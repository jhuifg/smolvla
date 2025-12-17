import os
import sys
import time
from loguru import logger
import torch as th
from dual_replay_buffer import DualReplayBuffer
from her_dual_replay_buffer import HerDualReplayBuffer
from her_wrappers import FR5GoalEnvWrapper
from reward import RewardCfg  # 导入奖励配置以获取默认值

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# utils 路径
utils_dir = os.path.join(os.path.dirname(__file__), "..", "utils")
utils_dir = os.path.abspath(utils_dir)
if utils_dir not in sys.path:
    sys.path.append(utils_dir)

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import (
    EvalCallback, CallbackList, CheckpointCallback
)
from stable_baselines3.common.buffers import ReplayBuffer  # 标准ReplayBuffer
from drb_schedule_callback import DRBScheduleCallback
from unified_metrics_callback import UnifiedMetricsCallback  # 统一的指标和进度回调
from success_rate_early_stopping import SuccessRateEarlyStoppingCallback  # 成功率早停
from learning_rate_schedule_callback import LearningRateScheduleCallback, PerformanceBasedLRScheduler  # 学习率调度
from arguments import get_args
from Fr5_env import FR5_Env

# =========================
# 基本配置
# =========================
now = time.strftime('%m%d-%H%M%S', time.localtime())
args, kwargs = get_args()

# 读取 reward.py 中的默认配置
reward_cfg = RewardCfg()

models_dir = args.models_dir
logs_dir = args.logs_dir
checkpoints = args.checkpoints
test = args.test
USE_HER = bool(getattr(args, "use_her", False))
USE_DRB = bool(getattr(args, "use_drb", False))  # 是否使用DualReplayBuffer
her_goal_selection = getattr(args, "her_goal_selection", "future")
her_n_sampled_goal = int(getattr(args, "her_n_sampled_goal", 4))
# 从 reward.py 读取默认值，确保一致性
her_distance_threshold = float(getattr(args, "her_distance_threshold", reward_cfg.reach_success_threshold))
her_lift_target = float(getattr(args, "her_lift_target", 0.0))  # 到达任务不需要抬升
resume_path = getattr(args, "resume_path", "") or getattr(args, "model_path", "")
moving_target = bool(getattr(args, "moving_target", True))
static_target_pos = getattr(args, "static_target_pos", None)

os.makedirs(models_dir, exist_ok=True)
os.makedirs(logs_dir, exist_ok=True)
os.makedirs(checkpoints, exist_ok=True)

# 全局随机种子（也会传给算法）
BASE_SEED = getattr(args, "seed", 42)
set_random_seed(BASE_SEED)

# =========================
# 环境工厂
# =========================
def make_env(i, gui=False, log_each_env=True):
    """
    i: 子环境编号
    gui: 是否开启 GUI（训练时仅在 i==0 的 Dummy 评估环境用）
    log_each_env: 是否为每个子环境单独写日志文件
    """
    def _init():
        # 为每个子环境设不同种子，便于复现与去相关
        env = FR5_Env(
            gui=gui,
            seed=BASE_SEED + i,
            moving_target=moving_target,
            static_target_pos=static_target_pos,
        )
        # 每个子环境独立 Monitor 文件，避免并行写同一个路径
        if log_each_env:
            env = Monitor(env, os.path.join(logs_dir, f"env_{i}.csv"))
        else:
            env = Monitor(env, os.path.join(logs_dir, "eval_env.csv"))
        if USE_HER:
            # FR5GoalEnvWrapper会自动从reward.py的RewardCfg读取所有参数
            # 只需指定HER特有的参数即可
            env = FR5GoalEnvWrapper(
                env,
                distance_threshold=her_distance_threshold,  # 从命令行参数读取
                lift_target=her_lift_target,  # 到达任务固定为0
                # 以下参数会自动从RewardCfg读取，无需手动指定：
                # - success_bonus: 从reward.py的bonus_success读取
                # - distance_scale: 从reward.py的distance_scale读取
                # - step_cost: 从reward.py的abs(penalty_time)读取
                # - collision_penalty: 从reward.py的penalty_collision读取
                # HER专用参数（不在reward.py中）：
                distance_temperature=0.08,  # 控制HER奖励梯度，保持独立设置
            )
        # 不在 worker 里 render，避免多进程卡住/浪费算力
        # env.render()
        return env
    return _init

if __name__ == '__main__':
    if moving_target:
        logger.info("Target mode: conveyor moving target enabled")
    else:
        logger.info("Target mode: STATIC target enabled (conveyor motion disabled)")
        if static_target_pos is not None:
            logger.info(f"Static target fixed X position: {static_target_pos:.3f} m")
    # =========================
    # 训练环境（并行）
    # =========================
    num_train = 16
    train_env_fns = []
    for i in range(num_train):
        # 仅让第一个子环境启用 GUI，方便实时观察训练效果，其余保持 headless 以节省资源
        show_gui = (i == 0)
        train_env_fns.append(make_env(i, gui=show_gui, log_each_env=True))
    train_env = SubprocVecEnv(train_env_fns)
    # 在外层再包一层 VecMonitor 统计向量环境指标（可选但推荐）
    train_env = VecMonitor(train_env, filename=os.path.join(logs_dir, "vec_monitor.csv"))

    # 估算单个环境完成一圈需要的步数
    steps_per_cycle = int(train_env.get_attr("steps_per_cycle")[0])
    cycle_vector_steps = steps_per_cycle * num_train

    # =========================
    # 输出并记录环境空间信息
    # =========================
    sample_env = train_env.envs[0]
    obs_space = sample_env.observation_space
    action_space = sample_env.action_space
    
    # 获取环境配置信息
    env_config_info = []
    env_config_info.append(f"\n{'='*70}")
    env_config_info.append("环境配置信息")
    env_config_info.append(f"{'='*70}")
    
    # 目标模式
    env_config_info.append(f"\n目标模式: {'移动目标 (传送带运动)' if moving_target else '静态目标 (传送带关闭)'}")
    if not moving_target and static_target_pos is not None:
        env_config_info.append(f"  静态目标位置 (X轴): {static_target_pos:.3f} m")
    
    # 观测空间
    env_config_info.append(f"\n观测空间 (Observation Space):")
    env_config_info.append(f"  类型: {type(obs_space).__name__}")
    env_config_info.append(f"  形状: {obs_space.shape}")
    env_config_info.append(f"  维度: {obs_space.shape[-1] if len(obs_space.shape) > 0 else 0}")
    env_config_info.append(f"  数据范围: [{obs_space.low.min():.1f}, {obs_space.high.max():.1f}]")
    env_config_info.append(f"  数据类型: {obs_space.dtype}")
    
    # 观测空间组成说明
    if moving_target:
        obs_dim = obs_space.shape[-1]
        env_config_info.append(f"\n  观测维度组成 ({obs_dim} 维):")
        env_config_info.append(f"    1. 夹爪中心位置 (x, y, z): 3 维")
        env_config_info.append(f"    2. 机械臂关节角度 (joint 1-6): 6 维")
        env_config_info.append(f"    3. 目标当前位置 (x, y, z): 3 维")
        env_config_info.append(f"    4. 目标历史位置 (5 个历史位置 × 3): 15 维")
        env_config_info.append(f"    5. 目标历史速度 (5 个历史速度 × 3): 15 维")
        env_config_info.append(f"    总计: 3 + 6 + 3 + 15 + 15 = {obs_dim} 维")
        env_config_info.append(f"\n  说明: 包含历史轨迹信息用于预测传送带上移动目标的运动")
    else:
        obs_dim = obs_space.shape[-1]
        env_config_info.append(f"\n  观测维度组成 ({obs_dim} 维):")
        env_config_info.append(f"    1. 夹爪中心位置 (x, y, z): 3 维")
        env_config_info.append(f"    2. 机械臂关节角度 (joint 1-6): 6 维")
        env_config_info.append(f"    3. 目标当前位置 (x, y, z): 3 维")
        env_config_info.append(f"    总计: 3 + 6 + 3 = {obs_dim} 维")
        env_config_info.append(f"\n  说明: 静态目标不需要历史轨迹信息")
    
    # 动作空间
    env_config_info.append(f"\n动作空间 (Action Space):")
    env_config_info.append(f"  类型: {type(action_space).__name__}")
    env_config_info.append(f"  形状: {action_space.shape}")
    env_config_info.append(f"  维度: {action_space.shape[0] if len(action_space.shape) > 0 else 0}")
    env_config_info.append(f"  数据范围: [{action_space.low[0]:.1f}, {action_space.high[0]:.1f}]")
    env_config_info.append(f"  数据类型: {action_space.dtype}")
    
    # 动作空间组成说明
    action_dim = action_space.shape[0] if len(action_space.shape) > 0 else 0
    env_config_info.append(f"\n  动作维度组成 ({action_dim} 维):")
    env_config_info.append(f"    机械臂 6 个关节的角度增量 (单位: 度)")
    env_config_info.append(f"    - Joint 1 (基座旋转)")
    env_config_info.append(f"    - Joint 2 (肩关节)")
    env_config_info.append(f"    - Joint 3 (肘关节)")
    env_config_info.append(f"    - Joint 4 (腕关节 1)")
    env_config_info.append(f"    - Joint 5 (腕关节 2)")
    env_config_info.append(f"    - Joint 6 (腕关节 3)")
    env_config_info.append(f"\n  说明: 夹爪由环境自动控制，不包含在动作空间中")
    
    # 训练环境配置
    env_config_info.append(f"\n训练环境配置:")
    env_config_info.append(f"  并行环境数量: {num_train}")
    env_config_info.append(f"  每个 episode 最大步数: 300")
    env_config_info.append(f"  传送带完整一圈步数: {steps_per_cycle}")
    env_config_info.append(f"  向量环境每圈步数: {cycle_vector_steps} ({steps_per_cycle} × {num_train})")
    
    env_config_info.append(f"{'='*70}\n")
    
    # 输出到终端
    for line in env_config_info:
        logger.info(line)
    
    # 保存到文件
    env_config_file = os.path.join(logs_dir, "environment_config.txt")
    with open(env_config_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(env_config_info))
    logger.info(f"环境配置信息已保存到: {env_config_file}")

    # =========================
    # 评估环境（独立、单进程）
    # =========================
    # 用 DummyVecEnv 包一层单环境，互不干扰，评估更稳定
    eval_env = DummyVecEnv([make_env(0, gui=False, log_each_env=False)])
    eval_env = VecMonitor(eval_env, filename=os.path.join(logs_dir, "eval_vec_monitor.csv"))

    # =========================
    # Logger
    # =========================
    new_logger = configure(logs_dir, ["stdout", "csv", "tensorboard"])

    # =========================
    # SAC 超参数
    # =========================
    policy_kwargs = dict(
        optimizer_class=th.optim.AdamW,  # L2 正则
        optimizer_kwargs=dict(weight_decay=1e-5),
    )
    policy_name = "MultiInputPolicy" if USE_HER else "MlpPolicy"

    dual_buffer_kwargs = dict(
        alpha_tau=0.2,
        zeta=0.0,
        reward_window=5000,
    )
    her_buffer_kwargs = dict(
        n_sampled_goal=her_n_sampled_goal,
        goal_selection_strategy=her_goal_selection,
        alpha_tau=dual_buffer_kwargs["alpha_tau"],
        zeta=dual_buffer_kwargs["zeta"],
        reward_window=dual_buffer_kwargs["reward_window"],
        her_ratio=0.8,
    )
    
    # 根据环境和HER配置动态计算合适的 learning_starts
    # 对于HER，需要收集足够多样化的goal来有效学习
    if USE_HER:
        # HER需要更多初始经验来生成有用的hindsight goal
        # 建议：至少20-30个episode的经验
        recommended_warmup_episodes = 25
    else:
        # 普通SAC可以用较少的warmup
        recommended_warmup_episodes = 15
    
    # 计算实际的learning_starts（考虑并行环境）
    initial_learning_starts = int(num_train * 300 * recommended_warmup_episodes)
    logger.info(f"推荐的 learning_starts: {initial_learning_starts} 步 "
                f"(约 {recommended_warmup_episodes} 个向量episode)")

    # 选择ReplayBuffer类型：HER+DRB / 纯HER / 纯DRB / 标准Buffer
    if USE_HER and USE_DRB:
        replay_buffer_class = HerDualReplayBuffer
        replay_buffer_kwargs = her_buffer_kwargs
        logger.info("使用 HerDualReplayBuffer (HER + 优先级采样)")
    elif USE_HER:
        from stable_baselines3.her.her_replay_buffer import HerReplayBuffer
        replay_buffer_class = HerReplayBuffer
        replay_buffer_kwargs = {
            "n_sampled_goal": her_n_sampled_goal,
            "goal_selection_strategy": her_goal_selection,
        }
        logger.info("使用 HerReplayBuffer (仅HER，无优先级采样)")
    elif USE_DRB:
        replay_buffer_class = DualReplayBuffer
        replay_buffer_kwargs = dual_buffer_kwargs
        logger.info("使用 DualReplayBuffer (仅优先级采样，无HER)")
    else:
        replay_buffer_class = ReplayBuffer
        replay_buffer_kwargs = {}
        logger.info("使用标准 ReplayBuffer (基线SAC)")

    model = None
    if resume_path and os.path.isfile(resume_path):
        logger.info(f"从 {resume_path} 恢复模型进行训练")
        custom_objects = {
            "policy_kwargs": policy_kwargs,
            "replay_buffer_class": replay_buffer_class,
            "replay_buffer_kwargs": replay_buffer_kwargs,
        }
        model = SAC.load(
            resume_path,
            env=train_env,
            custom_objects=custom_objects,
            print_system_info=True,
        )
    else:
        if resume_path:
            logger.warning(f"未找到可用的模型文件 {resume_path} ，将从头训练新模型")
        model_kwargs = dict(
            policy=policy_name,
            env=train_env,
            verbose=1,
            tensorboard_log=logs_dir,
            learning_rate=3e-4,
            buffer_size=1_000_000,
            learning_starts=initial_learning_starts,  # 使用动态计算的值
            batch_size=512,
            gamma=0.99,
            tau=0.005,
            train_freq=1,
            gradient_steps=2,
            ent_coef="auto",
            target_update_interval=1,
            device="cuda",
            seed=BASE_SEED,
            policy_kwargs=policy_kwargs,
            replay_buffer_class=replay_buffer_class,
            replay_buffer_kwargs=replay_buffer_kwargs,
        )
        logger.info(f"从头训练新模型，learning_starts={initial_learning_starts}")
        model = SAC(**model_kwargs)

    # Stable-Baselines3 默认不保存 replay buffer（太大），所以无论新训练还是恢复都需要初始化
    # 但恢复训练时可以降低 learning_starts，因为网络权重已经训练过
    logger.info("初始化 replay buffer（SB3默认不保存buffer到checkpoint）")
    if USE_HER and USE_DRB:
        # HER + DualReplayBuffer
        model.replay_buffer = HerDualReplayBuffer(
            buffer_size=model.buffer_size,
            observation_space=model.observation_space,
            action_space=model.action_space,
            env=train_env,
            device=model.device,
            n_envs=model.n_envs,
            optimize_memory_usage=model.optimize_memory_usage,
            handle_timeout_termination=getattr(model, "_handle_timeout_termination", True),
            n_sampled_goal=replay_buffer_kwargs["n_sampled_goal"],
            goal_selection_strategy=replay_buffer_kwargs["goal_selection_strategy"],
            alpha_tau=replay_buffer_kwargs["alpha_tau"],
            zeta=replay_buffer_kwargs["zeta"],
            reward_window=replay_buffer_kwargs["reward_window"],
        )
        if hasattr(model.replay_buffer, "set_env"):
            try:
                model.replay_buffer.set_env(train_env)
            except ValueError:
                pass
    elif USE_HER:
        # 纯HER（标准HerReplayBuffer）
        from stable_baselines3.her.her_replay_buffer import HerReplayBuffer
        model.replay_buffer = HerReplayBuffer(
            buffer_size=model.buffer_size,
            observation_space=model.observation_space,
            action_space=model.action_space,
            env=train_env,
            device=model.device,
            n_envs=model.n_envs,
            optimize_memory_usage=model.optimize_memory_usage,
            handle_timeout_termination=getattr(model, "_handle_timeout_termination", True),
            n_sampled_goal=replay_buffer_kwargs["n_sampled_goal"],
            goal_selection_strategy=replay_buffer_kwargs["goal_selection_strategy"],
        )
        if hasattr(model.replay_buffer, "set_env"):
            try:
                model.replay_buffer.set_env(train_env)
            except ValueError:
                pass
    elif USE_DRB:
        # 纯DualReplayBuffer（无HER）
        model.replay_buffer = DualReplayBuffer(
            buffer_size=model.buffer_size,
            observation_space=model.observation_space,
            action_space=model.action_space,
            device=model.device,
            n_envs=model.n_envs,
            optimize_memory_usage=model.optimize_memory_usage,
            **dual_buffer_kwargs,
        )
    else:
        # 标准ReplayBuffer（基线SAC）
        model.replay_buffer = ReplayBuffer(
            buffer_size=model.buffer_size,
            observation_space=model.observation_space,
            action_space=model.action_space,
            device=model.device,
            n_envs=model.n_envs,
            optimize_memory_usage=model.optimize_memory_usage,
        )
    
    # 如果是恢复训练，将 learning_starts 设为较小值，避免重复探索
    if resume_path and os.path.isfile(resume_path):
        # 设置为一个较小的值，例如1000步，让模型快速开始利用已训练的网络
        model.learning_starts = 1000
        logger.info(f"恢复训练模式：降低 learning_starts 至 {model.learning_starts} 步（网络权重已训练）")

    if resume_path and os.path.isfile(resume_path):
        model.num_timesteps = 0

    # 确保 HER 回放在采集完至少两轮向量 episode 后才开始训练，避免尚未写入完整 episode 时采样
    if USE_HER:
        current_learning_starts = int(getattr(model, "learning_starts", 0))
        resume_timesteps = int(getattr(model, "num_timesteps", 0))
        her_warmup_episodes = 2
        min_learning_starts = int(cycle_vector_steps * her_warmup_episodes)
        target_learning_starts = resume_timesteps + min_learning_starts
        if current_learning_starts < target_learning_starts:
            logger.warning(
                f"learning_starts={current_learning_starts} 过低，提升至 {target_learning_starts} "
                f"(当前已训练 {resume_timesteps} 向量步，需额外收集 ≈{her_warmup_episodes} 个向量 episode) "
                "以避免 HerDualReplayBuffer 在首个 episode 结束前尝试采样"
            )
            model.learning_starts = target_learning_starts

    model.set_logger(new_logger)

    # =========================
    # 训练调度
    # =========================
    if getattr(args, "timesteps", 0) and args.timesteps > 0:
        TIMESTEPS = args.timesteps
        env_steps_per_episode = max(1, TIMESTEPS // num_train)
        if env_steps_per_episode < steps_per_cycle:
            logger.warning(
                "自定义 timesteps ({}) 每个向量 episode 仅约 {} 步/环境, 少于完整一圈 {} 步".format(
                    TIMESTEPS, env_steps_per_episode, steps_per_cycle
                )
            )
    else:
        TIMESTEPS = cycle_vector_steps
        env_steps_per_episode = steps_per_cycle
    TOTAL_EPISODES = 10000
    total_ts = TIMESTEPS * TOTAL_EPISODES
    total_env_steps = env_steps_per_episode * TOTAL_EPISODES

    # —— 频率参数按并行环境修正 ——
    # SB3 在 VecEnv 下每次 step 会推进 num_envs 个 transition
    eval_every_transitions = 500000  # 降低评估频率：50万步评估一次（约每104个episode）
    eval_freq = max(1, eval_every_transitions // num_train)  # 约每 500k transition 评估一次

    ckpt_every_transitions = 50_000  # 降低保存频率：5万步保存一次（约每10个episode）
    ckpt_freq = max(1, ckpt_every_transitions // num_train)

    # =========================
    # 回调
    # =========================
    # UnifiedMetricsCallback: 统一记录所有训练指标
    # - 记录详细奖励分解（distance/pose/event）到 TensorBoard
    # - 保存训练历史到 JSON 文件
    # - 显示训练进度
    # - log_interval=30: 每30个完成的episode统计并记录到TensorBoard
    # - save_freq=100: 每100个episode保存历史数据到JSON文件
    unified_metrics_callback = UnifiedMetricsCallback(
        save_path=logs_dir, 
        log_interval=30,
        save_freq=100, 
        verbose=1
    )
    
    # CheckpointCallback: 定期保存检查点
    checkpoint_callback = CheckpointCallback(
        save_freq=ckpt_freq,
        save_path=checkpoints,
        name_prefix="fr5_model"
    )
    
    # EvalCallback: 定期评估模型性能
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=models_dir,
        log_path=logs_dir,
        eval_freq=eval_freq,
        deterministic=True,
        render=False,
        n_eval_episodes=20  # 训练期先少一点，加快外环迭代；收敛后可调到 50
    )
    
    # SuccessRateEarlyStoppingCallback: 成功率早停
    # 当成功率达到90%并稳定收敛时自动停止训练
    # 注意：此回调会额外进行评估，建议评估频率不要太高
    early_stopping_callback = SuccessRateEarlyStoppingCallback(
        target_success_rate=0.90,      # 目标成功率90%
        convergence_window=10,         # 最近10次评估
        convergence_std_threshold=0.05,  # 标准差<5%视为收敛
        min_evaluations=20,            # 至少评估20次后才考虑早停
        check_freq=eval_freq * 2,      # 降低检查频率为EvalCallback的一半，避免重复评估
        eval_env=eval_env,             # 使用评估环境
        n_eval_episodes=10,            # 减少评估episode数量
        verbose=1
    )
    
    # LearningRateScheduleCallback: 学习率调度
    # 使用余弦退火策略平滑降低学习率，防止后期训练不稳定
    lr_schedule_callback = LearningRateScheduleCallback(
        initial_lr=3e-4,               # 初始学习率
        final_lr=1e-5,                 # 最终学习率
        total_timesteps=total_ts,      # 总训练步数
        schedule_type='cosine',        # 余弦退火调度
        warmup_steps=10_000,           # 预热步数
        verbose=1
    )
    
    # PerformanceBasedLRScheduler: 性能保护型学习率调度
    # 检测性能下降并自动降低学习率，防止灾难性遗忘
    performance_lr_scheduler = PerformanceBasedLRScheduler(
        initial_lr=3e-4,               # 初始学习率
        min_lr=1e-6,                   # 最小学习率
        patience=3,                    # 容忍3次性能下降
        reduction_factor=0.5,          # 每次降低50%
        performance_threshold=0.2,     # 性能下降20%触发
        check_freq=50_000,             # 每5万步检查一次
        verbose=1
    )

    # 组合所有回调
    callback_list = [
        unified_metrics_callback,  # 统一的指标记录（替代了TensorboardCallback、MetricsCallback和ProgressCallback）
        checkpoint_callback,
        eval_callback,
        early_stopping_callback,   # 早停回调
        lr_schedule_callback,      # 学习率调度
        performance_lr_scheduler,  # 性能保护型学习率调度
    ]
    
    # 仅在使用DRB时添加DRB调度回调
    if USE_DRB:
        drb_schedule_callback = DRBScheduleCallback(total_timesteps=total_ts, verbose=1)
        callback_list.append(drb_schedule_callback)
        logger.info("已启用 DRB 自适应调度")
    
    logger.info("已启用成功率早停：目标90%成功率并收敛后自动停止训练")
    logger.info("已启用学习率调度：余弦退火 + 性能保护双重机制")
    logger.info(f"  - 余弦退火: {3e-4:.2e} → {1e-5:.2e} (总步数 {total_ts:,})")
    logger.info(f"  - 性能保护: 检测到性能下降时自动降低学习率")
    
    callbacks = CallbackList(callback_list)

    # =========================
    # 日志输出
    # =========================
    logger.info(f"\n{'='*60}")
    logger.info(
        f"开始训练! 每个 episode {TIMESTEPS} 向量步 (≈{env_steps_per_episode} 步/环境), 共 {TOTAL_EPISODES} 个 episodes"
    )
    
    # 显示算法配置
    algo_config = "Soft Actor-Critic (SAC)"
    if USE_HER and USE_DRB:
        algo_config += " + HER + DualReplayBuffer"
    elif USE_HER:
        algo_config += " + HER"
    elif USE_DRB:
        algo_config += " + DualReplayBuffer"
    else:
        algo_config += " (基线)"
    logger.info(f"使用算法: {algo_config}")
    logger.info(f"预计总训练步数: {total_ts:,} 向量步 (~{total_env_steps:,} 步/环境)")
    logger.info(f"模型保存目录: {models_dir}")
    logger.info(f"日志保存目录: {logs_dir}")
    logger.info(f"检查点保存目录: {checkpoints}")
    logger.info(f"{'='*60}\n")

    # =========================
    # 主训练循环
    # =========================
    for episode in range(TOTAL_EPISODES):
        logger.info(f"\n{'='*60}")
        logger.info(f"开始训练 Episode {episode}")
        logger.info(f"{'='*60}")

        model.learn(
            total_timesteps=TIMESTEPS,
            tb_log_name=f"SAC-run-episode{episode}",
            reset_num_timesteps=False,   # 累积步数，便于学习率/日志连续
            callback=callbacks,
            log_interval=10
        )

        # 保存当前模型
        ep_model_path = os.path.join(models_dir, f"SAC-run-episode{episode}")
        model.save(ep_model_path)
        logger.info(f"************** episode {episode} saved to {ep_model_path} **************")

    # 训练完成总结
    logger.info(f"\n{'='*60}")
    logger.info("训练完成!")
    logger.info(f"{'='*60}")
    logger.info(f"最终模型已保存到: {models_dir}")
    logger.info(f"训练历史与日志见: {logs_dir}")
    logger.info(f"检查点保存目录: {checkpoints}")
    logger.info(f"\n查看训练曲线:")
    logger.info(f"  方法1: tensorboard --logdir {logs_dir}")
    logger.info(f"  方法2: python FR_Gym/plot_training_results.py --history {logs_dir}/training_history.json")
    logger.info(f"{'='*60}\n")
