import os
import sys
os.environ['KMP_DUPLICATE_LIB_OK']='True'
utils_dir = os.path.join(os.path.dirname(__file__), "..", "utils")
utils_dir = os.path.abspath(utils_dir)
if utils_dir not in sys.path:
    sys.path.append(utils_dir)

from stable_baselines3 import A2C,PPO,DDPG,TD3,SAC
from stable_baselines3.common.vec_env import DummyVecEnv,SubprocVecEnv
from Fr5_env import FR5_Env
import time

from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback,CallbackList,BaseCallback,CheckpointCallback
from Callback import TensorboardCallback
from enhanced_callbacks import MetricsCallback, ProgressCallback
from loguru import logger
from arguments import get_args

now = time.strftime('%m%d-%H%M%S', time.localtime())
args, kwargs = get_args()

# HACK
models_dir = args.models_dir
logs_dir = args.logs_dir
checkpoints = args.checkpoints
test = args.test

def make_env(i):
    def _init():
        if i == 0:
            env = FR5_Env(gui=True)
        else:
            env = FR5_Env(gui=False)
        env = Monitor(env, logs_dir)
        env.render()
        env.reset()
        return env
    set_random_seed(0)
    return _init

if __name__ == '__main__':
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    if not os.path.exists(logs_dir):    
        os.makedirs(logs_dir)
    if not os.path.exists(checkpoints):
        os.makedirs(checkpoints)

    # Instantiate the env
    num_train = 16
    env = SubprocVecEnv([make_env(i) for i in range(num_train)])
    # env = DummyVecEnv([make_env() for i in range(num_train)])
    
    new_logger = configure(logs_dir, ["stdout", "csv", "tensorboard"])

    # HACK
    # Define and Train the agent
    # 从头开始训练的配置
    model = SAC(
        "MlpPolicy",
        env,
        verbose=1, 
        tensorboard_log=logs_dir,
        learning_rate=3e-4,
        buffer_size=1000_000,
        learning_starts=20_000,
        batch_size=256,
        gamma=0.99,
        tau=0.005,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
        target_update_interval=1,
        device="cuda",
    )
    # model = SAC(
    #         policy = "MlpPolicy",
    #         env = env,
    #         learning_rate = 3e-4,
    #         buffer_size = 1_000_000,
    #         learning_starts = 10000,
    #         batch_size = 256,
    #         tau = 0.005,
    #         gamma = 0.99,
    #         train_freq = 1,
    #         gradient_steps = 1,
    #         action_noise = None,
    #         use_sde = False,
    #         ent_coef = "auto",
    #         target_update_interval = 1,
    #         target_entropy = "auto",
    #         tensorboard_log = logs_dir,
    #         verbose = 1,
    #         seed = None,
    #         device = "cuda",
    #         _init_setup_model = True)
    
    # 加载已有模型继续训练
    # model = SAC.load("/home/mortal/RLshiyan/dynamic-grasp/models/SAC/1031-114156/best_model.zip",
    #                   env=env,
    #                   print_system_info=True)

    model.set_logger(new_logger)
    
    # 训练配置
    TIMESTEPS = args.timesteps
    TOTAL_EPISODES = 1000  # 总训练轮次
    
    # 创建回调函数
    tensorboard_callback = TensorboardCallback()
    metrics_callback = MetricsCallback(save_path=logs_dir, log_interval=100, verbose=1)
    progress_callback = ProgressCallback(total_timesteps=TIMESTEPS * TOTAL_EPISODES, verbose=1)
    checkpoint_callback = CheckpointCallback(save_freq=10000, save_path=checkpoints, 
                                            name_prefix='fr5_model')
    
    # 创建测试环境回调函数
    eval_callback = EvalCallback(env, best_model_save_path=models_dir,
                             log_path=logs_dir, eval_freq=5000,
                             deterministic=True, render=False, n_eval_episodes=50)

    # 合并所有回调
    callbacks = CallbackList([
        metrics_callback,
        progress_callback,
        checkpoint_callback,
        eval_callback,
        tensorboard_callback
    ])
    
    logger.info(f"\n{'='*60}")
    logger.info(f"开始训练! 每个episode {TIMESTEPS} 步, 共{TOTAL_EPISODES}个episodes")
    logger.info("使用算法: Soft Actor-Critic (SAC)")
    logger.info(f"预计总训练步数: {TIMESTEPS * TOTAL_EPISODES:,} 步")
    logger.info(f"模型保存目录: {models_dir}")
    logger.info(f"日志保存目录: {logs_dir}")
    logger.info(f"检查点保存目录: {checkpoints}")
    logger.info(f"{'='*60}\n")
    
    for eposide in range(TOTAL_EPISODES):
        logger.info(f"\n{'='*60}")
        logger.info(f"开始训练 Episode {eposide}")
        logger.info(f"{'='*60}")
        
        model.learn(total_timesteps=TIMESTEPS,
                    tb_log_name=f"SAC-run-eposide{eposide}", # TensorBoard 日志运行的名称
                    reset_num_timesteps=False,  # 是否重置模型的当前时间步数
                    callback=callbacks,  # 在每一步调用的回调
                    log_interval=10  #  记录一次信息的时间步数
                    )
        
        # 保存模型
        model.save(models_dir+f"/SAC-run-eposide{eposide}")
        logger.info(f"**************eposide--{eposide} saved**************")
    
    logger.info("\n训练完成!")
    logger.info(f"最终模型已保存到: {models_dir}")
    logger.info(f"训练历史已保存到: {logs_dir}/training_history.json")
    logger.info(f"\n使用以下命令绘制训练曲线:")
    logger.info(f"python FR_Gym/plot_training_results.py --logs-dir {logs_dir}")
