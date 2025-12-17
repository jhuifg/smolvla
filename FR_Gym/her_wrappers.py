import importlib  # 导入 importlib 模块以便动态加载模块

import numpy as np  # 导入 NumPy 以进行数组处理
import gymnasium as gym  # 导入 Gymnasium 以构建强化学习环境
from gymnasium import spaces  # 从 Gymnasium 中导入 spaces 用于定义空间


def _resolve_goal_env() -> type[gym.Env]:  # pragma: no cover - runtime import guard
    for module_name, attr_name in ("gymnasium.core", "GoalEnv"), ("gymnasium.envs.goal_env", "GoalEnv"):  # 遍历可能的 GoalEnv 定义位置
        try:
            module = importlib.import_module(module_name)  # 动态导入模块
            goal_cls = getattr(module, attr_name, None)  # 从模块中获取 GoalEnv 类
            if goal_cls is not None:
                return goal_cls  # 找到后立即返回
        except ImportError:
            continue  # 模块导入失败则忽略继续尝试

    class _GoalEnvFallback(gym.Env):
        """Minimal stand-in when Gymnasium lacks GoalEnv."""  # 当找不到 GoalEnv 时提供最小占位实现

    return _GoalEnvFallback  # 返回占位环境类


_GymGoalEnv = _resolve_goal_env()  # 解析并缓存 GoalEnv 类

try:  # Support both package and script execution
    from .reward import RewardCfg
except ImportError:  # pragma: no cover - fallback when run as script
    try:
        from reward import RewardCfg
    except ImportError:  # pragma: no cover - ultimate fallback
        RewardCfg = None


def _ensure_float32(array_like):  # 将输入转换为 float32 类型的数组
    arr = np.asarray(array_like, dtype=np.float32)  # 使用 np.asarray 转换并指定 dtype
    return arr.astype(np.float32)  # 确保返回值为 float32


class FR5GoalEnvWrapper(_GymGoalEnv):
    """Wrap ``FR5_Env`` to provide a goal-based interface compatible with HER.

    Reach-task semantics:
    - Achieved goal encodes [distance, lift_height].
    - Success is triggered purely by the distance term falling below the
        configured threshold (default 0.02m ≈ 2cm).
    - The lift dimension is kept for logging / optional shaping but no longer
        gates the success predicate.
    """

    metadata = {"render_modes": ["human"], "render_fps": 30}  # 指定渲染模式和帧率信息

    def __init__(
        self,
        env: gym.Env,
        *,
        distance_threshold: float = 0.02,  # 对应 reward.py 的 reach_success_threshold
        lift_target: float | None = 0.0,   # 到达任务固定为0，不需要抬升
        success_bonus: float | None = None,  # None表示从reward.py自动读取
        distance_scale: float | None = None,  # None表示从reward.py自动读取
        distance_temperature: float = 0.08,  # HER专用温度参数，控制奖励梯度
        lift_scale: float = 25.0,  # 到达任务不使用，保留兼容性
        step_cost: float | None = None,  # None表示从reward.py自动读取
        collision_penalty: float | None = None,  # None表示从reward.py自动读取
    ) -> None:
        super().__init__()  # 初始化父类 GoalEnv
        self.env = env  # 保存被包装的原始环境

        # 从 reward.py 读取默认值（如果参数为None）
        if RewardCfg is not None:
            cfg = RewardCfg()
            # 使用提供的值，或从RewardCfg读取
            if success_bonus is None:
                success_bonus = float(getattr(cfg, "bonus_success", 5000.0))
            if distance_scale is None:
                distance_scale = float(getattr(cfg, "distance_scale", 5.0))
            if step_cost is None:
                step_cost = float(abs(getattr(cfg, "penalty_time", 0.1)))
            if collision_penalty is None:
                collision_penalty = float(getattr(cfg, "penalty_collision", -100.0))
        else:
            # RewardCfg导入失败时的后备默认值
            if success_bonus is None:
                success_bonus = 5000.0
            if distance_scale is None:
                distance_scale = 5.0
            if step_cost is None:
                step_cost = 0.1
            if collision_penalty is None:
                collision_penalty = -100.0

        self.distance_threshold = float(distance_threshold)  # 设定距离阈值并转为浮点数
        if lift_target is None:
            lift_target = 0.0
        self.lift_target = float(max(0.0, lift_target))  # 仅用于奖励塑形，不再影响成功判定
        self.success_bonus = float(success_bonus)  # 设置成功奖励
        self.distance_scale = float(distance_scale)  # 设置距离奖励缩放
        self.distance_temperature = float(max(distance_temperature, 1e-4))  # 设置距离软阈值（防止为零）
        self.lift_scale = float(lift_scale)  # 设置抬升奖励的缩放系数
        self.step_cost = float(step_cost)  # 设置每步代价
        self.collision_penalty = float(collision_penalty)  # 设置碰撞惩罚

        # Achieved/desired goal is 2-dim: [distance, lift_height]
        goal_low = np.zeros(2, dtype=np.float32)  # 定义目标下界为零向量
        goal_high = np.array([np.finfo(np.float32).max, np.finfo(np.float32).max], dtype=np.float32)  # 定义目标上界为 float32 最大值

        self.observation_space = spaces.Dict(
            {
                "observation": self._transform_observation_space(env.observation_space),  # 原始观测空间转换
                "achieved_goal": spaces.Box(low=goal_low, high=goal_high, dtype=np.float32),  # 实际达到的目标空间
                "desired_goal": spaces.Box(low=goal_low.copy(), high=goal_high.copy(), dtype=np.float32),  # 期望目标空间
            }
        )
        self.action_space = env.action_space  # 动作空间与原环境一致
        self._env_chain_cache = None  # 初始化环境链缓存

    def _env_chain(self) -> list[gym.Env]:
        if self._env_chain_cache is not None:
            return self._env_chain_cache  # 若已缓存则直接返回
        chain: list[gym.Env] = []  # 初始化环境链列表
        target: gym.Env | None = self.env  # 从当前环境开始
        visited: set[int] = set()  # 记录已访问环境的 id 防循环
        while target is not None and id(target) not in visited:
            chain.append(target)  # 将当前环境加入链
            visited.add(id(target))  # 标记已访问
            target = getattr(target, "env", None)  # 继续向下获取被包装的环境
        self._env_chain_cache = chain  # 缓存结果
        return chain  # 返回环境链

    _MISSING = object()

    def _find_attr(self, name: str, default: object = _MISSING):
        for target in self._env_chain():
            if hasattr(target, name):
                return getattr(target, name)  # 若某层环境有该属性则返回
        if default is not self._MISSING:
            return default  # 若提供默认值则返回默认值
        raise AttributeError(name)  # 否则抛出属性不存在异常

    def _unwrap_base_env(self) -> gym.Env:
        chain = self._env_chain()  # 获取环境链列表
        return chain[-1]  # 返回最内层（底层）环境

    # ---------------------------------------------------------------------
    # Goal helpers
    # ---------------------------------------------------------------------
    def _transform_observation_space(self, space: spaces.Space) -> spaces.Space:
        if isinstance(space, spaces.Box) and len(space.shape) == 2 and space.shape[0] == 1:
            return spaces.Box(low=space.low.flatten(), high=space.high.flatten(), dtype=space.dtype)  # 将单行矩阵展平成向量
        return space  # 其他情况保持不变

    def _current_goal(self) -> tuple[np.ndarray, np.ndarray]:
        get_distance = self._find_attr("_get_gripper_to_target_distance")  # 获取距离计算函数
        distance = get_distance()  # 计算当前夹爪到目标距离

        # Reuse helper to compute lift height
        base_env = self._unwrap_base_env()  # 获取底层环境
        lift_height = getattr(base_env, "max_lift_height", 0.0)  # 获取已记录的最大抬升高度
        if hasattr(base_env, "_get_target_lift_height"):
            # 调用环境内置方法实时计算抬升高度
            lift_height = float(base_env._get_target_lift_height())

        achieved_goal = np.array([distance, lift_height], dtype=np.float32)  # 构造实际目标
        desired_goal = np.array([self.distance_threshold, self.lift_target], dtype=np.float32)  # 构造期望目标
        return achieved_goal, desired_goal  # 返回双目标元组

    def _wrap_observation(self, observation: np.ndarray) -> dict[str, np.ndarray]:
        achieved_goal, desired_goal = self._current_goal()  # 获取当前目标信息
        obs = observation  # 保存原始观测
        if obs.ndim == 2 and obs.shape[0] == 1:
            obs = obs.flatten()  # 如果是单行二维数组则展平
        return {
            "observation": _ensure_float32(obs),  # 转换观测为 float32
            "achieved_goal": _ensure_float32(achieved_goal),  # 转换实际目标为 float32
            "desired_goal": _ensure_float32(desired_goal),  # 转换期望目标为 float32
        }

    # ---------------------------------------------------------------------
    # gym.GoalEnv API
    # ---------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        observation, info = self.env.reset(seed=seed, options=options)  # 调用底层环境重置
        self._env_chain_cache = None  # 重置环境链缓存
        return self._wrap_observation(observation), info  # 返回包装后的观测与信息

    def step(self, action):
        observation, original_reward, terminated, truncated, info = self.env.step(action)
        wrapped_obs = self._wrap_observation(observation)
        achieved_goal = wrapped_obs["achieved_goal"]
        desired_goal = wrapped_obs["desired_goal"]
        her_reward = self.compute_reward(achieved_goal, desired_goal, info)
    
        # 确保info包含所有必要信息
        info = dict(info or {})
        info.setdefault("orig_reward", float(original_reward))
        info.setdefault("her_reward", float(her_reward))
    
        # 如果原始info有diagnostics，确保传递
        if "diagnostics" not in info and hasattr(self.env, "get_info_diagnostics"):
            info["diagnostics"] = self.env.get_info_diagnostics()
    
        return wrapped_obs, float(her_reward), terminated, truncated, info

    def compute_reward(self, achieved_goal, desired_goal, info):
        achieved_goal = np.asarray(achieved_goal, dtype=np.float32)
        desired_goal = np.asarray(desired_goal, dtype=np.float32)

        distance = achieved_goal[..., 0]
        target_distance = desired_goal[..., 0]
        success = (distance <= target_distance)

        # 1) Dense距离奖励（与reward.py一致）
        dense_distance = self.distance_scale * (np.exp(-distance / self.distance_temperature) - 1.0)
        reward = dense_distance - self.step_cost
    
        # 2) 分层接近奖励（与reward.py的proximity_bonus对应）
        # 使用NumPy向量化操作处理批量数据
        if RewardCfg is not None:
            cfg = RewardCfg()
            # 初始化proximity_bonus为0（支持标量和数组）
            proximity_bonus = np.zeros_like(distance, dtype=np.float32)
            
            # 使用np.where进行向量化条件赋值（分层递进）
            proximity_bonus = np.where(distance < getattr(cfg, "proximity_threshold_1", 0.05), 
                                      getattr(cfg, "proximity_bonus_1", 5.0), 
                                      proximity_bonus)
            proximity_bonus = np.where(distance < getattr(cfg, "proximity_threshold_2", 0.04), 
                                      getattr(cfg, "proximity_bonus_2", 10.0), 
                                      proximity_bonus)
            proximity_bonus = np.where(distance < getattr(cfg, "proximity_threshold_3", 0.03), 
                                      getattr(cfg, "proximity_bonus_3", 20.0), 
                                      proximity_bonus)
            proximity_bonus = np.where(distance < getattr(cfg, "proximity_threshold_4", 0.02), 
                                      getattr(cfg, "proximity_bonus_4", 40.0), 
                                      proximity_bonus)
        
            reward = reward + proximity_bonus
    
        # 3) 成功奖励
        reward = np.where(success, reward + self.success_bonus, reward)
    
        # 4) 碰撞惩罚（从info中提取）
        # HER在批量计算时，info可能是list of dicts
        if info is not None:
            # 统一处理为列表
            infos = [info] if isinstance(info, dict) else info
            
            # 创建碰撞掩码数组
            is_scalar = (reward.ndim == 0)
            batch_size = 1 if is_scalar else len(reward)
            collision_mask = np.zeros(batch_size, dtype=bool)
            
            for i, inf in enumerate(infos[:batch_size]):
                # 从diagnostics或直接从info中获取碰撞信息
                diagnostics = inf.get("diagnostics", {})
                collision_happened = bool(
                    diagnostics.get("collision_happened", False) or
                    diagnostics.get("conveyor_collision", False) or
                    diagnostics.get("table_collision", False) or
                    diagnostics.get("self_collision", False)
                )
                collision_mask[i] = collision_happened
            
            # 向量化应用碰撞惩罚
            if is_scalar:
                if collision_mask[0]:
                    reward = reward + self.collision_penalty
            else:
                reward = np.where(collision_mask, reward + self.collision_penalty, reward)

        return reward.astype(np.float32)

    # ------------------------------------------------------------------
    # Attribute forwarding & utilities
    # ------------------------------------------------------------------
    def __getattr__(self, name):
        # Ensure pickling works by avoiding recursion on standard attributes
        if name in {"env", "observation_space", "action_space", "_env_chain_cache"}:
            raise AttributeError(name)  # 避免访问核心属性时出现递归
        return self._find_attr(name)  # 其他属性委托给底层环境

    def render(self, *args, **kwargs):
        return self.env.render(*args, **kwargs)  # 直接调用底层环境的渲染

    def close(self):
        return self.env.close()  # 调用底层环境的关闭函数

    def seed(self, seed: int | None = None):
        if hasattr(self.env, "seed"):
            return self.env.seed(seed)  # 若底层环境支持设定随机种子则调用
        return None  # 否则返回 None

    def set_reward_params(
        self,
        *,
        distance_threshold: float | None = None,
        lift_target: float | None = None,
        success_bonus: float | None = None,
    ) -> None:
        if distance_threshold is not None:
            self.distance_threshold = float(distance_threshold)  # 动态更新距离阈值
        if lift_target is not None:
            self.lift_target = float(max(0.0, lift_target))  # 动态更新抬升目标（仅用于塑形）
        if success_bonus is not None:
            self.success_bonus = float(success_bonus)  # 动态更新成功奖励
        # clip to sane values
        self.distance_threshold = max(1e-4, self.distance_threshold)  # 防止阈值过小
        self.lift_target = max(0.0, self.lift_target)  # 抬升目标允许为零