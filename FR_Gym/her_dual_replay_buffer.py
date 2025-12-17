from __future__ import annotations  # 启用类型注解的未来特性

from collections import deque  # 导入双端队列，用于存储最近奖励
from typing import Any, Optional, Union  # 导入类型提示

import numpy as np  # 导入NumPy库，用于数值计算
import torch as th  # 导入PyTorch库，用于张量操作
from gymnasium import spaces  # 导入Gymnasium的空间定义

from stable_baselines3.common.type_aliases import DictReplayBufferSamples  # 导入重放缓冲区样本类型
from stable_baselines3.common.vec_env import VecEnv, VecNormalize  # 导入向量环境和标准化
from stable_baselines3.her.goal_selection_strategy import GoalSelectionStrategy  # 导入目标选择策略
from stable_baselines3.her.her_replay_buffer import HerReplayBuffer  # 导入HER重放缓冲区基类


class HerDualReplayBuffer(HerReplayBuffer):  # 定义HerDualReplayBuffer类，继承自HerReplayBuffer
    """Hindsight Experience Replay buffer augmented with dual-priority sampling."""  # 类文档字符串

    def __init__(  # 初始化方法
        self,
        buffer_size: int,  # 缓冲区大小
        observation_space: spaces.Dict,  # 观察空间
        action_space: spaces.Space,  # 动作空间
        env: VecEnv,  # 向量环境
        device: Union[th.device, str] = "auto",  # 设备
        n_envs: int = 1,  # 环境数量
        optimize_memory_usage: bool = False,  # 是否优化内存使用
        handle_timeout_termination: bool = True,  # 是否处理超时终止
        n_sampled_goal: int = 4,  # 采样目标数量
        goal_selection_strategy: Union[GoalSelectionStrategy, str] = "future",  # 目标选择策略
        copy_info_dict: bool = False,  # 是否复制信息字典
        alpha_tau: float = 0.2,  # tau参数
        zeta: float = 0.0,  # zeta阈值
        reward_window: int = 5000,  # 奖励窗口大小
        her_ratio: float = 0.8,  # HER比例
    ) -> None:
        super().__init__(  # 调用父类初始化
            buffer_size=buffer_size,
            observation_space=observation_space,
            action_space=action_space,
            env=env,
            device=device,
            n_envs=n_envs,
            optimize_memory_usage=optimize_memory_usage,
            handle_timeout_termination=handle_timeout_termination,
            n_sampled_goal=n_sampled_goal,
            goal_selection_strategy=goal_selection_strategy,
            copy_info_dict=copy_info_dict,
        )
        self.tau = float(np.clip(alpha_tau, 0.0, 1.0))  # 设置tau参数，限制在0到1之间
        self.zeta = float(zeta)  # 设置zeta阈值
        self.her_ratio = float(np.clip(her_ratio, 0.0, 1.0))  # 设置HER比例，限制在0到1之间
        self.recent_rewards: deque[float] = deque(maxlen=int(max(1, reward_window)))  # 初始化最近奖励队列
        self.high_priority = np.zeros((self.buffer_size, self.n_envs), dtype=bool)  # 初始化高优先级标志数组

    def set_tau_zeta(self, tau: Optional[float] = None, zeta: Optional[float] = None) -> None:  # 设置tau和zeta的方法
        if tau is not None:  # 如果tau不为None
            self.tau = float(np.clip(tau, 0.0, 1.0))  # 更新tau，限制在0到1之间
        if zeta is not None:  # 如果zeta不为None
            self.zeta = float(zeta)  # 更新zeta

    def adaptive_update(self, progress: float) -> None:  # 自适应更新方法
        progress = float(np.clip(progress, 0.0, 1.0))  # 限制进度在0到1之间
        self.tau = 0.2 + 0.5 * progress  # 根据进度更新tau
        if len(self.recent_rewards) > 1000:  # 如果最近奖励数量超过1000
            self.zeta = float(np.quantile(self.recent_rewards, 0.6))  # 更新zeta为最近奖励的60%分位数

    def add(  # type: ignore[override]  # 添加经验的方法
        self,
        obs: dict[str, np.ndarray],  # 当前观察
        next_obs: dict[str, np.ndarray],  # 下一个观察
        action: np.ndarray,  # 动作
        reward: np.ndarray,  # 奖励
        done: np.ndarray,  # 是否结束
        infos: list[dict[str, Any]],  # 信息列表
    ) -> None:
        to_clear: list[tuple[np.ndarray, int]] = []  # 初始化要清除的列表
        for env_idx in range(self.n_envs):  # 遍历每个环境
            episode_start = self.ep_start[self.pos, env_idx]  # 获取剧集开始位置
            episode_length = self.ep_length[self.pos, env_idx]  # 获取剧集长度
            if episode_length > 0:  # 如果剧集长度大于0
                episode_end = episode_start + episode_length  # 计算剧集结束位置
                episode_indices = np.arange(self.pos, episode_end) % self.buffer_size  # 计算剧集索引
                to_clear.append((episode_indices, env_idx))  # 添加到清除列表

        insert_pos = self.pos  # 记录插入位置
        super().add(obs, next_obs, action, reward, done, infos)  # 调用父类添加方法

        for episode_indices, env_idx in to_clear:  # 遍历要清除的剧集
            self.high_priority[episode_indices, env_idx] = False  # 重置高优先级标志

        rewards = np.asarray(reward, dtype=np.float32).reshape(-1)  # 将奖励转换为数组
        for r in rewards:  # 遍历奖励
            self.recent_rewards.append(float(r))  # 添加到最近奖励队列

        self.high_priority[insert_pos] = False  # 重置插入位置的高优先级
        env_count = min(rewards.shape[0], self.n_envs)  # 计算环境数量
        if env_count > 0:  # 如果环境数量大于0
            self.high_priority[insert_pos, :env_count] = rewards[:env_count] > self.zeta  # 设置高优先级

    def sample(  # 采样方法
        self, batch_size: int, env: Optional[VecNormalize] = None
    ) -> DictReplayBufferSamples:  # type: ignore[override]
        is_valid = self.ep_length > 0  # 检查有效的剧集
        if not np.any(is_valid):  # 如果没有有效剧集
            raise RuntimeError(  # 抛出运行时错误
                "Unable to sample before the end of the first episode. We recommend choosing a value "
                "for learning_starts that is greater than the maximum number of timesteps in the environment."
            )

        flat_valid = np.flatnonzero(is_valid)  # 获取有效索引的扁平数组
        high_candidates = np.flatnonzero(is_valid & self.high_priority)  # 获取高优先级候选
        low_candidates = np.flatnonzero(is_valid & ~self.high_priority)  # 获取低优先级候选

        target_high = int(batch_size * self.tau)  # 计算目标高优先级数量
        target_low = batch_size - target_high  # 计算目标低优先级数量

        high_indices = self._sample_candidate_indices(high_candidates, target_high)  # 采样高优先级索引
        low_indices = self._sample_candidate_indices(low_candidates, target_low)  # 采样低优先级索引

        selected = np.concatenate((high_indices, low_indices))  # 合并选定的索引
        if selected.size < batch_size:  # 如果选定数量小于批大小
            extra = self._sample_candidate_indices(flat_valid, batch_size - selected.size)  # 采样额外索引
            selected = np.concatenate((selected, extra))  # 合并额外索引
        elif selected.size > batch_size:  # 如果选定数量大于批大小
            selected = np.random.choice(selected, size=batch_size, replace=False)  # 随机选择

        if selected.size == 0:  # 如果没有选定索引
            raise RuntimeError("HerDualReplayBuffer: no samples available (buffer empty).")  # 抛出运行时错误

        np.random.shuffle(selected)  # 随机打乱选定索引
        batch_indices, env_indices = np.unravel_index(selected, is_valid.shape)  # 展开索引

        nb_virtual = int(self.her_ratio * batch_size)  # 计算虚拟样本数量
        virtual_batch_indices, real_batch_indices = np.split(batch_indices, [nb_virtual])  # 分割批索引
        virtual_env_indices, real_env_indices = np.split(env_indices, [nb_virtual])  # 分割环境索引

        real_data = self._get_real_samples(real_batch_indices, real_env_indices, env)  # 获取真实样本
        virtual_data = self._get_virtual_samples(virtual_batch_indices, virtual_env_indices, env)  # 获取虚拟样本

        observations = {  # 合并观察
            key: th.cat((real_data.observations[key], virtual_data.observations[key]))
            for key in virtual_data.observations.keys()
        }
        actions = th.cat((real_data.actions, virtual_data.actions))  # 合并动作
        next_observations = {  # 合并下一个观察
            key: th.cat((real_data.next_observations[key], virtual_data.next_observations[key]))
            for key in virtual_data.next_observations.keys()
        }
        dones = th.cat((real_data.dones, virtual_data.dones))  # 合并结束标志
        rewards = th.cat((real_data.rewards, virtual_data.rewards))  # 合并奖励

        return DictReplayBufferSamples(  # 返回样本
            observations=observations,
            actions=actions,
            next_observations=next_observations,
            dones=dones,
            rewards=rewards,
        )

    @staticmethod  # 静态方法
    def _sample_candidate_indices(candidates: np.ndarray, n: int) -> np.ndarray:  # 采样候选索引
        if n <= 0 or candidates.size == 0:  # 如果n小于等于0或候选为空
            return np.empty(0, dtype=np.int64)  # 返回空数组
        replace = candidates.size < n  # 是否允许替换
        return np.random.choice(candidates, size=n, replace=replace).astype(np.int64)  # 随机选择并转换类型