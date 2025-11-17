# dual_replay_buffer.py
from typing import Any, Dict, Optional, Tuple
import numpy as np
import torch as th
from collections import deque
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.type_aliases import ReplayBufferSamples

class DualReplayBuffer:
    """
    DRB: 双重回放缓存（A: 高奖励，B: 普通）
    用两个内部 ReplayBuffer 实现分流与分层采样。
    """
    def __init__(
        self,
        buffer_size: int,
        observation_space,
        action_space,
        device: th.device,
        n_envs: int = 1,
        optimize_memory_usage: bool = False,
        alpha_tau: float = 0.2,     # 初始 A 采样占比 τ
        zeta: float = 0.0,          # 初始奖励阈值 ζ
        reward_window: int = 5000,  # 用于自适应阈值的滑窗
        **kwargs,
    ):
        # 各占 1/2 容量（也可以 6:4 等）
        a_size = buffer_size // 2
        b_size = buffer_size - a_size

        self.A = ReplayBuffer(
            a_size, observation_space, action_space, device,
            n_envs=1, optimize_memory_usage=optimize_memory_usage
        )
        self.B = ReplayBuffer(
            b_size, observation_space, action_space, device,
            n_envs=1, optimize_memory_usage=optimize_memory_usage
        )
        self.device = device
        self.tau = alpha_tau
        self.zeta = zeta

        # 用于自适应阈值的奖励滑窗
        self.recent_rewards = deque(maxlen=reward_window)

    @property
    def buffer_size(self) -> int:
        return self.A.buffer_size + self.B.buffer_size

    def __len__(self) -> int:
        return self.A.size() + self.B.size()

    def add(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        infos: Optional[list] = None,
    ) -> None:
        """
        SB3 在 VecEnv 下会批量传入 (n_envs,) 形状的数组。
        这里逐个 env 分流到 A 或 B。
        """
        reward = np.asarray(reward).reshape(-1)
        infos = infos or [None] * reward.shape[0]

        for i, r in enumerate(reward):
            r = float(r)
            self.recent_rewards.append(r)
            target_buffer = self.A if r > self.zeta else self.B

            obs_i = np.expand_dims(obs[i], axis=0)
            next_obs_i = np.expand_dims(next_obs[i], axis=0)
            action_i = np.expand_dims(action[i], axis=0)
            reward_i = np.array([r], dtype=np.float32)
            done_i = np.array([done[i]], dtype=np.float32)
            info_i = [infos[i]]

            target_buffer.add(
                obs_i,
                next_obs_i,
                action_i,
                reward_i,
                done_i,
                info_i
            )

    def sample(self, batch_size: int, env: Optional[Any] = None) -> ReplayBufferSamples:
        a_size = self.A.size()
        b_size = self.B.size()

        if a_size + b_size == 0:
            raise ValueError("DualReplayBuffer is empty; collect rollouts before sampling.")

        target_a = int(batch_size * self.tau)
        target_b = batch_size - target_a

        n_a = min(target_a, a_size)
        n_b = min(target_b, b_size)

        remaining = batch_size - (n_a + n_b)
        if remaining > 0 and a_size > n_a:
            extra = min(remaining, a_size - n_a)
            n_a += extra
            remaining -= extra
        if remaining > 0 and b_size > n_b:
            extra = min(remaining, b_size - n_b)
            n_b += extra
            remaining -= extra

        actual_batch = n_a + n_b
        if actual_batch == 0:
            # Fallback: 尽量从非空缓存里拿一些样本
            if a_size > 0:
                n_a = min(batch_size, a_size)
                actual_batch = n_a
            elif b_size > 0:
                n_b = min(batch_size, b_size)
                actual_batch = n_b

        # 按实际数量采样
        samples_a = self.A.sample(n_a) if n_a > 0 else None
        samples_b = self.B.sample(n_b) if n_b > 0 else None

        if samples_a is None:
            return samples_b
        if samples_b is None:
            return samples_a

        def cat(a: th.Tensor, b: th.Tensor):
            return th.cat([a, b], dim=0)

        return ReplayBufferSamples(
            observations=cat(samples_a.observations, samples_b.observations),
            actions=cat(samples_a.actions, samples_b.actions),
            next_observations=cat(samples_a.next_observations, samples_b.next_observations),
            dones=cat(samples_a.dones, samples_b.dones),
            rewards=cat(samples_a.rewards, samples_b.rewards),
        )

    # —— 在回调里动态调整 τ/ζ ——
    def set_tau_zeta(self, tau: float = None, zeta: float = None):
        if tau is not None:
            self.tau = float(np.clip(tau, 0.0, 1.0))
        if zeta is not None:
            self.zeta = float(zeta)

    def adaptive_update(self, progress: float):
        """
        可选：根据训练进度/近期奖励自动更新 τ/ζ
        例：前期 τ 小一些偏探索；后期 τ 大一些偏高质量样本
        ζ 可用“近期奖励分位数”来设。
        """
        # τ：0.2 → 0.7 课程式
        self.tau = 0.2 + 0.5 * progress  # progress in [0,1]
        # ζ：用近期奖励的 60 分位作为阈值
        if len(self.recent_rewards) > 1000:
            z = np.quantile(self.recent_rewards, 0.6)
            self.zeta = float(z)
