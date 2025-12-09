from __future__ import annotations

from collections import deque
from typing import Any, Optional, Union

import numpy as np
import torch as th
from gymnasium import spaces

from stable_baselines3.common.type_aliases import DictReplayBufferSamples
from stable_baselines3.common.vec_env import VecEnv, VecNormalize
from stable_baselines3.her.goal_selection_strategy import GoalSelectionStrategy
from stable_baselines3.her.her_replay_buffer import HerReplayBuffer


class HerDualReplayBuffer(HerReplayBuffer):
    """Hindsight Experience Replay buffer augmented with dual-priority sampling."""

    def __init__(
        self,
        buffer_size: int,
        observation_space: spaces.Dict,
        action_space: spaces.Space,
        env: VecEnv,
        device: Union[th.device, str] = "auto",
        n_envs: int = 1,
        optimize_memory_usage: bool = False,
        handle_timeout_termination: bool = True,
        n_sampled_goal: int = 4,
        goal_selection_strategy: Union[GoalSelectionStrategy, str] = "future",
        copy_info_dict: bool = False,
        alpha_tau: float = 0.2,
        zeta: float = 0.0,
        reward_window: int = 5000,
        her_ratio: float = 0.8,
    ) -> None:
        super().__init__(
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
        self.tau = float(np.clip(alpha_tau, 0.0, 1.0))
        self.zeta = float(zeta)
        self.her_ratio = float(np.clip(her_ratio, 0.0, 1.0))
        self.recent_rewards: deque[float] = deque(maxlen=int(max(1, reward_window)))
        self.high_priority = np.zeros((self.buffer_size, self.n_envs), dtype=bool)

    def set_tau_zeta(self, tau: Optional[float] = None, zeta: Optional[float] = None) -> None:
        if tau is not None:
            self.tau = float(np.clip(tau, 0.0, 1.0))
        if zeta is not None:
            self.zeta = float(zeta)

    def adaptive_update(self, progress: float) -> None:
        progress = float(np.clip(progress, 0.0, 1.0))
        self.tau = 0.2 + 0.5 * progress
        if len(self.recent_rewards) > 1000:
            self.zeta = float(np.quantile(self.recent_rewards, 0.6))

    def add(  # type: ignore[override]
        self,
        obs: dict[str, np.ndarray],
        next_obs: dict[str, np.ndarray],
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        infos: list[dict[str, Any]],
    ) -> None:
        to_clear: list[tuple[np.ndarray, int]] = []
        for env_idx in range(self.n_envs):
            episode_start = self.ep_start[self.pos, env_idx]
            episode_length = self.ep_length[self.pos, env_idx]
            if episode_length > 0:
                episode_end = episode_start + episode_length
                episode_indices = np.arange(self.pos, episode_end) % self.buffer_size
                to_clear.append((episode_indices, env_idx))

        insert_pos = self.pos
        super().add(obs, next_obs, action, reward, done, infos)

        for episode_indices, env_idx in to_clear:
            self.high_priority[episode_indices, env_idx] = False

        rewards = np.asarray(reward, dtype=np.float32).reshape(-1)
        for r in rewards:
            self.recent_rewards.append(float(r))

        self.high_priority[insert_pos] = False
        env_count = min(rewards.shape[0], self.n_envs)
        if env_count > 0:
            self.high_priority[insert_pos, :env_count] = rewards[:env_count] > self.zeta

    def sample(
        self, batch_size: int, env: Optional[VecNormalize] = None
    ) -> DictReplayBufferSamples:  # type: ignore[override]
        is_valid = self.ep_length > 0
        if not np.any(is_valid):
            raise RuntimeError(
                "Unable to sample before the end of the first episode. We recommend choosing a value "
                "for learning_starts that is greater than the maximum number of timesteps in the environment."
            )

        flat_valid = np.flatnonzero(is_valid)
        high_candidates = np.flatnonzero(is_valid & self.high_priority)
        low_candidates = np.flatnonzero(is_valid & ~self.high_priority)

        target_high = int(batch_size * self.tau)
        target_low = batch_size - target_high

        high_indices = self._sample_candidate_indices(high_candidates, target_high)
        low_indices = self._sample_candidate_indices(low_candidates, target_low)

        selected = np.concatenate((high_indices, low_indices))
        if selected.size < batch_size:
            extra = self._sample_candidate_indices(flat_valid, batch_size - selected.size)
            selected = np.concatenate((selected, extra))
        elif selected.size > batch_size:
            selected = np.random.choice(selected, size=batch_size, replace=False)

        if selected.size == 0:
            raise RuntimeError("HerDualReplayBuffer: no samples available (buffer empty).")

        np.random.shuffle(selected)
        batch_indices, env_indices = np.unravel_index(selected, is_valid.shape)

        nb_virtual = int(self.her_ratio * batch_size)
        virtual_batch_indices, real_batch_indices = np.split(batch_indices, [nb_virtual])
        virtual_env_indices, real_env_indices = np.split(env_indices, [nb_virtual])

        real_data = self._get_real_samples(real_batch_indices, real_env_indices, env)
        virtual_data = self._get_virtual_samples(virtual_batch_indices, virtual_env_indices, env)

        observations = {
            key: th.cat((real_data.observations[key], virtual_data.observations[key]))
            for key in virtual_data.observations.keys()
        }
        actions = th.cat((real_data.actions, virtual_data.actions))
        next_observations = {
            key: th.cat((real_data.next_observations[key], virtual_data.next_observations[key]))
            for key in virtual_data.next_observations.keys()
        }
        dones = th.cat((real_data.dones, virtual_data.dones))
        rewards = th.cat((real_data.rewards, virtual_data.rewards))

        return DictReplayBufferSamples(
            observations=observations,
            actions=actions,
            next_observations=next_observations,
            dones=dones,
            rewards=rewards,
        )

    @staticmethod
    def _sample_candidate_indices(candidates: np.ndarray, n: int) -> np.ndarray:
        if n <= 0 or candidates.size == 0:
            return np.empty(0, dtype=np.int64)
        replace = candidates.size < n
        return np.random.choice(candidates, size=n, replace=replace).astype(np.int64)