from stable_baselines3.common.callbacks import EvalCallback,CallbackList,BaseCallback,CheckpointCallback

class TensorboardCallback(BaseCallback):
    def __init__(self, log_interval=30, verbose=0):
        super(TensorboardCallback, self).__init__(verbose)
        self.log_interval = max(1, int(log_interval))
        self.n_envs = 0
        self._reset_buffers()

    def _reset_buffers(self):
        if self.n_envs <= 0:
            self.episode_lengths = []
            self.episode_total_rewards = []
            self.episode_pose_rewards = []
            self.episode_dis_rewards = []
            self.episode_event_rewards = []
            self.episode_success_flag = []
            self.interval_totals = {}
            self.interval_counts = 0
            return

        self.episode_lengths = [0 for _ in range(self.n_envs)]
        self.episode_total_rewards = [0.0 for _ in range(self.n_envs)]
        self.episode_pose_rewards = [0.0 for _ in range(self.n_envs)]
        self.episode_dis_rewards = [0.0 for _ in range(self.n_envs)]
        self.episode_event_rewards = [0.0 for _ in range(self.n_envs)]
        self.episode_success_flag = [0 for _ in range(self.n_envs)]

        self.interval_totals = {
            "reward": 0.0,
            "pose_reward": 0.0,
            "distance_reward": 0.0,
            "event_reward": 0.0,
            "length": 0.0,
            "success": 0.0,
        }
        self.interval_counts = 0

    def _on_training_start(self) -> None:
        vec_env = getattr(self, "training_env", None)
        if vec_env is not None and hasattr(vec_env, "num_envs"):
            self.n_envs = int(vec_env.num_envs)
        else:
            self.n_envs = 1
        self._reset_buffers()

    def _on_step(self) -> bool:
        if self.n_envs <= 0:
            return True

        rewards = self.locals.get("rewards", [])
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        for env_idx in range(self.n_envs):
            if env_idx >= len(rewards):
                break

            self.episode_total_rewards[env_idx] += rewards[env_idx]
            info = infos[env_idx] if env_idx < len(infos) else {}
            self.episode_pose_rewards[env_idx] += info.get('pose_reward', 0.0)
            self.episode_dis_rewards[env_idx] += info.get('distance_reward', 0.0)
            self.episode_event_rewards[env_idx] += info.get('success_reward', 0.0)
            self.episode_lengths[env_idx] += 1

            if dones[env_idx]:
                is_success = 1.0 if info.get('is_success', False) else 0.0
                self.episode_success_flag[env_idx] = is_success

                self.interval_totals['reward'] += self.episode_total_rewards[env_idx]
                self.interval_totals['pose_reward'] += self.episode_pose_rewards[env_idx]
                self.interval_totals['distance_reward'] += self.episode_dis_rewards[env_idx]
                self.interval_totals['event_reward'] += self.episode_event_rewards[env_idx]
                self.interval_totals['length'] += self.episode_lengths[env_idx]
                self.interval_totals['success'] += self.episode_success_flag[env_idx]
                self.interval_counts += 1

                self.episode_total_rewards[env_idx] = 0.0
                self.episode_pose_rewards[env_idx] = 0.0
                self.episode_dis_rewards[env_idx] = 0.0
                self.episode_event_rewards[env_idx] = 0.0
                self.episode_lengths[env_idx] = 0
                self.episode_success_flag[env_idx] = 0

        if self.interval_counts >= self.log_interval:
            count = max(1, self.interval_counts)
            avg_reward = self.interval_totals['reward'] / count
            avg_pose = self.interval_totals['pose_reward'] / count
            avg_distance = self.interval_totals['distance_reward'] / count
            avg_event = self.interval_totals['event_reward'] / count
            avg_length = self.interval_totals['length'] / count
            success_rate = self.interval_totals['success'] / count

            self.model.logger.record("train/episode_reward_mean", avg_reward)
            self.model.logger.record("train/episode_distance_reward_mean", avg_distance)
            self.model.logger.record("train/episode_pose_reward_mean", avg_pose)
            self.model.logger.record("train/episode_event_reward_mean", avg_event)
            self.model.logger.record("train/episode_length_mean", avg_length)
            self.model.logger.record("train/episode_success_rate", success_rate)

            self.model.logger.dump(step=self.num_timesteps)

            self.interval_totals = {key: 0.0 for key in self.interval_totals}
            self.interval_counts = 0

        return True

    def _on_training_end(self) -> None:
        if self.interval_counts > 0:
            count = max(1, self.interval_counts)
            avg_reward = self.interval_totals['reward'] / count
            avg_pose = self.interval_totals['pose_reward'] / count
            avg_distance = self.interval_totals['distance_reward'] / count
            avg_event = self.interval_totals['event_reward'] / count
            avg_length = self.interval_totals['length'] / count
            success_rate = self.interval_totals['success'] / count

            self.model.logger.record("train/episode_reward_mean", avg_reward)
            self.model.logger.record("train/episode_distance_reward_mean", avg_distance)
            self.model.logger.record("train/episode_pose_reward_mean", avg_pose)
            self.model.logger.record("train/episode_event_reward_mean", avg_event)
            self.model.logger.record("train/episode_length_mean", avg_length)
            self.model.logger.record("train/episode_success_rate", success_rate)
            self.model.logger.dump(step=self.num_timesteps)