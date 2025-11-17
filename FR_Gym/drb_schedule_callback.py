from stable_baselines3.common.callbacks import BaseCallback

class DRBScheduleCallback(BaseCallback):
    def __init__(self, total_timesteps: int, verbose: int = 0):
        super().__init__(verbose)
        self.total_ts = total_timesteps

    def _on_step(self) -> bool:
        rb = self.model.replay_buffer  # DualReplayBuffer 实例
        # 训练进度（0~1）
        progress = min(1.0, self.num_timesteps / max(1, self.total_ts))
        # 直接用自适应逻辑（你也可以自己算 τ/ζ 再 set_tau_zeta）
        if hasattr(rb, "adaptive_update"):
            rb.adaptive_update(progress)
        return True