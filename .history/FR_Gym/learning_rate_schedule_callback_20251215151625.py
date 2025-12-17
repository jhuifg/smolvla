"""
学习率调度回调

根据训练进度或性能指标动态调整学习率，防止后期训练的性能衰退。
支持多种调度策略：线性衰减、余弦退火、基于性能的自适应调整等。
"""
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from loguru import logger
from collections import deque
from typing import Literal, Optional


class LearningRateScheduleCallback(BaseCallback):
    """
    动态调整学习率的回调
    
    支持三种调度策略：
    1. 'linear': 线性衰减（从initial_lr线性降到final_lr）
    2. 'cosine': 余弦退火（平滑衰减）
    3. 'adaptive': 基于性能自适应调整（性能下降时降低学习率）
    
    Args:
        initial_lr: 初始学习率，默认3e-4
        final_lr: 最终学习率，默认1e-5
        total_timesteps: 总训练步数（用于计算衰减比例）
        schedule_type: 调度策略类型 ('linear', 'cosine', 'adaptive')
        warmup_steps: 预热步数（在此期间学习率从0线性增加到initial_lr）
        adaptive_window: 自适应模式下监控的评估窗口大小
        adaptive_threshold: 自适应模式下触发降低学习率的性能下降阈值
        min_lr_reduction: 每次降低学习率的最小衰减比例
        verbose: 日志详细程度
    """
    def __init__(
        self,
        initial_lr: float = 3e-4,
        final_lr: float = 1e-5,
        total_timesteps: int = 10_000_000,
        schedule_type: Literal['linear', 'cosine', 'adaptive'] = 'cosine',
        warmup_steps: int = 10_000,
        adaptive_window: int = 5,
        adaptive_threshold: float = 0.1,
        min_lr_reduction: float = 0.5,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.initial_lr = initial_lr
        self.final_lr = final_lr
        self.total_timesteps = total_timesteps
        self.schedule_type = schedule_type
        self.warmup_steps = warmup_steps
        self.adaptive_window = adaptive_window
        self.adaptive_threshold = adaptive_threshold
        self.min_lr_reduction = min_lr_reduction
        
        # 记录历史性能（用于自适应调度）
        self.performance_history = deque(maxlen=adaptive_window)
        self.best_performance = -np.inf
        self.current_lr = initial_lr
        self.lr_reduction_count = 0
        
    def _init_callback(self) -> None:
        """初始化回调"""
        # 设置初始学习率
        self.current_lr = self.initial_lr
        self._update_learning_rate(self.current_lr)
        
        if self.verbose > 0:
            logger.info(
                f"学习率调度已启用: 策略={self.schedule_type}, "
                f"初始LR={self.initial_lr:.2e}, 最终LR={self.final_lr:.2e}, "
                f"总步数={self.total_timesteps:,}"
            )
            if self.warmup_steps > 0:
                logger.info(f"预热步数: {self.warmup_steps:,}")
    
    def _on_step(self) -> bool:
        """
        每步调用，更新学习率
        """
        progress = self.num_timesteps / self.total_timesteps
        
        if self.schedule_type == 'linear':
            new_lr = self._linear_schedule(progress)
        elif self.schedule_type == 'cosine':
            new_lr = self._cosine_schedule(progress)
        elif self.schedule_type == 'adaptive':
            new_lr = self._adaptive_schedule(progress)
        else:
            new_lr = self.current_lr
        
        # 更新学习率（仅在变化时）
        if abs(new_lr - self.current_lr) > 1e-10:
            self.current_lr = new_lr
            self._update_learning_rate(new_lr)
            
            if self.verbose > 1 and self.num_timesteps % 10000 == 0:
                logger.debug(
                    f"学习率更新: {new_lr:.2e} "
                    f"(进度: {progress*100:.1f}%, 步数: {self.num_timesteps:,})"
                )
        
        # 记录到tensorboard
        self.logger.record("train/learning_rate_scheduled", self.current_lr)
        
        return True
    
    def _linear_schedule(self, progress: float) -> float:
        """
        线性学习率衰减
        
        Args:
            progress: 训练进度 (0.0 到 1.0)
        
        Returns:
            新的学习率
        """
        # 预热阶段
        if self.num_timesteps < self.warmup_steps:
            warmup_progress = self.num_timesteps / self.warmup_steps
            return self.initial_lr * warmup_progress
        
        # 线性衰减阶段
        return self.initial_lr + (self.final_lr - self.initial_lr) * progress
    
    def _cosine_schedule(self, progress: float) -> float:
        """
        余弦退火学习率衰减
        
        使用余弦函数实现平滑的学习率衰减，在训练初期缓慢下降，中期加速，后期再次放缓。
        这种策略通常能在保持训练稳定性的同时提供良好的收敛效果。
        
        Args:
            progress: 训练进度 (0.0 到 1.0)
        
        Returns:
            新的学习率
        """
        # 预热阶段
        if self.num_timesteps < self.warmup_steps:
            warmup_progress = self.num_timesteps / self.warmup_steps
            return self.initial_lr * warmup_progress
        
        # 余弦退火阶段
        # 使用余弦函数: lr = final_lr + (initial_lr - final_lr) * 0.5 * (1 + cos(π * progress))
        cosine_decay = 0.5 * (1.0 + np.cos(np.pi * progress))
        return self.final_lr + (self.initial_lr - self.final_lr) * cosine_decay
    
    def _adaptive_schedule(self, progress: float) -> float:
        """
        基于性能的自适应学习率调度
        
        监控模型性能，当检测到性能下降或停滞时自动降低学习率。
        这种策略需要配合EvalCallback使用，从评估结果中获取性能指标。
        
        Args:
            progress: 训练进度 (0.0 到 1.0)
        
        Returns:
            新的学习率
        """
        # 预热阶段
        if self.num_timesteps < self.warmup_steps:
            warmup_progress = self.num_timesteps / self.warmup_steps
            return self.initial_lr * warmup_progress
        
        # 尝试从训练环境获取最近的性能指标
        current_performance = self._get_recent_performance()
        
        if current_performance is not None:
            self.performance_history.append(current_performance)
            self.best_performance = max(self.best_performance, current_performance)
            
            # 检查是否需要降低学习率
            if len(self.performance_history) >= self.adaptive_window:
                recent_mean = np.mean(list(self.performance_history))
                
                # 如果最近的平均性能明显低于历史最佳，降低学习率
                performance_drop = (self.best_performance - recent_mean) / max(abs(self.best_performance), 1e-8)
                
                if performance_drop > self.adaptive_threshold:
                    # 降低学习率
                    reduction_factor = max(self.min_lr_reduction, 1.0 - performance_drop)
                    new_lr = self.current_lr * reduction_factor
                    new_lr = max(new_lr, self.final_lr)  # 不低于最终学习率
                    
                    if new_lr < self.current_lr:
                        self.lr_reduction_count += 1
                        if self.verbose > 0:
                            logger.warning(
                                f"⚠ 检测到性能下降 {performance_drop*100:.1f}%，"
                                f"降低学习率: {self.current_lr:.2e} → {new_lr:.2e} "
                                f"(第{self.lr_reduction_count}次调整)"
                            )
                        return new_lr
        
        # 如果没有性能下降，使用余弦衰减作为基准
        return self._cosine_schedule(progress)
    
    def _get_recent_performance(self) -> Optional[float]:
        """
        获取最近的性能指标（平均奖励或成功率）
        
        Returns:
            最近的性能指标，如果无法获取则返回None
        """
        # 尝试从训练环境的最近episode中提取平均奖励
        # 注意：这个方法可能无法获取到数据，因为不是所有环境都有ep_info_buffer
        # 在这种情况下，自适应调度会退化为余弦调度
        try:
            if hasattr(self.training_env, "get_attr"):
                recent_episodes = []
                for env_idx in range(self.training_env.num_envs):
                    try:
                        ep_info_buffer = self.training_env.get_attr("ep_info_buffer", indices=[env_idx])[0]
                        if ep_info_buffer:
                            recent_episodes.extend(list(ep_info_buffer)[-5:])  # 每个环境最近5个episode
                    except (AttributeError, IndexError):
                        continue
                
                if recent_episodes:
                    # 优先使用成功率，其次使用平均奖励
                    if recent_episodes and "is_success" in recent_episodes[0]:
                        successes = [ep.get("is_success", 0.0) for ep in recent_episodes]
                        return np.mean(successes)
                    elif recent_episodes and "r" in recent_episodes[0]:
                        rewards = [ep.get("r", 0.0) for ep in recent_episodes]
                        return np.mean(rewards)
        except Exception:
            pass
        
        return None
    
    def _update_learning_rate(self, learning_rate: float) -> None:
        """
        更新模型的学习率
        
        Args:
            learning_rate: 新的学习率
        """
        # 更新策略网络的学习率
        if hasattr(self.model, 'policy') and hasattr(self.model.policy, 'optimizer'):
            for param_group in self.model.policy.optimizer.param_groups:
                param_group['lr'] = learning_rate
        
        # 更新actor的学习率（SAC特有）
        if hasattr(self.model, 'actor') and hasattr(self.model.actor, 'optimizer'):
            for param_group in self.model.actor.optimizer.param_groups:
                param_group['lr'] = learning_rate
        
        # 更新critic的学习率（SAC特有）
        if hasattr(self.model, 'critic') and hasattr(self.model.critic, 'optimizer'):
            for param_group in self.model.critic.optimizer.param_groups:
                param_group['lr'] = learning_rate
        
        # 更新熵系数优化器的学习率（SAC with auto entropy）
        if hasattr(self.model, 'ent_coef_optimizer'):
            for param_group in self.model.ent_coef_optimizer.param_groups:
                param_group['lr'] = learning_rate


class PerformanceBasedLRScheduler(BaseCallback):
    """
    基于性能衰退的学习率调度器（更激进的版本）
    
    专门用于防止训练后期的性能衰退问题。
    当检测到成功率或奖励持续下降时，立即大幅降低学习率。
    
    Args:
        initial_lr: 初始学习率
        min_lr: 最小学习率
        patience: 容忍性能下降的评估次数
        reduction_factor: 每次降低学习率的比例（0-1之间）
        performance_threshold: 触发降低学习率的性能下降阈值
        check_freq: 检查频率（训练步数）
        verbose: 日志详细程度
    """
    def __init__(
        self,
        initial_lr: float = 3e-4,
        min_lr: float = 1e-6,
        patience: int = 3,
        reduction_factor: float = 0.5,
        performance_threshold: float = 0.2,
        check_freq: int = 50_000,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.initial_lr = initial_lr
        self.min_lr = min_lr
        self.patience = patience
        self.reduction_factor = reduction_factor
        self.performance_threshold = performance_threshold
        self.check_freq = check_freq
        
        self.current_lr = initial_lr
        self.best_performance = -np.inf
        self.performance_history = []
        self.decline_count = 0
        self.last_check_step = 0
        self.lr_adjustments = []
        
    def _init_callback(self) -> None:
        """初始化回调"""
        self.current_lr = self.initial_lr
        if self.verbose > 0:
            logger.info(
                f"性能保护型学习率调度已启用: "
                f"初始LR={self.initial_lr:.2e}, 最小LR={self.min_lr:.2e}, "
                f"容忍度={self.patience}次, 衰减比例={self.reduction_factor}"
            )
    
    def _on_step(self) -> bool:
        """检查性能并调整学习率"""
        # 检查是否到达检查点
        if self.num_timesteps - self.last_check_step < self.check_freq:
            return True
        
        self.last_check_step = self.num_timesteps
        
        # 获取当前性能
        current_performance = self._get_performance()
        if current_performance is None:
            return True
        
        self.performance_history.append((self.num_timesteps, current_performance))
        
        # 更新最佳性能
        if current_performance > self.best_performance:
            self.best_performance = current_performance
            self.decline_count = 0  # 重置下降计数
        else:
            # 检查性能是否显著下降
            performance_drop = (self.best_performance - current_performance) / max(abs(self.best_performance), 1e-8)
            
            if performance_drop > self.performance_threshold:
                self.decline_count += 1
                
                if self.verbose > 1:
                    logger.warning(
                        f"检测到性能下降: {performance_drop*100:.1f}% "
                        f"(当前: {current_performance:.3f}, 最佳: {self.best_performance:.3f}) "
                        f"[{self.decline_count}/{self.patience}]"
                    )
                
                # 如果连续下降次数超过容忍度，降低学习率
                if self.decline_count >= self.patience:
                    self._reduce_learning_rate()
                    self.decline_count = 0  # 重置计数
        
        # 记录到tensorboard
        self.logger.record("lr_scheduler/current_lr", self.current_lr)
        self.logger.record("lr_scheduler/best_performance", self.best_performance)
        self.logger.record("lr_scheduler/current_performance", current_performance)
        self.logger.record("lr_scheduler/decline_count", self.decline_count)
        
        return True
    
    def _reduce_learning_rate(self) -> None:
        """降低学习率"""
        old_lr = self.current_lr
        new_lr = max(old_lr * self.reduction_factor, self.min_lr)
        
        if new_lr < old_lr:
            self.current_lr = new_lr
            self._update_learning_rate(new_lr)
            
            adjustment_info = {
                'step': self.num_timesteps,
                'old_lr': old_lr,
                'new_lr': new_lr,
                'best_performance': self.best_performance,
            }
            self.lr_adjustments.append(adjustment_info)
            
            if self.verbose > 0:
                logger.warning(
                    f"\n{'='*70}\n"
                    f"🔽 性能持续下降，降低学习率\n"
                    f"{'='*70}\n"
                    f"步数: {self.num_timesteps:,}\n"
                    f"学习率: {old_lr:.2e} → {new_lr:.2e} (×{self.reduction_factor})\n"
                    f"历史最佳性能: {self.best_performance:.3f}\n"
                    f"调整次数: {len(self.lr_adjustments)}\n"
                    f"{'='*70}\n"
                )
    
    def _get_performance(self) -> Optional[float]:
        """获取当前性能指标"""
        try:
            # 方法1: 从 logger 的 name_to_value 获取 rollout/success_rate（最可靠）
            if hasattr(self.logger, "name_to_value"):
                success_rate = self.logger.name_to_value.get("rollout/success_rate")
                if success_rate is not None:
                    return float(success_rate)
            
            # 方法2: 尝试从训练环境获取（备用方案）
            if hasattr(self.training_env, "get_attr"):
                recent_episodes = []
                for env_idx in range(self.training_env.num_envs):
                    try:
                        ep_info_buffer = self.training_env.get_attr("ep_info_buffer", indices=[env_idx])[0]
                        if ep_info_buffer:
                            recent_episodes.extend(list(ep_info_buffer)[-10:])
                    except (AttributeError, IndexError):
                        continue
                
                if recent_episodes:
                    if recent_episodes and "is_success" in recent_episodes[0]:
                        successes = [ep.get("is_success", 0.0) for ep in recent_episodes]
                        return np.mean(successes)
                    elif recent_episodes and "r" in recent_episodes[0]:
                        rewards = [ep.get("r", 0.0) for ep in recent_episodes]
                        return np.mean(rewards)
        except Exception:
            pass
        
        return None
    
    def _update_learning_rate(self, learning_rate: float) -> None:
        """更新模型的学习率"""
        if hasattr(self.model, 'policy') and hasattr(self.model.policy, 'optimizer'):
            for param_group in self.model.policy.optimizer.param_groups:
                param_group['lr'] = learning_rate
        
        if hasattr(self.model, 'actor') and hasattr(self.model.actor, 'optimizer'):
            for param_group in self.model.actor.optimizer.param_groups:
                param_group['lr'] = learning_rate
        
        if hasattr(self.model, 'critic') and hasattr(self.model.critic, 'optimizer'):
            for param_group in self.model.critic.optimizer.param_groups:
                param_group['lr'] = learning_rate
        
        if hasattr(self.model, 'ent_coef_optimizer'):
            for param_group in self.model.ent_coef_optimizer.param_groups:
                param_group['lr'] = learning_rate
