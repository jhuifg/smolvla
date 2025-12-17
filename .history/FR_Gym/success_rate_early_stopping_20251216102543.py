"""
成功率早停回调

当成功率达到目标阈值（如90%）并保持稳定（收敛）时，自动停止训练。
"""
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from loguru import logger
from collections import deque


class SuccessRateEarlyStoppingCallback(BaseCallback):
    """
    当成功率达到目标并收敛时停止训练
    
    Args:
        target_success_rate: 目标成功率（0-1之间），默认0.9（90%）
        convergence_window: 用于判断收敛的窗口大小（评估次数），默认10
        convergence_std_threshold: 判定收敛的标准差阈值，默认0.05（5%）
        min_evaluations: 开始检查早停的最小评估次数，默认20（避免过早停止）
        check_freq: 检查频率（训练步数），默认10000
        eval_env: 评估环境（可选，如果提供则自动评估）
        n_eval_episodes: 每次评估的episode数，默认20
        verbose: 日志详细程度
    """
    def __init__(
        self,
        target_success_rate: float = 0.9,
        convergence_window: int = 10,
        convergence_std_threshold: float = 0.05,
        min_evaluations: int = 20,
        check_freq: int = 10000,
        eval_env=None,
        n_eval_episodes: int = 20,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.target_success_rate = target_success_rate
        self.convergence_window = convergence_window
        self.convergence_std_threshold = convergence_std_threshold
        self.min_evaluations = min_evaluations
        self.check_freq = check_freq
        self.eval_env = eval_env
        self.n_eval_episodes = n_eval_episodes
        
        # 记录历史成功率
        self.success_rate_history = deque(maxlen=convergence_window)
        self.evaluation_count = 0
        self.best_success_rate = 0.0
        self.last_check_step = 0
        
    def _init_callback(self) -> None:
        """初始化回调"""
        if self.verbose > 0:
            logger.info(
                f"早停回调已启用: 目标成功率={self.target_success_rate:.1%}, "
                f"收敛窗口={self.convergence_window}, "
                f"收敛阈值={self.convergence_std_threshold:.1%}"
            )
    
    def _on_step(self) -> bool:
        """
        每步调用
        返回False会停止训练
        """
        # 检查是否到达检查点
        if self.num_timesteps - self.last_check_step < self.check_freq:
            return True
        
        self.last_check_step = self.num_timesteps
        
        # 执行评估（如果提供了评估环境）
        if self.eval_env is not None:
            success_rate = self._evaluate()
        else:
            # 从训练环境的info中提取成功率
            success_rate = self._extract_success_rate_from_training()
        
        if success_rate is None:
            return True
        
        # 更新历史记录
        self.success_rate_history.append(success_rate)
        self.evaluation_count += 1
        self.best_success_rate = max(self.best_success_rate, success_rate)
        
        # 记录到tensorboard
        self.logger.record("early_stopping/success_rate", success_rate)
        self.logger.record("early_stopping/best_success_rate", self.best_success_rate)
        self.logger.record("early_stopping/evaluation_count", self.evaluation_count)
        
        # 检查是否满足早停条件
        if self.evaluation_count >= self.min_evaluations:
            should_stop, reason = self._check_early_stopping()
            
            if should_stop:
                if self.verbose > 0:
                    logger.success(
                        f"\n{'='*80}\n"
                        f"🎉 训练目标已达成！触发早停\n"
                        f"{'='*80}\n"
                        f"原因: {reason}\n"
                        f"当前成功率: {success_rate:.1%}\n"
                        f"最佳成功率: {self.best_success_rate:.1%}\n"
                        f"训练步数: {self.num_timesteps:,}\n"
                        f"评估次数: {self.evaluation_count}\n"
                        f"{'='*80}\n"
                    )
                return False  # 停止训练
        
        return True  # 继续训练
    
    def _evaluate(self) -> float:
        """
        在评估环境上评估当前策略
        返回成功率
        """
        if self.eval_env is None:
            return None
        
        episode_rewards = []
        episode_successes = []
        
        for _ in range(self.n_eval_episodes):
            obs = self.eval_env.reset()
            done = False
            episode_success = False
            
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, done, info = self.eval_env.step(action)
                
                # 检查是否成功
                if isinstance(info, list):
                    info = info[0]
                if info.get("is_success", False):
                    episode_success = True
            
            episode_successes.append(float(episode_success))
        
        success_rate = np.mean(episode_successes)
        
        if self.verbose > 1:
            logger.info(
                f"评估完成 (步数={self.num_timesteps:,}): "
                f"成功率={success_rate:.1%} ({sum(episode_successes)}/{self.n_eval_episodes})"
            )
        
        return success_rate
    
    def _extract_success_rate_from_training(self) -> float:
        """
        从训练环境的最近episode中提取成功率
        
        修复: 直接从logger的rollout/success_rate读取，与EvalCallback保持一致
        """
        # 优先方案: 从logger获取rollout/success_rate（与EvalCallback一致）
        try:
            if hasattr(self.logger, "name_to_value"):
                success_rate = self.logger.name_to_value.get("rollout/success_rate")
                if success_rate is not None:
                    return float(success_rate)
        except Exception:
            pass
        
        # 备用方案1: 从环境的episode统计中获取
        if hasattr(self.training_env, "get_attr"):
            try:
                # 获取最近N个episode的成功信息
                recent_episodes = []
                for env_idx in range(self.training_env.num_envs):
                    ep_info_buffer = self.training_env.get_attr("ep_info_buffer", indices=[env_idx])[0]
                    if ep_info_buffer:
                        recent_episodes.extend(list(ep_info_buffer)[-10:])  # 每个环境最近10个episode
                
                if recent_episodes:
                    successes = [ep.get("is_success", False) for ep in recent_episodes]
                    return np.mean(successes)
            except:
                pass
        
        # 备用方案2: 从locals中获取
        if "infos" in self.locals:
            infos = self.locals["infos"]
            if infos and isinstance(infos, list):
                successes = [info.get("is_success", False) for info in infos if "is_success" in info]
                if successes:
                    return np.mean(successes)
        
        return None
    
    def _check_early_stopping(self) -> tuple[bool, str]:
        """
        检查是否满足早停条件
        
        Returns:
            (should_stop, reason): 是否停止和原因
        """
        if len(self.success_rate_history) < self.convergence_window:
            return False, ""
        
        recent_rates = list(self.success_rate_history)
        mean_rate = np.mean(recent_rates)
        std_rate = np.std(recent_rates)
        min_rate = np.min(recent_rates)
        
        # 记录收敛指标
        self.logger.record("early_stopping/mean_success_rate", mean_rate)
        self.logger.record("early_stopping/std_success_rate", std_rate)
        self.logger.record("early_stopping/min_success_rate", min_rate)
        
        # 条件1: 平均成功率达到目标
        if mean_rate >= self.target_success_rate:
            # 条件2: 标准差小于阈值（收敛）
            if std_rate <= self.convergence_std_threshold:
                # 条件3: 最近窗口内所有评估都高于目标的90%（确保稳定）
                stability_threshold = self.target_success_rate * 0.9
                if min_rate >= stability_threshold:
                    reason = (
                        f"成功率达标且收敛 (均值={mean_rate:.1%}, "
                        f"标准差={std_rate:.1%}, 最小值={min_rate:.1%})"
                    )
                    return True, reason
                else:
                    if self.verbose > 1:
                        logger.debug(
                            f"成功率达标但不够稳定: 最小值{min_rate:.1%} < {stability_threshold:.1%}"
                        )
            else:
                if self.verbose > 1:
                    logger.debug(
                        f"成功率达标但未收敛: 标准差{std_rate:.1%} > {self.convergence_std_threshold:.1%}"
                    )
        else:
            if self.verbose > 1:
                logger.debug(
                    f"成功率未达标: {mean_rate:.1%} < {self.target_success_rate:.1%}"
                )
        
        return False, ""
