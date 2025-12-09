"""
统一的指标记录回调 - 整合所有训练指标的记录和保存
避免多个回调之间的冲突和数据不一致
"""

import numpy as np
import os
import json
from stable_baselines3.common.callbacks import BaseCallback
from collections import deque
import time


class UnifiedMetricsCallback(BaseCallback):
    """
    统一的指标记录回调
    - 记录详细的奖励分解（distance, pose, success）
    - 统计成功率、episode长度、总奖励
    - 定期保存到 JSON 和 TensorBoard
    - 正确处理 VecEnv 的并行环境
    """
    
    def __init__(self, save_path, log_interval=30, save_freq=100, verbose=1):
        """
        Args:
            save_path: 保存日志的目录
            log_interval: 每多少个完成的 episode 统计一次平均值并记录到 TensorBoard
            save_freq: 每多少个完成的 episode 保存一次历史数据到文件
            verbose: 详细程度 (0: 不打印, 1: 打印关键信息)
        """
        super(UnifiedMetricsCallback, self).__init__(verbose)
        self.save_path = save_path
        self.log_interval = max(1, int(log_interval))
        self.save_freq = max(1, int(save_freq))
        
        os.makedirs(save_path, exist_ok=True)
        
        # 环境数量（在训练开始时初始化）
        self.n_envs = None
        
        # 每个环境当前 episode 的累积数据
        self.episode_rewards = None
        self.episode_lengths = None
        self.episode_distance_rewards = None
        self.episode_smooth_rewards = None  # 速度平滑奖励（原名pose_reward是错误的）
        self.episode_success_rewards = None
        
        # 间隔统计（用于 TensorBoard 记录）
        self.interval_totals = {}
        self.interval_counts = 0
        
        # 全局统计
        self.total_episodes_completed = 0
        self.total_timesteps_target = None  # 将在训练开始时设置
        self.last_progress_print = 0  # 上次打印进度的步数
        
        # 历史数据（用于保存到文件）
        self.history = {
            'timesteps': [],
            'episodes': [],
            'mean_reward': [],
            'std_reward': [],
            'mean_ep_length': [],
            'std_ep_length': [],
            'success_rate': [],
            'mean_distance_reward': [],
            'mean_smooth_reward': [],  # 速度平滑奖励（原名mean_pose_reward是错误的）
            'mean_event_reward': [],
            'time': []
        }
        
        # 滑动窗口（用于计算最近的统计量）
        self.recent_rewards = deque(maxlen=100)
        self.recent_lengths = deque(maxlen=100)
        self.recent_successes = deque(maxlen=100)
        self.recent_distance_rewards = deque(maxlen=100)
        self.recent_smooth_rewards = deque(maxlen=100)  # 速度平滑奖励
        self.recent_success_rewards = deque(maxlen=100)
        self.recent_event_rewards = deque(maxlen=100)   # 事件奖励（碰撞等）
        
        self.start_time = time.time()
    
    def _init_callback(self) -> None:
        """初始化环境相关的变量"""
        if self.n_envs is None:
            self.n_envs = self.training_env.num_envs
            if self.verbose > 0:
                print(f"\n{'='*60}")
                print(f"UnifiedMetricsCallback 初始化: {self.n_envs} 个并行环境")
                print(f"开始训练!")
                print(f"{'='*60}\n")
            
            # 初始化每个环境的累积数据
            self.episode_rewards = np.zeros(self.n_envs)
            self.episode_lengths = np.zeros(self.n_envs)
            self.episode_distance_rewards = np.zeros(self.n_envs)
            self.episode_smooth_rewards = np.zeros(self.n_envs)  # 速度平滑奖励
            self.episode_success_rewards = np.zeros(self.n_envs)
            self.episode_event_rewards = np.zeros(self.n_envs)   # 事件奖励（碰撞等）
            
            # 初始化间隔统计
            self._reset_interval_stats()
    
    def _reset_interval_stats(self):
        """重置间隔统计"""
        self.interval_totals = {
            'reward': 0.0,
            'length': 0.0,
            'success': 0.0,
            'distance_reward': 0.0,
            'smooth_reward': 0.0,    # 速度平滑奖励
            'success_reward': 0.0,   # 成功奖励
            'event_reward': 0.0,     # 事件奖励（碰撞+时间等）
        }
        self.interval_counts = 0
    
    def _on_step(self) -> bool:
        """每一步调用"""
        # 获取当前步的数据
        rewards = self.locals.get('rewards', [])
        dones = self.locals.get('dones', [])
        infos = self.locals.get('infos', [])
        
        # 累积每个环境的数据
        for env_idx in range(self.n_envs):
            if env_idx >= len(rewards):
                break
            
            # 累积奖励和步数
            self.episode_rewards[env_idx] += rewards[env_idx]
            self.episode_lengths[env_idx] += 1
            
            # 从 info 中提取详细奖励
            info = infos[env_idx] if env_idx < len(infos) else {}
            self.episode_distance_rewards[env_idx] += info.get('distance_reward', 0.0)
            self.episode_smooth_rewards[env_idx] += info.get('smooth_reward', 0.0)
            self.episode_success_rewards[env_idx] += info.get('success_reward', 0.0)
            # event_reward: 可选，用于其他事件奖励（如碰撞惩罚等）
            self.episode_event_rewards[env_idx] += info.get('collision_reward', 0.0) + info.get('time_reward', 0.0)
            
            # 如果 episode 结束
            if dones[env_idx]:
                # 在 episode 结束时判断成功标志
                is_success = 1 if info.get('is_success', False) else 0
                
                # 添加到滑动窗口
                self.recent_rewards.append(self.episode_rewards[env_idx])
                self.recent_lengths.append(self.episode_lengths[env_idx])
                self.recent_successes.append(is_success)
                self.recent_distance_rewards.append(self.episode_distance_rewards[env_idx])
                self.recent_smooth_rewards.append(self.episode_smooth_rewards[env_idx])
                self.recent_success_rewards.append(self.episode_success_rewards[env_idx])
                self.recent_event_rewards.append(self.episode_event_rewards[env_idx])
                
                # 添加到间隔统计
                self.interval_totals['reward'] += self.episode_rewards[env_idx]
                self.interval_totals['length'] += self.episode_lengths[env_idx]
                self.interval_totals['success'] += is_success
                self.interval_totals['distance_reward'] += self.episode_distance_rewards[env_idx]
                self.interval_totals['smooth_reward'] += self.episode_smooth_rewards[env_idx]
                self.interval_totals['success_reward'] += self.episode_success_rewards[env_idx]
                self.interval_totals['event_reward'] += self.episode_event_rewards[env_idx]
                self.interval_counts += 1
                
                # 全局计数
                self.total_episodes_completed += 1
                
                # 重置该环境的累积数据
                self.episode_rewards[env_idx] = 0.0
                self.episode_lengths[env_idx] = 0
                self.episode_distance_rewards[env_idx] = 0.0
                self.episode_smooth_rewards[env_idx] = 0.0
                self.episode_success_rewards[env_idx] = 0.0
                self.episode_event_rewards[env_idx] = 0.0
        
        # 达到日志间隔，记录到 TensorBoard
        if self.interval_counts >= self.log_interval:
            self._log_to_tensorboard()
            self._reset_interval_stats()
        
        # 达到保存频率，保存历史数据
        if self.total_episodes_completed > 0 and self.total_episodes_completed % self.save_freq == 0:
            self._update_and_save_history()
        
        # 每10000步显示一次进度（集成 ProgressCallback 功能）
        if self.num_timesteps - self.last_progress_print >= 10000:
            self._print_progress()
            self.last_progress_print = self.num_timesteps
        
        return True
    
    def _log_to_tensorboard(self):
        """记录指标到 TensorBoard"""
        if self.interval_counts == 0:
            return
        
        count = max(1, self.interval_counts)
        
        # 计算平均值
        avg_reward = self.interval_totals['reward'] / count
        avg_length = self.interval_totals['length'] / count
        success_rate = self.interval_totals['success'] / count
        avg_distance = self.interval_totals['distance_reward'] / count
        avg_smooth = self.interval_totals['smooth_reward'] / count  # 速度平滑奖励
        avg_event = self.interval_totals['event_reward'] / count
        
        # 记录到 logger
        self.logger.record("train/episode_reward_mean", avg_reward)
        self.logger.record("train/episode_length_mean", avg_length)
        self.logger.record("train/episode_success_rate", success_rate)
        self.logger.record("train/episode_distance_reward_mean", avg_distance)
        self.logger.record("train/episode_smooth_reward_mean", avg_smooth)  # 速度平滑奖励
        self.logger.record("train/episode_event_reward_mean", avg_event)
        
        # 显式 dump
        self.logger.dump(step=self.num_timesteps)
    
    def _print_progress(self):
        """打印训练进度"""
        elapsed_time = time.time() - self.start_time
        steps_per_sec = self.num_timesteps / elapsed_time if elapsed_time > 0 else 0
        
        print(f"进度: 步数 {self.num_timesteps:,} | "
              f"Episodes: {self.total_episodes_completed} | "
              f"速度: {steps_per_sec:.0f} steps/s")
    
    def _update_and_save_history(self):
        """更新并保存历史数据"""
        if len(self.recent_rewards) == 0:
            return
        
        # 计算统计量（基于滑动窗口）
        mean_reward = np.mean(self.recent_rewards)
        std_reward = np.std(self.recent_rewards)
        mean_length = np.mean(self.recent_lengths)
        std_length = np.std(self.recent_lengths)
        success_rate = np.mean(self.recent_successes)
        mean_distance = np.mean(self.recent_distance_rewards)
        mean_smooth = np.mean(self.recent_smooth_rewards)  # 速度平滑奖励
        mean_event = np.mean(self.recent_event_rewards)
        
        # 添加到历史
        self.history['timesteps'].append(int(self.num_timesteps))
        self.history['episodes'].append(int(self.total_episodes_completed))
        self.history['mean_reward'].append(float(mean_reward))
        self.history['std_reward'].append(float(std_reward))
        self.history['mean_ep_length'].append(float(mean_length))
        self.history['std_ep_length'].append(float(std_length))
        self.history['success_rate'].append(float(success_rate))
        self.history['mean_distance_reward'].append(float(mean_distance))
        self.history['mean_smooth_reward'].append(float(mean_smooth))  # 速度平滑奖励
        self.history['mean_event_reward'].append(float(mean_event))
        self.history['time'].append(time.time() - self.start_time)
        
        # 保存到文件
        save_file = os.path.join(self.save_path, 'training_history.json')
        with open(save_file, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        if self.verbose > 0:
            print(f"训练历史已保存到: {save_file}")
        
        # 每1000个episode打印详细统计
        if self.total_episodes_completed % 1000 == 0:
            print(f"\n{'='*60}")
            print(f"Episode: {self.total_episodes_completed} | Steps: {self.num_timesteps}")
            print(f"平均奖励: {mean_reward:.2f} ± {std_reward:.2f}")
            print(f"  - 距离奖励: {mean_distance:.2f}")
            print(f"  - 平滑奖励: {mean_smooth:.2f}")
            print(f"  - 事件奖励: {mean_event:.2f}")
            print(f"平均长度: {mean_length:.2f} ± {std_length:.2f}")
            print(f"成功率: {success_rate*100:.2f}%")
            print(f"{'='*60}\n")
    
    def _on_training_end(self) -> None:
        """训练结束时保存最终数据"""
        # 如果还有未记录的间隔数据，先记录
        if self.interval_counts > 0:
            self._log_to_tensorboard()
        
        # 保存最终历史数据
        self._update_and_save_history()
        
        if self.verbose > 0:
            print("训练完成! 最终历史数据已保存。")
