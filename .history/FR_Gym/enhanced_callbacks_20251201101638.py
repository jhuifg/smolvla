"""
增强的回调函数 - 用于训练过程中记录详细的训练指标
包括: 总奖励、成功率、距离奖励、姿态奖励、episode长度等
"""

import numpy as np
import os
import json
from stable_baselines3.common.callbacks import BaseCallback
from collections import deque
import time


class MetricsCallback(BaseCallback):
    """
    记录训练过程中的详细指标并保存到文件
    """
    def __init__(self, save_path, log_interval=100, verbose=0):
        super(MetricsCallback, self).__init__(verbose)
        self.save_path = save_path
        self.log_interval = log_interval
        
        # 创建保存目录
        os.makedirs(save_path, exist_ok=True)
        
        # 记录所有环境的累积数据
        self.n_envs = None  # 将在训练开始时初始化
        
        # 累积指标
        self.episode_rewards = None
        self.episode_lengths = None
        self.episode_successes = None
        self.episode_distance_rewards = None
        self.episode_pose_rewards = None
        self.episode_success_rewards = None
        
        # 全局统计
        self.global_step = 0
        self.episode_count = 0
        
        # 保存的历史数据
        self.history = {
            'timesteps': [],
            'episodes': [],
            'mean_reward': [],
            'std_reward': [],
            'mean_ep_length': [],
            'std_ep_length': [],
            'success_rate': [],
            'mean_distance_reward': [],
            'mean_pose_reward': [],
            'mean_success_reward': [],
            'time': []
        }
        
        # 用于计算滑动平均的缓冲区
        self.recent_rewards = deque(maxlen=100)
        self.recent_lengths = deque(maxlen=100)
        self.recent_successes = deque(maxlen=100)
        
        self.start_time = time.time()
        
    def _init_callback(self) -> None:
        """初始化环境数量相关的变量"""
        if self.n_envs is None:
            self.n_envs = self.training_env.num_envs
            print(f"初始化MetricsCallback: {self.n_envs} 个并行环境")
            
            # 初始化每个环境的累积数据
            self.episode_rewards = np.zeros(self.n_envs)
            self.episode_lengths = np.zeros(self.n_envs)
            self.episode_successes = np.zeros(self.n_envs)
            self.episode_distance_rewards = np.zeros(self.n_envs)
            self.episode_pose_rewards = np.zeros(self.n_envs)
            self.episode_success_rewards = np.zeros(self.n_envs)
    
    def _on_step(self) -> bool:
        """每一步调用"""
        # 修复：VecEnv 中每次 step 会推进 n_envs 个环境，所以要加 n_envs
        self.global_step += self.n_envs
        
        # 获取当前步的数据
        rewards = self.locals['rewards']
        dones = self.locals['dones']
        infos = self.locals['infos']
        
        # 累积每个环境的数据
        for i in range(self.n_envs):
            self.episode_rewards[i] += rewards[i]
            self.episode_lengths[i] += 1
            
            # 从info中提取详细奖励
            if 'distance_reward' in infos[i]:
                self.episode_distance_rewards[i] += infos[i]['distance_reward']
            if 'pose_reward' in infos[i]:
                self.episode_pose_rewards[i] += infos[i]['pose_reward']
            if 'success_reward' in infos[i]:
                self.episode_success_rewards[i] += infos[i]['success_reward']
            
            # 如果episode结束
            if dones[i]:
                self.episode_count += 1
                
                # 修复：在 episode 结束时才判断成功标志
                is_success = 1 if infos[i].get('is_success', False) else 0
                
                # 保存到缓冲区
                self.recent_rewards.append(self.episode_rewards[i])
                self.recent_lengths.append(self.episode_lengths[i])
                self.recent_successes.append(is_success)
                
                # 记录到TensorBoard
                if self.episode_count % self.log_interval == 0:
                    self._log_metrics()
                
                # 重置该环境的累积数据
                self.episode_rewards[i] = 0
                self.episode_lengths[i] = 0
                self.episode_successes[i] = 0
                self.episode_distance_rewards[i] = 0
                self.episode_pose_rewards[i] = 0
                self.episode_success_rewards[i] = 0
        
        return True
    
    def _log_metrics(self):
        """记录和保存指标"""
        if len(self.recent_rewards) == 0:
            return
        
        # 计算统计量
        mean_reward = np.mean(self.recent_rewards)
        std_reward = np.std(self.recent_rewards)
        mean_length = np.mean(self.recent_lengths)
        std_length = np.std(self.recent_lengths)
        success_rate = np.mean(self.recent_successes)
        
        # 保存到历史
        self.history['timesteps'].append(self.global_step)
        self.history['episodes'].append(self.episode_count)
        self.history['mean_reward'].append(float(mean_reward))
        self.history['std_reward'].append(float(std_reward))
        self.history['mean_ep_length'].append(float(mean_length))
        self.history['std_ep_length'].append(float(std_length))
        self.history['success_rate'].append(float(success_rate))
        self.history['time'].append(time.time() - self.start_time)
        
        # 记录到TensorBoard
        self.logger.record('rollout/ep_rew_mean', mean_reward)
        self.logger.record('rollout/ep_len_mean', mean_length)
        self.logger.record('rollout/success_rate', success_rate)
        
        # 修复：更频繁地保存数据，避免训练中断时丢失数据（从1000改为100）
        if self.episode_count % 100 == 0:
            self._save_history()
        
        # 每1000个episode打印一次详细统计
        if self.episode_count % 1000 == 0:
            print(f"\n{'='*60}")
            print(f"Episode: {self.episode_count} | Steps: {self.global_step}")
            print(f"平均奖励: {mean_reward:.2f} ± {std_reward:.2f}")
            print(f"平均长度: {mean_length:.2f} ± {std_length:.2f}")
            print(f"成功率: {success_rate*100:.2f}%")
            print(f"{'='*60}\n")
    
    def _save_history(self):
        """保存历史数据到JSON文件"""
        save_file = os.path.join(self.save_path, 'training_history.json')
        with open(save_file, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        if self.verbose > 0:
            print(f"训练历史已保存到: {save_file}")
    
    def _on_training_end(self) -> None:
        """训练结束时保存最终数据"""
        self._save_history()
        print("训练完成!历史数据已保存。")


class ProgressCallback(BaseCallback):
    """
    显示训练进度的回调函数
    """
    def __init__(self, total_timesteps, verbose=1):
        super(ProgressCallback, self).__init__(verbose)
        self.total_timesteps = total_timesteps
        self.start_time = None
        
    def _on_training_start(self) -> None:
        self.start_time = time.time()
        print(f"\n开始训练! 总步数: {self.total_timesteps:,}")
        print("="*60)
        
    def _on_step(self) -> bool:
        # 每10000步显示一次进度
        if self.num_timesteps % 10000 == 0:
            elapsed_time = time.time() - self.start_time
            progress = self.num_timesteps / self.total_timesteps * 100
            steps_per_sec = self.num_timesteps / elapsed_time if elapsed_time > 0 else 0
            
            print(f"进度: {progress:.1f}% | "
                  f"步数: {self.num_timesteps:,}/{self.total_timesteps:,} | "
                  f"速度: {steps_per_sec:.0f} steps/s")
        
        return True
