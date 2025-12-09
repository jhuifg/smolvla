#!/usr/bin/env python3
"""
分析训练结果 1209-124853 并生成可视化图表
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
from datetime import timedelta

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

def smooth_data(data, window=100):
    """使用滑动窗口平滑数据"""
    if len(data) < window:
        window = max(1, len(data) // 10)
    return pd.Series(data).rolling(window=window, min_periods=1).mean().values

def analyze_training_results(log_dir):
    """分析训练结果并生成报告和可视化"""
    
    log_path = Path(log_dir)
    
    # 读取训练历史数据
    print("正在加载训练数据...")
    with open(log_path / 'training_history.json', 'r') as f:
        history = json.load(f)
    
    # 读取进度CSV
    progress_df = pd.read_csv(log_path / 'progress.csv')
    
    # 提取关键指标
    timesteps = np.array(history['timesteps'])
    episodes = np.array(history['episodes'])
    rewards = np.array(history['episode_rewards'])
    success_rates = np.array(history['success_rates'])
    episode_lengths = np.array(history['episode_lengths'])
    
    # 计算统计信息
    total_episodes = len(episodes)
    total_timesteps = timesteps[-1] if len(timesteps) > 0 else 0
    max_reward = np.max(rewards) if len(rewards) > 0 else 0
    final_reward = np.mean(rewards[-100:]) if len(rewards) >= 100 else (rewards[-1] if len(rewards) > 0 else 0)
    max_success_rate = np.max(success_rates) * 100 if len(success_rates) > 0 else 0
    final_success_rate = np.mean(success_rates[-100:]) * 100 if len(success_rates) >= 100 else (success_rates[-1] * 100 if len(success_rates) > 0 else 0)
    final_ep_length_mean = np.mean(episode_lengths[-100:]) if len(episode_lengths) >= 100 else (episode_lengths[-1] if len(episode_lengths) > 0 else 0)
    final_ep_length_std = np.std(episode_lengths[-100:]) if len(episode_lengths) >= 100 else 0
    
    # 计算训练时长
    if 'time/time_elapsed' in progress_df.columns:
        time_elapsed = progress_df['time/time_elapsed'].dropna().iloc[-1] if len(progress_df['time/time_elapsed'].dropna()) > 0 else 0
        duration = str(timedelta(seconds=int(time_elapsed)))
    else:
        duration = "N/A"
    
    print(f"\n训练统计:")
    print(f"总回合数: {total_episodes:,}")
    print(f"总步数: {total_timesteps:,}")
    print(f"训练时长: {duration}")
    print(f"最大奖励: {max_reward:.2f}")
    print(f"最终平均奖励: {final_reward:.2f}")
    print(f"最大成功率: {max_success_rate:.2f}%")
    print(f"最终成功率: {final_success_rate:.2f}%")
    print(f"最终回合长度: {final_ep_length_mean:.2f} ± {final_ep_length_std:.2f}")
    
    # 创建可视化
    print("\n正在生成可视化图表...")
    fig = plt.figure(figsize=(16, 10))
    
    # 1. 训练奖励曲线 (左上)
    ax1 = plt.subplot(2, 3, 1)
    smoothed_rewards = smooth_data(rewards, window=100)
    ax1.plot(episodes, rewards, alpha=0.3, color='blue', label='Raw Data', linewidth=0.5)
    ax1.plot(episodes, smoothed_rewards, color='darkblue', label='Smoothed', linewidth=2)
    ax1.set_xlabel('Episodes', fontsize=11)
    ax1.set_ylabel('Mean Reward', fontsize=11)
    ax1.set_title('Training Reward Curve', fontsize=13, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 任务成功率 (中上)
    ax2 = plt.subplot(2, 3, 2)
    success_pct = success_rates * 100
    smoothed_success = smooth_data(success_pct, window=100)
    ax2.plot(episodes, success_pct, alpha=0.3, color='green', label='Raw Data', linewidth=0.5)
    ax2.plot(episodes, smoothed_success, color='darkgreen', label='Smoothed', linewidth=2)
    ax2.set_xlabel('Episodes', fontsize=11)
    ax2.set_ylabel('Success Rate (%)', fontsize=11)
    ax2.set_title('Task Success Rate', fontsize=13, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(-5, 105)
    
    # 3. 平均回合长度 (右上)
    ax3 = plt.subplot(2, 3, 3)
    smoothed_lengths = smooth_data(episode_lengths, window=100)
    ax3.plot(episodes, episode_lengths, alpha=0.3, color='orange', label='Raw Data', linewidth=0.5)
    ax3.plot(episodes, smoothed_lengths, color='darkorange', label='Smoothed', linewidth=2)
    ax3.set_xlabel('Episodes', fontsize=11)
    ax3.set_ylabel('Mean Steps', fontsize=11)
    ax3.set_title('Mean Episode Length', fontsize=13, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. 奖励 vs 时间步 (左下)
    ax4 = plt.subplot(2, 3, 4)
    smoothed_rewards_time = smooth_data(rewards, window=100)
    ax4.plot(timesteps, smoothed_rewards_time, color='darkblue', linewidth=2)
    ax4.set_xlabel('Training Timesteps', fontsize=11)
    ax4.set_ylabel('Mean Reward', fontsize=11)
    ax4.set_title('Reward vs Timesteps', fontsize=13, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    ax4.ticklabel_format(style='scientific', axis='x', scilimits=(0,0))
    
    # 5. 成功率 vs 时间步 (中下)
    ax5 = plt.subplot(2, 3, 5)
    smoothed_success_time = smooth_data(success_pct, window=100)
    ax5.plot(timesteps, smoothed_success_time, color='darkgreen', linewidth=2)
    ax5.set_xlabel('Training Timesteps', fontsize=11)
    ax5.set_ylabel('Success Rate (%)', fontsize=11)
    ax5.set_title('Success Rate vs Timesteps', fontsize=13, fontweight='bold')
    ax5.grid(True, alpha=0.3)
    ax5.ticklabel_format(style='scientific', axis='x', scilimits=(0,0))
    ax5.set_ylim(-5, 105)
    
    # 6. 统计摘要文本框 (右下)
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    
    summary_text = f"""Training Statistics Summary
{'='*42}

Total Episodes: {total_episodes:,}
Total Timesteps: {total_timesteps:,}
Training Duration: {duration}

Max Mean Reward: {max_reward:.2f}
Final Mean Reward: {final_reward:.2f}

Max Success Rate: {max_success_rate:.2f}%
Final Success Rate: {final_success_rate:.2f}%

Final Ep Length: {final_ep_length_mean:.2f} ± {final_ep_length_std:.2f}"""
    
    ax6.text(0.5, 0.5, summary_text, 
             transform=ax6.transAxes,
             fontsize=11,
             verticalalignment='center',
             horizontalalignment='center',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
             family='monospace')
    
    plt.tight_layout()
    
    # 保存图表
    output_dir = log_path / 'plots'
    output_dir.mkdir(exist_ok=True)
    
    plot_path = output_dir / 'training_visualization.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"图表已保存到: {plot_path}")
    
    # 保存文本报告
    report_path = output_dir / 'training_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("Training Report\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Total Episodes: {total_episodes:,}\n")
        f.write(f"Total Timesteps: {total_timesteps:,}\n")
        f.write(f"Training Duration: {duration}\n\n")
        f.write(f"Max Mean Reward: {max_reward:.4f}\n")
        f.write(f"Final Mean Reward: {final_reward:.4f}\n\n")
        f.write(f"Max Success Rate: {max_success_rate:.2f}%\n")
        f.write(f"Final Success Rate: {final_success_rate:.2f}%\n\n")
        f.write(f"Final Episode Length: {final_ep_length_mean:.2f} ± {final_ep_length_std:.2f}\n")
        f.write("=" * 60 + "\n")
    
    print(f"报告已保存到: {report_path}")
    
    # 显示图表
    plt.show()
    
    return {
        'total_episodes': total_episodes,
        'total_timesteps': total_timesteps,
        'max_reward': max_reward,
        'final_reward': final_reward,
        'max_success_rate': max_success_rate,
        'final_success_rate': final_success_rate,
        'duration': duration
    }

if __name__ == '__main__':
    log_dir = '/home/mortal/RLshiyan/smolvla/logs/SAC/1209-124853'
    results = analyze_training_results(log_dir)
    
    print("\n分析完成!")
