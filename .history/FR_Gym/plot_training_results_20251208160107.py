"""
绘制训练结果的脚本
读取训练历史数据并生成可视化图表
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import os
import argparse
from pathlib import Path

# 设置中文字体支持
# plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


def smooth_curve(data, weight=0.9):
    """平滑曲线"""
    smoothed = []
    last = data[0] if len(data) > 0 else 0
    for point in data:
        smoothed_val = last * weight + (1 - weight) * point
        smoothed.append(smoothed_val)
        last = smoothed_val
    return smoothed


def plot_training_results(history_file, save_dir=None):
    """
    绘制训练结果
    
    Args:
        history_file: 训练历史JSON文件路径
        save_dir: 图表保存目录,如果为None则显示图表
    """
    # 读取训练历史
    print(f"正在读取训练历史: {history_file}")
    with open(history_file, 'r') as f:
        history = json.load(f)
    
    if len(history['timesteps']) == 0:
        print("错误: 训练历史数据为空!")
        return
    
    print(f"读取到 {len(history['timesteps'])} 个数据点")
    
    # 准备数据
    timesteps = np.array(history['timesteps'])
    episodes = np.array(history['episodes'])
    mean_reward = np.array(history['mean_reward'])
    std_reward = np.array(history['std_reward'])
    mean_ep_length = np.array(history['mean_ep_length'])
    std_ep_length = np.array(history['std_ep_length'])
    success_rate = np.array(history['success_rate']) * 100  # 转换为百分比
    
    # 平滑曲线
    smooth_reward = smooth_curve(mean_reward)
    smooth_success = smooth_curve(success_rate)
    
    # 创建图表
    fig = plt.figure(figsize=(20, 12))
    
    # 1. 奖励曲线
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(episodes, mean_reward, alpha=0.3, color='blue', label='Raw Data')
    ax1.plot(episodes, smooth_reward, color='blue', linewidth=2, label='Smoothed')
    ax1.fill_between(episodes, 
                      mean_reward - std_reward, 
                      mean_reward + std_reward, 
                      alpha=0.2, color='blue')
    ax1.set_xlabel('Episodes', fontsize=12)
    ax1.set_ylabel('Mean Reward', fontsize=12)
    ax1.set_title('Training Reward Curve', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 2. 成功率曲线
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(episodes, success_rate, alpha=0.3, color='green', label='Raw Data')
    ax2.plot(episodes, smooth_success, color='green', linewidth=2, label='Smoothed')
    ax2.set_xlabel('Episodes', fontsize=12)
    ax2.set_ylabel('Success Rate (%)', fontsize=12)
    ax2.set_title('Task Success Rate', fontsize=14, fontweight='bold')
    ax2.set_ylim([0, 105])
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # 3. Episode长度
    ax3 = plt.subplot(2, 3, 3)
    ax3.plot(episodes, mean_ep_length, color='orange', linewidth=2)
    ax3.fill_between(episodes,
                      mean_ep_length - std_ep_length,
                      mean_ep_length + std_ep_length,
                      alpha=0.2, color='orange')
    ax3.set_xlabel('Episodes', fontsize=12)
    ax3.set_ylabel('Mean Steps', fontsize=12)
    ax3.set_title('Mean Episode Length', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # 4. 奖励vs训练步数
    ax4 = plt.subplot(2, 3, 4)
    ax4.plot(timesteps, smooth_reward, color='blue', linewidth=2)
    ax4.set_xlabel('Training Steps (Timesteps)', fontsize=12)
    ax4.set_ylabel('Mean Reward', fontsize=12)
    ax4.set_title('Reward vs Timesteps', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # 5. 成功率vs训练步数
    ax5 = plt.subplot(2, 3, 5)
    ax5.plot(timesteps, smooth_success, color='green', linewidth=2)
    ax5.set_xlabel('Training Steps (Timesteps)', fontsize=12)
    ax5.set_ylabel('Success Rate (%)', fontsize=12)
    ax5.set_title('Success Rate vs Timesteps', fontsize=14, fontweight='bold')
    ax5.set_ylim([0, 105])
    ax5.grid(True, alpha=0.3)
    
    # 6. 训练统计摘要
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    
    # 计算统计信息
    max_reward = np.max(mean_reward)
    final_reward = mean_reward[-1] if len(mean_reward) > 0 else 0
    max_success = np.max(success_rate)
    final_success = success_rate[-1] if len(success_rate) > 0 else 0
    total_episodes = episodes[-1] if len(episodes) > 0 else 0
    total_timesteps = timesteps[-1] if len(timesteps) > 0 else 0
    
    if 'time' in history and len(history['time']) > 0:
        total_time = history['time'][-1]
        hours = int(total_time // 3600)
        minutes = int((total_time % 3600) // 60)
        time_str = f"{hours}h {minutes}m"
    else:
        time_str = "N/A"
    
    stats_text = f"""
    Training Statistics Summary
    {'='*40}
    
    Total Episodes:    {total_episodes:,}
    Total Timesteps:   {total_timesteps:,}
    Training Time:     {time_str}
    
    Max Mean Reward:   {max_reward:.2f}
    Final Mean Reward: {final_reward:.2f}
    
    Max Success Rate:  {max_success:.2f}%
    Final Success Rate:{final_success:.2f}%
    
    Final Ep Length:   {mean_ep_length[-1]:.2f} ± {std_ep_length[-1]:.2f}
    """
    
    ax6.text(0.1, 0.5, stats_text, transform=ax6.transAxes,
             fontsize=11, verticalalignment='center',
             family='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    # 保存或显示
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, 'training_results.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图表已保存到: {save_path}")
        
        # 同时保存为PDF
        pdf_path = os.path.join(save_dir, 'training_results.pdf')
        plt.savefig(pdf_path, bbox_inches='tight')
        print(f"PDF已保存到: {pdf_path}")
    else:
        plt.show()
    
    plt.close()
    
    # 生成详细的文本报告
    if save_dir:
        report_path = os.path.join(save_dir, 'training_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write("Training Report\n")
            f.write("="*60 + "\n\n")
            f.write(f"Total Episodes: {total_episodes:,}\n")
            f.write(f"Total Timesteps: {total_timesteps:,}\n")
            f.write(f"Training Time: {time_str}\n\n")
            f.write(f"Max Mean Reward: {max_reward:.4f}\n")
            f.write(f"Final Mean Reward: {final_reward:.4f}\n\n")
            f.write(f"Max Success Rate: {max_success:.2f}%\n")
            f.write(f"Final Success Rate: {final_success:.2f}%\n\n")
            f.write(f"Final Episode Length: {mean_ep_length[-1]:.2f} ± {std_ep_length[-1]:.2f}\n")
            f.write("="*60 + "\n")
        print(f"Report saved to: {report_path}")


def main():
    parser = argparse.ArgumentParser(description='绘制FR5训练结果')
    parser.add_argument('--history', type=str, default=None,
                        help='训练历史JSON文件路径')
    parser.add_argument('--logs-dir', type=str, default='checkpoints/PPO',
                        help='日志目录')
    parser.add_argument('--save-dir', type=str, default=None,
                        help='图表保存目录(默认与历史文件同目录)')
    parser.add_argument('--show', action='store_true',
                        help='显示图表而不是保存')
    
    args = parser.parse_args()
    
    # 确定历史文件路径
    if args.history:
        history_file = args.history
    else:
        # 自动查找最新的历史文件
        logs_dir = Path(args.logs_dir)
        if not logs_dir.exists():
            print(f"错误: 日志目录不存在: {logs_dir}")
            return
        
        history_files = list(logs_dir.glob('**/training_history.json'))
        if not history_files:
            print(f"错误: 在 {logs_dir} 中未找到 training_history.json 文件")
            return
        
        # 使用最新的文件
        history_file = max(history_files, key=lambda p: p.stat().st_mtime)
        print(f"自动选择最新的历史文件: {history_file}")
    
    # 确定保存目录
    if args.show:
        save_dir = None
    elif args.save_dir:
        save_dir = args.save_dir
    else:
        save_dir = str(Path(history_file).parent)
    
    # 绘制结果
    plot_training_results(str(history_file), save_dir)


if __name__ == '__main__':
    main()
