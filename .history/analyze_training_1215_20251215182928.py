#!/usr/bin/env python3
"""
分析传送带动态目标训练结果 - 1215-154710
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import os
from pathlib import Path

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

log_dir = Path('/home/mortal/RLshiyan/smolvla/logs/SAC/1215-154710')

print("="*80)
print("传送带动态目标训练结果分析 - SAC算法")
print("="*80)

# 1. 读取主要训练数据
progress_df = pd.read_csv(log_dir / 'progress.csv')
vec_monitor_df = pd.read_csv(log_dir / 'vec_monitor.csv', skiprows=1)

print(f"\n训练总信息:")
print(f"- 总训练步数: {progress_df['time/total_timesteps'].max():,}")
print(f"- 总训练episode数: {progress_df['time/episodes'].max()}")
print(f"- 训练环境数: 16")
print(f"- 每个环境episode数: ~{len(vec_monitor_df) // 16}")

# 2. 成功率分析
print("\n" + "="*80)
print("成功率分析")
print("="*80)

# 获取成功率数据
success_rate_data = progress_df[progress_df['rollout/success_rate'].notna()]
if len(success_rate_data) > 0:
    final_success_rate = success_rate_data['rollout/success_rate'].iloc[-1]
    max_success_rate = success_rate_data['rollout/success_rate'].max()
    mean_success_rate = success_rate_data['rollout/success_rate'].mean()
    
    print(f"- 最终成功率: {final_success_rate:.2%}")
    print(f"- 最高成功率: {max_success_rate:.2%}")
    print(f"- 平均成功率: {mean_success_rate:.2%}")
    
    # 统计成功率变化
    if len(success_rate_data) > 1:
        early_sr = success_rate_data['rollout/success_rate'].iloc[:len(success_rate_data)//3].mean()
        mid_sr = success_rate_data['rollout/success_rate'].iloc[len(success_rate_data)//3:2*len(success_rate_data)//3].mean()
        late_sr = success_rate_data['rollout/success_rate'].iloc[2*len(success_rate_data)//3:].mean()
        
        print(f"\n成功率阶段统计:")
        print(f"- 前期 (0-33%):  {early_sr:.2%}")
        print(f"- 中期 (33-66%): {mid_sr:.2%}")
        print(f"- 后期 (66-100%): {late_sr:.2%}")
else:
    print("⚠ 警告: 训练过程中成功率始终为0，任务未能学会")

# 3. 奖励分析
print("\n" + "="*80)
print("奖励分析")
print("="*80)

reward_data = progress_df[progress_df['rollout/ep_rew_mean'].notna()]
if len(reward_data) > 0:
    initial_reward = reward_data['rollout/ep_rew_mean'].iloc[0]
    final_reward = reward_data['rollout/ep_rew_mean'].iloc[-1]
    max_reward = reward_data['rollout/ep_rew_mean'].max()
    min_reward = reward_data['rollout/ep_rew_mean'].min()
    
    print(f"- 初始平均奖励: {initial_reward:.2f}")
    print(f"- 最终平均奖励: {final_reward:.2f}")
    print(f"- 奖励改善: {final_reward - initial_reward:.2f} ({(final_reward/initial_reward - 1)*100:.1f}%)")
    print(f"- 最高奖励: {max_reward:.2f}")
    print(f"- 最低奖励: {min_reward:.2f}")
    
    # 奖励方差分析
    reward_std = reward_data['rollout/ep_rew_mean'].std()
    print(f"- 奖励标准差: {reward_std:.2f}")

# 4. Episode长度分析
print("\n" + "="*80)
print("Episode长度分析")
print("="*80)

ep_len_data = progress_df[progress_df['rollout/ep_len_mean'].notna()]
if len(ep_len_data) > 0:
    avg_ep_len = ep_len_data['rollout/ep_len_mean'].mean()
    final_ep_len = ep_len_data['rollout/ep_len_mean'].iloc[-1]
    
    print(f"- 平均Episode长度: {avg_ep_len:.1f} 步")
    print(f"- 最终Episode长度: {final_ep_len:.1f} 步")
    print(f"- 最大Episode长度: 300 步 (设定上限)")
    
    # 检查是否大部分都到达了最大长度
    max_len_ratio = (ep_len_data['rollout/ep_len_mean'] >= 295).sum() / len(ep_len_data)
    print(f"- 达到最大长度比例: {max_len_ratio:.1%}")
    
    if max_len_ratio > 0.8:
        print("  ⚠ 大部分episode都达到最大长度，说明任务未完成即超时")

# 5. 训练效率分析
print("\n" + "="*80)
print("训练效率分析")
print("="*80)

fps_data = progress_df[progress_df['time/fps'].notna()]
if len(fps_data) > 0:
    avg_fps = fps_data['time/fps'].mean()
    print(f"- 平均训练速度: {avg_fps:.0f} FPS")
    
total_time = progress_df['time/time_elapsed'].max()
print(f"- 总训练时间: {total_time:.0f} 秒 ({total_time/3600:.2f} 小时)")

# 6. 详细奖励组成分析
print("\n" + "="*80)
print("奖励组成分析")
print("="*80)

reward_components = [
    'train/episode_event_reward_mean',
    'train/episode_distance_reward_mean',
    'train/episode_reward_mean'
]

for comp in reward_components:
    if comp in progress_df.columns:
        comp_data = progress_df[progress_df[comp].notna()]
        if len(comp_data) > 0:
            comp_name = comp.split('/')[-1].replace('_', ' ').title()
            avg_val = comp_data[comp].mean()
            final_val = comp_data[comp].iloc[-1]
            print(f"- {comp_name}:")
            print(f"    平均: {avg_val:.2f}, 最终: {final_val:.2f}")

# 7. 学习率分析
print("\n" + "="*80)
print("学习率调度分析")
print("="*80)

lr_data = progress_df[progress_df['train/learning_rate'].notna()]
if len(lr_data) > 0:
    initial_lr = lr_data['train/learning_rate'].iloc[0]
    final_lr = lr_data['train/learning_rate'].iloc[-1]
    print(f"- 初始学习率: {initial_lr:.6f}")
    print(f"- 最终学习率: {final_lr:.6f}")
    print(f"- 学习率调整: {(final_lr/initial_lr):.2%}")

# 8. 从vec_monitor分析单个episode表现
print("\n" + "="*80)
print("Episode表现统计")
print("="*80)

episode_rewards = vec_monitor_df['r'].values
episode_lengths = vec_monitor_df['l'].values

print(f"- 总episode数: {len(episode_rewards)}")
print(f"- Episode奖励统计:")
print(f"    均值: {episode_rewards.mean():.2f}")
print(f"    中位数: {np.median(episode_rewards):.2f}")
print(f"    标准差: {episode_rewards.std():.2f}")
print(f"    最小值: {episode_rewards.min():.2f}")
print(f"    最大值: {episode_rewards.max():.2f}")

# 分析奖励分布
reward_ranges = [
    (-1000, -250, "非常差"),
    (-250, -200, "差"),
    (-200, -150, "中等"),
    (-150, -100, "良好"),
    (-100, -50, "很好"),
    (-50, 1000, "优秀")
]

print(f"\n奖励分布:")
for min_r, max_r, label in reward_ranges:
    count = ((episode_rewards >= min_r) & (episode_rewards < max_r)).sum()
    ratio = count / len(episode_rewards) * 100
    print(f"  {label} [{min_r}, {max_r}): {count} episodes ({ratio:.1f}%)")

# 9. 趋势分析：将训练分成几个阶段
print("\n" + "="*80)
print("训练阶段对比")
print("="*80)

n_episodes = len(episode_rewards)
stage_size = n_episodes // 4

stages = [
    (0, stage_size, "阶段1 (0-25%)"),
    (stage_size, 2*stage_size, "阶段2 (25-50%)"),
    (2*stage_size, 3*stage_size, "阶段3 (50-75%)"),
    (3*stage_size, n_episodes, "阶段4 (75-100%)")
]

for start, end, label in stages:
    stage_rewards = episode_rewards[start:end]
    print(f"\n{label}:")
    print(f"  平均奖励: {stage_rewards.mean():.2f}")
    print(f"  最佳奖励: {stage_rewards.max():.2f}")
    print(f"  最差奖励: {stage_rewards.min():.2f}")
    print(f"  标准差: {stage_rewards.std():.2f}")

# 10. 问题诊断
print("\n" + "="*80)
print("问题诊断与建议")
print("="*80)

issues = []
recommendations = []

# 检查成功率
if len(success_rate_data) > 0:
    if final_success_rate < 0.01:
        issues.append("✗ 成功率接近0%，任务基本未学会")
        recommendations.append("→ 检查奖励设计是否合理")
        recommendations.append("→ 考虑降低任务难度或增加引导奖励")
        recommendations.append("→ 检查目标物体的速度是否过快")
    elif final_success_rate < 0.1:
        issues.append("⚠ 成功率很低 (<10%)")
        recommendations.append("→ 需要继续训练或调整奖励权重")

# 检查奖励趋势
if len(reward_data) > 10:
    early_rewards = reward_data['rollout/ep_rew_mean'].iloc[:len(reward_data)//3].mean()
    late_rewards = reward_data['rollout/ep_rew_mean'].iloc[2*len(reward_data)//3:].mean()
    
    if late_rewards > early_rewards:
        issues.append("✓ 奖励呈上升趋势，学习有进展")
    else:
        issues.append("⚠ 奖励无明显上升，可能陷入局部最优")
        recommendations.append("→ 考虑增加探索噪声")
        recommendations.append("→ 调整熵系数以增加探索")

# 检查episode长度
if max_len_ratio > 0.9:
    issues.append("✗ 超过90%的episode都超时，任务未能完成")
    recommendations.append("→ 增加训练时间")
    recommendations.append("→ 简化任务或增加时间限制")
    recommendations.append("→ 检查奖励是否能引导智能体完成任务")

# 检查奖励方差
if reward_std > 50:
    issues.append("⚠ 奖励方差较大，表现不稳定")
    recommendations.append("→ 可能需要更长时间训练以稳定策略")

print("\n发现的问题:")
for issue in issues:
    print(f"  {issue}")

print("\n改进建议:")
for rec in recommendations:
    print(f"  {rec}")

# 11. 可视化
print("\n" + "="*80)
print("生成可视化图表...")
print("="*80)

fig, axes = plt.subplots(3, 2, figsize=(16, 12))
fig.suptitle('传送带动态目标训练分析 - SAC (1215-154710)', fontsize=16, fontweight='bold')

# 1. 奖励曲线
ax1 = axes[0, 0]
if len(reward_data) > 0:
    ax1.plot(reward_data['time/total_timesteps'], reward_data['rollout/ep_rew_mean'], 
             linewidth=2, color='#2E86AB')
    ax1.set_xlabel('训练步数')
    ax1.set_ylabel('平均Episode奖励')
    ax1.set_title('奖励曲线')
    ax1.grid(True, alpha=0.3)

# 2. 成功率曲线
ax2 = axes[0, 1]
if len(success_rate_data) > 0:
    ax2.plot(success_rate_data['time/total_timesteps'], 
             success_rate_data['rollout/success_rate'] * 100,
             linewidth=2, color='#A23B72')
    ax2.set_xlabel('训练步数')
    ax2.set_ylabel('成功率 (%)')
    ax2.set_title('成功率曲线')
    ax2.grid(True, alpha=0.3)
else:
    ax2.text(0.5, 0.5, '无成功率数据', ha='center', va='center', fontsize=14)
    ax2.set_title('成功率曲线')

# 3. Episode长度
ax3 = axes[1, 0]
if len(ep_len_data) > 0:
    ax3.plot(ep_len_data['time/total_timesteps'], ep_len_data['rollout/ep_len_mean'],
             linewidth=2, color='#F18F01')
    ax3.axhline(y=300, color='r', linestyle='--', label='最大长度', alpha=0.7)
    ax3.set_xlabel('训练步数')
    ax3.set_ylabel('平均Episode长度')
    ax3.set_title('Episode长度变化')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

# 4. 学习率
ax4 = axes[1, 1]
if len(lr_data) > 0:
    ax4.plot(lr_data['time/total_timesteps'], lr_data['train/learning_rate'],
             linewidth=2, color='#C73E1D')
    ax4.set_xlabel('训练步数')
    ax4.set_ylabel('学习率')
    ax4.set_title('学习率调度')
    ax4.grid(True, alpha=0.3)

# 5. 奖励分布直方图
ax5 = axes[2, 0]
ax5.hist(episode_rewards, bins=50, color='#6A994E', alpha=0.7, edgecolor='black')
ax5.axvline(episode_rewards.mean(), color='r', linestyle='--', 
            linewidth=2, label=f'均值: {episode_rewards.mean():.1f}')
ax5.set_xlabel('Episode奖励')
ax5.set_ylabel('频数')
ax5.set_title('Episode奖励分布')
ax5.legend()
ax5.grid(True, alpha=0.3, axis='y')

# 6. 滑动平均奖励
ax6 = axes[2, 1]
window_size = min(100, len(episode_rewards) // 10)
if window_size > 0:
    rolling_mean = pd.Series(episode_rewards).rolling(window=window_size).mean()
    rolling_std = pd.Series(episode_rewards).rolling(window=window_size).std()
    
    ax6.plot(rolling_mean, linewidth=2, color='#2E86AB', label=f'{window_size}-episode滑动平均')
    ax6.fill_between(range(len(rolling_mean)), 
                     rolling_mean - rolling_std, 
                     rolling_mean + rolling_std,
                     alpha=0.3, color='#2E86AB')
    ax6.set_xlabel('Episode数')
    ax6.set_ylabel('奖励')
    ax6.set_title('奖励滑动平均')
    ax6.legend()
    ax6.grid(True, alpha=0.3)

plt.tight_layout()
output_path = log_dir / 'training_analysis.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ 图表已保存至: {output_path}")

print("\n" + "="*80)
print("分析完成!")
print("="*80)
