#!/usr/bin/env python3
"""
分析传送带移动物体抓取训练结果
训练日期: 2024-12-15 18:39:07
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

log_dir = Path("/home/mortal/RLshiyan/smolvla/logs/SAC/1215-183907")

print("=" * 80)
print("传送带移动物体抓取训练分析报告")
print("=" * 80)

# 1. 读取训练进度数据
progress_df = pd.read_csv(log_dir / "progress.csv")
print(f"\n总训练步数: {progress_df['time/total_timesteps'].max():,}")
print(f"训练记录条数: {len(progress_df)}")

# 2. 关键指标分析
print("\n" + "=" * 80)
print("关键训练指标")
print("=" * 80)

# 成功率分析
if 'rollout/success_rate' in progress_df.columns:
    success_data = progress_df[progress_df['rollout/success_rate'].notna()]['rollout/success_rate']
    if len(success_data) > 0:
        final_success_rate = success_data.iloc[-1]
        max_success_rate = success_data.max()
        print(f"\n成功率:")
        print(f"  - 最终成功率: {final_success_rate:.2%}")
        print(f"  - 最高成功率: {max_success_rate:.2%}")
        
        # 找到首次达到高成功率的时间点
        high_success = success_data[success_data >= 0.8]
        if len(high_success) > 0:
            first_80_idx = high_success.index[0]
            first_80_timestep = progress_df.loc[first_80_idx, 'time/total_timesteps']
            print(f"  - 首次达到80%: {first_80_timestep:,} 步")
        
        high_success_90 = success_data[success_data >= 0.9]
        if len(high_success_90) > 0:
            first_90_idx = high_success_90.index[0]
            first_90_timestep = progress_df.loc[first_90_idx, 'time/total_timesteps']
            print(f"  - 首次达到90%: {first_90_timestep:,} 步")

# 奖励分析
if 'rollout/ep_rew_mean' in progress_df.columns:
    reward_data = progress_df[progress_df['rollout/ep_rew_mean'].notna()]['rollout/ep_rew_mean']
    if len(reward_data) > 0:
        print(f"\n平均奖励:")
        print(f"  - 初始: {reward_data.iloc[0]:.2f}")
        print(f"  - 最终: {reward_data.iloc[-1]:.2f}")
        print(f"  - 最大: {reward_data.max():.2f}")
        print(f"  - 改进: {reward_data.iloc[-1] - reward_data.iloc[0]:.2f}")

# 回合长度分析
if 'rollout/ep_len_mean' in progress_df.columns:
    ep_len_data = progress_df[progress_df['rollout/ep_len_mean'].notna()]['rollout/ep_len_mean']
    if len(ep_len_data) > 0:
        print(f"\n回合平均长度:")
        print(f"  - 初始: {ep_len_data.iloc[0]:.1f} 步")
        print(f"  - 最终: {ep_len_data.iloc[-1]:.1f} 步")
        print(f"  - 最小: {ep_len_data.min():.1f} 步")

# 3. 训练稳定性分析
print("\n" + "=" * 80)
print("训练稳定性分析")
print("=" * 80)

if 'rollout/success_rate' in progress_df.columns:
    success_data = progress_df[progress_df['rollout/success_rate'].notna()]['rollout/success_rate']
    if len(success_data) > 100:
        # 最后100个数据点的统计
        recent_success = success_data.iloc[-100:]
        print(f"\n最近100个评估点:")
        print(f"  - 平均成功率: {recent_success.mean():.2%}")
        print(f"  - 标准差: {recent_success.std():.4f}")
        print(f"  - 最小值: {recent_success.min():.2%}")
        print(f"  - 最大值: {recent_success.max():.2%}")

# 4. 学习效率分析
print("\n" + "=" * 80)
print("学习效率分析")
print("=" * 80)

if 'time/fps' in progress_df.columns:
    fps_data = progress_df[progress_df['time/fps'].notna()]['time/fps']
    if len(fps_data) > 0:
        print(f"\n训练速度 (FPS):")
        print(f"  - 平均: {fps_data.mean():.1f}")
        print(f"  - 最大: {fps_data.max():.1f}")
        print(f"  - 最小: {fps_data.min():.1f}")

total_time = progress_df['time/time_elapsed'].max()
print(f"\n总训练时间: {total_time/3600:.2f} 小时")

# 5. 评估环境性能
print("\n" + "=" * 80)
print("评估环境性能")
print("=" * 80)

if 'eval/success_rate' in progress_df.columns:
    eval_success = progress_df[progress_df['eval/success_rate'].notna()]['eval/success_rate']
    if len(eval_success) > 0:
        print(f"\n评估成功率:")
        print(f"  - 最终: {eval_success.iloc[-1]:.2%}")
        print(f"  - 最大: {eval_success.max():.2%}")

if 'eval/mean_reward' in progress_df.columns:
    eval_reward = progress_df[progress_df['eval/mean_reward'].notna()]['eval/mean_reward']
    if len(eval_reward) > 0:
        print(f"\n评估平均奖励:")
        print(f"  - 最终: {eval_reward.iloc[-1]:.2f}")
        print(f"  - 最大: {eval_reward.max():.2f}")

# 6. 创建可视化图表
print("\n" + "=" * 80)
print("生成可视化图表...")
print("=" * 80)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('传送带移动物体抓取训练分析 (2024-12-15)', fontsize=16, fontweight='bold')

# 6.1 成功率曲线
ax = axes[0, 0]
if 'rollout/success_rate' in progress_df.columns:
    success_df = progress_df[progress_df['rollout/success_rate'].notna()]
    ax.plot(success_df['time/total_timesteps'], success_df['rollout/success_rate'], 
            linewidth=2, color='green', alpha=0.8)
    ax.axhline(y=0.8, color='r', linestyle='--', alpha=0.5, label='80%目标')
    ax.axhline(y=0.9, color='orange', linestyle='--', alpha=0.5, label='90%目标')
    ax.set_xlabel('训练步数')
    ax.set_ylabel('成功率')
    ax.set_title('训练成功率变化')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_ylim([0, 1.05])

# 6.2 平均奖励曲线
ax = axes[0, 1]
if 'rollout/ep_rew_mean' in progress_df.columns:
    reward_df = progress_df[progress_df['rollout/ep_rew_mean'].notna()]
    ax.plot(reward_df['time/total_timesteps'], reward_df['rollout/ep_rew_mean'], 
            linewidth=2, color='blue', alpha=0.8)
    ax.set_xlabel('训练步数')
    ax.set_ylabel('平均奖励')
    ax.set_title('平均回合奖励变化')
    ax.grid(True, alpha=0.3)

# 6.3 回合长度曲线
ax = axes[0, 2]
if 'rollout/ep_len_mean' in progress_df.columns:
    ep_len_df = progress_df[progress_df['rollout/ep_len_mean'].notna()]
    ax.plot(ep_len_df['time/total_timesteps'], ep_len_df['rollout/ep_len_mean'], 
            linewidth=2, color='purple', alpha=0.8)
    ax.set_xlabel('训练步数')
    ax.set_ylabel('平均回合长度')
    ax.set_title('平均回合长度变化')
    ax.grid(True, alpha=0.3)

# 6.4 Actor Loss
ax = axes[1, 0]
if 'train/actor_loss' in progress_df.columns:
    actor_loss_df = progress_df[progress_df['train/actor_loss'].notna()]
    ax.plot(actor_loss_df['time/total_timesteps'], actor_loss_df['train/actor_loss'], 
            linewidth=1.5, color='red', alpha=0.6)
    ax.set_xlabel('训练步数')
    ax.set_ylabel('Actor Loss')
    ax.set_title('Actor 损失变化')
    ax.grid(True, alpha=0.3)

# 6.5 Critic Loss
ax = axes[1, 1]
if 'train/critic_loss' in progress_df.columns:
    critic_loss_df = progress_df[progress_df['train/critic_loss'].notna()]
    ax.plot(critic_loss_df['time/total_timesteps'], critic_loss_df['train/critic_loss'], 
            linewidth=1.5, color='orange', alpha=0.6)
    ax.set_xlabel('训练步数')
    ax.set_ylabel('Critic Loss')
    ax.set_title('Critic 损失变化')
    ax.grid(True, alpha=0.3)

# 6.6 熵系数变化
ax = axes[1, 2]
if 'train/ent_coef' in progress_df.columns:
    ent_coef_df = progress_df[progress_df['train/ent_coef'].notna()]
    ax.plot(ent_coef_df['time/total_timesteps'], ent_coef_df['train/ent_coef'], 
            linewidth=2, color='brown', alpha=0.8)
    ax.set_xlabel('训练步数')
    ax.set_ylabel('熵系数')
    ax.set_title('熵系数自动调整')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
output_path = log_dir / "training_analysis.png"
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"\n图表已保存至: {output_path}")

# 7. 读取并分析 vec_monitor 数据
print("\n" + "=" * 80)
print("环境监控数据分析")
print("=" * 80)

try:
    vec_monitor_df = pd.read_csv(log_dir / "vec_monitor.csv", skiprows=1)
    print(f"\n总回合数: {len(vec_monitor_df)}")
    print(f"平均回合奖励: {vec_monitor_df['r'].mean():.2f}")
    print(f"平均回合长度: {vec_monitor_df['l'].mean():.1f}")
    
    # 最近100个回合的性能
    if len(vec_monitor_df) >= 100:
        recent_episodes = vec_monitor_df.tail(100)
        print(f"\n最近100个回合:")
        print(f"  - 平均奖励: {recent_episodes['r'].mean():.2f}")
        print(f"  - 平均长度: {recent_episodes['l'].mean():.1f}")
        print(f"  - 最佳奖励: {recent_episodes['r'].max():.2f}")
except Exception as e:
    print(f"读取 vec_monitor 数据失败: {e}")

# 8. 训练建议
print("\n" + "=" * 80)
print("训练表现总结与建议")
print("=" * 80)

if 'rollout/success_rate' in progress_df.columns:
    final_success = progress_df[progress_df['rollout/success_rate'].notna()]['rollout/success_rate'].iloc[-1]
    
    print(f"\n当前训练状态: ", end="")
    if final_success >= 0.95:
        print("✅ 优秀 (成功率 ≥ 95%)")
        print("\n表现分析:")
        print("  • 模型已经达到很高的成功率")
        print("  • 可以考虑部署到实际机器人上进行测试")
        print("\n建议:")
        print("  1. 导出模型进行实物测试")
        print("  2. 尝试增加任务难度（更快的传送带速度、不同形状的物体）")
        print("  3. 测试模型的泛化能力")
        
    elif final_success >= 0.8:
        print("✓ 良好 (成功率 80%-95%)")
        print("\n表现分析:")
        print("  • 模型具有较好的抓取能力")
        print("  • 仍有一定的提升空间")
        print("\n建议:")
        print("  1. 继续训练以提高稳定性")
        print("  2. 分析失败案例，针对性改进奖励函数")
        print("  3. 适当调整探索策略")
        
    elif final_success >= 0.5:
        print("△ 中等 (成功率 50%-80%)")
        print("\n表现分析:")
        print("  • 模型已学到基本策略，但不够稳定")
        print("  • 需要进一步优化")
        print("\n建议:")
        print("  1. 延长训练时间")
        print("  2. 检查奖励函数设计是否合理")
        print("  3. 调整学习率或网络结构")
        print("  4. 增加训练环境数量以提高样本效率")
        
    else:
        print("✗ 需改进 (成功率 < 50%)")
        print("\n表现分析:")
        print("  • 模型学习效果不理想")
        print("  • 可能存在设计或配置问题")
        print("\n建议:")
        print("  1. 重新检查奖励函数设计")
        print("  2. 检查环境配置和物理参数")
        print("  3. 降低任务难度，逐步增加")
        print("  4. 考虑使用预训练模型或调整算法超参数")

# 9. 与静态抓取对比
print("\n" + "=" * 80)
print("与静态抓取任务对比")
print("=" * 80)

print("\n动态抓取（传送带）特点:")
print("  • 物体持续移动，需要预测性抓取")
print("  • 时序信息更重要")
print("  • 对反应速度要求更高")
print("  • 失败后重试机会较少")

print("\n如果成功率明显低于静态抓取，可能原因:")
print("  1. 预测移动物体位置的能力不足")
print("  2. 动作执行速度需要优化")
print("  3. 观察历史帧数可能需要调整")
print("  4. 奖励函数需要更多考虑时序因素")

print("\n" + "=" * 80)
print("分析完成!")
print("=" * 80)

plt.show()
