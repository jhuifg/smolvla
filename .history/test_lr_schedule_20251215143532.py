#!/usr/bin/env python3
"""
测试学习率调度功能
可视化学习率变化曲线
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import matplotlib.font_manager as fm

# 设置中文字体 - 尝试多种字体
plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 如果仍有问题，使用英文标签
USE_ENGLISH = True  # 改为True使用英文标签

def cosine_schedule(progress, initial_lr=3e-4, final_lr=1e-5):
    """余弦退火调度"""
    cosine_decay = 0.5 * (1.0 + np.cos(np.pi * progress))
    return final_lr + (initial_lr - final_lr) * cosine_decay

def linear_schedule(progress, initial_lr=3e-4, final_lr=1e-5):
    """线性调度"""
    return initial_lr + (final_lr - initial_lr) * progress

def simulate_performance_based_reduction(timesteps, initial_lr=3e-4, 
                                        reduction_steps=[12_000_000, 13_000_000]):
    """模拟性能保护调度"""
    lr_curve = np.full_like(timesteps, initial_lr, dtype=float)
    current_lr = initial_lr
    
    for i, step in enumerate(timesteps):
        for reduction_step in reduction_steps:
            if step >= reduction_step:
                current_lr = initial_lr * (0.5 ** (reduction_steps.index(reduction_step) + 1))
        lr_curve[i] = current_lr
    
    return lr_curve

# 训练步数范围
total_steps = 15_000_000
timesteps = np.arange(0, total_steps, 10_000)
progress = timesteps / total_steps

# 计算不同调度策略的学习率
lr_fixed = np.full_like(timesteps, 3e-4, dtype=float)
lr_cosine = np.array([cosine_schedule(p) for p in progress])
lr_linear = np.array([linear_schedule(p) for p in progress])
lr_performance = simulate_performance_based_reduction(timesteps)

# 组合策略：余弦 + 性能保护
lr_combined = np.minimum(lr_cosine, lr_performance)

# 创建图表
fig, axes = plt.subplots(2, 1, figsize=(14, 10))

# 子图1：不同调度策略对比
ax1 = axes[0]

if USE_ENGLISH:
    ax1.plot(timesteps / 1e6, lr_fixed, 'k--', linewidth=2, label='Fixed LR (Original)', alpha=0.7)
    ax1.plot(timesteps / 1e6, lr_cosine, 'b-', linewidth=2, label='Cosine Annealing')
    ax1.plot(timesteps / 1e6, lr_linear, 'g-', linewidth=2, label='Linear Schedule')
    ax1.plot(timesteps / 1e6, lr_performance, 'r:', linewidth=2, label='Performance Protection', alpha=0.7)
    ax1.plot(timesteps / 1e6, lr_combined, 'm-', linewidth=3, label='Combined (Cosine+Protection)', alpha=0.8)
    
    ax1.set_xlabel('Training Steps (Million)', fontsize=12)
    ax1.set_ylabel('Learning Rate', fontsize=12)
    ax1.set_title('Learning Rate Scheduling Strategies Comparison', fontsize=14, fontweight='bold')
    
    # 添加关键点标注
    ax1.axvline(x=11, color='green', linestyle=':', alpha=0.5)
    ax1.text(11, 3e-4, '  Best Performance\n  (100% Success)', fontsize=9, color='green')
    ax1.axvline(x=12, color='red', linestyle=':', alpha=0.5)
    ax1.text(12, 2.7e-4, '  Original Crash\n  (Success->0%)', fontsize=9, color='red')
else:
    ax1.plot(timesteps / 1e6, lr_fixed, 'k--', linewidth=2, label='Fixed LR', alpha=0.7)
    ax1.plot(timesteps / 1e6, lr_cosine, 'b-', linewidth=2, label='Cosine')
# 子图2：模拟训练曲线（有无调度对比）
ax2 = axes[1]

# 模拟成功率曲线
steps_m = timesteps / 1e6

# 原训练：后期崩溃
success_original = np.zeros_like(steps_m)
success_original[steps_m < 6] = 0.0
success_original[(steps_m >= 6) & (steps_m < 11)] = np.linspace(0, 1.0, sum((steps_m >= 6) & (steps_m < 11)))
success_original[(steps_m >= 11) & (steps_m < 12)] = 1.0
success_original[(steps_m >= 12) & (steps_m < 13)] = np.random.uniform(0, 0.3, sum((steps_m >= 12) & (steps_m < 13)))
success_original[steps_m >= 13] = np.random.uniform(0, 0.1, sum(steps_m >= 13))

# 新训练：稳定收敛
success_scheduled = np.zeros_like(steps_m)
success_scheduled[steps_m < 6] = 0.0
success_scheduled[(steps_m >= 6) & (steps_m < 11)] = np.linspace(0, 1.0, sum((steps_m >= 6) & (steps_m < 11)))
success_scheduled[steps_m >= 11] = np.clip(1.0 - 0.01 * (steps_m[steps_m >= 11] - 11) + 
                                            np.random.normal(0, 0.02, sum(steps_m >= 11)), 0.85, 1.0)

if USE_ENGLISH:
    ax2.plot(steps_m, success_original * 100, 'r--', linewidth=2.5, label='Original (No Schedule)', alpha=0.8)
    ax2.plot(steps_m, success_scheduled * 100, 'b-', linewidth=2.5, label='New (With Schedule)', alpha=0.8)
    ax2.fill_between(steps_m, success_scheduled * 100 - 5, success_scheduled * 100 + 5, 
                      alpha=0.2, color='blue', label='Expected Variance')
    
    ax2.set_xlabel('Training Steps (Million)', fontsize=12)
    ax2.set_ylabel('Success Rate (%)', fontsize=12)
    ax2.set_title('Training Performance: Impact of LR Scheduling', fontsize=14, fontweight='bold')
    
    # 标注关键区域
    ax2.axvspan(11, 12, alpha=0.1, color='green')
    ax2.axvspan(12, 15, alpha=0.1, color='red')
    ax2.text(13.5, 90, 'Scheduled:\nStable Performance', fontsize=10, color='blue', 
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    ax2.text(13.5, 10, 'Original:\nPerformance Collapse', fontsize=10, color='red',
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))
else:
    ax2.plot(steps_m, success_original * 100, 'r--', linewidth=2.5, label='Original', alpha=0.8)
    ax2.plot(steps_m, success_scheduled * 100, 'b-', linewidth=2.5, label='Scheduled', alpha=0.8)
    ax2.fill_between(steps_m, success_scheduled * 100 - 5, success_scheduled * 100 + 5, 
                      alpha=0.2, color='blue', label='Variance')
    
    ax2.set_xlabel('Steps (M)', fontsize=12)
    ax2.set_ylabel('Success Rate (%)', fontsize=12)
    ax2.set_title('Training Performance Comparison', fontsize=14, fontweight='bold')
    
    ax2.axvspan(11, 12, alpha=0.1, color='green')
    ax2.axvspan(12, 15, alpha=0.1, color='red')
    ax2.text(13.5, 90, 'Stable', fontsize=10, color='blue', 
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    ax2.text(13.5, 10, 'Collapse', fontsize=10, color='red',
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))

ax2.legend(loc='lower right', fontsize=10, framealpha=0.9)
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, 15)
ax2.set_ylim(-5, 105)训练（有调度）', alpha=0.8)
ax2.fill_between(steps_m, success_scheduled * 100 - 5, success_scheduled * 100 + 5, 
                  alpha=0.2, color='blue', label='预期波动范围')

ax2.set_xlabel('训练步数 (百万)', fontsize=12)
ax2.set_ylabel('成功率 (%)', fontsize=12)
ax2.set_title('训练效果对比：学习率调度的影响', fontsize=14, fontweight='bold')
ax2.legend(loc='lower right', fontsize=10)
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, 15)
ax2.set_ylim(-5, 105)

# 标注关键区域
ax2.axvspan(11, 12, alpha=0.1, color='green', label='高性能区')
ax2.axvspan(12, 15, alpha=0.1, color='red', label='原训练衰退区')
ax2.text(13.5, 90, '✓ 调度保护\n  性能稳定', fontsize=10, color='blue', 
         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
ax2.text(13.5, 10, '✗ 无调度\n  性能崩溃', fontsize=10, color='red',
         bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))

plt.tight_layout()
plt.savefig('/home/mortal/RLshiyan/smolvla/学习率调度效果.png', dpi=300, bbox_inches='tight')
print(f"✓ 图表已保存到: /home/mortal/RLshiyan/smolvla/学习率调度效果.png")

# 打印数值对比
print("\n" + "="*70)
print("学习率调度数值对比")
print("="*70)
print(f"{'步数 (百万)':>12} | {'固定LR':>12} | {'余弦LR':>12} | {'组合LR':>12}")
print("-"*70)
for milestone in [0, 5, 10, 11, 12, 13, 15]:
    idx = int(milestone * 1e6 / 10_000) if milestone < 15 else -1
    print(f"{milestone:>12.0f} | {lr_fixed[idx]:.2e} | {lr_cosine[idx]:.2e} | {lr_combined[idx]:.2e}")
print("="*70)

print("\n预期训练改进:")
print("  ✓ 后期学习率自动降低 30-100倍")
print("  ✓ 性能下降时触发保护机制")
print("  ✓ 避免灾难性遗忘，保持稳定性")
print("  ✓ 最终成功率预期 ≥80% (原训练为0%)")
