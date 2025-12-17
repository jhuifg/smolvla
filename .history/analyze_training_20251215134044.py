#!/usr/bin/env python3
"""
训练结果分析脚本
分析 SAC 训练日志并生成详细报告
"""

import numpy as np
import json
import os
from pathlib import Path

def analyze_training_log(log_dir):
    """分析训练日志"""
    log_path = Path(log_dir)
    
    print("="*80)
    print(f"训练结果分析报告")
    print(f"日志目录: {log_dir}")
    print("="*80)
    
    # 1. 分析评估数据
    eval_file = log_path / "evaluations.npz"
    if eval_file.exists():
        print("\n【评估数据分析】")
        print("-"*80)
        data = np.load(eval_file)
        
        timesteps = data['timesteps']
        results = data['results']
        successes = data['successes']
        
        # 计算成功率
        success_rates = np.mean(successes, axis=1)
        mean_rewards = np.mean(results, axis=1)
        
        print(f"总评估次数: {len(timesteps)}")
        print(f"总训练步数: {timesteps[-1]:,}")
        print(f"\n成功率统计:")
        print(f"  初始成功率: {success_rates[0]*100:>6.1f}%")
        print(f"  最终成功率: {success_rates[-1]*100:>6.1f}%")
        print(f"  最高成功率: {np.max(success_rates)*100:>6.1f}% (步数 {timesteps[np.argmax(success_rates)]:,})")
        print(f"  平均成功率: {np.mean(success_rates)*100:>6.1f}%")
        
        print(f"\n奖励统计:")
        print(f"  初始奖励: {mean_rewards[0]:>10.2f}")
        print(f"  最终奖励: {mean_rewards[-1]:>10.2f}")
        print(f"  最高奖励: {np.max(mean_rewards):>10.2f} (步数 {timesteps[np.argmax(mean_rewards)]:,})")
        print(f"  平均奖励: {np.mean(mean_rewards):>10.2f}")
        
        # 首次成功分析
        positive_idx = np.where(success_rates > 0)[0]
        if len(positive_idx) > 0:
            print(f"\n学习进度:")
            print(f"  首次成功: 在第 {timesteps[positive_idx[0]]:,} 步")
            
            idx_50 = np.where(success_rates >= 0.5)[0]
            if len(idx_50) > 0:
                print(f"  达到50%: 在第 {timesteps[idx_50[0]]:,} 步")
            else:
                print(f"  达到50%: 未达到")
            
            idx_80 = np.where(success_rates >= 0.8)[0]
            if len(idx_80) > 0:
                print(f"  达到80%: 在第 {timesteps[idx_80[0]]:,} 步")
            else:
                print(f"  达到80%: 未达到")
        
        # 显示详细评估结果
        print(f"\n评估详细记录 (最后10次):")
        print(f"{'步数':>12} | {'成功率':>8} | {'平均奖励':>12} | {'奖励标准差':>12}")
        print("-"*52)
        for i in range(max(0, len(timesteps)-10), len(timesteps)):
            reward_std = np.std(results[i])
            print(f"{timesteps[i]:>12,} | {success_rates[i]*100:>7.1f}% | {mean_rewards[i]:>12.2f} | {reward_std:>12.2f}")
    
    # 2. 分析训练历史
    history_file = log_path / "training_history.json"
    if history_file.exists():
        print("\n\n【训练历史分析】")
        print("-"*80)
        
        with open(history_file, 'r') as f:
            history = json.load(f)
        
        timesteps = np.array(history['timesteps'])
        print(f"训练记录数: {len(timesteps):,}")
        print(f"训练步数: {timesteps[0]:,} -> {timesteps[-1]:,}")
        
        # 分析关键指标
        if 'episode_reward_mean' in history:
            rewards = np.array(history['episode_reward_mean'])
            valid_rewards = rewards[~np.isnan(rewards)]
            if len(valid_rewards) > 0:
                print(f"\nEpisode奖励:")
                print(f"  样本数: {len(valid_rewards):,}")
                print(f"  范围: {np.min(valid_rewards):.2f} -> {np.max(valid_rewards):.2f}")
                print(f"  平均: {np.mean(valid_rewards):.2f}")
                
                # 计算趋势
                if len(valid_rewards) >= 100:
                    first_100 = np.mean(valid_rewards[:100])
                    last_100 = np.mean(valid_rewards[-100:])
                    improvement = last_100 - first_100
                    print(f"  前100均值: {first_100:.2f}")
                    print(f"  后100均值: {last_100:.2f}")
                    print(f"  改进: {improvement:+.2f} ({improvement/abs(first_100)*100:+.1f}%)")
        
        if 'episode_success_rate' in history:
            success = np.array(history['episode_success_rate'])
            valid_success = success[~np.isnan(success)]
            if len(valid_success) > 0:
                print(f"\nEpisode成功率:")
                print(f"  样本数: {len(valid_success):,}")
                print(f"  范围: {np.min(valid_success)*100:.1f}% -> {np.max(valid_success)*100:.1f}%")
                print(f"  平均: {np.mean(valid_success)*100:.1f}%")
                
                if len(valid_success) >= 100:
                    first_100 = np.mean(valid_success[:100])
                    last_100 = np.mean(valid_success[-100:])
                    print(f"  前100均值: {first_100*100:.1f}%")
                    print(f"  后100均值: {last_100*100:.1f}%")
        
        # 分析损失
        if 'actor_loss' in history:
            actor_loss = np.array(history['actor_loss'])
            valid_loss = actor_loss[~np.isnan(actor_loss)]
            if len(valid_loss) > 0:
                print(f"\nActor损失:")
                print(f"  样本数: {len(valid_loss):,}")
                print(f"  范围: {np.min(valid_loss):.2f} -> {np.max(valid_loss):.2f}")
                print(f"  平均: {np.mean(valid_loss):.2f}")
                print(f"  最终值: {valid_loss[-1]:.2f}")
        
        if 'critic_loss' in history:
            critic_loss = np.array(history['critic_loss'])
            valid_loss = critic_loss[~np.isnan(critic_loss)]
            if len(valid_loss) > 0:
                print(f"\nCritic损失:")
                print(f"  样本数: {len(valid_loss):,}")
                print(f"  范围: {np.min(valid_loss):.2f} -> {np.max(valid_loss):.2f}")
                print(f"  平均: {np.mean(valid_loss):.2f}")
                print(f"  最终值: {valid_loss[-1]:.2f}")
        
        if 'ent_coef' in history:
            ent_coef = np.array(history['ent_coef'])
            valid_ent = ent_coef[~np.isnan(ent_coef)]
            if len(valid_ent) > 0:
                print(f"\n熵系数 (自适应):")
                print(f"  初始: {valid_ent[0]:.6f}")
                print(f"  最终: {valid_ent[-1]:.6f}")
                print(f"  范围: {np.min(valid_ent):.6f} -> {np.max(valid_ent):.6f}")
    
    # 3. 分析环境监控数据
    vec_monitor_file = log_path / "vec_monitor.csv"
    if vec_monitor_file.exists():
        print("\n\n【环境交互统计】")
        print("-"*80)
        
        # 读取CSV文件（跳过前两行的头部）
        with open(vec_monitor_file, 'r') as f:
            lines = f.readlines()
        
        if len(lines) > 2:
            # 解析数据
            rewards = []
            lengths = []
            for line in lines[2:]:  # 跳过前两行
                parts = line.strip().split(',')
                if len(parts) >= 2:
                    try:
                        rewards.append(float(parts[0]))
                        lengths.append(int(parts[1]))
                    except:
                        pass
            
            if rewards:
                rewards = np.array(rewards)
                lengths = np.array(lengths)
                
                print(f"总Episode数: {len(rewards):,}")
                print(f"\nEpisode奖励分布:")
                print(f"  最小值: {np.min(rewards):>10.2f}")
                print(f"  25分位: {np.percentile(rewards, 25):>10.2f}")
                print(f"  中位数: {np.median(rewards):>10.2f}")
                print(f"  75分位: {np.percentile(rewards, 75):>10.2f}")
                print(f"  最大值: {np.max(rewards):>10.2f}")
                print(f"  平均值: {np.mean(rewards):>10.2f}")
                print(f"  标准差: {np.std(rewards):>10.2f}")
                
                print(f"\nEpisode长度分布:")
                print(f"  最小值: {np.min(lengths):>6}")
                print(f"  平均值: {np.mean(lengths):>6.1f}")
                print(f"  最大值: {np.max(lengths):>6}")
                
                # 分析最近的表现
                if len(rewards) >= 1000:
                    recent_rewards = rewards[-1000:]
                    recent_lengths = lengths[-1000:]
                    print(f"\n最近1000个Episode:")
                    print(f"  平均奖励: {np.mean(recent_rewards):>10.2f}")
                    print(f"  平均长度: {np.mean(recent_lengths):>6.1f}")
                    print(f"  奖励标准差: {np.std(recent_rewards):>10.2f}")
    
    # 4. 总结与建议
    print("\n\n【训练总结与建议】")
    print("="*80)
    
    if eval_file.exists():
        data = np.load(eval_file)
        success_rates = np.mean(data['successes'], axis=1)
        mean_rewards = np.mean(data['results'], axis=1)
        
        final_success = success_rates[-1]
        max_success = np.max(success_rates)
        
        print(f"\n训练状态: ", end="")
        if final_success >= 0.8:
            print("✓ 优秀 - 已达到高成功率")
        elif final_success >= 0.5:
            print("○ 良好 - 成功率中等，可继续优化")
        elif max_success >= 0.8:
            print("⚠ 不稳定 - 曾达到高成功率但下降了")
        elif max_success >= 0.3:
            print("△ 学习中 - 有学习迹象，建议继续训练")
        else:
            print("✗ 较差 - 需要检查环境和奖励设计")
        
        print(f"\n关键指标:")
        print(f"  最终成功率: {final_success*100:>6.1f}%")
        print(f"  历史最高: {max_success*100:>6.1f}%")
        print(f"  最终奖励: {mean_rewards[-1]:>10.2f}")
        print(f"  历史最高: {np.max(mean_rewards):>10.2f}")
        
        # 判断训练稳定性
        if len(success_rates) >= 5:
            recent_variance = np.var(success_rates[-5:])
            print(f"  近期波动: {recent_variance:.4f} ", end="")
            if recent_variance < 0.01:
                print("(稳定)")
            elif recent_variance < 0.05:
                print("(较稳定)")
            else:
                print("(不稳定)")
        
        print(f"\n建议:")
        if final_success < 0.5 and max_success >= 0.8:
            print("  ⚠ 训练出现性能衰退，可能原因:")
            print("     - 过拟合或灾难性遗忘")
            print("     - 探索-利用平衡问题")
            print("     - 建议回退到高性能检查点继续训练")
            print("     - 考虑调整学习率或熵系数")
        elif final_success < max_success * 0.7:
            print("  ⚠ 性能有所下降，建议:")
            print("     - 检查是否需要降低学习率")
            print("     - 考虑增加训练稳定性措施")
            print("     - 使用早停机制保留最佳模型")
        elif final_success >= 0.8:
            print("  ✓ 训练效果良好，可以:")
            print("     - 尝试更具挑战性的任务")
            print("     - 微调超参数进一步优化")
            print("     - 部署模型进行实际测试")
        else:
            print("  ○ 继续训练以提升性能")
            print("     - 保持当前设置继续训练")
            print("     - 监控学习曲线的变化趋势")
            print("     - 适时调整探索策略")
    
    print("\n" + "="*80)
    print("分析完成")
    print("="*80)

if __name__ == "__main__":
    log_dir = "/home/mortal/RLshiyan/smolvla/logs/SAC/1211-170106"
    analyze_training_log(log_dir)
