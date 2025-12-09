#!/usr/bin/env python3
"""
配置验证脚本 - 检查所有配置文件之间的一致性
确保环境、奖励、HER配置完全匹配
"""

import sys
import os

# 添加路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from reward import RewardCfg
from her_wrappers import FR5GoalEnvWrapper, SUCCESS_BONUS, CLOSENESS_SCALE, STEP_COST
from arguments import get_args
import importlib

def verify_configurations():
    """验证所有配置的一致性"""
    
    print("="*80)
    print("配置验证报告 - 到达任务（Reach Task）")
    print("="*80)
    
    # 1. 读取 RewardCfg
    reward_cfg = RewardCfg()
    
    print("\n【1. reward.py 配置】")
    print(f"  reach_success_threshold: {reward_cfg.reach_success_threshold} m  (成功判定阈值)")
    print(f"  proximity_threshold_4:   {reward_cfg.proximity_threshold_4} m  (最高接近奖励阈值)")
    print(f"  bonus_success:          {reward_cfg.bonus_success}         (成功奖励)")
    print(f"  distance_scale:         {reward_cfg.distance_scale}         (距离奖励缩放)")
    print(f"  penalty_time:           {reward_cfg.penalty_time}        (时间惩罚/步)")
    print(f"  penalty_collision:      {reward_cfg.penalty_collision}       (碰撞惩罚)")
    
    # 2. 读取 arguments.py 默认值
    args, _ = get_args()
    
    print("\n【2. arguments.py 默认配置】")
    print(f"  her_distance_threshold: {args.her_distance_threshold} m  (HER成功阈值)")
    print(f"  her_lift_target:        {args.her_lift_target} m    (HER抬升目标)")
    print(f"  her_n_sampled_goal:     {args.her_n_sampled_goal}           (HER采样数)")
    print(f"  her_goal_selection:     {args.her_goal_selection}      (HER策略)")
    
    # 3. 检查 her_wrappers.py 常量
    print("\n【3. her_wrappers.py 从 RewardCfg 导出的常量】")
    print(f"  SUCCESS_BONUS:          {SUCCESS_BONUS}         (对应 reward.bonus_success)")
    print(f"  CLOSENESS_SCALE:        {CLOSENESS_SCALE}         (对应 reward.distance_scale)")
    print(f"  STEP_COST:              {STEP_COST}          (对应 abs(reward.penalty_time))")
    
    # 4. 一致性检查
    print("\n【4. 一致性检查】")
    errors = []
    warnings = []
    
    # 检查成功阈值
    if reward_cfg.reach_success_threshold != reward_cfg.proximity_threshold_4:
        errors.append(
            f"❌ reach_success_threshold ({reward_cfg.reach_success_threshold}) "
            f"!= proximity_threshold_4 ({reward_cfg.proximity_threshold_4})"
        )
    else:
        print(f"✅ reach_success_threshold == proximity_threshold_4 = {reward_cfg.reach_success_threshold} m")
    
    if args.her_distance_threshold != reward_cfg.reach_success_threshold:
        errors.append(
            f"❌ her_distance_threshold ({args.her_distance_threshold}) "
            f"!= reach_success_threshold ({reward_cfg.reach_success_threshold})"
        )
    else:
        print(f"✅ her_distance_threshold == reach_success_threshold = {reward_cfg.reach_success_threshold} m")
    
    # 检查抬升目标（到达任务应该为0）
    if args.her_lift_target != 0.0:
        warnings.append(
            f"⚠️  her_lift_target ({args.her_lift_target}) != 0.0 (到达任务不应该有抬升要求)"
        )
    else:
        print(f"✅ her_lift_target = 0.0 (到达任务无抬升要求)")
    
    # 检查奖励常量
    if SUCCESS_BONUS != reward_cfg.bonus_success:
        errors.append(
            f"❌ HER SUCCESS_BONUS ({SUCCESS_BONUS}) != reward.bonus_success ({reward_cfg.bonus_success})"
        )
    else:
        print(f"✅ HER SUCCESS_BONUS == reward.bonus_success = {reward_cfg.bonus_success}")
    
    if CLOSENESS_SCALE != reward_cfg.distance_scale:
        errors.append(
            f"❌ HER CLOSENESS_SCALE ({CLOSENESS_SCALE}) != reward.distance_scale ({reward_cfg.distance_scale})"
        )
    else:
        print(f"✅ HER CLOSENESS_SCALE == reward.distance_scale = {reward_cfg.distance_scale}")
    
    expected_step_cost = abs(reward_cfg.penalty_time)
    if abs(STEP_COST - expected_step_cost) > 1e-6:
        errors.append(
            f"❌ HER STEP_COST ({STEP_COST}) != abs(reward.penalty_time) ({expected_step_cost})"
        )
    else:
        print(f"✅ HER STEP_COST == abs(reward.penalty_time) = {STEP_COST}")
    
    # 5. 总结
    print("\n" + "="*80)
    if errors:
        print("❌ 发现配置不一致!")
        for err in errors:
            print(f"  {err}")
        print("\n请修复这些问题后再训练。")
        return False
    elif warnings:
        print("⚠️  配置基本正确，但有以下建议:")
        for warn in warnings:
            print(f"  {warn}")
        print("\n可以继续训练，但建议检查上述警告。")
        return True
    else:
        print("✅ 所有配置完全一致! 可以开始训练。")
        print("\n配置摘要:")
        print(f"  - 任务类型: 到达任务 (Reach Task)")
        print(f"  - 成功阈值: {reward_cfg.reach_success_threshold} m (1cm)")
        print(f"  - 成功奖励: {reward_cfg.bonus_success}")
        print(f"  - 距离奖励: {reward_cfg.distance_scale} × exp(-{reward_cfg.distance_scale} × distance) - 1")
        print(f"  - 碰撞惩罚: {reward_cfg.penalty_collision}")
        print(f"  - 时间惩罚: {reward_cfg.penalty_time} /步")
        print(f"  - HER配置: distance_threshold={args.her_distance_threshold}m, lift_target={args.her_lift_target}m")
        return True

if __name__ == "__main__":
    success = verify_configurations()
    sys.exit(0 if success else 1)
