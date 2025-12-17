#!/usr/bin/env python3
"""
验证环境的episode长度配置
用于确认移动目标模式下的max_episode_steps是否正确设置为完整传送带周期
"""

import sys
from FR_Gym.Fr5_env import Fr5_Env
import math

def verify_episode_length():
    """验证episode长度配置是否正确"""
    
    print("=" * 60)
    print("Episode 长度配置验证")
    print("=" * 60)
    
    # 1. 创建移动目标环境
    print("\n[测试 1] 移动目标模式")
    print("-" * 40)
    env_moving = Fr5_Env(moving_target=True, is_render=False, is_good_view=False)
    
    # 获取环境参数
    conveyor_length = env_moving.conveyor_end_x - env_moving.conveyor_start_x
    conveyor_speed = env_moving.conveyor_speed
    time_per_step = env_moving.pyb_time_step * env_moving.simulation_substeps
    
    print(f"传送带长度: {conveyor_length:.3f} m")
    print(f"传送带速度: {conveyor_speed:.4f} m/s")
    print(f"每步模拟时间: {time_per_step:.6f} s")
    
    # 理论计算
    theoretical_steps = math.ceil(conveyor_length / (conveyor_speed * time_per_step))
    print(f"\n理论步数 (完整周期): {theoretical_steps} 步")
    print(f"实际 max_episode_steps: {env_moving.max_episode_steps} 步")
    
    # 验证是否匹配
    if env_moving.max_episode_steps >= theoretical_steps * 0.9:  # 允许10%误差
        print("✓ 配置正确: max_episode_steps 足够让目标完成完整周期")
        status_moving = "✓ 通过"
    else:
        print("✗ 配置错误: max_episode_steps 太小,目标无法完成完整周期")
        status_moving = "✗ 失败"
    
    # 计算预期时长
    real_time = theoretical_steps * time_per_step
    print(f"预期完整周期时长: {real_time:.2f} 秒 ({real_time/60:.2f} 分钟)")
    
    env_moving.close()
    
    # 2. 创建静态目标环境
    print("\n[测试 2] 静态目标模式")
    print("-" * 40)
    env_static = Fr5_Env(moving_target=False, is_render=False, is_good_view=False)
    
    print(f"max_episode_steps: {env_static.max_episode_steps} 步")
    
    if env_static.max_episode_steps < 1000:
        print("✓ 配置合理: 静态目标使用较短的episode长度")
        status_static = "✓ 通过"
    else:
        print("⚠ 静态目标的 max_episode_steps 可能过长")
        status_static = "⚠ 警告"
    
    env_static.close()
    
    # 3. 总结
    print("\n" + "=" * 60)
    print("验证总结")
    print("=" * 60)
    print(f"移动目标模式: {status_moving}")
    print(f"静态目标模式: {status_static}")
    
    if "✓" in status_moving and "✓" in status_static:
        print("\n✓ 所有配置验证通过,可以开始训练!")
        return 0
    else:
        print("\n✗ 存在配置问题,请检查环境设置!")
        return 1

if __name__ == "__main__":
    sys.exit(verify_episode_length())
