#!/usr/bin/env python3
"""验证episode长度配置"""

import math
from FR_Gym.Fr5_env import Fr5_Env

def verify_config():
    print("="*60)
    print("Episode 配置验证")
    print("="*60)
    
    # 测试移动目标模式
    print("\n[1] 移动目标模式")
    print("-"*40)
    env_moving = Fr5_Env(moving_target=True, is_render=False, is_good_view=False)
    
    # 传送带参数
    conveyor_length = env_moving.conveyor_end_x - env_moving.conveyor_start_x
    conveyor_speed = env_moving.conveyor_speed
    time_per_step = env_moving.pyb_time_step * env_moving.simulation_substeps
    
    print(f"传送带长度: {conveyor_length:.3f} m")
    print(f"传送带速度: {conveyor_speed:.4f} m/s")
    print(f"每步时间: {time_per_step:.6f} s")
    
    # 理论计算
    theoretical_steps = math.ceil(conveyor_length / (conveyor_speed * time_per_step))
    actual_steps = env_moving.max_episode_steps
    
    print(f"\n理论步数 (完整周期): {theoretical_steps}")
    print(f"实际 max_episode_steps: {actual_steps}")
    
    # 验证
    if actual_steps >= theoretical_steps:
        print(f"✓ 配置正确: max_episode_steps足够完成完整周期")
        moving_ok = True
    else:
        print(f"✗ 配置错误: max_episode_steps={actual_steps} < 理论步数={theoretical_steps}")
        moving_ok = False
    
    # 预估时长
    real_time = actual_steps * time_per_step
    print(f"预计episode时长: {real_time:.2f} 秒")
    
    env_moving.close()
    
    # 测试静态目标模式  
    print("\n[2] 静态目标模式")
    print("-"*40)
    env_static = Fr5_Env(moving_target=False, is_render=False, is_good_view=False)
    
    print(f"max_episode_steps: {env_static.max_episode_steps}")
    
    if env_static.max_episode_steps < 1000:
        print("✓ 配置合理: 静态目标使用较短episode")
        static_ok = True
    else:
        print("⚠ 静态目标的max_episode_steps可能过长")
        static_ok = False
    
    env_static.close()
    
    # 总结
    print("\n" + "="*60)
    print("验证结果")
    print("="*60)
    print(f"移动目标: {'✓ 通过' if moving_ok else '✗ 失败'}")
    print(f"静态目标: {'✓ 通过' if static_ok else '✗ 失败'}")
    
    if moving_ok and static_ok:
        print("\n✓ 所有配置正确,可以开始训练!")
        return 0
    else:
        print("\n✗ 配置存在问题!")
        return 1

if __name__ == "__main__":
    import sys
    sys.exit(verify_config())
