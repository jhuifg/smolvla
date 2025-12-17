#!/usr/bin/env python3
"""快速检查环境的观测空间和动作空间维度"""

import sys
import os

# 添加路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from Fr5_env import FR5_Env
from arguments import get_args

def check_environment_spaces(moving_target=True, static_target_pos=None):
    """检查环境空间配置"""
    print("\n" + "="*70)
    print("环境空间维度检查")
    print("="*70)
    
    # 创建环境
    print(f"\n创建环境...")
    print(f"  目标模式: {'移动目标 (传送带运动)' if moving_target else '静态目标 (传送带关闭)'}")
    if not moving_target and static_target_pos is not None:
        print(f"  静态目标位置: {static_target_pos}")
    
    env = FR5_Env(
        gui=False,
        seed=42,
        moving_target=moving_target,
        static_target_pos=static_target_pos
    )
    
    # 观测空间
    obs_space = env.observation_space
    print(f"\n观测空间 (Observation Space):")
    print(f"  类型: {type(obs_space).__name__}")
    print(f"  形状: {obs_space.shape}")
    print(f"  维度: {obs_space.shape[-1] if len(obs_space.shape) > 0 else 0}")
    print(f"  数据范围: [{obs_space.low.min():.1f}, {obs_space.high.max():.1f}]")
    print(f"  数据类型: {obs_space.dtype}")
    
    # 观测空间详细组成
    obs_dim = obs_space.shape[-1] if len(obs_space.shape) > 0 else 0
    print(f"\n  观测维度详细组成 ({obs_dim} 维):")
    if moving_target:
        print(f"    ✓ 夹爪中心位置 (x, y, z): 3 维")
        print(f"    ✓ 机械臂关节角度 (joint 1-6): 6 维")
        print(f"    ✓ 目标当前位置 (x, y, z): 3 维")
        print(f"    ✓ 目标历史位置 (5 帧 × xyz): 15 维")
        print(f"    ✓ 目标历史速度 (5 帧 × vxyz): 15 维")
        print(f"    {'—'*30}")
        print(f"    总计: 3 + 6 + 3 + 15 + 15 = 42 维 ✓")
        
        # 验证计算
        expected_dim = 3 + 6 + 3 + 15 + 15
        if obs_dim == expected_dim:
            print(f"\n  ✅ 维度正确！观测空间为 {obs_dim} 维")
        else:
            print(f"\n  ⚠️  维度不匹配！期望 {expected_dim} 维，实际 {obs_dim} 维")
    else:
        print(f"    ✓ 夹爪中心位置 (x, y, z): 3 维")
        print(f"    ✓ 机械臂关节角度 (joint 1-6): 6 维")
        print(f"    ✓ 目标当前位置 (x, y, z): 3 维")
        print(f"    {'—'*30}")
        print(f"    总计: 3 + 6 + 3 = 12 维 ✓")
        
        # 验证计算
        expected_dim = 12
        if obs_dim == expected_dim:
            print(f"\n  ✅ 维度正确！观测空间为 {obs_dim} 维")
        else:
            print(f"\n  ⚠️  维度不匹配！期望 {expected_dim} 维，实际 {obs_dim} 维")
    
    # 动作空间
    action_space = env.action_space
    print(f"\n动作空间 (Action Space):")
    print(f"  类型: {type(action_space).__name__}")
    print(f"  形状: {action_space.shape}")
    print(f"  维度: {action_space.shape[0] if len(action_space.shape) > 0 else 0}")
    print(f"  数据范围: [{action_space.low[0]:.1f}, {action_space.high[0]:.1f}]")
    print(f"  数据类型: {action_space.dtype}")
    
    action_dim = action_space.shape[0] if len(action_space.shape) > 0 else 0
    print(f"\n  动作维度详细组成 ({action_dim} 维):")
    print(f"    ✓ 机械臂 6 个关节的角度增量")
    print(f"    ✓ 夹爪由环境自动控制 (不在动作空间)")
    
    if action_dim == 6:
        print(f"\n  ✅ 维度正确！动作空间为 {action_dim} 维")
    else:
        print(f"\n  ⚠️  维度异常！期望 6 维，实际 {action_dim} 维")
    
    # 测试 reset
    print(f"\n测试环境重置...")
    obs, info = env.reset()
    actual_obs_shape = obs.shape
    print(f"  重置后观测形状: {actual_obs_shape}")
    print(f"  观测数据范围: [{obs.min():.3f}, {obs.max():.3f}]")
    
    # 验证观测形状
    if actual_obs_shape == obs_space.shape:
        print(f"  ✅ 观测形状与空间定义一致")
    else:
        print(f"  ⚠️  观测形状不一致！空间定义: {obs_space.shape}, 实际: {actual_obs_shape}")
    
    env.close()
    print("\n" + "="*70)
    print("检查完成！")
    print("="*70 + "\n")
    
    return obs_dim, action_dim


if __name__ == "__main__":
    # 从命令行参数获取配置
    args, _ = get_args()
    moving_target = bool(getattr(args, "moving_target", True))
    static_target_pos = getattr(args, "static_target_pos", None)
    
    # 检查环境空间
    obs_dim, action_dim = check_environment_spaces(
        moving_target=moving_target,
        static_target_pos=static_target_pos
    )
    
    # 输出总结
    print("\n📊 总结:")
    print(f"  观测空间维度: {obs_dim} 维")
    print(f"  动作空间维度: {action_dim} 维")
    print(f"  目标模式: {'移动目标 (42维观测)' if moving_target else '静态目标 (12维观测)'}")
    print()
