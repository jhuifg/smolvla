"""
静态环境功能测试 (不使用 SmolVLA)

这个脚本用于验证 FR5 静态环境是否正常工作:
1. 创建静态目标环境
2. 使用随机动作测试环境响应
3. 验证观测、奖励、碰撞检测等功能
4. 不依赖 SmolVLA 模型，避免加载问题
"""

import sys
import os
import time
import numpy as np
from pathlib import Path

# 添加路径
sys.path.insert(0, str(Path(__file__).parent / "FR_Gym"))

from smolvla_adapter import make_smolvla_env


def test_static_environment(target_position=0.0, gui=True, num_steps=100):
    """
    测试静态环境功能
    
    Args:
        target_position: 目标物体的 X 坐标位置
        gui: 是否显示 GUI
        num_steps: 测试步数
    """
    print(f"\n{'='*70}")
    print(f"🧪 静态环境功能测试")
    print(f"{'='*70}")
    print(f"目标位置: X = {target_position:.3f}m")
    print(f"GUI 模式: {gui}")
    print(f"测试步数: {num_steps}")
    
    # 创建环境
    print(f"\n{'─'*70}")
    print(f"步骤 1: 创建静态环境")
    print(f"{'─'*70}")
    
    env = make_smolvla_env(
        gui=gui,
        moving_target=False,           # 静态目标
        static_target_pos=target_position
    )
    
    print(f"✅ 环境创建成功")
    print(f"   动作空间: {env.action_space}")
    print(f"   观测空间: {list(env.observation_space.spaces.keys())}")
    
    # 重置环境
    print(f"\n{'─'*70}")
    print(f"步骤 2: 重置环境")
    print(f"{'─'*70}")
    
    obs, info = env.reset()
    
    print(f"✅ 环境已重置")
    print(f"\n观测结构:")
    for key, value in obs.items():
        if isinstance(value, np.ndarray):
            print(f"   {key}: shape={value.shape}, dtype={value.dtype}")
        else:
            print(f"   {key}: {type(value)}")
    
    # 验证目标是否静止
    print(f"\n{'─'*70}")
    print(f"步骤 3: 验证目标静止")
    print(f"{'─'*70}")
    
    # 获取环境内部的目标位置
    base_env = env.env  # 解包装器
    initial_target_pos = np.array(base_env.p.getBasePositionAndOrientation(base_env.target)[0])
    
    print(f"初始目标位置: X={initial_target_pos[0]:.4f}, Y={initial_target_pos[1]:.4f}, Z={initial_target_pos[2]:.4f}")
    
    # 执行几步，检查目标是否移动
    for _ in range(10):
        action = env.action_space.sample()  # 随机动作
        obs, reward, terminated, truncated, info = env.step(action)
    
    current_target_pos = np.array(base_env.p.getBasePositionAndOrientation(base_env.target)[0])
    position_change = np.linalg.norm(current_target_pos - initial_target_pos)
    
    print(f"执行 10 步后目标位置: X={current_target_pos[0]:.4f}, Y={current_target_pos[1]:.4f}, Z={current_target_pos[2]:.4f}")
    print(f"位置变化量: {position_change:.6f}m")
    
    if position_change < 0.001:
        print(f"✅ 目标保持静止 (变化 < 1mm)")
    else:
        print(f"⚠️  目标可能在移动 (变化 = {position_change*1000:.2f}mm)")
    
    # 运行测试循环
    print(f"\n{'─'*70}")
    print(f"步骤 4: 运行测试循环 ({num_steps} 步)")
    print(f"{'─'*70}")
    
    obs, info = env.reset()
    total_reward = 0.0
    
    for step in range(num_steps):
        # 使用随机动作
        action = env.action_space.sample()
        
        # 执行动作
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        # 每 20 步打印一次
        if step % 20 == 0 or step < 3:
            diagnostics = info.get("diagnostics", {})
            
            gripper_dist = diagnostics.get("gripper_center_distance", 0)
            lift_height = diagnostics.get("lift_height", 0)
            is_grasped = diagnostics.get("is_grasped", False)
            conveyor_collision = diagnostics.get("conveyor_collision", False)
            
            print(f"  步骤 {step:3d}: "
                  f"奖励={reward:7.2f} | "
                  f"累积={total_reward:8.2f} | "
                  f"距离={gripper_dist:.3f}m | "
                  f"抬升={lift_height:.3f}m | "
                  f"抓取={'✓' if is_grasped else '✗'} | "
                  f"碰撞={'⚠' if conveyor_collision else '✓'}")
        
        # 检查终止条件
        if info.get("is_success", False):
            print(f"\n🎉 任务成功! (步数: {step + 1})")
            break
        
        if terminated:
            print(f"\n⚠️  Episode 终止 (碰撞或其他原因), 步数: {step + 1}")
            break
        
        if truncated:
            print(f"\n⏱️  Episode 超时, 步数: {step + 1}")
            break
    
    # 测试总结
    print(f"\n{'─'*70}")
    print(f"测试总结")
    print(f"{'─'*70}")
    print(f"总步数: {step + 1}")
    print(f"总奖励: {total_reward:.2f}")
    print(f"平均奖励: {total_reward / (step + 1):.2f}")
    print(f"是否成功: {'是' if info.get('is_success', False) else '否'}")
    
    # 关闭环境
    env.close()
    print(f"\n✅ 环境已关闭")


def test_multiple_positions():
    """测试多个位置的静态环境"""
    
    positions = [-0.3, 0.0, 0.3]
    
    print(f"\n{'='*70}")
    print(f"🎯 多位置静态环境测试")
    print(f"{'='*70}")
    print(f"测试位置: {positions}")
    
    for i, pos in enumerate(positions, 1):
        print(f"\n\n{'#'*70}")
        print(f"测试 {i}/{len(positions)}: 位置 X = {pos:.2f}m")
        print(f"{'#'*70}")
        
        test_static_environment(
            target_position=pos,
            gui=True,
            num_steps=50  # 减少步数以加快测试
        )
        
        if i < len(positions):
            print(f"\n⏳ 等待 2 秒...")
            time.sleep(2)
    
    print(f"\n{'='*70}")
    print(f"✅ 所有测试完成")
    print(f"{'='*70}")


def test_observation_structure():
    """测试观测数据结构"""
    
    print(f"\n{'='*70}")
    print(f"🔍 观测数据结构测试")
    print(f"{'='*70}")
    
    env = make_smolvla_env(
        gui=False,  # 不显示 GUI 以加快速度
        moving_target=False,
        static_target_pos=0.0
    )
    
    obs, info = env.reset()
    
    print(f"\n观测空间详细信息:")
    print(f"{'─'*70}")
    
    # 检查摄像头图像
    for i in range(1, 4):
        cam_key = f"camera{i}"
        if cam_key in obs:
            img = obs[cam_key]
            print(f"\n📷 {cam_key}:")
            print(f"   形状: {img.shape}")
            print(f"   数据类型: {img.dtype}")
            print(f"   值范围: [{img.min():.1f}, {img.max():.1f}]")
            print(f"   内存大小: {img.nbytes / 1024:.2f} KB")
        else:
            print(f"\n❌ {cam_key}: 未找到")
    
    # 检查状态向量
    if "observation.state" in obs:
        state = obs["observation.state"]
        print(f"\n🤖 observation.state:")
        print(f"   形状: {state.shape}")
        print(f"   数据类型: {state.dtype}")
        print(f"   值: {state}")
    else:
        print(f"\n❌ observation.state: 未找到")
    
    # 执行一步，再次检查
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    
    print(f"\n执行一步后:")
    print(f"   奖励: {reward:.3f}")
    print(f"   终止: {terminated}")
    print(f"   截断: {truncated}")
    
    env.close()
    print(f"\n✅ 观测结构测试完成")


def main():
    """主函数"""
    print(f"\n{'='*70}")
    print(f"🧪 FR5 静态环境测试套件")
    print(f"{'='*70}")
    print(f"\n说明: 此脚本不使用 SmolVLA 模型，仅测试环境功能")
    
    print(f"\n请选择测试模式:")
    print(f"  1. 单次测试 (指定位置)")
    print(f"  2. 多位置测试")
    print(f"  3. 观测结构测试")
    print(f"  4. 全部测试")
    
    try:
        choice = input("\n请输入选择 (1-4, 默认 1): ").strip()
        
        if choice == "2":
            test_multiple_positions()
        elif choice == "3":
            test_observation_structure()
        elif choice == "4":
            print(f"\n运行全部测试...")
            test_observation_structure()
            time.sleep(2)
            test_multiple_positions()
        else:
            # 默认单次测试
            pos_input = input("请输入目标位置 X 坐标 [-0.5 到 0.5, 默认 0.0]: ").strip()
            target_pos = float(pos_input) if pos_input else 0.0
            target_pos = np.clip(target_pos, -0.5, 0.5)
            
            test_static_environment(
                target_position=target_pos,
                gui=True,
                num_steps=100
            )
    
    except KeyboardInterrupt:
        print(f"\n\n⚠️  用户中断")
    except Exception as e:
        print(f"\n❌ 测试出错: {e}")
        import traceback
        traceback.print_exc()
    
    print(f"\n{'='*70}")
    print(f"✨ 测试结束")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
