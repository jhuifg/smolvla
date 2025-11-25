"""
静态环境 SmolVLA 抓取测试脚本

这个脚本展示如何在静态环境中使用 SmolVLA 进行抓取:
1. 创建静态目标环境 (moving_target=False)
2. 使用 SmolVLA 零样本推理
3. 测试不同位置的抓取
"""

import sys
import os
import time
import numpy as np
import torch
from pathlib import Path

# 添加路径
sys.path.insert(0, str(Path(__file__).parent / "FR_Gym"))

from smolvla_adapter import make_smolvla_env


def load_smolvla_policy(model_path="lerobot/smolvla_base", device="cpu"):
    """加载 SmolVLA 策略模型"""
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    
    print(f"\n🤖 加载 SmolVLA 模型: {model_path}")
    print(f"   设备: {device}")
    
    policy = SmolVLAPolicy.from_pretrained(
        model_path,
        revision="main"
    ).to(device)
    
    policy.eval()
    print(f"✅ 模型加载成功")
    
    return policy


def prepare_observation_for_policy(obs, device="cpu", instruction="Pick up the cylinder"):
    """将环境观测转换为策略输入格式"""
    from transformers import AutoTokenizer
    
    batch = {}
    
    # 处理摄像头图像
    for cam_name in ["camera1", "camera2", "camera3"]:
        if cam_name in obs:
            img = obs[cam_name]
            img_tensor = torch.from_numpy(img).float()
            img_tensor = img_tensor.permute(2, 0, 1)  # (H, W, 3) -> (3, H, W)
            img_tensor = img_tensor.unsqueeze(0)       # (3, H, W) -> (1, 3, H, W)
            img_tensor = img_tensor / 255.0            # 归一化到 [0, 1]
            batch[f"observation.images.{cam_name}"] = img_tensor.to(device)
    
    # 处理状态
    if "observation.state" in obs:
        state = obs["observation.state"]
        state_tensor = torch.from_numpy(state).float()
        state_tensor = state_tensor.unsqueeze(0)
        batch["observation.state"] = state_tensor.to(device)
    
    # 添加语言指令
    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
    tokenized = tokenizer(
        instruction,
        return_tensors="pt",
        padding="max_length",
        max_length=48,
        truncation=True
    )
    
    batch["observation.language.tokens"] = tokenized["input_ids"].to(device)
    batch["observation.language.attention_mask"] = tokenized["attention_mask"].to(device)
    
    return batch


def test_static_grasp(policy, target_position, gui=True, device="cpu", max_steps=200):
    """
    测试在指定位置的静态抓取
    
    Args:
        policy: SmolVLA 策略
        target_position: 目标物体的 X 坐标位置 (在传送带上)
        gui: 是否显示 GUI
        device: 设备
        max_steps: 最大步数
        
    Returns:
        success: 是否成功
        total_reward: 总奖励
        steps: 完成步数
    """
    print(f"\n{'='*70}")
    print(f"📍 测试静态抓取 - 目标位置: X={target_position:.3f}m")
    print(f"{'='*70}")
    
    # 创建环境 (静态目标)
    env = make_smolvla_env(
        gui=gui,
        moving_target=False,           # 关键: 静态目标
        static_target_pos=target_position
    )
    
    try:
        # 重置环境
        obs, info = env.reset()
        print("✅ 环境已重置，目标物体静止")
        
        episode_reward = 0.0
        episode_success = False
        
        # 任务指令
        instruction = f"Grasp the cylinder at position {target_position:.2f}m"
        
        for step in range(max_steps):
            # 准备模型输入
            batch = prepare_observation_for_policy(
                obs, 
                device=device,
                instruction=instruction
            )
            
            # 运行策略推理
            with torch.no_grad():
                output = policy.select_action(batch)
            
            # 提取动作
            if isinstance(output, dict) and "action" in output:
                action = output["action"].cpu().numpy().squeeze()
            else:
                action = output.cpu().numpy().squeeze()
            
            # 执行动作
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            
            # 每 20 步打印一次信息
            if step % 20 == 0 or step < 5:
                diagnostics = info.get("diagnostics", {})
                gripper_dist = diagnostics.get("gripper_center_distance", 0)
                lift_height = diagnostics.get("lift_height", 0)
                is_grasped = diagnostics.get("is_grasped", False)
                
                print(f"  步骤 {step:3d}: "
                      f"奖励={reward:6.2f} | "
                      f"累积={episode_reward:7.2f} | "
                      f"距离={gripper_dist:5.3f}m | "
                      f"抬升={lift_height:5.3f}m | "
                      f"抓取={'✓' if is_grasped else '✗'}")
            
            # 检查是否成功
            if info.get("is_success", False):
                episode_success = True
                print(f"\n🎉 抓取成功! (步数: {step + 1})")
                print(f"   最终奖励: {episode_reward:.2f}")
                break
            
            # 检查是否结束
            if terminated or truncated:
                reason = "碰撞终止" if terminated else "超时截断"
                print(f"\n❌ Episode 结束 ({reason}), 步数: {step + 1}")
                print(f"   最终奖励: {episode_reward:.2f}")
                break
        
        return episode_success, episode_reward, step + 1
    
    finally:
        env.close()


def test_multiple_positions(policy, device="cpu", gui=True):
    """测试多个不同位置的静态抓取"""
    
    # 定义测试位置 (在传送带范围内: -0.5 到 0.5)
    test_positions = [
        -0.3,  # 传送带左侧
        0.0,   # 传送带中央
        0.3,   # 传送带右侧
    ]
    
    print(f"\n{'='*70}")
    print(f"🎯 多位置静态抓取测试")
    print(f"{'='*70}")
    print(f"测试位置: {test_positions}")
    print(f"传送带范围: [-0.5m, 0.5m]")
    
    results = []
    
    for i, pos in enumerate(test_positions, 1):
        print(f"\n\n{'#'*70}")
        print(f"测试 {i}/{len(test_positions)}")
        print(f"{'#'*70}")
        
        success, reward, steps = test_static_grasp(
            policy=policy,
            target_position=pos,
            gui=gui,
            device=device,
            max_steps=200
        )
        
        results.append({
            'position': pos,
            'success': success,
            'reward': reward,
            'steps': steps
        })
        
        # 等待一下再进行下一个测试
        if i < len(test_positions):
            print(f"\n⏳ 等待 3 秒后进行下一个测试...")
            time.sleep(3)
    
    # 打印总结
    print(f"\n\n{'='*70}")
    print(f"📊 测试结果总结")
    print(f"{'='*70}")
    print(f"{'位置 (m)':<15} {'成功':<10} {'奖励':<15} {'步数':<10}")
    print(f"{'-'*70}")
    
    success_count = 0
    for r in results:
        success_mark = '✅' if r['success'] else '❌'
        print(f"{r['position']:>8.3f}       {success_mark:<10} {r['reward']:>10.2f}     {r['steps']:>5d}")
        if r['success']:
            success_count += 1
    
    print(f"{'-'*70}")
    print(f"成功率: {success_count}/{len(results)} ({100*success_count/len(results):.1f}%)")
    print(f"{'='*70}")
    
    return results


def main():
    """主函数"""
    print(f"\n{'='*70}")
    print(f"🤖 SmolVLA 静态环境抓取测试")
    print(f"{'='*70}")
    
    # 配置
    model_path = "lerobot/smolvla_base"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gui = True
    
    print(f"\n⚙️  配置:")
    print(f"   模型: {model_path}")
    print(f"   设备: {device}")
    print(f"   GUI: {gui}")
    
    # 加载策略
    print(f"\n{'─'*70}")
    print(f"步骤 1: 加载 SmolVLA 策略")
    print(f"{'─'*70}")
    
    try:
        policy = load_smolvla_policy(model_path, device=device)
    except Exception as e:
        print(f"\n❌ 模型加载失败: {e}")
        print("\n💡 请确保:")
        print("   1. 已安装 lerobot: pip install lerobot")
        print("   2. 可以访问 HuggingFace Hub")
        print("   3. 模型路径正确")
        return
    
    # 选择测试模式
    print(f"\n{'─'*70}")
    print(f"步骤 2: 选择测试模式")
    print(f"{'─'*70}")
    print(f"\n请选择测试模式:")
    print(f"  1. 单次抓取测试 (指定位置)")
    print(f"  2. 多位置抓取测试 (自动测试 3 个位置)")
    
    try:
        choice = input("\n请输入选择 (1 或 2, 默认 2): ").strip()
        if choice == "1":
            # 单次测试
            pos_input = input("请输入目标位置 X 坐标 [-0.5 到 0.5, 默认 0.0]: ").strip()
            target_pos = float(pos_input) if pos_input else 0.0
            target_pos = np.clip(target_pos, -0.5, 0.5)
            
            print(f"\n{'─'*70}")
            print(f"步骤 3: 运行单次抓取测试")
            print(f"{'─'*70}")
            
            success, reward, steps = test_static_grasp(
                policy=policy,
                target_position=target_pos,
                gui=gui,
                device=device
            )
            
            print(f"\n{'='*70}")
            print(f"✨ 测试完成")
            print(f"{'='*70}")
            
        else:
            # 多位置测试
            print(f"\n{'─'*70}")
            print(f"步骤 3: 运行多位置抓取测试")
            print(f"{'─'*70}")
            
            results = test_multiple_positions(
                policy=policy,
                device=device,
                gui=gui
            )
            
    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断测试")
    except Exception as e:
        print(f"\n❌ 测试过程出错: {e}")
        import traceback
        traceback.print_exc()
    
    print(f"\n{'='*70}")
    print(f"✨ 程序结束")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
