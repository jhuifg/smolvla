"""
测试脚本: 使用 SmolVLA 模型控制 FR5 机械臂

这个脚本展示如何:
1. 加载 SmolVLA 预训练模型
2. 使用适配器包装 FR5 环境
3. 运行推理循环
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


# ============================================================
# Monkey Patch: 修复 attention_mask 类型问题
# ============================================================
def patch_policy_attention(policy):
    """
    修补已加载策略的 attention_mask 类型问题
    直接修改模型实例的方法
    """
    try:
        # 获取模型中的 vlm_with_expert 对象
        if hasattr(policy, 'model') and hasattr(policy.model, 'vlm_with_expert'):
            vlm_model = policy.model.vlm_with_expert
            
            # 保存原始方法
            original_method = vlm_model.eager_attention_forward
            
            def patched_eager_attention_forward(attention_mask, batch_size, head_dim, query_states, key_states, value_states):
                """修补版本: 确保 attention_mask 是布尔类型"""
                # 转换 attention_mask 为布尔类型
                if attention_mask is not None and attention_mask.dtype != torch.bool:
                    attention_mask = attention_mask.bool()
                
                # 调用原始方法
                return original_method(attention_mask, batch_size, head_dim, query_states, key_states, value_states)
            
            # 绑定修补后的方法到实例
            import types
            vlm_model.eager_attention_forward = types.MethodType(patched_eager_attention_forward, vlm_model)
            
            print("✓ 已应用 attention_mask 类型修复补丁到模型实例")
            return True
        else:
            print("⚠ 模型结构不匹配,无法应用补丁")
            return False
            
    except Exception as e:
        print(f"⚠ 应用补丁时出错: {e}")
        return False


def load_smolvla_policy(model_path="lerobot/smolvla_base", device="cpu"):
    """
    加载 SmolVLA 策略模型
    
    Args:
        model_path: 模型路径或 HuggingFace repo ID
        device: 运行设备 ("cpu" 或 "cuda")
        
    Returns:
        policy: SmolVLA 策略对象
    """
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    
    print(f"\n加载 SmolVLA 模型: {model_path}")
    print(f"设备: {device}")
    
    # 直接使用 from_pretrained，让它自动处理配置加载
    policy = SmolVLAPolicy.from_pretrained(
        model_path,
        revision="main"  # 使用主分支
    ).to(device)
    
    policy.eval()
    
    # 应用补丁修复 attention_mask 类型问题
    # patch_policy_attention(policy)
    
    print(f"✓ 模型加载成功")
    print(f"  - 配置: {policy.config}")
    
    return policy


def prepare_observation_for_policy(obs, device="cpu", instruction="Pick up the cylinder"):
    """
    将环境观测转换为策略输入格式
    
    Args:
        obs: 环境返回的观测字典
        device: 目标设备
        instruction: 任务指令文本
        
    Returns:
        batch: 策略所需的批次字典
    """
    from transformers import AutoTokenizer
    
    batch = {}
    
    # 处理摄像头图像
    for cam_name in ["camera1", "camera2", "camera3"]:
        if cam_name in obs:
            # 转换为 torch tensor: (H, W, 3) -> (1, 3, H, W)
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
        state_tensor = state_tensor.unsqueeze(0)  # (6,) -> (1, 6)
        batch["observation.state"] = state_tensor.to(device)
    
    # 添加语言指令 (SmolVLA 需要!)
    # 使用 SmolVLM 的 tokenizer
    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
    tokenized = tokenizer(
        instruction,
        return_tensors="pt",
        padding="max_length",
        max_length=48,  # 与配置中的 tokenizer_max_length 匹配
        truncation=True
    )
    
    batch["observation.language.tokens"] = tokenized["input_ids"].to(device)
    batch["observation.language.attention_mask"] = tokenized["attention_mask"].to(device)
    
    return batch


def run_inference_loop(policy, env, num_episodes=3, max_steps=100, device="cpu"):
    """
    运行推理循环
    
    Args:
        policy: SmolVLA 策略
        env: FR5 环境 (已包装)
        num_episodes: 运行的 episode 数量
        max_steps: 每个 episode 的最大步数
        device: 设备
    """
    print("\n" + "=" * 60)
    print(f"开始推理循环: {num_episodes} episodes, 最大 {max_steps} 步/episode")
    print("=" * 60)
    
    for episode in range(num_episodes):
        print(f"\n{'='*40}")
        print(f"Episode {episode + 1}/{num_episodes}")
        print(f"{'='*40}")
        
        # 重置环境
        obs, info = env.reset()
        print("✓ 环境已重置")
        
        episode_reward = 0.0
        episode_success = False
        
        for step in range(max_steps):
            # 准备模型输入 (添加任务指令)
            batch = prepare_observation_for_policy(
                obs, 
                device=device,
                instruction="Pick up the cylinder from the conveyor belt"  # 任务描述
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
            
            # 打印信息
            if step % 10 == 0:
                print(f"  Step {step:3d}: reward={reward:6.3f}, "
                      f"累积奖励={episode_reward:7.3f}")
            
            # 检查是否成功
            if info.get("is_success", False):
                episode_success = True
                print(f"\n✓ 任务成功! (步数: {step + 1})")
                break
            
            # 检查是否结束
            if terminated or truncated:
                reason = "terminated" if terminated else "truncated"
                print(f"\nEpisode 结束 ({reason}), 步数: {step + 1}")
                break
        
        # Episode 总结
        print(f"\nEpisode {episode + 1} 总结:")
        print(f"  总奖励: {episode_reward:.3f}")
        print(f"  成功: {'是' if episode_success else '否'}")
        
        time.sleep(1)
    
    print("\n" + "=" * 60)
    print("推理循环完成!")
    print("=" * 60)


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("SmolVLA + FR5 机械臂推理测试")
    print("=" * 60)
    
    # 配置
    model_path = "lerobot/smolvla_base"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gui = True
    num_episodes = 3
    max_steps_per_episode = 100
    
    print(f"\n配置:")
    print(f"  模型: {model_path}")
    print(f"  设备: {device}")
    print(f"  GUI: {gui}")
    print(f"  Episodes: {num_episodes}")
    print(f"  最大步数/episode: {max_steps_per_episode}")
    
    # 1. 创建环境
    print("\n" + "-" * 60)
    print("步骤 1: 创建 FR5 环境")
    print("-" * 60)
    
    env = make_smolvla_env(
        gui=gui,
        moving_target=False,  # 使用静态目标便于测试
        static_target_pos=0.0
    )
    
    print("✓ 环境创建成功")
    print(f"  动作空间: {env.action_space.shape}")
    print(f"  观测空间keys: {list(env.observation_space.spaces.keys())}")
    
    # 2. 加载策略
    print("\n" + "-" * 60)
    print("步骤 2: 加载 SmolVLA 策略")
    print("-" * 60)
    
    try:
        policy = load_smolvla_policy(model_path, device=device)
    except Exception as e:
        print(f"\n❌ 模型加载失败: {e}")
        print("\n请确保:")
        print("  1. 已安装 lerobot: pip install lerobot")
        print("  2. 可以访问 HuggingFace Hub")
        print("  3. 模型路径正确")
        env.close()
        return
    
    # 3. 运行推理
    print("\n" + "-" * 60)
    print("步骤 3: 运行推理循环")
    print("-" * 60)
    
    try:
        run_inference_loop(
            policy=policy,
            env=env,
            num_episodes=num_episodes,
            max_steps=max_steps_per_episode,
            device=device
        )
    except KeyboardInterrupt:
        print("\n\n用户中断")
    except Exception as e:
        print(f"\n❌ 推理过程出错: {e}")
        import traceback
        traceback.print_exc()
    finally:
        env.close()
        print("\n环境已关闭")
    
    print("\n测试完成!")


if __name__ == "__main__":
    main()
