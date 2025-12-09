"""
增强版测试脚本: 使用 SmolVLA 模型控制 FR5 机械臂
添加详细的推理过程可视化和日志输出
"""

import sys
import os
import time
import threading
import queue
import numpy as np
import torch
from pathlib import Path
from datetime import datetime
from collections import deque

# 添加路径
sys.path.insert(0, str(Path(__file__).parent / "FR_Gym"))

from smolvla_adapter import make_smolvla_env
from transformers import AutoTokenizer


# ============================================================
# Monkey Patch: 修复 attention_mask 类型问题
# ============================================================
def patch_policy_attention(policy):
    """
    只把 SmolVLM 里名为 attention_mask 的参数转成 bool，
    不再对其他 tensor 做任何 dtype 修改，避免把 query/key/value 搞成 bool。
    """
    import torch
    import types
    import inspect

    try:
        if not hasattr(policy, "model") or not hasattr(policy.model, "vlm_with_expert"):
            print("⚠ 模型结构不包含 vlm_with_expert，跳过补丁")
            return

        vlm = policy.model.vlm_with_expert

        if not hasattr(vlm, "eager_attention_forward"):
            print("⚠ 模型不包含 eager_attention_forward 方法，跳过补丁")
            return

        # 保存原始 bound method 和 unbound function
        original_bound = vlm.eager_attention_forward
        original_func = getattr(original_bound, "__func__", original_bound)

        # 解析原函数参数列表，找到 attention_mask 在第几个位置
        try:
            sig = inspect.getfullargspec(original_func)
            arg_names = sig.args
        except Exception:
            code = original_func.__code__
            arg_names = list(code.co_varnames[:code.co_argcount])

        attn_idx = None
        if "attention_mask" in arg_names:
            attn_idx = arg_names.index("attention_mask")

        def patched(self, *args, **kwargs):
            # 1) 先处理 kwargs 里的 attention_mask
            if "attention_mask" in kwargs:
                mask = kwargs["attention_mask"]
                if isinstance(mask, torch.Tensor) and mask.dtype != torch.bool:
                    kwargs["attention_mask"] = mask.bool()

            # 2) 如果 attention_mask 是位置参数
            if attn_idx is not None:
                pos = attn_idx - 1
                if 0 <= pos < len(args):
                    mask = args[pos]
                    if isinstance(mask, torch.Tensor) and mask.dtype != torch.bool:
                        args = list(args)
                        args[pos] = mask.bool()
                        args = tuple(args)

            return original_func(self, *args, **kwargs)

        vlm.eager_attention_forward = types.MethodType(patched, vlm)
        print("✓ 已成功应用 attention_mask 类型修复补丁（安全版）")

    except Exception as e:
        print(f"⚠ 修补 attention_mask 时发生异常: {e}")


def load_smolvla_policy(model_path="lerobot/smolvla_base", device="cpu", verbose=True):
    """
    加载 SmolVLA 策略模型
    
    Args:
        model_path: 模型路径或 HuggingFace repo ID
        device: 运行设备 ("cpu" 或 "cuda")
        verbose: 是否显示详细信息
        
    Returns:
        policy: SmolVLA 策略对象
    """
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"📦 加载 SmolVLA 模型")
        print(f"{'='*60}")
        print(f"  模型路径: {model_path}")
        print(f"  设备: {device}")
        print(f"  开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    start_time = time.time()
    
    try:
        # 直接使用 from_pretrained，让它自动处理配置加载
        policy = SmolVLAPolicy.from_pretrained(
            model_path,
            revision="main"
        ).to(device)
        
        policy.eval()
        
        # 应用补丁修复 attention_mask 类型问题
        patch_policy_attention(policy)
        
        load_time = time.time() - start_time
        
        if verbose:
            print(f"✓ 模型加载成功 (耗时: {load_time:.2f} 秒)")
            print(f"  模型配置:")
            # 使用正确的属性名
            if hasattr(policy.config, 'max_action_dim'):
                print(f"    - 最大动作维度: {policy.config.max_action_dim}")
            if hasattr(policy.config, 'max_state_dim'):
                print(f"    - 最大状态维度: {policy.config.max_state_dim}")
            if hasattr(policy.config, 'resize_imgs_with_padding'):
                print(f"    - 图像尺寸: {policy.config.resize_imgs_with_padding}")
            if hasattr(policy.config, 'vlm_model_name'):
                print(f"    - 语言模型: {policy.config.vlm_model_name}")
            if hasattr(policy.config, 'n_action_steps'):
                print(f"    - 动作步数: {policy.config.n_action_steps}")
            if hasattr(policy.config, 'num_vlm_layers'):
                print(f"    - VLM 层数: {policy.config.num_vlm_layers}")
        
        return policy
        
    except Exception as e:
        print(f"\n❌ 模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        raise


def prepare_observation_for_policy(
    obs,
    device="cpu",
    instruction="Pick up the cylinder",
    verbose=False,
    tokenizer=None,
):
    """
    将环境观测转换为策略输入格式
    
    Args:
        obs: 环境返回的观测字典
        device: 目标设备
        instruction: 任务指令文本
        verbose: 是否显示详细信息
        
    Returns:
        batch: 策略所需的批次字典
    """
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
            
            if verbose:
                print(f"    {cam_name}: shape={img_tensor.shape}, "
                      f"range=[{img_tensor.min():.3f}, {img_tensor.max():.3f}], "
                      f"mean={img_tensor.mean():.3f}")
    
    # 处理状态
    if "observation.state" in obs:
        state = obs["observation.state"]
        state_tensor = torch.from_numpy(state).float()
        state_tensor = state_tensor.unsqueeze(0)  # (6,) -> (1, 6)
        batch["observation.state"] = state_tensor.to(device)
        
        if verbose:
            print(f"    状态: shape={state_tensor.shape}, "
                  f"值={state_tensor.squeeze().cpu().numpy()}")
    
    # 添加语言指令 (SmolVLA 需要!)
    if tokenizer is None:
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
    
    if verbose:
        print(f"    语言指令: '{instruction}'")
        print(f"    Token IDs: {tokenized['input_ids'].squeeze().cpu().numpy()[:10]}...")
    
    return batch


class AsyncInferenceWorker:
    """Background worker that keeps the policy busy while the env executes."""

    def __init__(
        self,
        policy,
        device="cpu",
        instruction="Pick up the cylinder",
        tokenizer=None,
        queue_maxsize=2,
    ):
        self.policy = policy
        self.device = device
        self.instruction = instruction
        self.tokenizer = tokenizer
        self.obs_queue = queue.Queue(maxsize=queue_maxsize)
        self.action_queue = queue.Queue(maxsize=queue_maxsize)
        self.stop_event = threading.Event()
        self.thread = None

    def start(self):
        if self.thread is not None:
            return
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        # Unblock the queue if needed
        try:
            self.obs_queue.put_nowait(None)
        except queue.Full:
            pass
        if self.thread is not None:
            self.thread.join(timeout=2.0)
            self.thread = None

    def submit_observation(self, obs, step_index=0, verbose=False):
        payload = (obs, step_index, verbose)
        while not self.stop_event.is_set():
            try:
                self.obs_queue.put(payload, timeout=0.1)
                return
            except queue.Full:
                continue

    def get_action(self, timeout=None):
        try:
            return self.action_queue.get(timeout=timeout)
        except queue.Empty:
            return None
        
    def get_chunk_nowait(self):
        """非阻塞地拿一个 chunk，没有就返回 None。"""
        try:
            return self.action_queue.get_nowait()
        except queue.Empty:
            return None    

    def _loop(self):
        while not self.stop_event.is_set():
            try:
                item = self.obs_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if item is None:
                break

            obs, step_index, verbose = item
            start_time = time.time()
            batch = prepare_observation_for_policy(
                obs,
                device=self.device,
                instruction=self.instruction,
                verbose=verbose,
                tokenizer=self.tokenizer,
            )

            with torch.no_grad():
                actions = self.policy.predict_action_chunk(batch)

            inference_time = time.time() - start_time

            actions = actions.detach().cpu().numpy()

            if isinstance(output, dict) and "action" in output:
                actions = output["action"].detach().cpu().numpy()   # [1, n, act_dim] or [n, act_dim]
            else:
                actions = output.detach().cpu().numpy()

            # 统一成 [n, act_dim]
            if actions.ndim == 3:
                actions = actions[0]          # [n, act_dim]
            elif actions.ndim == 2:
                pass                          # 已经是 [n, act_dim]
            else:
                raise ValueError(f"Expect actions of shape [n, act_dim], got {actions.shape}")
            
            try:
                self.action_queue.put(
                    {
                        "actions": actions,              # <--- 注意这里改成 actions
                        "inference_time": inference_time,
                        "step_index": step_index,
                    },
                    timeout=0.1,
                )
            except queue.Full:
                # Drop the oldest item to keep the freshest action
                try:
                    _ = self.action_queue.get_nowait()
                except queue.Empty:
                    pass
                self.action_queue.put(
                    {
                        "actions": actions,              # <--- 这里同样改成 actions
                        "inference_time": inference_time,
                        "step_index": step_index,
                    }
                )

def needs_processing(prev_state, new_state, eps=0.01):
    """简单 joint-space 相似度过滤，对应论文的 NeedsProcessing."""
    if prev_state is None:
        return True
    diff = new_state - prev_state
    return float(np.linalg.norm(diff)) > eps

def merge_action_queues(old_queue, new_chunk, overlap=10):
    """
    一个简单的 f(A_t, Ã_{t+1})：
    - 保留旧队列最后 overlap 个动作
    - 再接上整个新 chunk
    """
    n = new_chunk.shape[0]
    old_list = list(old_queue)
    if len(old_list) == 0:
        return deque(new_chunk)

    tail = old_list[-overlap:] if overlap > 0 else []
    merged = []
    merged.extend(tail)
    merged.extend(list(new_chunk))

    return deque(merged)

def run_inference_loop(policy, env, num_episodes=3, max_steps=100, device="cpu", 
                       instruction="Pick up the cylinder from the conveyor belt",
                       save_images=True, verbose=True):
    """
    运行推理循环，带详细日志
    
    Args:
        policy: SmolVLA 策略
        env: FR5 环境 (已包装)
        num_episodes: 运行的 episode 数量
        max_steps: 每个 episode 的最大步数
        device: 设备
        instruction: 任务指令
        save_images: 是否保存摄像头图像
        verbose: 是否显示详细信息
    """
    print("\n" + "=" * 60)
    print(f"🚀 开始推理循环")
    print("=" * 60)
    print(f"  Episodes: {num_episodes}")
    print(f"  最大步数/episode: {max_steps}")
    print(f"  任务指令: '{instruction}'")
    print(f"  设备: {device}")
    print(f"  保存图像: {save_images}")
    
    # 统计信息
    all_episode_rewards = []
    all_episode_successes = []
    all_inference_times = []
    
    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct")

    for episode in range(num_episodes):
        print(f"\n{'='*60}")
        print(f"📹 Episode {episode + 1}/{num_episodes}")
        print(f"{'='*60}")
        print(f"开始时间: {datetime.now().strftime('%H:%M:%S')}")
        
        # 重置环境
        obs, info = env.reset()
        print("✓ 环境已重置")
        
        if verbose:
            print("\n初始观测:")
            for key, value in obs.items():
                if isinstance(value, np.ndarray):
                    if len(value.shape) == 3:  # 图像
                        print(f"  {key}: shape={value.shape}, "
                              f"mean={value.mean():.1f}, range=[{value.min()}, {value.max()}]")
                    else:  # 状态
                        print(f"  {key}: shape={value.shape}, value={value}")
        
        episode_reward = 0.0
        episode_success = False
        step_inference_times = []

        async_worker = AsyncInferenceWorker(
            policy=policy,
            device=device,
            instruction=instruction,
            tokenizer=tokenizer,
        )
        async_worker.start()
        if verbose:
            print(f"\n准备模型输入 (Step 0)...")
        async_worker.submit_observation(obs, step_index=0, verbose=verbose)

        current_actions = deque()
        request_in_flight = False
        last_state_for_infer = None
        n_action_steps = getattr(policy.config, "n_action_steps", 50)
        g = 0.7  # 阈值，可调

        try:
            # 等第一个 chunk（允许阻塞一次）
            first_packet = async_worker.get_action(timeout=10.0)
            if first_packet is None:
                print("\n⚠️ 初始动作 chunk 等待超时，提前结束 episode")
                return

            first_chunk = first_packet["actions"]          # [n, act_dim]
            first_inf_t = first_packet.get("inference_time", 0.0)
            step_inference_times.append(first_inf_t)
            current_actions = deque(list(first_chunk))
            last_state_for_infer = obs["observation.state"].copy()

            print(f"✓ 收到初始动作 chunk，长度: {len(current_actions)}")

            # ====== 主控制循环：每次 PopFront 一个动作 ======
            for step in range(max_steps):
                step_start_time = time.time()

                # (1) 非阻塞地尝试接收新的 chunk，并合并到队列里
                packet = async_worker.get_chunk_nowait()
                if packet is not None:
                    new_chunk = packet["actions"]
                    inf_t = packet.get("inference_time", 0.0)
                    step_inference_times.append(inf_t)
                    current_actions = merge_action_queues(
                        current_actions,
                        new_chunk,
                        overlap=10,  # 可调
                    )
                    request_in_flight = False
                    if verbose:
                        print(f"\n  收到新 chunk, 合并后队列长度: {len(current_actions)}")

                # (2) 如果队列空了，只能阻塞等待一个新 chunk（最坏情况）
                if len(current_actions) == 0:
                    print("⚠️ 动作队列耗尽，阻塞等待一个新 chunk")
                    packet = async_worker.get_action(timeout=10.0)
                    if packet is None:
                        print("\n⚠️ 等待新 chunk 超时，提前结束 episode")
                        break
                    new_chunk = packet["actions"]
                    inf_t = packet.get("inference_time", 0.0)
                    step_inference_times.append(inf_t)
                    current_actions = deque(list(new_chunk))
                    request_in_flight = False

                # (3) PopFront 一个动作执行
                action = current_actions.popleft()
                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward
                step_time = time.time() - step_start_time

                if step % 10 == 0 or verbose:
                    print(f"\n  Step {step:3d}:")
                    print(f"    队列剩余: {len(current_actions)} / n={n_action_steps}")
                    print(f"    总耗时: {step_time*1000:.1f} ms")
                    print(f"    动作: {action}")
                    print(f"    奖励: {reward:6.3f} (累积: {episode_reward:7.3f})")
                    if "is_success" in info:
                        print(f"    成功标志: {info['is_success']}")

                # (4) 定期保存图像 —— 保留你原来的逻辑
                if save_images and step % 20 == 0:
                    try:
                        import cv2
                        os.makedirs(f"episode_{episode+1}_images", exist_ok=True)
                        for cam_name in ["camera1", "camera2", "camera3"]:
                            if cam_name in obs:
                                cv2.imwrite(
                                    f"episode_{episode+1}_images/step_{step:03d}_{cam_name}.png",
                                    obs[cam_name]
                                )
                    except Exception as e:
                        if verbose:
                            print(f"    警告: 保存图像失败: {e}")

                # (5) 成功 / 终止判断
                if info.get("is_success", False):
                    episode_success = True
                    print(f"\n🎉 任务成功! (步数: {step + 1})")
                    break

                if terminated or truncated:
                    reason = "terminated" if terminated else "truncated"
                    print(f"\nEpisode 结束 ({reason}), 步数: {step + 1}")
                    break

                # (6) g 阈值 + 相似度过滤，决定是否发起新的异步推理
                queue_ratio = len(current_actions) / float(n_action_steps)
                cur_state = obs["observation.state"].copy()
                if (queue_ratio < g) and (not request_in_flight):
                    if needs_processing(last_state_for_infer, cur_state, eps=0.01):
                        if verbose:
                            print(f"    触发异步推理: |A_t|/n={queue_ratio:.2f} < g={g}")
                        async_worker.submit_observation(
                            obs, step_index=step + 1, verbose=False
                        )
                        last_state_for_infer = cur_state
                        request_in_flight = True
                    else:
                        if verbose:
                            print("    跳过推理：观测与上次过于相似")

        finally:
            async_worker.stop()
        
        # Episode 总结
        avg_inference_time = np.mean(step_inference_times) if step_inference_times else 0
        all_inference_times.extend(step_inference_times)
        
        print(f"\n{'='*60}")
        print(f"📊 Episode {episode + 1} 总结")
        print(f"{'='*60}")
        print(f"  总步数: {step + 1}")
        print(f"  总奖励: {episode_reward:.3f}")
        print(f"  成功: {'✅ 是' if episode_success else '❌ 否'}")
        print(f"  平均推理时间: {avg_inference_time*1000:.1f} ms")
        print(f"  结束时间: {datetime.now().strftime('%H:%M:%S')}")
        
        all_episode_rewards.append(episode_reward)
        all_episode_successes.append(episode_success)
        
        time.sleep(1)
    
    # 总体统计
    print(f"\n{'='*60}")
    print(f"📈 总体统计")
    print(f"{'='*60}")
    print(f"  总 Episodes: {num_episodes}")
    print(f"  成功 Episodes: {sum(all_episode_successes)}/{num_episodes}")
    print(f"  成功率: {sum(all_episode_successes)/num_episodes*100:.1f}%")
    print(f"  平均奖励: {np.mean(all_episode_rewards):.3f} ± {np.std(all_episode_rewards):.3f}")
    print(f"  平均推理时间: {np.mean(all_inference_times)*1000:.1f} ms")
    print(f"  最快推理: {np.min(all_inference_times)*1000:.1f} ms")
    print(f"  最慢推理: {np.max(all_inference_times)*1000:.1f} ms")
    print(f"{'='*60}")
    print("推理循环完成! ✓")


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("🤖 SmolVLA + FR5 机械臂推理测试 (增强版)")
    print("=" * 60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 配置
    model_path = "lerobot/smolvla_base"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gui = True
    num_episodes = 3
    max_steps_per_episode = 100
    instruction = "Pick up the cylinder from the conveyor belt"
    save_images = True  # 设置为 True 可以保存摄像头图像
    verbose = True  # 显示详细信息
    
    print(f"\n⚙️  配置:")
    print(f"  模型: {model_path}")
    print(f"  设备: {device}")
    print(f"  GUI: {gui}")
    print(f"  Episodes: {num_episodes}")
    print(f"  最大步数/episode: {max_steps_per_episode}")
    print(f"  任务指令: '{instruction}'")
    print(f"  保存图像: {save_images}")
    
    # 1. 创建环境
    print("\n" + "-" * 60)
    print("步骤 1: 创建 FR5 环境")
    print("-" * 60)
    
    env = make_smolvla_env(
        gui=gui,
        moving_target=False,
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
        policy = load_smolvla_policy(model_path, device=device, verbose=verbose)
    except Exception as e:
        print(f"\n❌ 模型加载失败: {e}")
        print("\n请确保:")
        print("  1. 已安装 lerobot: pip install lerobot")
        print("  2. 可以访问 HuggingFace Hub")
        print("  3. 模型路径正确")
        print("  4. 有足够的 GPU/CPU 内存")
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
            device=device,
            instruction=instruction,
            save_images=save_images,
            verbose=verbose
        )
    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断")
    except Exception as e:
        print(f"\n❌ 推理过程出错: {e}")
        import traceback
        traceback.print_exc()
    finally:
        env.close()
        print("\n环境已关闭")
    
    print(f"\n{'='*60}")
    print("✅ 测试完成!")
    print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)


if __name__ == "__main__":
    main()

