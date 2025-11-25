# SmolVLA 静态环境抓取指南

## 📋 概述

本指南介绍如何在**静态环境**中使用 SmolVLA 进行机械臂抓取任务。静态环境意味着目标物体保持固定位置，不会随传送带移动。

---

## 🎯 静态 vs 动态环境

### FR5_Env 环境参数

您的 `FR5_Env` 环境支持两种模式：

| 参数 | 说明 | 静态模式 | 动态模式 |
|------|------|----------|----------|
| `moving_target` | 目标是否运动 | `False` | `True` |
| `static_target_pos` | 静态位置 (X坐标) | `-0.5` ~ `0.5` | `None` |

**传送带坐标范围：**
- X 轴：`-0.5m` (起点) 到 `0.5m` (终点)
- Y 轴：固定 `0.5m`
- Z 轴：传送带表面 (自动计算)

---

## 🚀 快速开始

### 方法 1: 使用测试脚本（推荐）

```bash
# 1. 激活环境
cd /home/mortal/RLshiyan/smolvla
conda activate smolvla

# 2. 运行静态抓取测试
python test_static_grasp.py
```

**脚本提供两种模式：**

#### 模式 1: 单次抓取测试
```
请选择测试模式:
  1. 单次抓取测试 (指定位置)
  2. 多位置抓取测试 (自动测试 3 个位置)

请输入选择: 1
请输入目标位置 X 坐标 [-0.5 到 0.5, 默认 0.0]: 0.2
```

#### 模式 2: 多位置自动测试
```
请选择测试模式: 2

# 将自动测试 3 个位置:
#   - 左侧: X = -0.3m
#   - 中央: X =  0.0m
#   - 右侧: X =  0.3m
```

---

### 方法 2: 代码集成

如果您想在自己的代码中使用静态环境：

```python
from smolvla_adapter import make_smolvla_env
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
import torch

# 1. 创建静态环境
env = make_smolvla_env(
    gui=True,
    moving_target=False,        # ✅ 关键：设置为 False
    static_target_pos=0.0       # 目标放在传送带中央 (X=0.0m)
)

# 2. 加载 SmolVLA 模型
device = "cuda" if torch.cuda.is_available() else "cpu"
policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").to(device)
policy.eval()

# 3. 运行抓取循环
obs, info = env.reset()
for step in range(200):
    # 准备观测 (参考 test_static_grasp.py 中的函数)
    batch = prepare_observation_for_policy(
        obs, 
        device=device,
        instruction="Pick up the cylinder"
    )
    
    # 推理
    with torch.no_grad():
        action = policy.select_action(batch)["action"].cpu().numpy()
    
    # 执行
    obs, reward, terminated, truncated, info = env.step(action)
    
    if info.get("is_success"):
        print("✅ 抓取成功!")
        break
    
    if terminated or truncated:
        break

env.close()
```

---

## 🔧 自定义目标位置

### 在不同位置测试抓取

```python
# 测试位置列表
test_positions = [
    -0.4,  # 传送带左端附近
    -0.2,  # 左侧区域
    0.0,   # 中央
    0.2,   # 右侧区域
    0.4,   # 传送带右端附近
]

for pos in test_positions:
    env = make_smolvla_env(
        gui=True,
        moving_target=False,
        static_target_pos=pos  # 设置目标位置
    )
    
    # ... 运行抓取测试 ...
    
    env.close()
```

### 位置选择建议

| 位置范围 | 难度 | 说明 |
|---------|------|------|
| `-0.4 ~ -0.2` | 中等 | 靠近传送带左端，机械臂需要伸展 |
| `-0.1 ~ 0.1` | 简单 | 传送带中央，机械臂最容易到达 |
| `0.2 ~ 0.4` | 中等 | 靠近传送带右端 |
| `< -0.45` 或 `> 0.45` | 困难 | 接近边界，可能超出机械臂工作范围 |

---

## 📊 观测输出示例

运行 `test_static_grasp.py` 时，您会看到：

```
📍 测试静态抓取 - 目标位置: X=0.000m
══════════════════════════════════════════════════════════════════════
✅ 环境已重置，目标物体静止

  步骤   0: 奖励= -5.23 | 累积=  -5.23 | 距离=0.387m | 抬升=0.000m | 抓取=✗
  步骤  20: 奖励=  2.15 | 累积= -45.67 | 距离=0.234m | 抬升=0.000m | 抓取=✗
  步骤  40: 奖励=  8.43 | 累积= -12.45 | 距离=0.089m | 抬升=0.002m | 抓取=✓
  步骤  60: 奖励= 15.20 | 累积= 125.34 | 距离=0.012m | 抬升=0.045m | 抓取=✓

🎉 抓取成功! (步数: 78)
   最终奖励: 234.56
```

**关键指标说明：**
- **距离**: 夹爪中心到目标中心的距离 (米)
- **抬升**: 目标相对基线的抬升高度 (米)
- **抓取**: 是否已建立抓取约束 (✓/✗)

---

## ⚙️ 环境参数调优

### 修改 FR5_Env 初始化参数

如果需要调整环境行为，可以修改 `make_smolvla_env()` 调用：

```python
env = make_smolvla_env(
    gui=True,                           # 是否显示 GUI
    seed=42,                            # 随机种子
    moving_target=False,                # ✅ 静态模式
    static_target_pos=0.0,              # 目标位置
    success_streak_threshold=3,         # 成功判定需要连续满足条件的帧数
)
```

### 调整 SmolVLA 推理参数

```python
# 修改任务指令 (影响模型行为)
instruction = "Carefully grasp the cylinder without collision"

# 修改最大步数
max_steps = 300  # 更长时间尝试

# 使用 GPU 加速
device = "cuda"  # 替代 "cpu"
```

---

## 🐛 常见问题

### Q1: 模型加载失败

**错误:** `❌ 模型加载失败: No module named 'lerobot'`

**解决:**
```bash
pip install lerobot transformers>=4.40.0
```

### Q2: 抓取总是失败

**可能原因:**
1. **目标位置超出工作范围** → 使用 `-0.3` ~ `0.3` 范围
2. **步数不足** → 增加 `max_steps` 到 300+
3. **SmolVLA 零样本性能限制** → 考虑微调模型

**调试方法:**
```python
# 打开 GUI 观察机械臂行为
env = make_smolvla_env(gui=True, ...)

# 打印详细诊断信息
diagnostics = info.get("diagnostics", {})
print(f"夹爪距离: {diagnostics['gripper_center_distance']}")
print(f"抬升高度: {diagnostics['lift_height']}")
print(f"碰撞状态: {diagnostics['conveyor_collision']}")
```

### Q3: 内存/性能问题

**如果遇到 OOM 或推理慢:**
```python
# 1. 使用 CPU (降低内存)
device = "cpu"

# 2. 减少测试位置数量
test_positions = [0.0]  # 只测试中央位置

# 3. 关闭 GUI
env = make_smolvla_env(gui=False, ...)
```

### Q4: 运行时 dtype 错误

**已知问题:** SmolVLA 模型当前存在内部 tensor dtype 不匹配的 bug。

**临时解决方案:**
1. **使用适配器收集数据** → 然后用其他策略 (ACT, Diffusion Policy)
2. **等待 lerobot 更新** → 关注 GitHub issues
3. **尝试微调模式** → 可能绕过零样本推理的 bug

---

## 📚 相关文件

| 文件 | 说明 |
|------|------|
| `test_static_grasp.py` | 静态抓取测试脚本 (本指南主要工具) |
| `test_smolvla_fr5.py` | 通用 SmolVLA 测试脚本 |
| `smolvla_adapter.py` | FR5 到 SmolVLA 的适配器 |
| `Fr5_env.py` | FR5 PyBullet 环境核心代码 |
| `QUICK_START.md` | SmolVLA + FR5 快速入门指南 |
| `LANGUAGE_INSTRUCTION_GUIDE.md` | VLA 语言指令说明 |

---

## 🎓 进阶使用

### 1. 数据收集 (用于后续微调)

```python
# 使用静态环境收集演示数据
from lerobot.common.datasets.push_dataset_to_hub import save_dataset

episodes = []
for pos in [-0.2, 0.0, 0.2]:
    env = make_smolvla_env(moving_target=False, static_target_pos=pos)
    # ... 收集人工遥操作数据 ...
    episodes.append(episode_data)

# 保存为 LeRobot 数据集格式
save_dataset(episodes, repo_id="your-username/fr5-static-grasp")
```

### 2. 微调 SmolVLA

```bash
# 使用收集的数据微调模型
python lerobot/scripts/train.py \
    policy=smolvla \
    env=fr5_static_grasp \
    dataset_repo_id=your-username/fr5-static-grasp
```

### 3. 结合其他策略

```python
# SmolVLA 适配器可以与任何 LeRobot 策略一起使用
from lerobot.common.policies.act import ACTPolicy

env = make_smolvla_env(moving_target=False, static_target_pos=0.0)
policy = ACTPolicy.from_pretrained("lerobot/act_aloha")

# 推理循环与 SmolVLA 相同
```

---

## ✅ 总结

**立即开始静态抓取测试：**

```bash
cd /home/mortal/RLshiyan/smolvla
conda activate smolvla
python test_static_grasp.py
```

**核心要点：**
1. ✅ 使用 `moving_target=False` 创建静态环境
2. ✅ 通过 `static_target_pos` 设置目标位置 (-0.5 ~ 0.5)
3. ✅ 使用 `test_static_grasp.py` 进行自动化测试
4. ✅ GUI 模式下可视化观察机械臂行为

**下一步：**
- 🔍 观察 SmolVLA 的零样本抓取行为
- 📊 分析不同位置的成功率
- 🎯 根据结果决定是否需要微调模型
- 💾 收集演示数据用于监督学习

祝抓取成功！🚀
