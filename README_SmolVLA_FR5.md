# SmolVLA + FR5 机械臂集成指南

本指南介绍如何将 SmolVLA 视觉-语言-动作模型与 FR5 机械臂仿真环境集成。

## 📋 目录

1. [环境适配器介绍](#环境适配器介绍)
2. [安装依赖](#安装依赖)
3. [快速开始](#快速开始)
4. [摄像头配置](#摄像头配置)
5. [使用示例](#使用示例)
6. [故障排查](#故障排查)

---

## 🔧 环境适配器介绍

### 为什么需要适配器?

SmolVLA 模型期望的输入格式:
- **图像输入**: 3个摄像头 (`camera1`, `camera2`, `camera3`)
- **状态输入**: 6维向量 (关节角度)
- **动作输出**: 6维向量

原始 FR5_Env 环境:
- **观测**: 43维向量 (关节角度 + 夹爪位置 + 目标历史等)
- **无摄像头**: PyBullet 环境默认没有图像输出
- **动作**: 6维向量 ✓ (已匹配)

### 适配器功能

`SmolVLAAdapter` 提供:

1. ✅ **3个虚拟摄像头**
   - `camera1`: 顶部俯视摄像头 (固定)
   - `camera2`: 腕部摄像头 (跟随末端执行器)
   - `camera3`: 侧面摄像头 (固定)

2. ✅ **观测空间转换**
   - 从 43维向量 → 字典格式 (图像 + 6维状态)
   
3. ✅ **LeRobot 兼容**
   - 符合 `gym.Wrapper` 接口
   - 返回字典格式观测

---

## 📦 安装依赖

### 1. 基础依赖

```bash
# 进入 smolvla 环境
conda activate smolvla

# 安装 gymnasium (如果未安装)
pip install gymnasium

# 安装 PyBullet (如果未安装)
pip install pybullet

# 安装 scipy
pip install scipy
```

### 2. LeRobot 框架

```bash
# 克隆 lerobot 仓库 (如果还没有)
cd /home/mortal
git clone https://github.com/huggingface/lerobot.git

# 安装 lerobot
cd lerobot
pip install -e .
```

### 3. 验证安装

```bash
python -c "import gymnasium; import pybullet; import lerobot; print('✓ 所有依赖已安装')"
```

---

## 🚀 快速开始

### 方法 1: 测试适配器 (无需 SmolVLA 模型)

```bash
cd /home/mortal/RLshiyan/smolvla/FR_Gym
python smolvla_adapter.py
```

这将:
- 创建带 3 个摄像头的 FR5 环境
- 执行随机动作
- 显示摄像头图像信息
- 验证适配器工作正常

### 方法 2: 使用 SmolVLA 模型推理

```bash
cd /home/mortal/RLshiyan/smolvla
python test_smolvla_fr5.py
```

这将:
- 加载 `lerobot/smolvla_base` 预训练模型
- 创建适配后的 FR5 环境
- 运行 3 个测试 episodes
- 显示推理结果

---

## 📷 摄像头配置

### Camera 1: 顶部俯视摄像头

```python
"camera1": {
    "target_position": [0.0, 0.5, 0.0],  # 看向传送带中心
    "distance": 1.2,                      # 距离 1.2m
    "yaw": 90,                            # 水平角度
    "pitch": -45,                         # 向下俯视 45°
    "fov": 60                             # 视场角 60°
}
```

**用途**: 全局场景理解,监控传送带和目标物体位置

### Camera 2: 腕部摄像头

```python
"camera2": {
    "link_index": 6,                      # 安装在 Link6
    "local_position": [0.0, 0.0, 0.1],   # 相对偏移
    "fov": 60
}
```

**用途**: 近距离抓取视觉,跟随末端执行器移动

### Camera 3: 侧面摄像头

```python
"camera3": {
    "target_position": [0.0, 0.5, 0.2],  # 看向工作区
    "distance": 1.0,
    "yaw": 0,                             # 从侧面看
    "pitch": -20,
    "fov": 60
}
```

**用途**: 提供侧面深度信息,辅助空间定位

### 自定义摄像头参数

在 `smolvla_adapter.py` 中修改 `_setup_cameras()` 方法:

```python
configs["camera1"] = {
    "target_position": [x, y, z],  # 目标点
    "distance": d,                  # 距离
    "yaw": yaw_angle,               # 水平角度
    "pitch": pitch_angle,           # 俯仰角度
    "fov": field_of_view            # 视场角
}
```

---

## 💡 使用示例

### 示例 1: 创建环境并获取观测

```python
from smolvla_adapter import make_smolvla_env

# 创建环境
env = make_smolvla_env(gui=True, moving_target=False)

# 重置环境
obs, info = env.reset()

# 查看观测内容
print("摄像头图像:")
for cam in ["camera1", "camera2", "camera3"]:
    print(f"  {cam}: {obs[cam].shape}")  # (224, 224, 3)

print(f"关节状态: {obs['observation.state'].shape}")  # (6,)

env.close()
```

### 示例 2: 手动控制测试

```python
import numpy as np
from smolvla_adapter import make_smolvla_env

env = make_smolvla_env(gui=True)
obs, _ = env.reset()

# 执行预定义动作序列
for i in range(50):
    # 生成平滑动作 (正弦波)
    action = np.sin(np.arange(6) + i * 0.1) * 0.1
    
    obs, reward, terminated, truncated, info = env.step(action)
    
    if terminated or truncated:
        obs, _ = env.reset()

env.close()
```

### 示例 3: 使用 SmolVLA 策略

```python
import torch
from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from smolvla_adapter import make_smolvla_env

# 加载模型
device = "cuda" if torch.cuda.is_available() else "cpu"
policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").to(device)
policy.eval()

# 创建环境
env = make_smolvla_env(gui=True)
obs, _ = env.reset()

# 推理循环
for step in range(100):
    # 准备输入
    batch = {
        "observation.images.camera1": torch.from_numpy(obs["camera1"]).permute(2,0,1).unsqueeze(0).float() / 255.0,
        "observation.images.camera2": torch.from_numpy(obs["camera2"]).permute(2,0,1).unsqueeze(0).float() / 255.0,
        "observation.images.camera3": torch.from_numpy(obs["camera3"]).permute(2,0,1).unsqueeze(0).float() / 255.0,
        "observation.state": torch.from_numpy(obs["observation.state"]).unsqueeze(0)
    }
    batch = {k: v.to(device) for k, v in batch.items()}
    
    # 推理
    with torch.no_grad():
        action = policy.select_action(batch)["action"].cpu().numpy().squeeze()
    
    # 执行
    obs, reward, terminated, truncated, info = env.step(action)
    
    if terminated or truncated:
        break

env.close()
```

---

## 🐛 故障排查

### 问题 1: 模型加载失败

**错误**: `ModuleNotFoundError: No module named 'lerobot'`

**解决**:
```bash
pip install lerobot
# 或从源码安装
cd /home/mortal/lerobot && pip install -e .
```

### 问题 2: 摄像头图像全黑

**可能原因**: PyBullet 渲染器配置问题

**解决**:
```python
# 在 smolvla_adapter.py 中修改渲染器
img_data = p_client.getCameraImage(
    width=width,
    height=height,
    viewMatrix=view_matrix,
    projectionMatrix=projection_matrix,
    renderer=p.ER_TINY_RENDERER  # 改用 TINY_RENDERER
)
```

### 问题 3: 动作维度不匹配

**错误**: `ValueError: Expected action dimension 6, got X`

**检查**:
```python
print(f"动作空间: {env.action_space.shape}")  # 应该是 (6,)
print(f"动作: {action.shape}")                # 确保是 (6,)
```

### 问题 4: CUDA 内存不足

**解决**: 使用 CPU 推理
```python
device = "cpu"
policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").to(device)
```

### 问题 5: 关节角度超出范围

**错误**: Joint angle limits exceeded

**解决**: 在适配器中添加动作裁剪
```python
# 在 step() 方法中
action = np.clip(action, -1.0, 1.0)
```

---

## 📊 性能优化建议

### 1. 降低图像分辨率 (如果推理慢)

```python
env = make_smolvla_env(
    gui=True,
    image_width=160,   # 默认 224
    image_height=160
)
```

### 2. 使用批量推理

```python
# 收集多个观测
obs_batch = [obs1, obs2, obs3, ...]

# 批量推理
with torch.no_grad():
    actions = policy.select_action(obs_batch)
```

### 3. 禁用 GUI 加速仿真

```python
env = make_smolvla_env(gui=False)  # 无可视化,速度更快
```

---

## 📝 下一步

1. **训练 SmolVLA**: 在 FR5 环境上收集数据并微调
2. **真实机器人部署**: 修改摄像头配置以匹配真实硬件
3. **任务自定义**: 修改 FR5_Env 的奖励函数以适应新任务

---

## 🤝 贡献

如有问题或改进建议,请提交 Issue 或 Pull Request!

---

## 📄 许可

遵循 LeRobot 和 FR5 环境的原始许可协议。
