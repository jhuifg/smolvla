# SmolVLA + FR5 快速使用指南

## 🎯 核心概念

```
原始 FR5 环境                SmolVLA 适配器                 SmolVLA 模型
┌─────────────┐           ┌──────────────────┐           ┌─────────────┐
│             │           │  📷 Camera1      │           │             │
│  PyBullet   │──────────>│  📷 Camera2      │──────────>│   SmolVLA   │
│  仿真环境    │  43维观测  │  📷 Camera3      │  图像+状态  │   策略网络   │
│             │           │  + 6维状态        │           │             │
│  6维动作 ←───────────────────────────────────────────────  6维动作    │
└─────────────┘           └──────────────────┘           └─────────────┘
```

## 📁 文件说明

### 1. `smolvla_adapter.py` - 核心适配器

**功能**: 将 FR5_Env 包装为 SmolVLA 兼容格式

**主要类**:
- `SmolVLAAdapter`: Gymnasium Wrapper
  - 添加 3 个虚拟摄像头
  - 转换观测格式: 43维向量 → 字典(图像+状态)
  - 保持动作空间不变 (6维)

**关键方法**:
```python
def _setup_cameras()         # 配置 3 个摄像头参数
def _get_camera_image()      # 从 PyBullet 渲染图像
def _get_joint_states()      # 提取 6 个关节角度
def _get_observation()       # 组装完整观测字典
```

### 2. `test_smolvla_fr5.py` - 完整测试脚本

**功能**: 演示如何使用 SmolVLA 模型控制 FR5 机械臂

**流程**:
1. 加载 SmolVLA 预训练模型
2. 创建适配后的环境
3. 运行推理循环
4. 显示结果统计

### 3. `Fr5_env.py` - 原始环境 (已存在)

**功能**: PyBullet 机械臂抓取任务

**特点**:
- 6 个关节的机械臂
- 传送带上的目标物体
- 奖励塑形

---

## 🚀 使用方式

### 方式 A: 仅测试适配器 (推荐先运行)

```bash
# 1. 激活环境
conda activate smolvla  # 或你的环境名

# 2. 进入目录
cd /home/mortal/RLshiyan/smolvla/FR_Gym

# 3. 运行适配器测试
python3 smolvla_adapter.py
```

**预期输出**:
```
============================================================
测试 SmolVLA 适配器
============================================================

观测空间:
  camera1: (224, 224, 3) uint8
  camera2: (224, 224, 3) uint8
  camera3: (224, 224, 3) uint8
  observation.state: (6,) float32

动作空间: (6,) float32

重置环境...

观测数据:
  camera1: shape=(224, 224, 3), dtype=uint8, range=[0.000, 255.000]
  camera2: shape=(224, 224, 3), dtype=uint8, range=[0.000, 255.000]
  camera3: shape=(224, 224, 3), dtype=uint8, range=[0.000, 255.000]
  observation.state: shape=(6,), dtype=float32, range=[-3.142, 3.142]

执行随机动作测试...
...
测试完成! 适配器工作正常 ✓
```

### 方式 B: 使用 SmolVLA 模型推理

```bash
# 1. 确保已安装 lerobot
pip install lerobot

# 2. 运行完整测试
cd /home/mortal/RLshiyan/smolvla
python3 test_smolvla_fr5.py
```

**预期输出**:
```
============================================================
SmolVLA + FR5 机械臂推理测试
============================================================

配置:
  模型: lerobot/smolvla_base
  设备: cpu
  GUI: True
  Episodes: 3
  最大步数/episode: 100

步骤 1: 创建 FR5 环境
✓ 环境创建成功

步骤 2: 加载 SmolVLA 策略
✓ 模型加载成功

步骤 3: 运行推理循环
Episode 1/3
  Step 0: reward=...
  ...
```

---

## 🔧 自定义摄像头

### 编辑 `smolvla_adapter.py` 中的 `_setup_cameras()` 方法:

```python
def _setup_cameras(self):
    configs = {}
    
    # 修改 Camera 1 - 顶部摄像头
    configs["camera1"] = {
        "target_position": [0.0, 0.5, 0.0],  # 修改目标点
        "distance": 1.5,                      # 修改距离
        "yaw": 90,                            # 修改角度
        "pitch": -60,                         # 修改俯仰
        "fov": 70                             # 修改视场角
    }
    
    # Camera 2 - 腕部摄像头 (跟随末端执行器)
    configs["camera2"] = {
        "link_index": 6,                      # Link6
        "local_position": [0.0, 0.0, 0.15],  # 调整偏移
        "fov": 60
    }
    
    # Camera 3 - 侧面摄像头
    configs["camera3"] = {
        "target_position": [0.0, 0.5, 0.2],
        "distance": 1.2,
        "yaw": 30,                            # 改变角度
        "pitch": -15,
        "fov": 60
    }
    
    return configs
```

---

## 📊 观测空间详解

### 输入格式 (SmolVLA 期望)

```python
observation = {
    "camera1": np.ndarray,        # shape=(224, 224, 3), dtype=uint8
    "camera2": np.ndarray,        # shape=(224, 224, 3), dtype=uint8  
    "camera3": np.ndarray,        # shape=(224, 224, 3), dtype=uint8
    "observation.state": np.ndarray  # shape=(6,), dtype=float32, 关节角度(弧度)
}
```

### 转换为模型输入

```python
# 在 test_smolvla_fr5.py 中的 prepare_observation_for_policy()

batch = {
    "observation.images.camera1": torch.Tensor,  # shape=(1, 3, 224, 224)
    "observation.images.camera2": torch.Tensor,  # shape=(1, 3, 224, 224)
    "observation.images.camera3": torch.Tensor,  # shape=(1, 3, 224, 224)
    "observation.state": torch.Tensor             # shape=(1, 6)
}
```

---

## ⚙️ 参数调优

### 图像分辨率 (影响速度)

```python
# 创建环境时指定
env = SmolVLAAdapter(
    gui=True,
    image_width=160,   # 降低分辨率加速 (默认 224)
    image_height=160
)
```

### 环境参数

```python
env = make_smolvla_env(
    gui=True,                    # 是否显示界面
    moving_target=False,         # 目标是否移动
    static_target_pos=0.0,       # 静态目标位置
    success_streak_threshold=3   # 成功判定阈值
)
```

---

## 🐛 常见问题

### Q1: 摄像头图像全黑?

**A**: 修改渲染器类型
```python
# 在 _get_camera_image() 中
renderer=p.ER_TINY_RENDERER  # 或 p.ER_BULLET_HARDWARE_OPENGL
```

### Q2: 模型加载失败?

**A**: 检查网络连接和 HuggingFace 访问
```bash
# 测试连接
python3 -c "from huggingface_hub import hf_hub_download; print('✓ HF连接正常')"
```

### Q3: 动作执行异常?

**A**: 检查动作范围
```python
# 动作应该在 [-1, 1] 范围内
action = np.clip(action, -1.0, 1.0)
```

### Q4: 内存不足?

**A**: 使用 CPU 模式
```python
device = "cpu"
policy = policy.to(device)
```

---

## 📈 下一步开发

1. **收集数据**: 使用遥操作或专家策略收集演示数据
2. **微调模型**: 在 FR5 任务上微调 SmolVLA
3. **真实部署**: 适配到真实机器人硬件

---

## 📞 支持

遇到问题? 检查:
1. Python 环境是否正确激活
2. 所有依赖是否安装 (`pip list | grep -E "gymnasium|pybullet|torch"`)
3. URDF 文件路径是否正确
4. PyBullet GUI 是否正常启动

---

**创建时间**: 2025-11-20  
**适配器版本**: 1.0  
**兼容**: LeRobot + SmolVLA + FR5 环境
