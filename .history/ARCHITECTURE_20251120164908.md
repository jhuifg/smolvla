# SmolVLA + FR5 集成架构总结

## 📦 已创建的文件

```
/home/mortal/RLshiyan/smolvla/
├── FR_Gym/
│   ├── Fr5_env.py              # ✅ 原始环境 (已存在)
│   └── smolvla_adapter.py      # ✨ 新建: SmolVLA 适配器
├── test_smolvla_fr5.py         # ✨ 新建: 完整测试脚本
├── README_SmolVLA_FR5.md       # ✨ 新建: 详细使用文档
└── QUICK_START.md              # ✨ 新建: 快速开始指南
```

---

## 🏗️ 架构图

```
┌────────────────────────────────────────────────────────────────┐
│                     SmolVLA 模型推理系统                         │
└────────────────────────────────────────────────────────────────┘
                              ▲
                              │ 6维动作
                              │
┌─────────────────────────────┴──────────────────────────────────┐
│                    SmolVLA 策略网络                              │
│  - 输入: 3个摄像头图像 + 6维状态                                  │
│  - 输出: 6维动作 (关节角度增量)                                   │
│  - 模型: lerobot/smolvla_base (450M 参数)                       │
└─────────────────────────────┬──────────────────────────────────┘
                              │ 观测字典
                              │ {"camera1": img1, 
                              │  "camera2": img2,
                              │  "camera3": img3,
                              │  "observation.state": [θ1...θ6]}
                              │
┌─────────────────────────────┴──────────────────────────────────┐
│                    SmolVLAAdapter 包装器                         │
│                                                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐         │
│  │  Camera 1    │  │  Camera 2    │  │  Camera 3    │         │
│  │  顶部俯视     │  │  腕部跟随     │  │  侧面视角     │         │
│  │  (224x224)   │  │  (224x224)   │  │  (224x224)   │         │
│  └──────────────┘  └──────────────┘  └──────────────┘         │
│                                                                  │
│  ┌────────────────────────────────────────────────────┐        │
│  │  状态提取: 6个关节角度 [θ1, θ2, θ3, θ4, θ5, θ6]    │        │
│  └────────────────────────────────────────────────────┘        │
│                                                                  │
└─────────────────────────────┬──────────────────────────────────┘
                              │ 43维向量观测
                              │ (关节+夹爪+目标历史)
                              │
┌─────────────────────────────┴──────────────────────────────────┐
│                      FR5_Env 原始环境                            │
│                                                                  │
│  ┌────────────────────────────────────────────────────┐        │
│  │           PyBullet 物理仿真引擎                      │        │
│  │                                                      │        │
│  │  • FR303 机械臂 (6关节)                              │        │
│  │  • 传送带系统                                         │        │
│  │  • 圆柱目标物体                                       │        │
│  │  • 碰撞检测                                           │        │
│  │  • 奖励塑形                                           │        │
│  └────────────────────────────────────────────────────┘        │
│                                                                  │
│  动作空间: Box(6,) ∈ [-1, 1]  (关节角度增量)                    │
│  观测空间: Box(1, 43) ∈ [0, 1] (归一化后的状态)                 │
└──────────────────────────────────────────────────────────────────┘
```

---

## 🎯 核心组件详解

### 1. FR5_Env (原始环境)

**位置**: `/home/mortal/RLshiyan/smolvla/FR_Gym/Fr5_env.py`

**特点**:
- ✅ 动作空间: 6维 (与 SmolVLA 完美匹配!)
- ❌ 观测空间: 43维向量 (需要转换)
- ❌ 无摄像头图像 (需要添加)

**关键属性**:
```python
self.arm_joint_indices = [1, 2, 3, 4, 5, 6]  # 6个控制关节
self.action_space = Box(-1.0, 1.0, shape=(6,))  # 6维动作
self.observation_space = Box(0.0, 1.0, shape=(1, 43))  # 43维观测
```

### 2. SmolVLAAdapter (适配器)

**位置**: `/home/mortal/RLshiyan/smolvla/FR_Gym/smolvla_adapter.py`

**功能**:
- ✅ 添加 3 个虚拟摄像头
- ✅ 转换观测格式: 向量 → 字典
- ✅ 提取 6 维关节状态
- ✅ 保持动作空间不变

**摄像头配置**:

| 摄像头 | 类型 | 位置 | 用途 |
|--------|------|------|------|
| camera1 | 固定 | 顶部俯视 (1.2m高) | 全局场景理解 |
| camera2 | 跟随 | 末端执行器 (Link6) | 近距离抓取 |
| camera3 | 固定 | 侧面视角 (1.0m远) | 深度信息补充 |

**观测转换**:

```python
# 输入 (从 FR5_Env)
observation_vector: np.ndarray  # shape=(1, 43)

# 输出 (给 SmolVLA)
observation_dict = {
    "camera1": np.ndarray,           # (224, 224, 3) uint8
    "camera2": np.ndarray,           # (224, 224, 3) uint8
    "camera3": np.ndarray,           # (224, 224, 3) uint8
    "observation.state": np.ndarray  # (6,) float32 [弧度]
}
```

### 3. 测试脚本

**位置**: `/home/mortal/RLshiyan/smolvla/test_smolvla_fr5.py`

**流程**:
1. 加载 SmolVLA 预训练模型
2. 创建适配后的环境
3. 准备观测数据 (图像归一化等)
4. 运行推理循环
5. 显示结果统计

---

## 🔄 数据流

### 正向流程 (观测 → 动作)

```
1. FR5_Env.step(action)
   └─> 返回 43维观测向量

2. SmolVLAAdapter._get_observation()
   ├─> _get_camera_image("camera1")  # 渲染顶部摄像头
   ├─> _get_camera_image("camera2")  # 渲染腕部摄像头
   ├─> _get_camera_image("camera3")  # 渲染侧面摄像头
   └─> _get_joint_states()           # 提取6个关节角度
   └─> 返回观测字典

3. prepare_observation_for_policy(obs)
   ├─> 图像: (H,W,3) → (1,3,H,W) → /255.0
   └─> 状态: (6,) → (1,6)
   └─> 返回批次字典

4. SmolVLAPolicy.select_action(batch)
   └─> 返回 6维动作 (1, 6)

5. env.step(action)
   └─> 执行动作,循环继续
```

### 摄像头渲染细节

```python
# Camera 1 & 3: 固定位置
view_matrix = p.computeViewMatrixFromYawPitchRoll(
    cameraTargetPosition=[x, y, z],
    distance=d,
    yaw=yaw,
    pitch=pitch,
    roll=roll
)

# Camera 2: 跟随末端
link_state = p.getLinkState(robot_id, link_index)
camera_pos = link_state[4] + rotation.apply(offset)
view_matrix = p.computeViewMatrix(
    cameraEyePosition=camera_pos,
    cameraTargetPosition=target_pos,
    cameraUpVector=[0,0,1]
)

# 渲染
img = p.getCameraImage(width, height, view_matrix, projection_matrix)
rgb = img[2].reshape(height, width, 4)[:,:,:3]
```

---

## 📊 兼容性矩阵

| 组件 | 版本/要求 | 状态 |
|------|----------|------|
| Python | 3.8+ | ✅ |
| Gymnasium | 0.28+ | ✅ |
| PyBullet | 3.2+ | ✅ |
| NumPy | 1.20+ | ✅ |
| PyTorch | 1.13+ | ✅ |
| LeRobot | 0.4.2+ | ✅ |
| SmolVLA | lerobot/smolvla_base | ✅ |
| FR5_Env | 自定义 | ✅ |

---

## 🚀 使用示例

### 最简单的测试

```bash
cd /home/mortal/RLshiyan/smolvla/FR_Gym
python3 smolvla_adapter.py
```

### 使用 SmolVLA 模型

```bash
cd /home/mortal/RLshiyan/smolvla
python3 test_smolvla_fr5.py
```

### Python 代码示例

```python
from smolvla_adapter import make_smolvla_env

# 创建环境
env = make_smolvla_env(gui=True)

# 重置
obs, info = env.reset()

# 查看观测
print(f"Camera 1: {obs['camera1'].shape}")  # (224, 224, 3)
print(f"Camera 2: {obs['camera2'].shape}")  # (224, 224, 3)
print(f"Camera 3: {obs['camera3'].shape}")  # (224, 224, 3)
print(f"State: {obs['observation.state'].shape}")  # (6,)

# 执行动作
action = env.action_space.sample()
obs, reward, done, truncated, info = env.step(action)

env.close()
```

---

## 🎓 关键技术点

### 1. Gymnasium Wrapper 模式

```python
class SmolVLAAdapter(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        # 修改观测空间
        self.observation_space = spaces.Dict({...})
    
    def reset(self, **kwargs):
        self.env.reset(**kwargs)  # 调用原始环境
        return self._get_observation()  # 返回转换后的观测
    
    def step(self, action):
        self.env.step(action)  # 调用原始环境
        return self._get_observation(), ...  # 返回转换后的观测
```

### 2. PyBullet 摄像头渲染

```python
# 计算视图矩阵 (相机位置和朝向)
view_matrix = p.computeViewMatrixFromYawPitchRoll(...)

# 计算投影矩阵 (视场角、近远裁剪面)
projection_matrix = p.computeProjectionMatrixFOV(...)

# 渲染图像
img_data = p.getCameraImage(width, height, view_matrix, projection_matrix)
rgb = img_data[2]  # 第3个元素是 RGB 数据
```

### 3. 末端执行器跟随摄像头

```python
# 获取末端Link的世界坐标
link_state = p.getLinkState(robot_id, link_index)
link_pos = link_state[4]  # 世界坐标位置
link_orn = link_state[5]  # 世界坐标四元数

# 应用本地偏移
rotation = R.from_quat(link_orn)
camera_world_pos = link_pos + rotation.apply(local_offset)
```

---

## 📈 性能指标

### 观测获取延迟

| 组件 | 延迟 (估计) |
|------|------------|
| 关节状态读取 | ~0.1ms |
| 单个摄像头渲染 (224x224) | ~5-10ms |
| 3个摄像头总计 | ~15-30ms |
| 观测处理 | ~1ms |
| **总计** | **~20-35ms** |

### 推理延迟 (SmolVLA)

| 设备 | 延迟 (估计) |
|------|------------|
| CPU (Intel i7) | ~100-200ms |
| GPU (RTX 3090) | ~20-40ms |
| GPU (RTX 4090) | ~10-20ms |

---

## ✅ 验证清单

在使用前,确保:

- [ ] Python 3.8+ 已安装
- [ ] 所有依赖已安装 (`gymnasium`, `pybullet`, `torch`, `lerobot`)
- [ ] FR5_Env 可以独立运行
- [ ] PyBullet GUI 可以正常显示
- [ ] 网络连接正常 (用于下载 SmolVLA 模型)
- [ ] CUDA 可用 (可选,用于 GPU 加速)

---

## 🔮 未来改进方向

1. **真实机器人部署**
   - 替换 PyBullet 摄像头为真实摄像头驱动
   - 添加机器人通信接口 (ROS/REST API)
   - 实现安全机制 (碰撞检测、急停)

2. **数据收集与训练**
   - 实现遥操作界面收集演示数据
   - 在 FR5 任务上微调 SmolVLA
   - 支持多任务学习

3. **性能优化**
   - 异步摄像头渲染
   - 模型量化 (INT8/FP16)
   - 批量推理

4. **功能扩展**
   - 支持语言指令输入
   - 多模态融合 (触觉、力反馈)
   - 在线学习与适应

---

## 📞 支持与反馈

遇到问题?
1. 检查 `README_SmolVLA_FR5.md` 中的故障排查部分
2. 阅读 `QUICK_START.md` 快速开始指南
3. 运行 `python3 smolvla_adapter.py` 测试适配器

---

**文档版本**: 1.0  
**创建日期**: 2025-11-20  
**适用于**: LeRobot + SmolVLA + FR5 机械臂环境

**作者**: GitHub Copilot  
**许可**: 遵循原项目许可协议
