# 静态环境使用总结

## 🎯 您的需求

**"我想在静态环境中使用 SmolVLA 进行抓取"**

## ✅ 解决方案

已为您创建了完整的静态抓取测试系统，包括 3 个脚本和 1 个指南。

---

## 📦 新增文件清单

### 1. `test_static_grasp.py` ⭐ 推荐
**完整的 SmolVLA 静态抓取测试脚本**

**功能:**
- ✅ 单次指定位置抓取测试
- ✅ 多位置自动化测试 (左/中/右)
- ✅ 详细的诊断信息输出
- ✅ 成功率统计

**使用方法:**
```bash
cd /home/mortal/RLshiyan/smolvla
conda activate smolvla
python test_static_grasp.py
```

**交互式选项:**
```
请选择测试模式:
  1. 单次抓取测试 (指定位置)
  2. 多位置抓取测试 (自动测试 3 个位置)

请输入选择 (1 或 2, 默认 2): 1
请输入目标位置 X 坐标 [-0.5 到 0.5, 默认 0.0]: 0.2
```

---

### 2. `test_static_env_only.py` 🛠️ 调试工具
**不依赖 SmolVLA 的环境功能测试**

**功能:**
- ✅ 验证静态环境是否正常工作
- ✅ 测试目标是否真的静止
- ✅ 检查观测数据结构
- ✅ 使用随机动作测试环境响应

**使用方法:**
```bash
python test_static_env_only.py
```

**适用场景:**
- 🔍 验证环境配置是否正确
- 🔍 不想加载大模型，只测试环境
- 🔍 调试观测数据问题

---

### 3. `STATIC_GRASP_GUIDE.md` 📖 完整指南
**静态环境使用详细文档**

**内容包括:**
- 📋 静态 vs 动态环境对比
- 🚀 快速开始指南
- 🔧 代码集成示例
- 📊 参数调优建议
- 🐛 常见问题解答
- 🎓 进阶使用 (数据收集、微调)

---

## 🚀 快速开始 (3 步)

### 步骤 1: 先测试环境功能
```bash
cd /home/mortal/RLshiyan/smolvla
conda activate smolvla

# 测试环境是否正常 (不加载模型)
python test_static_env_only.py
# 选择: 1 (单次测试)
# 输入位置: 0.0 (默认)
```

**预期输出:**
```
✅ 环境创建成功
✅ 环境已重置
✅ 目标保持静止 (变化 < 1mm)
```

---

### 步骤 2: 使用 SmolVLA 抓取
```bash
# 运行 SmolVLA 静态抓取
python test_static_grasp.py
# 选择: 1 (单次测试)
# 输入位置: 0.0 (中央位置最容易)
```

**预期输出:**
```
🤖 加载 SmolVLA 模型: lerobot/smolvla_base
✅ 模型加载成功
📍 测试静态抓取 - 目标位置: X=0.000m
✅ 环境已重置，目标物体静止

步骤   0: 奖励= -5.23 | 累积=  -5.23 | 距离=0.387m | ...
步骤  20: 奖励=  2.15 | 累积= -45.67 | 距离=0.234m | ...
...
```

---

### 步骤 3: 多位置测试 (可选)
```bash
python test_static_grasp.py
# 选择: 2 (多位置测试)
```

将自动测试 3 个位置并生成成功率报告。

---

## 🔧 核心代码示例

### 创建静态环境
```python
from smolvla_adapter import make_smolvla_env

# 创建静态环境
env = make_smolvla_env(
    gui=True,                    # 显示 GUI
    moving_target=False,         # ✅ 关键：静态模式
    static_target_pos=0.0        # 目标位置 (传送带中央)
)
```

### 位置参数说明
```python
# 传送带坐标范围
X_MIN = -0.5  # 传送带左端
X_MAX =  0.5  # 传送带右端

# 推荐测试位置
POSITIONS = {
    '左侧': -0.3,
    '中央':  0.0,  # ⭐ 最容易抓取
    '右侧':  0.3,
}
```

---

## 📊 环境模式对比

| 特性 | 静态模式 | 动态模式 |
|------|----------|----------|
| **参数** | `moving_target=False` | `moving_target=True` |
| **目标运动** | 固定不动 | 随传送带移动 |
| **位置参数** | `static_target_pos` 必须指定 | `static_target_pos` 忽略 |
| **难度** | 中等 (位置固定) | 困难 (需预测运动) |
| **适用场景** | 学习抓取策略 | 动态拾取任务 |
| **调试友好度** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |

---

## ⚠️ 已知问题

### SmolVLA dtype bug
**问题描述:**
```
❌ 推理过程出错: where expected condition to be a boolean tensor, 
   but got a tensor with dtype Long
```

**影响:** SmolVLA 零样本推理在某些情况下会失败

**解决方案:**

#### 方案 1: 仅使用适配器环境 (推荐)
```bash
# 使用 test_static_env_only.py
# 验证环境功能，用于数据收集
python test_static_env_only.py
```

#### 方案 2: 切换到其他策略
```python
# 使用 ACT 或 Diffusion Policy 替代 SmolVLA
from lerobot.common.policies.act import ACTPolicy

env = make_smolvla_env(moving_target=False, static_target_pos=0.0)
policy = ACTPolicy.from_pretrained("lerobot/act_aloha")
# ... 推理循环 ...
```

#### 方案 3: 等待更新
- 关注 lerobot GitHub issues
- 尝试 `pip install --upgrade lerobot transformers`

---

## 🎯 使用建议

### 初学者
1. ✅ 从 `test_static_env_only.py` 开始
2. ✅ 观察环境行为，熟悉坐标系
3. ✅ 尝试不同位置的静态目标

### 进阶用户
1. ✅ 使用 `test_static_grasp.py` 测试 SmolVLA
2. ✅ 分析不同位置的成功率
3. ✅ 收集数据用于微调模型

### 研究用途
1. ✅ 静态环境收集演示数据
2. ✅ 微调 SmolVLA 或其他策略
3. ✅ 对比不同算法在静态 vs 动态环境的表现

---

## 📈 下一步行动

### 立即可做
```bash
# 1. 测试环境功能
cd /home/mortal/RLshiyan/smolvla
conda activate smolvla
python test_static_env_only.py

# 2. 尝试 SmolVLA 抓取
python test_static_grasp.py
```

### 短期目标
- 📊 收集不同位置的成功率数据
- 🎥 录制抓取视频分析机械臂行为
- 📝 根据结果调整奖励函数参数

### 长期目标
- 💾 收集人工遥操作演示数据
- 🎓 微调 SmolVLA 或训练其他策略
- 🔄 扩展到动态环境测试

---

## 📚 文件索引

| 文件名 | 用途 | 依赖 SmolVLA |
|--------|------|-------------|
| `test_static_grasp.py` | SmolVLA 静态抓取测试 | ✅ 是 |
| `test_static_env_only.py` | 环境功能测试 | ❌ 否 |
| `STATIC_GRASP_GUIDE.md` | 完整使用指南 | - |
| `smolvla_adapter.py` | 环境适配器 (已存在) | ❌ 否 |
| `Fr5_env.py` | FR5 PyBullet 环境 (已存在) | ❌ 否 |

---

## 💡 提示

### GUI 显示问题
如果 PyBullet GUI 显示不正常:
```python
env = make_smolvla_env(gui=False, ...)  # 关闭 GUI
```

### 性能优化
```python
# CPU 模式 (降低内存)
device = "cpu"

# 减少测试步数
max_steps = 100  # 默认 200
```

### 调试技巧
```python
# 打印详细诊断信息
diagnostics = info["diagnostics"]
print(f"夹爪距离: {diagnostics['gripper_center_distance']}")
print(f"抬升高度: {diagnostics['lift_height']}")
print(f"是否抓取: {diagnostics['is_grasped']}")
```

---

## ✅ 总结

**您现在拥有:**

1. ✅ **完整的静态抓取测试系统**
   - 独立环境测试脚本
   - SmolVLA 集成测试脚本
   - 详细使用文档

2. ✅ **灵活的测试选项**
   - 单次指定位置测试
   - 多位置自动化测试
   - 观测数据结构验证

3. ✅ **完善的文档支持**
   - 快速开始指南
   - 代码示例
   - 常见问题解答

**立即开始:**
```bash
cd /home/mortal/RLshiyan/smolvla
conda activate smolvla
python test_static_env_only.py  # 先测试环境
# 或
python test_static_grasp.py     # 直接测试 SmolVLA
```

祝抓取成功！🎉
