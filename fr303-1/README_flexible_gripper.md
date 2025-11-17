# 柔性二指夹爪使用说明

## 概述

本项目为FR303机械臂添加了一个柔性二指夹爪，具有以下特性：

- **柔性特性**：使用弹簧-阻尼系统模拟柔性夹爪的物理特性
- **力控制**：支持基于力的夹持控制，避免过度夹紧
- **位置控制**：精确的位置控制，支持多种夹持模式
- **安全保护**：内置力阈值检测和紧急停止功能

## 文件结构

```
arm_description/
├── urdf/
│   └── fr303_gazebo_with_gripper.urdf  # 包含夹爪的URDF文件
├── meshes/
│   ├── hand_base_link.STL              # 夹爪基座模型
│   ├── finger_link1.STL                # 左手指模型
│   └── finger_link2.STL                # 右手指模型
├── config/
│   └── gripper_controllers.yaml        # 夹爪控制器配置
└── launch/
    └── gripper_control.launch.py       # 夹爪控制器启动文件

simple_gripper_control.py               # 柔性夹爪控制器
test_gripper.py                         # 夹爪测试脚本
```

## 夹爪特性

### 物理参数
- **夹爪基座质量**：0.2 kg
- **手指质量**：0.05 kg（每个）
- **最大夹持力**：50 N
- **运动范围**：0-0.05 m
- **弹簧常数**：100 N/m
- **阻尼常数**：10 N·s/m

### 控制特性
- **控制频率**：100 Hz
- **位置精度**：±1 mm
- **力检测阈值**：5 N
- **响应时间**：< 100 ms

## 使用方法

### 1. 启动夹爪控制器

```bash
# 启动柔性夹爪控制器
ros2 launch arm_description gripper_control.launch.py

# 或者直接运行控制器
python3 simple_gripper_control.py
```

### 2. 测试夹爪功能

```bash
# 运行测试脚本
python3 test_gripper.py
```

### 3. 手动控制夹爪

```bash
# 开启夹爪
ros2 topic pub /gripper/left_finger_joint/command std_msgs/msg/Float64 "data: 0.05"
ros2 topic pub /gripper/right_finger_joint/command std_msgs/msg/Float64 "data: -0.05"

# 关闭夹爪
ros2 topic pub /gripper/left_finger_joint/command std_msgs/msg/Float64 "data: 0.0"
ros2 topic pub /gripper/right_finger_joint/command std_msgs/msg/Float64 "data: 0.0"
```

### 4. 查看夹爪状态

```bash
# 查看关节状态
ros2 topic echo /joint_states

# 查看夹爪位置
ros2 topic echo /gripper/left_finger_joint/state
ros2 topic echo /gripper/right_finger_joint/state
```

## 控制接口

### 话题接口

#### 发布话题
- `/gripper/left_finger_joint/command` (std_msgs/Float64)
  - 左手指位置命令
- `/gripper/right_finger_joint/command` (std_msgs/Float64)
  - 右手指位置命令

#### 订阅话题
- `/joint_states` (sensor_msgs/JointState)
  - 关节状态信息
- `/gripper/force_sensor` (geometry_msgs/WrenchStamped)
  - 力传感器数据（可选）

### 服务接口

#### 夹爪控制服务
- `/gripper/open` - 开启夹爪
- `/gripper/close` - 关闭夹爪
- `/gripper/set_position` - 设置夹爪位置
- `/gripper/set_force` - 设置夹持力

## 配置参数

### 控制器参数
```yaml
# 位置控制器增益
gains:
  p: 100.0    # 比例增益
  i: 0.0      # 积分增益
  d: 10.0     # 微分增益

# 运动限制
limits:
  max_velocity: 0.1    # 最大速度 (m/s)
  max_effort: 50.0     # 最大力 (N)

# 软限制
soft_limits:
  min_position: 0.0    # 最小位置 (m)
  max_position: 0.05   # 最大位置 (m)
```

### 柔性参数
```yaml
# 弹簧-阻尼参数
spring_constant: 100.0      # 弹簧常数 (N/m)
damping_constant: 10.0      # 阻尼常数 (N·s/m)

# 力控制参数
max_grasp_force: 50.0       # 最大夹持力 (N)
force_threshold: 5.0        # 力检测阈值 (N)
```

## 故障排除

### 常见问题

1. **夹爪不响应命令**
   - 检查控制器是否正常启动
   - 确认话题名称是否正确
   - 检查关节限制是否合理

2. **夹爪运动不稳定**
   - 调整PID参数
   - 检查弹簧-阻尼参数
   - 确认物理参数设置

3. **夹持力不足**
   - 增加最大夹持力参数
   - 检查力传感器是否正常工作
   - 调整力控制参数

### 调试命令

```bash
# 查看控制器状态
ros2 control list_controllers

# 查看关节信息
ros2 topic echo /joint_states --once

# 查看夹爪参数
ros2 param list /flexible_gripper_controller
```

## 扩展功能

### 1. 添加力传感器
在夹爪基座添加力传感器，实现更精确的力控制：

```xml
<!-- 在URDF中添加力传感器 -->
<gazebo>
  <plugin name="force_sensor" filename="libgazebo_ros_force.so">
    <robotNamespace>/gripper</robotNamespace>
    <bodyName>gripper_base</bodyName>
    <topicName>force_sensor</topicName>
  </plugin>
</gazebo>
```

### 2. 添加视觉反馈
集成摄像头实现视觉引导夹取：

```python
# 在控制器中添加视觉处理
def process_vision_data(self, image_msg):
    # 处理图像数据
    # 计算目标位置
    # 更新夹爪控制
    pass
```

### 3. 多指夹爪
扩展为三指或四指夹爪：

```xml
<!-- 添加更多手指 -->
<link name="middle_finger">
  <!-- 中指定义 -->
</link>
<joint name="middle_finger_joint" type="prismatic">
  <!-- 中指关节 -->
</joint>
```

## 许可证

本项目采用MIT许可证，详见LICENSE文件。

## 贡献

欢迎提交Issue和Pull Request来改进这个柔性夹爪系统。 