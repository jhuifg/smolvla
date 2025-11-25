# 自定义夹爪控制说明

本文档说明如何控制FR303机器人末端新添加的夹爪关节。

## 概述

原始的URDF文件中，`tool`是一个固定的末端执行器，无法控制夹爪的开关。我们创建了一个新的URDF文件，将夹爪分解为可控制的关节：

- `gripper_base`: 夹爪基座
- `left_finger`: 左夹爪
- `right_finger`: 右夹爪
- `left_finger_joint`: 左夹爪关节（主动关节）
- `right_finger_joint`: 右夹爪关节（跟随左夹爪运动）

## 文件说明

### 1. URDF文件
- `fr303_gazebo_with_gripper.urdf`: 包含可控制夹爪的新URDF文件

### 2. 控制器配置
- `gripper_controllers.yaml`: 夹爪控制器配置文件

### 3. 控制脚本
- `simple_gripper_control.py`: 简单的夹爪控制脚本

## 使用方法

### 1. 启动机器人（使用新的URDF）

```bash
# 设置机器人描述参数
export ROBOT_DESCRIPTION=$(catkin_find arm_description urdf/fr303_gazebo_with_gripper.urdf)

# 启动Gazebo仿真
ros2 launch arm_description gazebo_demo.launch.py

# 或者手动启动
ros2 launch gazebo_ros gazebo.launch.py world:=empty.world
ros2 run robot_state_publisher robot_state_publisher
ros2 run joint_state_publisher_gui joint_state_publisher_gui
```

### 2. 启动夹爪控制器

```bash
# 加载夹爪控制器
ros2 control load_controller --set-state active left_finger_joint_position_controller
ros2 control load_controller --set-state active right_finger_joint_position_controller
ros2 control load_controller --set-state active gripper_action_controller
```

### 3. 使用控制脚本

```bash
# 打开夹爪
python3 simple_gripper_control.py open

# 关闭夹爪
python3 simple_gripper_control.py close

# 设置到指定位置（0.0-0.04）
python3 simple_gripper_control.py position 0.02

# 查看夹爪状态
python3 simple_gripper_control.py status
```

### 4. 使用ROS2命令行工具

```bash
# 发布夹爪位置命令
ros2 topic pub /left_finger_joint_position_controller/commands std_msgs/msg/Float64 "data: 0.0"  # 打开
ros2 topic pub /left_finger_joint_position_controller/commands std_msgs/msg/Float64 "data: 0.04" # 关闭

# 查看关节状态
ros2 topic echo /joint_states

# 查看控制器状态
ros2 control list_controllers
```

### 5. 使用夹爪动作接口

```bash
# 发送夹爪动作命令
ros2 action send_goal /gripper_action_controller/gripper_cmd control_msgs/action/GripperCommand "{command: {position: 0.0, max_effort: 100.0}}"
```

## 夹爪参数

### 位置范围
- **0.0**: 完全打开
- **0.04**: 完全关闭
- **中间值**: 根据实际需要设置

### 关节限制
- 左夹爪关节: `left_finger_joint`
- 右夹爪关节: `right_finger_joint` (跟随左夹爪)
- 运动范围: 0.0 - 0.04 米
- 最大速度: 0.1 m/s
- 最大力度: 100 N

## 在代码中使用

```python
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64

class GripperControl(Node):
    def __init__(self):
        super().__init__('gripper_control')
        
        # 创建夹爪命令发布器
        self.gripper_pub = self.create_publisher(
            Float64, 
            '/left_finger_joint_position_controller/commands', 
            10
        )
    
    def set_gripper_position(self, position):
        """设置夹爪位置"""
        command = Float64()
        command.data = position
        self.gripper_pub.publish(command)
    
    def open_gripper(self):
        """打开夹爪"""
        self.set_gripper_position(0.0)
    
    def close_gripper(self):
        """关闭夹爪"""
        self.set_gripper_position(0.04)
```

## 注意事项

1. **几何体简化**: 当前使用简化的几何体（圆柱体和立方体），实际使用时应该分离出夹爪各部分的STL文件
2. **参数调整**: 根据实际夹爪的物理参数调整关节限制和控制器参数
3. **碰撞检测**: 确保夹爪的碰撞几何体设置正确
4. **控制器调优**: 根据实际性能调整PID参数

## 故障排除

### 1. 夹爪不响应
- 检查控制器是否已启动
- 确认关节名称正确
- 查看关节状态话题

### 2. 夹爪运动异常
- 检查关节限制设置
- 调整控制器PID参数
- 确认URDF文件正确加载

### 3. 几何体显示问题
- 检查STL文件路径
- 确认几何体坐标系设置
- 调整视觉和碰撞几何体

## 下一步改进

1. **分离STL文件**: 将`tool.STL`分离为夹爪各部分的独立STL文件
2. **添加传感器**: 集成夹爪力传感器和位置传感器
3. **高级控制**: 实现力控制和自适应抓取
4. **可视化**: 改进夹爪的可视化效果 