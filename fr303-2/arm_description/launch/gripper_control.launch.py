#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
柔性夹爪控制器启动文件
"""

from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

def generate_launch_description():
    return LaunchDescription([
        # 声明启动参数
        DeclareLaunchArgument(
            'gripper_control_rate',
            default_value='100.0',
            description='夹爪控制频率 (Hz)'
        ),
        
        DeclareLaunchArgument(
            'max_grasp_force',
            default_value='50.0',
            description='最大夹持力 (N)'
        ),
        
        # 启动柔性夹爪控制器
        Node(
            package='arm_description',
            executable='simple_gripper_control.py',
            name='flexible_gripper_controller',
            output='screen',
            parameters=[{
                'control_rate': LaunchConfiguration('gripper_control_rate'),
                'max_force': LaunchConfiguration('max_grasp_force'),
                'spring_constant': 100.0,
                'damping_constant': 10.0,
                'force_threshold': 5.0
            }],
            remappings=[
                ('/joint_states', '/joint_states'),
                ('/gripper/force_sensor', '/gripper/force_sensor')
            ]
        ),
        
        # 启动关节状态发布器（如果需要）
        Node(
            package='joint_state_publisher',
            executable='joint_state_publisher',
            name='joint_state_publisher',
            parameters=[{
                'use_gui': False,
                'publish_default_positions': True,
                'publish_default_velocities': True,
                'publish_default_efforts': True
            }]
        ),
        
        # 启动机器人状态发布器
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            parameters=[{
                'robot_description': LaunchConfiguration('robot_description')
            }]
        )
    ]) 