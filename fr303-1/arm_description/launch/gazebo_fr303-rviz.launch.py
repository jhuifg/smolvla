import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, ExecuteProcess
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # 获取包路径
    arm_description_pkg = get_package_share_directory('arm_description')
    gazebo_ros_pkg = get_package_share_directory('gazebo_ros')
    
    # 世界文件路径
    world_file = os.path.join(arm_description_pkg, 'world', 'world_demo.world')
    
    # 包含Gazebo启动文件
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gazebo_ros_pkg, 'launch', 'gazebo.launch.py')
        ),
        launch_arguments={'world': world_file}.items()
    )
    
    # 加载机器人描述
    xacro_file = os.path.join(arm_description_pkg, 'config', 'gazebo_fr303.urdf.xacro')
    robot_description = {'robot_description': Command(['xacro ', xacro_file])}
    
    # 生成机器人模型
    spawn_entity = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=['-topic', 'robot_description', '-entity', 'robot', '-z', '1.05'],
        output='screen'
    )
    
    # 启动joint_state_publisher_gui
    joint_state_publisher_gui = Node(
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        name='joint_state_publisher_gui',
        output='screen'
    )
    
    # 启动robot_state_publisher
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[robot_description, {'use_sim_time': True}]
    )
    
    # 启动RViz
    rviz_config_file = os.path.join(arm_description_pkg, 'rviz', 'view.rviz')
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz',
        arguments=['-d', rviz_config_file],
        parameters=[{'use_sim_time': True}],
        output='screen'
    )
    
    # 加载控制器
    load_joint_state_controller = ExecuteProcess(
        cmd=['ros2', 'control', 'load_controller', '--set-state', 'active', 'joint_state_broadcaster'],
        output='screen'
    )
    
    load_arm_controller = ExecuteProcess(
        cmd=['ros2', 'control', 'load_controller', '--set-state', 'active', 'test_group_controller'],
        output='screen'
    )
    
    # 等待Gazebo完全启动后再加载控制器
    delay_controllers = ExecuteProcess(
        cmd=['bash', '-c', 'sleep 5'],
        output='screen'
    )
    
    return LaunchDescription([
        gazebo,
        robot_state_publisher,
        spawn_entity,
        joint_state_publisher_gui,  # 添加joint_state_publisher_gui
        rviz,  # 添加RViz
        delay_controllers,  # 添加延迟，确保Gazebo和机器人模型完全加载
        load_joint_state_controller,
        load_arm_controller
    ])