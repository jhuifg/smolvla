"""
SmolVLA 适配器 - 将 FR5_Env 包装为 SmolVLA 兼容的环境

这个适配器提供:
1. 3个虚拟摄像头 (camera1: 顶部, camera2: 腕部, camera3: 侧面)
2. 6维状态观测 (关节角度)
3. 6维动作输出
4. LeRobot 兼容的观测字典格式
"""

import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pybullet as p
from typing import Dict, Any, Tuple
from Fr5_env import FR5_Env


class SmolVLAAdapter(gym.Wrapper):
    """
    将 FR5_Env 适配为 SmolVLA 兼容的环境
    
    SmolVLA 要求:
    - 输入: 3个摄像头图像 (camera1, camera2, camera3) + 6维状态
    - 输出: 6维动作
    """
    
    def __init__(
        self,
        env: FR5_Env = None,
        image_width: int = 224,
        image_height: int = 224,
        gui: bool = False,
        **env_kwargs
    ):
        """
        初始化适配器
        
        Args:
            env: FR5_Env 实例 (如果为 None 则自动创建)
            image_width: 摄像头图像宽度
            image_height: 摄像头图像高度
            gui: 是否显示 PyBullet GUI
            **env_kwargs: 传递给 FR5_Env 的其他参数
        """
        # 创建或使用现有环境
        if env is None:
            env = FR5_Env(gui=gui, **env_kwargs)
        
        super().__init__(env)
        
        self.image_width = image_width
        self.image_height = image_height
        
        # 摄像头配置
        self.camera_configs = self._setup_cameras()
        
        # 重新定义观测空间为 SmolVLA 格式
        self.observation_space = spaces.Dict({
            # 3个摄像头图像
            "camera1": spaces.Box(
                low=0, high=255,
                shape=(image_height, image_width, 3),
                dtype=np.uint8
            ),
            "camera2": spaces.Box(
                low=0, high=255,
                shape=(image_height, image_width, 3),
                dtype=np.uint8
            ),
            "camera3": spaces.Box(
                low=0, high=255,
                shape=(image_height, image_width, 3),
                dtype=np.uint8
            ),
            # 6维状态 (关节角度)
            "observation.state": spaces.Box(
                low=-np.pi, high=np.pi,
                shape=(6,),
                dtype=np.float32
            )
        })
        
        # 动作空间已经是 6 维,保持不变
        # self.action_space 继承自 FR5_Env (已经是 6 维)
        
        print(f"[SmolVLA Adapter] 初始化完成")
        print(f"  - 摄像头分辨率: {image_width}x{image_height}")
        print(f"  - 动作维度: {self.action_space.shape}")
        print(f"  - 状态维度: 6 (关节角度)")
    
    def _setup_cameras(self) -> Dict[str, Dict[str, Any]]:
        """
        设置3个虚拟摄像头的参数
        
        Returns:
            摄像头配置字典
        """
        configs = {}
        
        # Camera 1: 顶部俯视摄像头 (Top-down view)
        configs["camera1"] = {
            "target_position": [0.0, 0.5, 0.2],      # 看向传送带中心
            "distance": 0.8,                          # 距离目标点 0.9m
            "yaw": 180,                                # 水平旋转角度
            "pitch": -80,                             # 俯仰角度 (向下看)
            "roll": 0,
            "fov": 60,                                # 视场角
            "aspect": self.image_width / self.image_height,
            "near": 0.1,
            "far": 3.0
        }
        
        # Camera 2: 腕部摄像头 (Wrist-mounted camera)
        # 这个摄像头会跟随机械臂末端移动
        configs["camera2"] = {
            "link_index": 5,                          # 安装在 Link5 (wrist3_link) 上
            "local_position": [0.03, -0.03, 0.12],       # 相对 Link5 的位置偏移
            "local_orientation": [0, 0, 0, 1],       # 四元数 (朝向)
            "fov": 60,
            "aspect": self.image_width / self.image_height,
            "near": 0.05,
            "far": 1.5
        }
        
        # Camera 3: 侧面摄像头 (Side view)
        configs["camera3"] = {
            "target_position": [0.0, 0.3, 0.2],      # 看向工作区域
            "distance": 1.0,
            "yaw": 90,                                 # 从侧面看
            "pitch": -20,
            "roll": 0,
            "fov": 60,
            "aspect": self.image_width / self.image_height,
            "near": 0.1,
            "far": 3.0
        }
        
        return configs
    
    def _get_camera_image(self, camera_name: str) -> np.ndarray:
        """
        获取指定摄像头的图像
        
        Args:
            camera_name: 摄像头名称 ("camera1", "camera2", "camera3")
            
        Returns:
            RGB图像 (H, W, 3) uint8
        """
        config = self.camera_configs[camera_name]
        p_client = self.env.p
        
        if camera_name == "camera2":
            # 腕部摄像头 - 需要根据当前机械臂姿态计算位置
            link_state = p_client.getLinkState(
                self.env.fr5, 
                config["link_index"],
                computeForwardKinematics=True
            )
            link_pos = link_state[4]  # 世界坐标系位置
            link_orn = link_state[5]  # 世界坐标系四元数
            
            # 计算摄像头在世界坐标系中的位置
            from scipy.spatial.transform import Rotation as R
            rotation = R.from_quat(link_orn)
            camera_world_pos = np.array(link_pos) + rotation.apply(config["local_position"])
            
            # 摄像头朝向 (沿着末端执行器的方向看)
            forward_vector = rotation.apply([0, 0, 1])  # Z轴方向
            target_pos = camera_world_pos + forward_vector * 0.3
            
            # 计算视图矩阵
            view_matrix = p_client.computeViewMatrix(
                cameraEyePosition=camera_world_pos.tolist(),
                cameraTargetPosition=target_pos.tolist(),
                cameraUpVector=[0, 0, 1]
            )
        else:
            # 固定位置摄像头 (camera1 和 camera3)
            view_matrix = p_client.computeViewMatrixFromYawPitchRoll(
                cameraTargetPosition=config["target_position"],
                distance=config["distance"],
                yaw=config["yaw"],
                pitch=config["pitch"],
                roll=config["roll"],
                upAxisIndex=2
            )
        
        # 投影矩阵
        projection_matrix = p_client.computeProjectionMatrixFOV(
            fov=config["fov"],
            aspect=config["aspect"],
            nearVal=config["near"],
            farVal=config["far"]
        )
        
        # 渲染图像
        width, height = self.image_width, self.image_height
        img_data = p_client.getCameraImage(
            width=width,
            height=height,
            viewMatrix=view_matrix,
            projectionMatrix=projection_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL
        )
        
        # 提取 RGB 数据
        rgb_array = np.array(img_data[2], dtype=np.uint8)
        rgb_array = rgb_array.reshape((height, width, 4))[:, :, :3]  # 去掉 alpha 通道
        
        return rgb_array
    
    def _get_joint_states(self) -> np.ndarray:
        """
        获取6个关节的角度状态
        
        Returns:
            关节角度数组 (6,) 弧度制
        """
        joint_angles = []
        for joint_index in self.env.arm_joint_indices:
            joint_info = self.env.p.getJointState(self.env.fr5, joint_index)
            joint_angle = joint_info[0]  # 弧度制
            joint_angles.append(joint_angle)
        
        return np.array(joint_angles, dtype=np.float32)
    
    def _get_observation(self) -> Dict[str, np.ndarray]:
        """
        获取 SmolVLA 格式的观测
        
        Returns:
            包含摄像头图像和状态的字典
        """
        obs = {
            "camera1": self._get_camera_image("camera1"),
            "camera2": self._get_camera_image("camera2"),
            "camera3": self._get_camera_image("camera3"),
            "observation.state": self._get_joint_states()
        }
        
        return obs
    
    def reset(self, seed=None, options=None) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """
        重置环境
        
        Returns:
            observation: SmolVLA 格式的观测字典
            info: 信息字典
        """
        # 调用原始环境的 reset
        _, info = self.env.reset(seed=seed, options=options)
        
        # 获取 SmolVLA 格式的观测
        observation = self._get_observation()
        
        return observation, info
    
    def step(self, action: np.ndarray) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """
        执行一步
        
        Args:
            action: 6维动作向量
            
        Returns:
            observation: SmolVLA 格式的观测字典
            reward: 奖励
            terminated: 是否终止
            truncated: 是否截断
            info: 信息字典
        """
        # 执行原始环境的 step
        _, reward, terminated, truncated, info = self.env.step(action)
        
        # 获取 SmolVLA 格式的观测
        observation = self._get_observation()
        
        return observation, reward, terminated, truncated, info
    
    def render(self):
        """渲染环境"""
        return self.env.render()
    
    def close(self):
        """关闭环境"""
        return self.env.close()


def make_smolvla_env(gui=False, **kwargs):
    """
    便捷函数: 创建 SmolVLA 兼容的 FR5 环境
    
    Args:
        gui: 是否显示 PyBullet GUI
        **kwargs: 传递给 FR5_Env 的其他参数
        
    Returns:
        SmolVLAAdapter 实例
    """
    return SmolVLAAdapter(gui=gui, **kwargs)


if __name__ == "__main__":
    import time
    
    print("=" * 60)
    print("测试 SmolVLA 适配器")
    print("=" * 60)
    
    # 创建环境
    env = make_smolvla_env(gui=True, moving_target=False)
    
    print("\n观测空间:")
    for key, space in env.observation_space.spaces.items():
        print(f"  {key}: {space.shape} {space.dtype}")
    
    print(f"\n动作空间: {env.action_space.shape} {env.action_space.dtype}")
    
    # 重置环境
    print("\n重置环境...")
    obs, info = env.reset()
    
    print("\n观测数据:")
    for key, value in obs.items():
        print(f"  {key}: shape={value.shape}, dtype={value.dtype}, range=[{value.min():.3f}, {value.max():.3f}]")
    
    # 渲染环境
    env.render()
    
    print("\n执行随机动作测试...")
    for i in range(5):
        # 生成随机动作
        action = env.action_space.sample()
        print(f"\nStep {i+1}: action = {action}")
        
        # 执行动作
        obs, reward, terminated, truncated, info = env.step(action)
        
        print(f"  reward: {reward:.4f}")
        print(f"  terminated: {terminated}, truncated: {truncated}")
        
        # 检查摄像头图像
        for cam_name in ["camera1", "camera2", "camera3"]:
            img = obs[cam_name]
            print(f"  {cam_name}: shape={img.shape}, mean_pixel={img.mean():.1f}")
        
        time.sleep(0.5)
        
        if terminated or truncated:
            print("\nEpisode 结束")
            obs, info = env.reset()
    
    print("\n" + "=" * 60)
    print("测试完成! 适配器工作正常 ✓")
    print("=" * 60)
    
    time.sleep(2)
    env.close()
