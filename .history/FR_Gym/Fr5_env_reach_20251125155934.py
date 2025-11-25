# 到达任务专用环境
# 从抓取任务改为到达任务，目标距离小于1cm视为成功

# 将原Fr5_env.py的内容复制过来，然后修改step和reset函数

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding
import pybullet as p
import pybullet_data
import math
import time
from pybullet_utils import bullet_client
from scipy.spatial.transform import Rotation as R
from loguru import logger
import random
from collections import deque
from reward import RewardCfg, RewardShaper

# 获取项目根目录的绝对路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class FR5_Env_Reach(gym.Env):
    """到达任务环境 - 目标是让末端执行器到达目标位置"""

    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(
        self,
        gui=False,
        seed=None,
        moving_target: bool = True,
        static_target_pos: float | None = None,
        success_streak_threshold: int = 3,
    ):
        super().__init__()
        self.np_random = None
        self.seed_value = None
        self.seed(seed)
        self.step_num = 0
        self.Con_cube = None

        # 目标是否运动的配置
        self.moving_target = bool(moving_target)
        self.static_target_pos = static_target_pos

        # 仿真步长与终止控制
        self.pyb_time_step = 1.0 / 240.0
        self.simulation_substeps = 20

        self._cycle_completed = False
        self.truncated = False
        self.steps_in_cycle = 0
        self.max_episode_steps = 300

        # 奖励塑形器配置
        self.reward_cfg = RewardCfg()
        step_dt = self.pyb_time_step * max(1, self.simulation_substeps)
        self.reward_shaper = RewardShaper(cfg=self.reward_cfg, dt=step_dt)

        # 成功判定需要连续成功几帧
        self.success_required_streak = max(1, int(success_streak_threshold))
        self.success_streak = 0

        # 控制关节索引配置
        self.arm_joint_indices = [0, 1, 2, 3, 4, 5]
        self.gripper_joint_indices = []  # 到达任务不需要夹爪
        self.control_joint_indices = self.arm_joint_indices.copy()
        self.finger_link_names = []
        self._finger_link_indices = tuple()

        # 关节电机控制参数
        self.arm_max_force = 180.0
        self.gripper_max_force = 120.0
        self.arm_position_gain = 0.08
        self.gripper_position_gain = 0.6
        self.arm_velocity_gain = 1.0
        self.gripper_velocity_gain = 1.0
        self._recompute_motor_control_vectors()

        # 夹爪相关（到达任务中保留但不使用）
        self.gripper_min_width = 0.0
        self.gripper_max_width = 0.04
        self.gripper_default_width = self.gripper_min_width
        self.gripper_open_width = self.gripper_min_width
        self.gripper_closed_width = self.gripper_max_width
        self.current_gripper_width = self.gripper_default_width
        self.gripper_is_closed = False
        self.gripper_close_distance = 0.01
        self.gripper_close_x_threshold = 0.01
        self.gripper_close_y_threshold = 0.01
        self.gripper_close_z_threshold = 0.01
        self.gripper_contact_ok = False
        self.gripper_force_ok = False
        self.hand_base_link_index = None
        self._link_name_to_index = {}
        self.hand_center_local_offset = np.zeros(3, dtype=np.float32)
        self.gripper_max_speed = 0.03

        # 流水线运动参数
        self.conveyor_speed = 0.025
        self.conveyor_start_x = -0.5
        self.conveyor_end_x = 0.5
        self.current_conveyor_pos = self.conveyor_start_x
        self.conveyor_y = 0.5

        # 真实传送带结构参数
        self.conveyor_width = 0.18
        self.conveyor_thickness = 0.04
        self.conveyor_frame_height = 0.12
        self.roller_radius = 0.025
        self.roller_length = self.conveyor_width * 0.9
        self.roller_count = 4
        self.conveyor_length = self.conveyor_end_x - self.conveyor_start_x
        self.belt_slat_count = 12
        self.belt_loop_length = self.conveyor_length
        self.steps_per_cycle = max(
            1,
            int(math.ceil(
                self.conveyor_length /
                (self.conveyor_speed * self.pyb_time_step * self.simulation_substeps)
            ))
        )

        # 运行时状态缓存
        self.conveyor_height = self.conveyor_thickness
        self.roller_angle = 0.0
        self.rollers = []
        self.roller_positions = []
        self.belt_slats = []
        self.belt_slat_offsets = []
        self.conveyor_body_ids = []
        self.conveyor_collision = False
        self.conveyor_contact_force = 0.0
        self.last_conveyor_contact = None
        self.conveyor_collision_penalty = 150.0
        self.terminate_on_conveyor_collision = True
        self.table_collision = False
        self.self_collision = False

        # 目标历史缓存配置
        self.history_length = 5
        self.target_velocity_limit = max(0.1, self.conveyor_speed * 2)
        self.target_pos_history = deque([], maxlen=self.history_length)
        self.target_vel_history = deque([], maxlen=self.history_length)
        self.target_prev_position = None
        self.target_velocity = np.zeros(3, dtype=np.float32)
        self.target_lift_baseline = None
        self.max_lift_height = 0.0
        self.target_grasp_library = self._build_target_grasp_library()
        self.current_target_shape = "cylinder_upright"
        self.target_grasp_pose = self._select_target_grasp_pose(self.current_target_shape)
        self.grasp_cid = None
        self.is_grasped = False

        # 设置动作空间（仅包含机械臂关节）
        action_dim = len(self.arm_joint_indices)
        low_action = np.full(action_dim, -1.0, dtype=np.float32)
        high_action = np.full(action_dim, 1.0, dtype=np.float32)
        self.action_space = spaces.Box(low=low_action, high=high_action, dtype=np.float32)

        self.observation_dim = 13 + self.history_length * 6
        self.observation_shape = (1, self.observation_dim)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=self.observation_shape,
            dtype=np.float32
        )

        # 初始化pybullet环境
        if gui == False:
            self.p = bullet_client.BulletClient(connection_mode=p.DIRECT)
        else:
            self.p = bullet_client.BulletClient(connection_mode=p.GUI)
            self.p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
            self.p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
            self.p.configureDebugVisualizer(6, 1)  # 碰撞

        self.p.setTimeStep(self.pyb_time_step)
        self.p.setGravity(0, 0, -9.81)
        self.p.setAdditionalSearchPath(pybullet_data.getDataPath())

        # 初始化环境
        self.init_env()

    # ... [其他辅助方法保持不变，从原Fr5_env.py复制] ...
