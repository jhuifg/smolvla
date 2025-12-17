import os                       # 导入 OS 库，用于操作环境变量、路径等
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 允许某些 MKL / OMP 库重复加载，避免报错

import gymnasium as gym         # Gymnasium：强化学习环境接口
import numpy as np             # NumPy：数值计算
from gymnasium import spaces   # spaces：定义动作/观测空间
from gymnasium.utils import seeding  # seeding：统一随机数种子
import pybullet as p           # PyBullet：物理仿真引擎
import pybullet_data           # PyBullet 自带的资源路径
import math                    # 数学库
import time                    # 时间相关（sleep 等）
from pybullet_utils import bullet_client  # bullet_client：支持 GUI / DIRECT 两种连接方式
from scipy.spatial.transform import Rotation as R  # 旋转矩阵 / 四元数工具
from loguru import logger      # loguru：日志输出
import random                  # Python 内置随机库
from collections import deque  # deque：高效队列，用于保存历史轨迹
from reward import RewardCfg, RewardShaper  # 自定义奖励配置与奖励计算类

# 获取项目根目录的绝对路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class FR5_Env(gym.Env):
    """FR5 机械臂到达任务环境。
    
    任务目标：控制机械臂末端执行器到达目标物体位置。
    成功条件：夹爪中心与目标物体距离小于1cm。
    """

    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(
        self,
        gui=False,
        seed=None,
        moving_target: bool = True,
        static_target_pos: float | None = None,
        success_streak_threshold: int = 1,   # 判定为“成功”时，抬起高度连续满足条件的次数
    ):
        super().__init__()
        self.np_random = None
        self.seed_value = None
        self.seed(seed)
        self.step_num = 0
        self.Con_cube = None
        # self.last_success = False

        # ---------- 目标是否运动的配置 ----------
        self.moving_target = bool(moving_target)        # True 表示目标随传送带一起运动
        self.static_target_pos = static_target_pos      # False 时的静态位置（可选）

        # 仿真步长与终止控制
        self.pyb_time_step = 1.0 / 240.0
        self.simulation_substeps = 20

        # 一个“传送带周期”相关的状态
        self._cycle_completed = False       # 当前传送带上物体是否完成了一整圈
        self.truncated = False              # 是否因为时间等原因被截断（TimeLimit）
        self.steps_in_cycle = 0             # 当前周期内的步数计数器

        # 奖励塑形器配置
        self.reward_cfg = RewardCfg()
        step_dt = self.pyb_time_step * max(1, self.simulation_substeps)
        self.reward_shaper = RewardShaper(cfg=self.reward_cfg, dt=step_dt)

        # “成功”判定需要连续成功几帧
        self.success_required_streak = max(1, int(success_streak_threshold)) 
        self.success_streak = 0     # 当前已连续满足成功条件的帧数

        # 控制关节索引配置
        self.arm_joint_indices = [0, 1, 2, 3, 4, 5]     # 机械臂决定控制的关节索引
        self.gripper_joint_indices = []             # 夹爪控制的关节索引
        self.control_joint_indices = self.arm_joint_indices.copy()        # 所有需要控制的关节索引列表
        self.finger_link_names = []       # 夹指 link 名称，用于碰撞检测
        self._finger_link_indices = tuple()                        # 夹指 link 索引缓存

        # 关节电机控制参数（单位：N 或 N·m / 位置增益）
        self.arm_max_force = 180.0                  # 机械臂关节最大力矩 / 力度
        self.gripper_max_force = 120.0              # 夹爪关节最大力矩 / 力度
        self.arm_position_gain = 0.08               # 机械臂位置控制增益
        self.gripper_position_gain = 0.6            # 关节速度控制增益（用于速度限制）
        self.arm_velocity_gain = 1.0                # 机械臂速度控制增益
        self.gripper_velocity_gain = 1.0            # 夹爪速度控制增益
        # 夹爪最大张开/闭合速度（米/秒），用于限制单步目标变化，实现平滑动作
        self.gripper_max_speed = 0.03                # 夹爪最大张开/闭合速度（米/秒）
        self._recompute_motor_control_vectors()        # 预计算电机控制向量


        # 夹爪行程配置（单位：米）
        self.gripper_min_width = 0.0                # 夹爪最小开合宽度
        self.gripper_max_width = 0.04               # 夹爪最大开合宽度
        self.gripper_default_width = self.gripper_min_width         # 夹爪默认开合宽度
        self.gripper_open_width = self.gripper_min_width            # 夹爪完全张开位置
        self.gripper_closed_width = self.gripper_max_width          # 夹爪完全闭合位置
        self.current_gripper_width = self.gripper_default_width     # 当前夹爪开合宽度
        self.gripper_is_closed = False                  # 夹爪当前是否处于闭合状态
        self.gripper_close_distance = 0.01              # 原始版本中统一阈值（这里保留字段）
        # 自动闭合判定阈值：逐轴约束
        self.gripper_close_x_threshold = 0.01   # X 方向 1cm 以内视为对齐
        self.gripper_close_y_threshold = 0.01   # Y 方向 1cm 以内触发闭合
        self.gripper_close_z_threshold = 0.01  # Z 方向 1cm 以内视为对齐
        self.gripper_contact_ok = False         # 标记夹指与目标接触是否“有效”（没有额外误触）
        self.gripper_force_ok = False          # 标记夹指施加在目标上的力是否“有效”（没有过大施力导致滑落等）
        self.hand_base_link_index = None            # 机械臂手部基座 link 索引缓存
        self._link_name_to_index = {}           # 机械臂 link 名称到索引的映射缓存
        self.hand_center_local_offset = np.zeros(3, dtype=np.float32)           # 夹爪中心相对于手部基座的本地偏移

        # 流水线运动参数
        self.conveyor_speed = 0.025  # 皮带线速度 (m/s)，可根据需要调整
        self.conveyor_start_x = -0.5  # 流水线起点 X 坐标（1米长度）
        self.conveyor_end_x = 0.5    # 流水线终点 X 坐标（1米长度）
        self.current_conveyor_pos = self.conveyor_start_x  # 当前流水线上目标的位置
        self.conveyor_y = 0.65  # 流水线固定Y坐标

        # 真实传送带结构参数
        self.conveyor_width = 0.18          # 皮带宽度
        self.conveyor_thickness = 0.04  # 皮带厚度
        self.conveyor_frame_height = 0.12  # 框架抬高高度
        self.roller_radius = 0.025          # 滚筒半径
        self.roller_length = self.conveyor_width * 0.9      # 滚筒长度
        self.roller_count = 4           # 滚筒数量
        self.conveyor_length = self.conveyor_end_x - self.conveyor_start_x          # 传送带长度
        self.belt_slat_count = 12           # 皮带表面视觉条带数量
        self.belt_loop_length = self.conveyor_length            # 皮带循环长度（与传送带长度相同）
        # 根据速度和步长计算一圈需要的步数（用于估计 steps_per_cycle）
        self.steps_per_cycle = max(         
            1,
            int(math.ceil(
                self.conveyor_length /
                (self.conveyor_speed * self.pyb_time_step * self.simulation_substeps)
            ))
        )

        # 根据目标模式动态设置 max_episode_steps:
        # - 移动目标: 需要完整传送带周期让目标从起点到终点
        # - 静态目标: 使用较短的固定值
        if self.moving_target:
            self.max_episode_steps = self.steps_per_cycle
            logger.info(f"移动目标模式: max_episode_steps = {self.max_episode_steps} (传送带完整周期)")
        else:
            self.max_episode_steps = 300
            logger.info(f"静态目标模式: max_episode_steps = {self.max_episode_steps}")

        # 运行时状态缓存
        self.conveyor_height = self.conveyor_thickness  # 将在 init_env 中重算
        self.roller_angle = 0.0         # 滚筒当前旋转角度
        self.rollers = []
        self.roller_positions = []
        self.belt_slats = []
        self.belt_slat_offsets = []
        self.conveyor_body_ids = []
        self.conveyor_collision = False             # 传送带碰撞状态
        self.conveyor_contact_force = 0.0           # 与传送带碰撞时的接触力
        self.last_conveyor_contact = None               # 上一步与传送带接触的对象 ID
        self.conveyor_collision_penalty = 150.0         # 与传送带碰撞的惩罚值
        self.terminate_on_conveyor_collision = True         # 是否因碰撞传送带而终止
        self.table_collision = False                # 桌子碰撞状态
        self.target_collision = False               # 目标物体碰撞状态
        self.self_collision = False                 # 自身碰撞状态

        # 目标历史缓存配置
        self.history_length = 5                 # 历史记录长度
        self.target_velocity_limit = max(0.1, self.conveyor_speed * 2)          # 目标最大速度限制
        self.target_pos_history = deque([], maxlen=self.history_length)         # 目标位置历史
        self.target_vel_history = deque([], maxlen=self.history_length)         # 目标速度历史
        self.target_prev_position = None                        # 目标上一帧位置缓存
        self.target_velocity = np.zeros(3, dtype=np.float32)                # 目标当前速度缓存
        self.target_lift_baseline = None                    # 目标抬升基线位置（用于计算 lift_height）
        self.max_lift_height = 0.0                          # 目标在当前周期内达到的最大抬升高度
        self.target_grasp_library = self._build_target_grasp_library()          # 目标抓取位姿库
        self.current_target_shape = "cylinder_upright"          # 当前目标形状
        self.target_grasp_pose = self._select_target_grasp_pose(self.current_target_shape)          # 当前目标抓取位姿
        self.grasp_cid = None          # 抓取约束 ID
        self.is_grasped = False          # 是否已抓取
        # 设置动作空间（仅包含机械臂关节，夹爪由环境自动控制）
        action_dim = len(self.arm_joint_indices)                        # 动作维度等于机械臂关节数
        low_action = np.full(action_dim, -1.0, dtype=np.float32)            # 每个维度最小值 -1
        high_action = np.full(action_dim, 1.0, dtype=np.float32)            # 每个维度最大值 +1
        self.action_space = spaces.Box(low=low_action, high=high_action, dtype=np.float32)

        # 动态计算观测维度：静态环境不需要目标历史信息
        # 基础维度：夹爪中心位置(3) + 关节角度(6) + 目标位置(3) = 12
        # 注意：到达任务不需要夹爪开合信息，夹爪由环境自动控制
        if self.moving_target:
            # 动态环境：需要目标历史位置和速度来预测运动轨迹
            self.observation_dim = 12 + self.history_length * 6  # 12 + 位置历史(3*5) + 速度历史(3*5) = 42
        else:
            # 静态环境：目标静止，不需要历史信息
            self.observation_dim = 12  # 仅包含当前状态
        
        self.observation_shape = (1, self.observation_dim)              # 观测形状
        self.observation_space = spaces.Box(                    
            low=0.0, high=1.0,
            shape=self.observation_shape,
            dtype=np.float32
        )

        # 初始化pybullet环境
        if gui == False:
            self.p = bullet_client.BulletClient(connection_mode=p.DIRECT)
        else :
            self.p = bullet_client.BulletClient(connection_mode=p.GUI)
        # self.p.setTimeStep(1/240)
        # print(self.p)
            self.p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
            self.p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
            self.p.configureDebugVisualizer(6, 1)  # 碰撞
            
        self.p.setTimeStep(self.pyb_time_step)

        self.p.setGravity(0, 0, -9.81)                  # 设置重力加速度（Z 轴向下）
        self.p.setAdditionalSearchPath(pybullet_data.getDataPath())             

        # 初始化环境
        self.init_env()


    # =========================
    # 环境场景初始化：机械臂 + 桌子 + 传送带 + 目标
    # =========================
    def init_env(self):
        '''
            仿真环境初始化
        '''
        self.conveyor_body_ids = []
        # boxId = self.p.loadURDF("plane.urdf")
        # 创建机械臂
        # urdf_path = os.path.join(PROJECT_ROOT, "fr5_description/urdf/fr5v6.urdf")
        urdf_path = os.path.join(PROJECT_ROOT, "jxb_new/urdf/jxb_new.urdf")
        self.fr5 = self.p.loadURDF(
            urdf_path,
            useFixedBase=True,              # 使用固定底座（不参与动力学）
            basePosition=[0, 0, 0],             # 机械臂基座位置
            baseOrientation=self.p.getQuaternionFromEuler([0, 0, np.pi]),           # 机械臂基座朝向（绕 Z 轴旋转 180 度）
            flags=p.URDF_USE_SELF_COLLISION             # 启用自身碰撞检测
        )

        self.finger_link1_index = None
        self.finger_link2_index = None

        # 末端 link：用 wrist3_link 代替 hand_base_link
        self.hand_base_link_index = self._find_link_index("wrist3_link")
        if self.hand_base_link_index is None:
            raise ValueError("Link 'wrist3_link' not found in loaded URDF")
        self._calibrate_gripper_center_offset()
        # self._disable_internal_gripper_collisions()              # 禁用内部夹爪碰撞

        # 创建桌子
        self.table = self.p.loadURDF(
            "table/table.urdf",
            basePosition=[0, 0.5, -0.63],               # 桌子在世界坐标的位置
            baseOrientation=self.p.getQuaternionFromEuler([0, 0, np.pi/2])          # 桌子朝向（绕 Z 轴旋转 90 度）
        )

        # 创建传送带（真实结构）
        conveyor_length = self.conveyor_end_x - self.conveyor_start_x
        conveyor_center_x = (self.conveyor_start_x + self.conveyor_end_x) / 2
        table_top_z = 0.0  # 桌面高度

        frame_height = self.conveyor_frame_height
        belt_half_thickness = self.conveyor_thickness / 2
        frame_top_z = table_top_z + frame_height
        belt_center_z = frame_top_z + belt_half_thickness
        belt_top_z = belt_center_z + belt_half_thickness

        self.belt_center_z = belt_center_z
        self.belt_top_z = belt_top_z

        # 更新供外部使用的皮带高度（目标中心高度会在目标创建后更新）
        self.conveyor_height = belt_top_z

        # 传送带皮带主体
        belt_collision = self.p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[conveyor_length/2, self.conveyor_width/2, belt_half_thickness]
        )
        belt_visual = self.p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[conveyor_length/2, self.conveyor_width/2, belt_half_thickness],
            rgbaColor=[0.15, 0.15, 0.15, 1]
        )
        self.belt_surface = self.p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=belt_collision,
            baseVisualShapeIndex=belt_visual,
            basePosition=[conveyor_center_x, self.conveyor_y, belt_center_z]
        )
        self.conveyor_body_ids.append(self.belt_surface)

        # 侧向支撑梁
        rail_half_extents = [conveyor_length/2, 0.015, frame_height/2]
        rail_color = [0.3, 0.3, 0.32, 1]
        rail_visual = self.p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=rail_half_extents,
            rgbaColor=rail_color
        )
        rail_collision = self.p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=rail_half_extents
        )
        rail_y_offset = self.conveyor_width/2 + rail_half_extents[1]
        for direction in (-1, 1):
            rail_body = self.p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=rail_collision,
                baseVisualShapeIndex=rail_visual,
                basePosition=[conveyor_center_x, self.conveyor_y + direction * rail_y_offset, table_top_z + frame_height/2]
            )
            self.conveyor_body_ids.append(rail_body)

        # 前后横梁
        beam_half_extents = [0.02, self.conveyor_width/2 + rail_half_extents[1], frame_height/2]
        beam_visual = self.p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=beam_half_extents,
            rgbaColor=rail_color
        )
        beam_collision = self.p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=beam_half_extents
        )
        for x in (self.conveyor_start_x, self.conveyor_end_x):
            beam_body = self.p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=beam_collision,
                baseVisualShapeIndex=beam_visual,
                basePosition=[x, self.conveyor_y, table_top_z + frame_height/2]
            )
            self.conveyor_body_ids.append(beam_body)

        # 支撑腿
        leg_half_extents = [0.02, 0.02, frame_height/2]
        leg_visual = self.p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=leg_half_extents,
            rgbaColor=[0.25, 0.25, 0.27, 1]
        )
        leg_collision = self.p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=leg_half_extents
        )
        leg_x_positions = [self.conveyor_start_x + 0.05, self.conveyor_end_x - 0.05]
        leg_y_offsets = [self.conveyor_width/2 + rail_half_extents[1], -(self.conveyor_width/2 + rail_half_extents[1])]
        for x in leg_x_positions:
            for y_offset in leg_y_offsets:
                leg_body = self.p.createMultiBody(
                    baseMass=0,
                    baseCollisionShapeIndex=leg_collision,
                    baseVisualShapeIndex=leg_visual,
                    basePosition=[x, self.conveyor_y + y_offset, table_top_z + leg_half_extents[2]]
                )
                self.conveyor_body_ids.append(leg_body)

        # 驱动/支撑滚筒
        self.rollers = []
        self.roller_positions = []
        roller_z = table_top_z + frame_height + self.roller_radius
        roller_visual = self.p.createVisualShape(
            shapeType=p.GEOM_CYLINDER,
            radius=self.roller_radius,
            length=self.roller_length,
            rgbaColor=[0.1, 0.1, 0.12, 1]
        )
        roller_collision = self.p.createCollisionShape(
            shapeType=p.GEOM_CYLINDER,
            radius=self.roller_radius,
            height=self.roller_length
        )
        roller_positions = np.linspace(self.conveyor_start_x, self.conveyor_end_x, self.roller_count)
        for x in roller_positions:
            roller_body = self.p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=roller_collision,
                baseVisualShapeIndex=roller_visual,
                basePosition=[x, self.conveyor_y, roller_z],
                baseOrientation=self.p.getQuaternionFromEuler([np.pi/2, 0, 0])
            )
            self.rollers.append(roller_body)
            self.roller_positions.append([x, self.conveyor_y, roller_z])
            self.conveyor_body_ids.append(roller_body)

        # 皮带表面视觉条带用于表现运动
        self.belt_slats = []
        self.belt_slat_offsets = []
        slat_half_extents = [0.015, self.conveyor_width/2, 0.002]
        self.belt_slat_half_height = slat_half_extents[2]
        slat_visual = self.p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=slat_half_extents,
            rgbaColor=[0.9, 0.75, 0.2, 1]
        )
        spacing = conveyor_length / self.belt_slat_count
        for i in range(self.belt_slat_count):
            offset = i * spacing
            x_pos = self.conveyor_start_x + offset
            slat_body = self.p.createMultiBody(
                baseMass=0,
                baseVisualShapeIndex=slat_visual,
                basePosition=[x_pos, self.conveyor_y, belt_top_z + slat_half_extents[2]]
            )
            self.belt_slats.append(slat_body)
            self.belt_slat_offsets.append(offset)

        # 创建目标
        self.target_height = 0.07  # 目标圆柱体高度
        self.target_mass = 0.25    # 目标质量（kg），可根据实际物体调整
        collisionTargetId = self.p.createCollisionShape(
            shapeType=p.GEOM_CYLINDER,
            radius=0.015,           # 圆柱半径
            height=self.target_height
        )
        
         # 决定目标 X 初始位置：根据是否移动目标来选择
        if not self.moving_target:
            # 静态目标：在传送带上随机生成位置（除非明确指定了static_target_pos）
            if self.static_target_pos is not None:
                # 如果指定了静态位置，使用指定位置
                self.current_conveyor_pos = float(self.static_target_pos)
            else:
                # 否则在传送带范围内随机生成（留出边缘安全距离）
                margin = 0.05  # 距离传送带边缘5cm的安全距离
                self.current_conveyor_pos = self.np_random.uniform(
                    self.conveyor_start_x + margin,
                    self.conveyor_end_x - margin
                )
        else:
            # 动态目标：从传送带起点开始往前移动
            self.current_conveyor_pos = self.conveyor_start_x
        
        # 创建目标刚体（只有碰撞形状，无可视化形状默认）
        self.target = self.p.createMultiBody(
            baseMass=self.target_mass,
            baseCollisionShapeIndex=collisionTargetId,
            basePosition=[
                self.current_conveyor_pos,
                self.conveyor_y,
                belt_top_z + self.target_height / 2 + 0.02
            ]
        )

        # 设置目标物体的动力学属性（摩擦、弹性、阻尼等）
        self.p.changeDynamics(
            self.target,
            -1,
            lateralFriction=0.7,            # 侧向摩擦系数
            spinningFriction=0.01,         # 旋转摩擦系数
            rollingFriction=0.01,          # 滚动摩擦系数
            restitution=0.05,                # 恢复系数（0 表示完全非弹性）
            linearDamping=0.02,             # 线性阻尼
            angularDamping=0.08             # 角阻尼    
        )

        # 更新目标中心高度（皮带表面 + 物体高度的一半）
        self.conveyor_height = belt_top_z + self.target_height / 2
        self.target_lift_baseline = float(self.conveyor_height)
        self.max_lift_height = 0.0
        self.target_grasp_pose = self._select_target_grasp_pose(self.current_target_shape)

    def _find_link_index(self, link_name):
        if not link_name:
            return None
        cache = getattr(self, "_link_name_to_index", None)
        if cache is None:
            cache = {}
            self._link_name_to_index = cache
        if link_name in cache:
            return cache[link_name]

        if not hasattr(self, "fr5"):
            return None

        num_joints = self.p.getNumJoints(self.fr5)
        for joint_index in range(num_joints):
            joint_info = self.p.getJointInfo(self.fr5, joint_index)
            child_link_name = joint_info[12].decode("utf-8") if joint_info[12] else ""
            if child_link_name == link_name:
                cache[link_name] = joint_index
                return joint_index
        return None

    def _get_finger_link_indices(self):
        cached = getattr(self, "_finger_link_indices", None)
        if cached is not None:
                return cached

        indices = []
        for link_name in getattr(self, "finger_link_names", []):
            link_index = self._find_link_index(link_name)
            if link_index is None:
                logger.error("Finger link '{}' not found. Please fix 'finger_link_names' to match URDF.", link_name)
            else:
                indices.append(int(link_index))

        if not indices:
            # 不再用关节索引兜底，直接禁用抓取接触判定，防止误判
            logger.error(
                "No valid finger link indices resolved. Grasp contact checks will be disabled "
                "(self.gripper_contact_ok=False, self.gripper_force_ok=False)."
            )
            self._finger_link_indices = tuple()
        else:
            self._finger_link_indices = tuple(indices)

        return self._finger_link_indices

    def _calibrate_gripper_center_offset(self):
        """标定“手心”相对 hand_base_link 的偏移，用于计算抓取中心点。"""
        try:
            link6_state = self.p.getLinkState(self.fr5, 5, computeForwardKinematics=True)
            hand_state = self.p.getLinkState(self.fr5, self.hand_base_link_index, computeForwardKinematics=True)
        except Exception as exc:
            logger.warning("Failed to calibrate gripper center offset: {}", exc)
            self.hand_center_local_offset = np.zeros(3, dtype=np.float32)
            return

        hand_rotation = R.from_quat(hand_state[5])
        hand_position = np.asarray(hand_state[4], dtype=np.float32)
        link6_position = np.asarray(link6_state[0], dtype=np.float32)

        default_relative = np.array([-0.045, 0.045, 0.13], dtype=np.float32)     # 默认手心相对 link6 的位置偏移（沿 Z 轴正方向 15cm）
        reference_center = link6_position + hand_rotation.apply(default_relative)
        delta_world = reference_center - hand_position              # 世界坐标系下：参考点 - 手掌位置 = 偏移向量
        local_offset = hand_rotation.inv().apply(delta_world)

        self.hand_center_local_offset = np.asarray(local_offset, dtype=np.float32)
        if np.linalg.norm(self.hand_center_local_offset) < 1e-6:
            logger.warning("Calibrated gripper center offset near zero; verify URDF geometry or adjust default offset")

    def _recompute_motor_control_vectors(self):
        arm_count = len(self.arm_joint_indices)
        if arm_count:
            self._arm_force_vector = np.full(arm_count, self.arm_max_force, dtype=np.float32)
            self._arm_position_gain_vector = np.full(arm_count, self.arm_position_gain, dtype=np.float32)
            self._arm_velocity_gain_vector = np.full(arm_count, self.arm_velocity_gain, dtype=np.float32)
            self._arm_zero_velocity_vector = np.zeros(arm_count, dtype=np.float32)
        else:
            self._arm_force_vector = np.zeros(0, dtype=np.float32)
            self._arm_position_gain_vector = np.zeros(0, dtype=np.float32)
            self._arm_velocity_gain_vector = np.zeros(0, dtype=np.float32)
            self._arm_zero_velocity_vector = np.zeros(0, dtype=np.float32)

    def _reset_joint_states(self, arm_positions, gripper_positions=None):
        arm_positions = np.asarray(arm_positions, dtype=np.float32).reshape(-1)

        if arm_positions.size != len(self.arm_joint_indices):
            raise ValueError(
                f"Arm reset size mismatch: expected {len(self.arm_joint_indices)}, got {arm_positions.size}"
            )

        for joint_index, value in zip(self.arm_joint_indices, arm_positions):
            self.p.resetJointState(self.fr5, joint_index, float(value), targetVelocity=0.0)

        # 如果没有夹爪关节，直接跳过
        if not self.gripper_joint_indices:
            return
        
        if gripper_positions is None:
            raise ValueError("Gripper positions must be provided when gripper joints exist")

        gripper_positions = np.asarray(gripper_positions, dtype=np.float32).reshape(-1)
        if gripper_positions.size != len(self.gripper_joint_indices):
            raise ValueError(
                f"Gripper reset size mismatch: expected {len(self.gripper_joint_indices)}, got {gripper_positions.size}"
            )

        for joint_index, value in zip(self.gripper_joint_indices, gripper_positions):
            self.p.resetJointState(self.fr5, joint_index, float(value), targetVelocity=0.0)

    def _apply_joint_targets(self, arm_targets, gripper_targets=None):
        """给机械臂 & 夹爪设置位置控制的目标角度/张开度。"""
        arm_targets = np.asarray(arm_targets, dtype=np.float32).reshape(-1)
        if arm_targets.size != len(self.arm_joint_indices):
            raise ValueError(
                f"Arm target size mismatch: expected {len(self.arm_joint_indices)}, "
                f"got {arm_targets.size}"
            )

        if arm_targets.size:
            self.p.setJointMotorControlArray(
                bodyUniqueId=self.fr5,
                jointIndices=self.arm_joint_indices,
                controlMode=p.POSITION_CONTROL,
                targetPositions=arm_targets,
                targetVelocities=self._arm_zero_velocity_vector,
                forces=self._arm_force_vector,
                positionGains=self._arm_position_gain_vector,
                velocityGains=self._arm_velocity_gain_vector
            )

        # 没有夹爪时直接返回
        if not self.gripper_joint_indices:
            return
        
        if gripper_targets is None:
            raise ValueError("Gripper targets must be provided when gripper joints exist")

        gripper_targets = np.asarray(gripper_targets, dtype=np.float32).reshape(-1)
        if gripper_targets.size != len(self.gripper_joint_indices):
            raise ValueError(
                f"Gripper target size mismatch: expected {len(self.gripper_joint_indices)}, "
                f"got {gripper_targets.size}"
            )

        if gripper_targets.size:
            clipped_targets = np.clip(gripper_targets, self.gripper_min_width, self.gripper_max_width)
            for joint_index, target in zip(self.gripper_joint_indices, clipped_targets):
                self.p.setJointMotorControl2(
                    bodyUniqueId=self.fr5,
                    jointIndex=joint_index,
                    controlMode=p.POSITION_CONTROL,
                    targetPosition=float(target),
                    targetVelocity=0.0,
                    force=self.gripper_max_force,
                    positionGain=self.gripper_position_gain,
                    velocityGain=self.gripper_velocity_gain
                )

    def _disable_internal_gripper_collisions(self):
        """关闭夹爪手指之间的自碰撞，避免“自己夹自己”导致不稳定。"""
        finger_indices = list(self._get_finger_link_indices())
        if len(finger_indices) < 2:
            return
        for i in range(len(finger_indices)):
            for j in range(i + 1, len(finger_indices)):
                try:
                    self.p.setCollisionFilterPair(
                        bodyUniqueIdA=self.fr5,
                        bodyUniqueIdB=self.fr5,
                        linkIndexA=finger_indices[i],
                        linkIndexB=finger_indices[j],
                        enableCollision=0
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to disable collision between finger links {} and {}: {}",
                        finger_indices[i],
                        finger_indices[j],
                        exc
                    )

    def update_conveyor_collision_state(self):
        """检测机械臂与传送带的碰撞状态"""
        self.last_conveyor_contact = None
        self.conveyor_contact_force = 0.0
        conveyor_collision = False

        for body_id in self.conveyor_body_ids:
            contacts = self.p.getContactPoints(bodyA=self.fr5, bodyB=body_id)
            if contacts:
                conveyor_collision = True
                self.last_conveyor_contact = contacts
                max_force = max(abs(contact[9]) for contact in contacts if len(contact) > 9)
                if max_force > self.conveyor_contact_force:
                    self.conveyor_contact_force = max_force
                if self.terminate_on_conveyor_collision:
                    break

        self.conveyor_collision = conveyor_collision

    def update_table_and_target_collisions(self):
        """更新机械臂与桌面/目标的碰撞状态。"""
        self.table_collision = bool(self.p.getContactPoints(bodyA=self.fr5, bodyB=self.table))
        target_contacts = self.p.getContactPoints(bodyA=self.fr5, bodyB=self.target)
        self.target_collision = bool(target_contacts)

    def step(self, action):
        '''step'''
        info = {}
        # Execute one time step within the environment
        action = np.asarray(action, dtype=np.float32).flatten()
        expected_action_dim = len(self.arm_joint_indices)
        if action.size != expected_action_dim:
            raise ValueError(f"Expected action dimension {expected_action_dim}, got {action.size}")

        # 初始化关节角度列表
        joint_angles = []

        # 获取每个关节的状态
        for joint_index in self.arm_joint_indices:
            joint_info = self.p.getJointState(self.fr5, joint_index)
            joint_angle = joint_info[0]  # 第一个元素是当前关节角度
            joint_angles.append(joint_angle)

        # 执行动作：机械臂关节增量以角度（度）表示
        arm_action = action[:len(self.arm_joint_indices)]
        Fr5_joint_angles = np.array(joint_angles) + (arm_action / 180.0 * np.pi)

        step_duration = self.pyb_time_step * max(1, self.simulation_substeps)

        # 目标物体当前的基座位置（世界坐标）
        target_base_position = np.array(
            self.p.getBasePositionAndOrientation(self.target)[0],
            dtype=np.float32
        )
        # 当前夹爪“手心”中心的世界坐标
        gripper_center = self._get_gripper_center_position()
        # 夹爪中心相对目标中心的偏移向量（gripper - target）
        delta_center = gripper_center - target_base_position
        # 三维距离（欧氏距离），用于观测和诊断
        gripper_distance = float(np.linalg.norm(delta_center))

        # 各个轴上的绝对偏移：X / Y / Z
        x_delta_abs = float(abs(delta_center[0]))
        y_delta_abs = float(abs(delta_center[1]))
        z_delta = float(abs(delta_center[2]))
        xy_distance = float(np.linalg.norm(delta_center[:2]))

        # 自动闭合判定窗口的阈值（优先使用专门的 axis 阈值，没有就用旧的统一阈值）
        x_threshold = float(getattr(self, "gripper_close_x_threshold", self.gripper_close_distance))
        y_threshold = float(getattr(self, "gripper_close_y_threshold", self.gripper_close_distance))
        z_threshold = float(getattr(self, "gripper_close_z_threshold", self.gripper_close_distance))

        # 判断目标是否落在“可抓取窗口”内（X/Y/Z 都在阈值范围内）
        target_in_grip_window = bool(
            (y_delta_abs <= y_threshold)
            and (x_delta_abs <= x_threshold)
            and (z_delta <= z_threshold)
        )

        # ------- 决定夹爪目标开合宽度（自动闭合/保持/张开） -------
        if getattr(self, "gripper_contact_ok", False) or self.is_grasped:
            # 已经确认夹爪与物体接触良好，或者已经建立约束认为抓住：
            # 此时认为当前宽度就是合适宽度，不再大幅度自动调整
            gripper_target = self.current_gripper_width     # 目标就设成当前宽度
            auto_close_active = False   # 视为自动闭合阶段结束
        else:
            # 还没碰到物体时，按照原始逻辑：进窗口就闭合、否则张开
            if target_in_grip_window:
                # 当目标进入窗口：自动把夹爪闭合到预设的“闭合宽度”
                gripper_target = self.gripper_closed_width
                auto_close_active = True   # 视为自动闭合阶段开始
            else:
                # 目标不在窗口：让夹爪处于“张开宽度”，避免乱撞
                gripper_target = self.gripper_open_width
                auto_close_active = False

        # 夹爪单步最大变化量 = 最大速度 * step_duration
        max_delta = float(self.gripper_max_speed * step_duration)
        if max_delta <= 0.0:
            # 没有速度限制或时间步为 0：直接跳到目标宽度
            next_width = gripper_target
        else:
            # 按照限速做线性逼近，防止顿挫
            delta = gripper_target - self.current_gripper_width
            if abs(delta) > max_delta:
                # 若超出单步最大变化量，就截断到最大步长方向
                delta = math.copysign(max_delta, delta)
            next_width = self.current_gripper_width + delta

        next_width = float(np.clip(next_width, self.gripper_min_width, self.gripper_max_width))
        self.current_gripper_width = next_width
        self.gripper_is_closed = self.current_gripper_width >= (self.gripper_closed_width - 1e-5)
        gripper_targets = np.array([self.current_gripper_width, self.current_gripper_width], dtype=np.float32)

        
        # 下发关节目标：只控制机械臂 6 个关节
        self._apply_joint_targets(Fr5_joint_angles)
        
        # 更新流水线上目标物体与传送带部件的位置
        cycle_completed = False
        time_step = self.pyb_time_step
        simulation_steps = self.simulation_substeps
        effective_speed = self.conveyor_speed if self.moving_target else 0.0
        angular_step = 0.0
        if self.roller_radius > 0 and effective_speed != 0.0:
            angular_step = (effective_speed / self.roller_radius) * time_step

        loops_executed = 0
        prev_target_position = self.target_prev_position.copy() if self.target_prev_position is not None else np.array(self.target_position, dtype=np.float32)
        contact_during_step = False

        for _ in range(simulation_steps):
            loops_executed += 1
            # 目标沿流水线移动
            wrapped = False
            if not self.is_grasped:
                # —— 未抓住：用硬搬运推进目标 —— #
                if self.moving_target:
                    self.current_conveyor_pos += self.conveyor_speed * time_step
                    if self.current_conveyor_pos > self.conveyor_end_x:
                        self.current_conveyor_pos = self.conveyor_start_x
                        cycle_completed = True
                        wrapped = True

                    self.target_position = [self.current_conveyor_pos, self.goaly, self.goalz]
                    self.p.resetBasePositionAndOrientation(
                        self.target,
                        self.target_position,
                        [0, 0, 0, 1]
                    )
                else:
                    pass
            else:
                pass

            # 皮带视觉条带循环
            if self.belt_slats and effective_speed != 0.0:
                for idx, slat_body in enumerate(self.belt_slats):
                    offset = (self.belt_slat_offsets[idx] + effective_speed * time_step) % self.belt_loop_length
                    self.belt_slat_offsets[idx] = offset
                    x_pos = self.conveyor_start_x + offset
                    self.p.resetBasePositionAndOrientation(
                        slat_body,
                        [x_pos, self.conveyor_y, self.belt_top_z + self.belt_slat_half_height],
                        [0, 0, 0, 1]
                    )

            # 滚筒自转
            if self.rollers and angular_step != 0.0:
                self.roller_angle = (self.roller_angle + angular_step) % (2 * np.pi)
                r_align = R.from_euler('x', np.pi/2)
                r_spin = R.from_euler('z', self.roller_angle)
                combined = r_align * r_spin
                quat = combined.as_quat()
                for pos, roller_body in zip(self.roller_positions, self.rollers):
                    self.p.resetBasePositionAndOrientation(roller_body, pos, quat)

            self.p.stepSimulation()

            if wrapped:
                break

        total_time = time_step * max(1, loops_executed)

        current_target_position = np.array(
            self.p.getBasePositionAndOrientation(self.target)[0],
            dtype=np.float32
        )
        self.target_position = current_target_position.copy()
        delta_position = current_target_position - prev_target_position
        if not self.is_grasped:
            conveyor_range = self.conveyor_end_x - self.conveyor_start_x
            if prev_target_position[0] > current_target_position[0] and abs(delta_position[0]) > 0.5 * conveyor_range:
                delta_position[0] = (self.conveyor_end_x - prev_target_position[0]) + (current_target_position[0] - self.conveyor_start_x)
        velocity = delta_position / max(total_time, 1e-6)
        self.target_prev_position = current_target_position
        self.target_velocity = velocity.astype(np.float32)
        self._append_target_history(current_target_position, self.target_velocity)

        # ------- 更新碰撞状态 -------
        self.update_conveyor_collision_state()
        self.update_table_and_target_collisions()

        # ------- 到达任务：成功 & 终止判定（仍在 Env 内定义任务逻辑） -------
        ee_position = self._get_gripper_center_position()
        dist = float(np.linalg.norm(ee_position - self.target_position))

        # 碰撞状态：由前面的 update_* 已经更新好
        collision_happened = (
            self.conveyor_collision
            or getattr(self, "table_collision", False)
            or getattr(self, "self_collision", False)
        )

        # 目标碰撞单独记录，但不当成失败条件
        soft_target_collision = bool(getattr(self, "target_collision", False))

        # 成功阈值从 RewardCfg 里拿，避免 env 里再写一遍常数
        reach_threshold = float(
            getattr(self.reward_cfg, "reach_success_threshold", 0.01)
        )

        if collision_happened:
            self.success = False
            self.terminated = True
        elif dist < reach_threshold:
            self.success = True
            self.terminated = True
        else:
            # 还没成功也没碰撞时，不修改 terminated，由后面的 time-limit 控制截断
            self.success = False

        # if self.step_num % 10 == 0:  # 可选：每 10 步打印一次，避免太多日志
        #     print(f"[DEBUG] dist = {dist:.4f}, success = {self.success}")

        self._cycle_completed = cycle_completed

        # 计算 observation
        self.get_observation()

        # 步数 & 截断控制
        self.step_num += 1
        self.steps_in_cycle = getattr(self, "steps_in_cycle", 0) + 1
        if cycle_completed:
            self._cycle_completed = True
            self.steps_in_cycle = 0
        else:
            self._cycle_completed = False

        self.episode_steps = getattr(self, "episode_steps", 0) + 1
        
        # 截断逻辑:
        # - 移动目标: 完成完整周期时截断，触发reset（目标回起点，机械臂也回初始位置）
        # - 静态目标: 超过步数限制才截断
        # - 碰撞或成功: 已设置terminated,不需要截断
        if not self.terminated:
            if self.moving_target:
                # 移动目标模式: 目标完成完整周期时截断episode
                if self._cycle_completed:
                    # 设置truncated=True，触发episode结束和reset
                    # 这样下一个episode开始时，目标和机械臂都会回到初始位置
                    self.truncated = True
                    info["cycle_completed"] = True
                    info["TimeLimit.truncated"] = True
            else:
                # 静态目标模式: 使用步数限制
                if self.episode_steps >= self.max_episode_steps:
                    self.truncated = True
                    info["TimeLimit.truncated"] = True

        # ------- 组装 diagnostics，并交给 RewardShaper 计算奖励 -------
        diagnostics = {
            "ee_position": ee_position.tolist(),
            "target_position": self.target_position.tolist(),
            "ee_target_distance": dist,
            "reach_threshold": reach_threshold,
            "conveyor_collision": bool(self.conveyor_collision),
            "table_collision": bool(getattr(self, "table_collision", False)),
            "target_collision": bool(getattr(self, "target_collision", False)),
            "self_collision": bool(getattr(self, "self_collision", False)),
            "collision_happened": bool(collision_happened),
            "is_success": bool(self.success),
        }

        # 奖励完全交给 RewardShaper（reward.py）定义
        total_reward, reward_components = self.reward_shaper.compute(
            diagnostics,
            step_idx=self.step_num,
            return_components=True,
        )
        self.reward = float(total_reward)

        # ------- 填充 info：diagnostics + 各子项奖励（给 TensorBoardCallback 用） -------
        info.setdefault("diagnostics", {})
        info["diagnostics"].update(diagnostics)
        info.setdefault("is_success", bool(self.success))
        info["collision_happened"] = bool(collision_happened)
        if collision_happened:
            info["termination_reason"] = "collision"
        elif self.success:
            info["termination_reason"] = "success"
        info["cycle_completed"] = cycle_completed

        # 拆分奖励组件，便于 TensorBoard 可视化
        # distance_reward: 距离相关奖励（dense + proximity）
        # smooth_reward: 速度平滑奖励（减少抖动）
        # success_reward: 成功奖励
        distance_reward = reward_components["dense"] + reward_components["proximity"]
        smooth_reward = reward_components["smooth"]
        success_reward = reward_components["success"]

        info["distance_reward"] = float(distance_reward)
        info["smooth_reward"] = float(smooth_reward)  # 修正：原来错误命名为 pose_reward
        info["success_reward"] = float(success_reward)
        

        return self.observation, self.reward, self.terminated, self.truncated, info

    def reset(self, seed=None, options=None):
        '''重置环境参数'''
        if seed is not None:
            self.seed(seed)
        self.step_num = 0
        self.reward = 0
        self.terminated = False
        self.truncated = False
        self.success = False
        self.success_streak = 0
        self.conveyor_collision = False
        self.conveyor_contact_force = 0.0
        self.last_conveyor_contact = None
        self.gripper_is_closed = False
        self.current_gripper_width = self.gripper_default_width
        self.gripper_contact_ok = False
        self.gripper_force_ok = False
        if getattr(self, "grasp_cid", None) is not None:
            self.p.removeConstraint(self.grasp_cid)
        self.grasp_cid = None
        self.is_grasped = False

        self.episode_steps = 0

        self.reward_shaper.reset()
        self.table_collision = False
        self.target_collision = False
        self.self_collision = False

        # 重新设置机械臂和夹爪的位置
        arm_neutral_deg = [-104.5987542, -114.41967168762541, 122.72755971702233, -173.31973302707402, -110, -94]      # 机械臂各关节的标定中立位置（单位：度）
        # arm_neutral_deg =[ -49.45849125928217, -57.601209583849, -138.394013961943, -164.0052115563118,-49.45849125928217,0]
        neutral_arm = [x * math.pi / 180 for x in arm_neutral_deg]
        self._reset_joint_states(neutral_arm)
        self._apply_joint_targets(neutral_arm)

        # 重新设置目标位置 - 流水线上匀速运动（X轴方向）
        if self.moving_target:
            self.current_conveyor_pos = self.conveyor_start_x
        else:
            # 静态模式：每次reset时随机生成新位置（除非明确指定了static_target_pos）
            if self.static_target_pos is not None:
                # 如果指定了静态位置，使用指定位置
                self.current_conveyor_pos = float(self.static_target_pos)
            else:
                # 否则在传送带范围内随机生成（留出边缘安全距离）
                margin = 0.05  # 距离传送带边缘5cm的安全距离
                self.current_conveyor_pos = self.np_random.uniform(
                    self.conveyor_start_x + margin,
                    self.conveyor_end_x - margin
                )

        self.goalx = self.current_conveyor_pos
        self.goaly = self.conveyor_y  # 使用固定Y坐标
        self.goalz = self.conveyor_height  # 使用固定高度
        self.target_position = [self.goalx, self.goaly, self.goalz]
        self.p.resetBasePositionAndOrientation(self.target, self.target_position, [0, 0, 0, 1])
        self.p.resetBaseVelocity(self.target, [0, 0, 0], [0, 0, 0])
        self.target_lift_baseline = float(self.target_position[2])
        self.max_lift_height = 0.0
        self.target_grasp_pose = self._select_target_grasp_pose(self.current_target_shape)
        self.steps_in_cycle = 0
        self._cycle_completed = False

        initial_position = np.array(self.target_position, dtype=np.float32)
        self.target_prev_position = initial_position.copy()
        self.target_velocity = np.zeros(3, dtype=np.float32)
        self.target_pos_history = deque([initial_position.copy() for _ in range(self.history_length)], maxlen=self.history_length)
        self.target_vel_history = deque([np.zeros(3, dtype=np.float32) for _ in range(self.history_length)], maxlen=self.history_length)

        for _ in range(100):
            self.p.stepSimulation()
            # time.sleep(10./240.)

        self.get_observation()

        infos = {
            'is_success': False,
            'reward': 0,
            'step_num': 0
        }
        return self.observation, infos

    def get_observation(self, add_noise=False):
        """计算observation"""
        gripper_centre_pos, gripper_orientation_quat = self._get_hand_link_pose()
        rotation = R.from_quat(gripper_orientation_quat)

        # --------- 1. 读取机械臂各关节角度，并可选加入噪声 ---------
        joint_angles = []
        for joint_index in self.arm_joint_indices:
            joint_info = self.p.getJointState(self.fr5, joint_index)
            joint_angle = joint_info[0] * 180 / np.pi  # 第一个元素是当前关节角度
            if add_noise:
                joint_angle = self.add_noise(joint_angle, range=0, gaussian=True)
            joint_angles.append(joint_angle)
        # print("joint_angles",str(joint_angles))
        # print("gripper_centre_pos",str(gripper_centre_pos))

         # --------- 2. 计算夹爪朝向（欧拉角）并做归一化 ---------
        # 计算夹爪的朝向
        gripper_orientation = rotation.as_euler('xyz', degrees=True)

        # 计算obs
        joint_angles = np.array(joint_angles, dtype=np.float32)
        obs_joint_angles = ((joint_angles / 180.0) + 1.0) / 2.0
        
        # gripper_centre_pos[0] = self.add_noise(gripper_centre_pos[0],range=0.005,gaussian=True)
        # gripper_centre_pos[1] = self.add_noise(gripper_centre_pos[1],range=0.005,gaussian=True)
        # gripper_centre_pos[2] = self.add_noise(gripper_centre_pos[2],range=0.005,gaussian=True)
        # 将夹爪中心位置归一化：
        obs_gripper_centre_pos = np.array([
            (gripper_centre_pos[0] + 0.922) / 1.844,
            (gripper_centre_pos[1] + 0.922) / 1.844,
            (gripper_centre_pos[2] + 0.5) / 1.0
        ], dtype=np.float32)
        
        # 夹爪欧拉角 gripper_orientation ∈ [-180, 180]，映射到 [0,1]
        obs_gripper_orientation = (np.array([gripper_orientation[0], gripper_orientation[1], gripper_orientation[2]], dtype=np.float32) + 180) / 360

        # --------- 3. 夹爪开合信息（到达任务不需要，已注释） ---------
        # 注意：到达任务不需要夹爪开合信息，夹爪由环境根据距离自动控制
        # gripper_is_closed = 0.0
        # if self.gripper_joint_indices:
        #     positions = [self.p.getJointState(self.fr5, idx)[0] for idx in self.gripper_joint_indices]
        #     if positions:
        #         gripper_mean_width = float(np.mean(positions))
        #         gripper_range = self.gripper_max_width - self.gripper_min_width
        #         if gripper_range > 1e-6:
        #             gripper_is_closed = (gripper_mean_width - self.gripper_min_width) / gripper_range
        #         else:
        #             gripper_is_closed = 0.0
        # obs_gripper_open = float(np.clip(gripper_is_closed, 0.0, 1.0))
        
        # --------- 4. 目标物体当前状态 + 历史轨迹特征 ---------
        self.target_position = np.array(self.p.getBasePositionAndOrientation(self.target)[0])

        # 更新归一化范围以匹配流水线运动范围
        # X: [-0.5, 0.5] (流水线方向，1米长传送带)
        # Y: 固定0.7, Z: 固定在传送带上表面（约0.075）
        # Z归一化：假设范围[0.0, 0.2]映射到[0, 1]
        obs_target_position = self._normalize_target_position(self.target_position)

        # --------- 4. 拼接所有观测特征，得到最终观测向量 ---------
        if self.moving_target:
            # 动态环境：包含目标历史信息以预测运动轨迹
            history_positions = []
            history_velocities = []
            if len(self.target_pos_history) < self.history_length:
                current_pos = np.array(self.target_position, dtype=np.float32)
                zero_velocity = np.zeros(3, dtype=np.float32)
                while len(self.target_pos_history) < self.history_length:
                    self.target_pos_history.append(current_pos.copy())
                    self.target_vel_history.append(zero_velocity.copy())

            for pos in self.target_pos_history:
                history_positions.append(self._normalize_target_position(pos))
            for vel in self.target_vel_history:
                history_velocities.append(self._normalize_target_velocity(vel))

            history_features = np.concatenate(history_positions + history_velocities).astype(np.float32)
            
            observation_vector = np.concatenate((
                obs_gripper_centre_pos,
                obs_joint_angles,
                obs_target_position,
                history_features
            ))
        else:
            # 静态环境：仅包含当前状态，不包含历史信息
            observation_vector = np.concatenate((
                obs_gripper_centre_pos,
                obs_joint_angles,
                obs_target_position
            ))

        flat_observation = observation_vector.astype(np.float32)
        self.observation = flat_observation.reshape(self.observation_shape)
        # self.observation = np.hstack((np.array(joint_angles,dtype=np.float32),target_delta_position[0]),dtype=np.float32)

    def _get_hand_link_pose(self):
        link_index = getattr(self, "hand_base_link_index", None)
        if link_index is None:
            # 用腕部末端 wrist3_link 作为“末端执行器”坐标系
            link_index = self._find_link_index("wrist3_link")
            if link_index is None:
                raise ValueError("Link 'wrist3_link' not found; cannot compute EE pose")
            self.hand_base_link_index = link_index

        link_state = self.p.getLinkState(self.fr5, link_index, computeForwardKinematics=True)
        base_position = np.array(link_state[4], dtype=np.float32)
        orientation = np.array(link_state[5], dtype=np.float32)
        rotation = R.from_quat(orientation)
        local_offset = getattr(self, "hand_center_local_offset", None)
        if local_offset is None:
            local_offset = np.zeros(3, dtype=np.float32)
        adjusted_position = base_position + rotation.apply(np.asarray(local_offset, dtype=np.float32))
        return adjusted_position, orientation

    def _get_mean_gripper_width(self):
        positions = [self.p.getJointState(self.fr5, idx)[0] for idx in self.gripper_joint_indices]
        if not positions:
            return float(self.current_gripper_width)
        return float(np.mean(positions))

    def _update_gripper_success_flags(self):
        finger_indices = set(self._get_finger_link_indices())
        if not finger_indices:
            self.gripper_contact_ok = False
            self.gripper_force_ok = False
            return
        contacts_with_target = self.p.getContactPoints(bodyA=self.fr5, bodyB=self.target)
        gripper_contacts = []
        extraneous_contacts = []
        for contact in contacts_with_target:
            link_index = contact[3]
            if link_index in finger_indices:
                gripper_contacts.append(contact)
            else:
                extraneous_contacts.append(contact)

        table_contacts = self.p.getContactPoints(bodyA=self.fr5, bodyB=self.table)
        table_touch = any(cp[3] not in (0, 1) for cp in table_contacts)
        conveyor_touch = getattr(self, "conveyor_collision", False)

        # gripper_contact_ok：要求
        # 1）确实有“手指”与目标接触；
        # 2）没有多余接触（手指以外的 link 不碰目标）；
        # 3）没有碰桌子；
        # 4）没有碰传送带。
        self.gripper_contact_ok = bool(gripper_contacts) and not extraneous_contacts and not table_touch and not conveyor_touch
        self.table_collision = bool(table_touch)        # 是否与桌子发生碰撞
        self.self_collision = bool(extraneous_contacts)     # 是否发生机械臂自碰撞

         # 计算当前夹爪平均宽度，用来判断“夹紧程度”
        width = self._get_mean_gripper_width()
        opening_span = self.gripper_max_width - self.gripper_min_width
        if opening_span <= 1e-6:
            pos_norm = 0.0
        else:
            pos_norm = (width - self.gripper_min_width) / opening_span
        pos_norm = float(np.clip(pos_norm, 0.0, 1.0))

        # 计算“手心”和“目标中心”的欧氏距离
        distance = self._get_gripper_to_target_distance()
        # gripper_force_ok：认为“抓得稳”的条件
        self.gripper_force_ok = (
            self.gripper_contact_ok
            # and pos_norm >= 0.75
            and distance < 0.04         # 手心与目标中心距离小于 4cm
        )


    def _create_grasp_constraint(self):
        """用一个临时约束把目标绑到手上（手掌/手心 link）"""
        if self.is_grasped or self.grasp_cid is not None:
            return
        # 注意：用“手掌/手心”的 link index
        self.grasp_cid = self.p.createConstraint(
            parentBodyUniqueId=self.fr5,
            parentLinkIndex=self.hand_base_link_index,
            childBodyUniqueId=self.target,
            childLinkIndex=-1,
            jointType=self.p.JOINT_FIXED,      
            jointAxis=[0, 0, 0],
            parentFramePosition=[0, 0, 0],
            childFramePosition=[0, 0, 0],
        )
        self.is_grasped = True
        # 防止残余速度把物体“拽走”
        self.p.resetBaseVelocity(self.target, [0, 0, 0], [0, 0, 0])

    def _release_grasp_constraint(self):
        """解除临时约束，恢复为可被传送带带走"""
        if self.grasp_cid is not None:
            self.p.removeConstraint(self.grasp_cid)
            self.grasp_cid = None
        self.is_grasped = False

    def _get_gripper_center_position(self):
        # 调用 _get_hand_link_pose 拿到“手心位置”和“姿态”（这里只关心位置）
        position, _ = self._get_hand_link_pose()
        return np.array(position, dtype=np.float32)

    def _get_target_lift_height(self):
        """计算目标相对‘基准面’的抬升高度（Z 方向提升量）。"""
        current_position = np.array(self.p.getBasePositionAndOrientation(self.target)[0], dtype=np.float32)
        baseline = getattr(self, "target_lift_baseline", None)
        if baseline is None:
            baseline = float(current_position[2])
            self.target_lift_baseline = baseline
        lift_height = float(current_position[2] - baseline)
        self.max_lift_height = max(getattr(self, "max_lift_height", 0.0), lift_height)
        return lift_height

    def _get_gripper_to_target_distance(self):
        """计算手心到目标中心之间的三维距离。"""
        gripper_center = self._get_gripper_center_position()
        target_position = np.array(self.p.getBasePositionAndOrientation(self.target)[0], dtype=np.float32)
        return float(np.linalg.norm(gripper_center - target_position))

    def _build_target_grasp_library(self):
        library = {
            "cylinder_upright": {
                "target_euler": np.array([90.0, 0.0, 0.0], dtype=np.float32),
                "tolerance": np.array([30.0, 20.0, 20.0], dtype=np.float32),
                "approach_axis": np.array([0.0, 0.0, -1.0], dtype=np.float32)
            },
            "box_top_grasp": {
                "target_euler": np.array([90.0, 0.0, 0.0], dtype=np.float32),
                "tolerance": np.array([25.0, 15.0, 15.0], dtype=np.float32),
                "approach_axis": np.array([0.0, 0.0, -1.0], dtype=np.float32)
            },
            "box_side_grasp": {
                "target_euler": np.array([90.0, 0.0, 90.0], dtype=np.float32),
                "tolerance": np.array([20.0, 15.0, 15.0], dtype=np.float32),
                "approach_axis": np.array([1.0, 0.0, 0.0], dtype=np.float32)
            }
        }
        return library

    def _select_target_grasp_pose(self, shape_key):
        library = getattr(self, "target_grasp_library", None)
        if library is None:
            library = self._build_target_grasp_library()
        pose_cfg = library.get(shape_key)
        if pose_cfg is None:
            raise KeyError(f"Unknown target shape '{shape_key}' for grasp pose selection")
        return {
            "target_euler": np.asarray(pose_cfg["target_euler"], dtype=np.float32),
            "tolerance": np.asarray(pose_cfg.get("tolerance", np.array([90.0, 45.0, 45.0])), dtype=np.float32),
            "approach_axis": np.asarray(pose_cfg.get("approach_axis", np.array([0.0, 0.0, -1.0])), dtype=np.float32)
        }

    def configure_target_shape(self, shape_key):
        pose = self._select_target_grasp_pose(shape_key)
        self.current_target_shape = shape_key
        self.target_grasp_pose = pose

    def _append_target_history(self, position, velocity):
        """把当前目标的位置和速度写入历史队列（用于观测和奖励）。"""
        if self.target_pos_history.maxlen != self.history_length:
            self.target_pos_history = deque(self.target_pos_history, maxlen=self.history_length)
        if self.target_vel_history.maxlen != self.history_length:
            self.target_vel_history = deque(self.target_vel_history, maxlen=self.history_length)

        self.target_pos_history.append(position.astype(np.float32))
        self.target_vel_history.append(velocity.astype(np.float32))

    def _normalize_scalar(self, value, min_val, max_val):
        if max_val - min_val <= 0:
            return 0.5
        return np.clip((value - min_val) / (max_val - min_val), 0.0, 1.0)

    def _normalize_target_position(self, position):
        position = np.asarray(position, dtype=np.float32)
        x_norm = self._normalize_scalar(position[0], self.conveyor_start_x, self.conveyor_end_x)
        y_norm = self._normalize_scalar(position[1], self.conveyor_y - 0.1, self.conveyor_y + 0.1)
        z_norm = self._normalize_scalar(position[2], 0.0, 0.2)
        return np.array([x_norm, y_norm, z_norm], dtype=np.float32)

    def _normalize_target_velocity(self, velocity):
        velocity = np.asarray(velocity, dtype=np.float32)
        limit = max(self.target_velocity_limit, 1e-3)
        clipped = np.clip(velocity, -limit, limit)
        return ((clipped + limit) / (2 * limit)).astype(np.float32)

    def _map_gripper_action_to_target(self, action_value):
        fraction = (action_value + 1.0) * 0.5
        fraction = np.clip(fraction, 0.0, 1.0)
        return float(self.gripper_min_width + fraction * (self.gripper_max_width - self.gripper_min_width))



    def render(self):
        '''设置观察角度'''
        self.p.resetDebugVisualizerCamera(
            cameraDistance=1.0, cameraYaw=90, cameraPitch=-7.6, cameraTargetPosition=[0.39, 0.45, 0.42])
    
    def close(self):
        self.p.disconnect()

    def add_noise(self, angle, range, gaussian=False):
        '''添加噪声'''
        if gaussian:
            angle += np.clip(self.np_random.normal(0, 1) * range, -1, 1)
        else:
            angle += self.np_random.uniform(-5, 5)
        return angle

    def seed(self, seed=None):
        self.np_random, final_seed = seeding.np_random(seed)
        if final_seed is None or not (0 <= final_seed < 2**32):
            final_seed = np.random.randint(0, 2**32)
        random.seed(final_seed)
        np.random.seed(final_seed)
        self.seed_value = final_seed
        return [final_seed]
    
    def get_info_diagnostics(self):
        """获取当前状态的诊断信息，用于HER包装器"""
        ee_position = self._get_gripper_center_position()
        dist = float(np.linalg.norm(ee_position - self.target_position))
    
        return {
            "ee_position": ee_position.tolist(),
            "target_position": self.target_position.tolist(),
            "ee_target_distance": dist,
            "conveyor_collision": bool(self.conveyor_collision),
            "table_collision": bool(self.table_collision),
            "target_collision": bool(self.target_collision),
            "self_collision": bool(self.self_collision),
            "collision_happened": bool(
                self.conveyor_collision or 
                self.table_collision or 
                self.self_collision
            ),
            "is_success": bool(self.success),
        }

if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env 
    Env = FR5_Env(gui=True)
    Env.reset()
    check_env(Env, warn=True)
    # for i in range(100):
    #         Env.p.stepSimulation()
    #         time.sleep(1./240.) 
    Env.render()
    print("test going")
    time.sleep(10)
    # observation, reward, terminated, truncated, info = Env.step([0, 0, 0, 0, 0, 0, 1])
    # print(reward)
    time.sleep(100)
