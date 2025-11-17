import gymnasium as gym
import numpy as np
from gymnasium import spaces
import math
from scipy.spatial.transform import Rotation as R
from loguru import logger
import random
from interval import Interval

LIFT_SUCCESS_DELTA = 0.03     # 目标物体需要抬升的最小高度 (m)
SUCCESS_STREAK = 4            # 连续满足距离阈值的步数
CLOSENESS_SCALE = 12.0        # 绝对距离项转换为正奖励的尺度
PROGRESS_RATIO_SCALE = 8.0    # 比例进步奖励的尺度
PROGRESS_RATIO_CLIP = 1.0     # 比例进步奖励的截断范围
POSE_SCALE = 0.05             # 姿态奖励缩放（全程启用，权重较小）
AXIS_ALIGNMENT_WEIGHT = 0.35  # 姿态奖励中轴向对齐占比
SUCCESS_BONUS = 150.0         # 成功奖励（+终止）
PENALTY_TABLE = -60.0         # 硬失败：碰桌子
PENALTY_CONVEYOR = -80.0      # 硬失败：碰传送带
PENALTY_TOUCH_SOFT = -10.0     # 软失败：触碰目标/夹爪—前期不终止
MIN_REF_DISTANCE = 0.05       # 参考距离下限，避免除零
EARLY_COLLISION_STEPS = 30    # 早期碰撞窗口
EARLY_COLLISION_MULTIPLIER = 2.0
DISTANCE_REF_DECAY = 0.9      # distance_reference 指数滑动因子
NEAR_BONUS_DISTANCE = 0.1    # 近距离奖励阈值（5 cm）
NEAR_BONUS_SCALE = 4.0        # 近距离额外奖励尺度
TOUCH_PENALTY_DECAY = 0.9     # 接触惩罚缩放的指数滑动因子
STEP_COST = 0.05              # 每步固定成本，鼓励尽快完成
FAILED_CYCLE_PENALTY = 60.0   # 跑完一圈未成功时的失败终止惩罚


def _angle_diff_deg(current, target):
    current = np.asarray(current, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    diff = current - target
    diff = (diff + 180.0) % 360.0 - 180.0
    return diff

def reset_success_counters(self):
    # 在 env.reset() 时调用
    self.success = False
    self.success_streak = 0
    self.distance_last = None
    self.distance_reference = None
    self.touch_penalty_scale = 1.0
    self.target_lift_baseline = None
    self.max_lift_height = 0.0
    # 前半程放宽接触（例如按训练步数或回合数切换）
    self.strict_contact_termination = getattr(self, "strict_contact_termination", False)
    self._phi_last = None

def judge_success(self, lift_height, success_delta=LIFT_SUCCESS_DELTA):
    """成功判定（放宽版）

    训练前期：暂时只看抬升高度 + 连续步数，忽略夹爪接触质量，
    方便先学会“托起目标”。后期如需严格判定，可再加回 gripper_ok/contact_ok。"""

    if lift_height >= success_delta:
        self.success_streak += 1
    else:
        self.success_streak = 0

    self.success = (self.success_streak >= SUCCESS_STREAK)

def get_distance(self):
    gripper_centre_pos, _ = self._get_hand_link_pose()
    self.target_position = np.array(self.p.getBasePositionAndOrientation(self.target)[0])
    distance = np.linalg.norm(gripper_centre_pos - self.target_position)
    return float(distance)

def get_target_lift_height(self):
    current_position = np.array(self.p.getBasePositionAndOrientation(self.target)[0])
    baseline = getattr(self, "target_lift_baseline", None)
    if baseline is None:
        baseline = float(current_position[2])
        self.target_lift_baseline = baseline

    lift_height = float(current_position[2] - baseline)
    self.max_lift_height = max(getattr(self, "max_lift_height", 0.0), lift_height)
    return lift_height

def cal_pose_reward(self):
    # 目标姿态：保持手爪朝下，允许适度偏差
    _, gripper_orientation = self._get_hand_link_pose()
    rotation = R.from_quat(gripper_orientation)
    eul = np.asarray(rotation.as_euler('xyz', degrees=True), dtype=np.float32)

    pose_cfg = getattr(self, "target_grasp_pose", {})
    target_euler = np.asarray(pose_cfg.get("target_euler", np.array([-90.0, 0.0, 0.0], dtype=np.float32)), dtype=np.float32)
    tolerance = np.asarray(pose_cfg.get("tolerance", np.array([90.0, 45.0, 45.0], dtype=np.float32)), dtype=np.float32)
    approach_axis = np.asarray(pose_cfg.get("approach_axis", np.array([0.0, 0.0, -1.0], dtype=np.float32)), dtype=np.float32)

    tolerance = np.maximum(tolerance, 1e-3)
    error = np.abs(_angle_diff_deg(eul, target_euler))
    normalized_error = error / tolerance
    orientation_score = 1.0 - np.clip(np.linalg.norm(normalized_error) / math.sqrt(3.0), 0.0, 1.0)

    desired_axis = approach_axis.astype(np.float32)
    if np.linalg.norm(desired_axis) < 1e-6:
        desired_axis = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    desired_axis = desired_axis / np.linalg.norm(desired_axis)
    local_approach_axis = rotation.apply(np.array([0.0, 0.0, -1.0], dtype=np.float32))
    axis_alignment = float(max(0.0, np.dot(local_approach_axis, desired_axis)))

    orientation_weight = 1.0 - AXIS_ALIGNMENT_WEIGHT
    pose_reward = orientation_weight * orientation_score + AXIS_ALIGNMENT_WEIGHT * axis_alignment

    self.pose_orientation_score = float(orientation_score)
    self.pose_axis_alignment = float(axis_alignment)
    return float(POSE_SCALE * pose_reward)

def cal_contact_flags(self):
    try:
        finger_indices = set(self._get_finger_link_indices())
    except AttributeError:
        finger_indices = set(getattr(self, "gripper_joint_indices", []))

    target_contact_points = self.p.getContactPoints(bodyA=self.fr5, bodyB=self.target)
    table_contact_points = self.p.getContactPoints(bodyA=self.fr5, bodyB=self.table)
    conveyor_contact = getattr(self, "conveyor_collision", False)

    gripper_contact = False
    other_contact = False
    target_contact = False

    for cp in target_contact_points:
        link_index = cp[3]
        if link_index in finger_indices:
            gripper_contact = True
        elif not gripper_contact:
            target_contact = True

    for cp in table_contact_points:
        link_index = cp[3]
        if link_index not in (0, 1):
            other_contact = True

    return gripper_contact, target_contact, other_contact, conveyor_contact

def cal_success_reward_sac(self, distance):
    """
    SAC 友好的事件奖励/终止逻辑：
    - 成功：+SUCCESS_BONUS 并终止（依据目标抬升高度）
    - 硬失败（桌/传送带）：负奖励并终止
    - 软失败（触碰目标/夹爪）：小罚分，不终止（若 strict_contact_termination=False）
    - Episode 循环终止由环境在物体完成单圈时负责
    """
    success_reward = 0.0
    self.terminated = False

    ref = self.distance_reference if self.distance_reference is not None else distance
    target_scale = np.clip(ref / NEAR_BONUS_DISTANCE, 0.0, 1.0)
    current_scale = getattr(self, "touch_penalty_scale", 1.0)
    current_scale = TOUCH_PENALTY_DECAY * current_scale + (1.0 - TOUCH_PENALTY_DECAY) * target_scale
    self.touch_penalty_scale = float(current_scale)

    gripper_contact, target_contact, other_contact, conveyor_contact = cal_contact_flags(self)

    # 成功（带停留判定）
    if self.success:
        success_reward += SUCCESS_BONUS
        self.terminated = True
        return success_reward

    # 硬失败：桌子/传送带
    if other_contact:
        penalty = PENALTY_TABLE
        if self.step_num < EARLY_COLLISION_STEPS:
            penalty *= EARLY_COLLISION_MULTIPLIER
        self.terminated = True
        return penalty
    if conveyor_contact:
        penalty = PENALTY_CONVEYOR
        if self.step_num < EARLY_COLLISION_STEPS:
            penalty *= EARLY_COLLISION_MULTIPLIER
        self.terminated = True
        return penalty

    # 软失败：触碰目标/夹爪（前期不终止，后期可切换为终止）
    if (gripper_contact or target_contact):
        if getattr(self, "strict_contact_termination", False):
            self.terminated = True
        success_reward += PENALTY_TOUCH_SOFT * self.touch_penalty_scale

    return success_reward

# def cal_dense_distance_reward(self, distance):
#     """
#     正向稠密奖励：
#     - 距离越小，closeness 越高，奖励越大
#     - 进步按比例计算，抑制不同距离尺度下的奖励不均衡
#     """
#     if self.distance_reference is None:
#         self.distance_reference = max(distance, MIN_REF_DISTANCE)
#     else:
#         target_ref = max(distance, MIN_REF_DISTANCE)
#         self.distance_reference = (
#             DISTANCE_REF_DECAY * self.distance_reference
#             + (1.0 - DISTANCE_REF_DECAY) * target_ref
#         )
#
#     r_abs = CLOSENESS_SCALE * float(np.exp(-distance / 0.02))
#
#     if self.distance_last is None:
#         r_prog = 0.0
#     else:
#         delta = self.distance_last - distance
#         denom = max(self.distance_last, MIN_REF_DISTANCE)
#         progress_ratio = delta / denom
#         r_prog = np.clip(progress_ratio * PROGRESS_RATIO_SCALE, -PROGRESS_RATIO_CLIP, PROGRESS_RATIO_CLIP)
#
#     near_bonus = 0.0
#     if distance < NEAR_BONUS_DISTANCE:
#         proximity = (NEAR_BONUS_DISTANCE - distance) / NEAR_BONUS_DISTANCE
#         near_bonus = NEAR_BONUS_SCALE * (proximity ** 2)
#
#     self.distance_last = distance
#     return float(r_abs + r_prog + near_bonus)

def cal_dense_distance_reward(self, distance):
    # 参考量更新
    if self.distance_reference is None:
        self.distance_reference = max(distance, MIN_REF_DISTANCE)
    else:
        target_ref = max(distance, MIN_REF_DISTANCE)
        self.distance_reference = (
            DISTANCE_REF_DECAY * self.distance_reference
            + (1.0 - DISTANCE_REF_DECAY) * target_ref
        )

    # 潜在函数差分：避免驻留刷分
    phi = float(np.exp(-distance / 0.02))
    if getattr(self, "_phi_last", None) is None:
        r_abs = 0.0
    else:
        r_abs = CLOSENESS_SCALE * (phi - self._phi_last)
    self._phi_last = phi

    # 比例进步项：在远距离时有效，近距离自动减弱
    if self.distance_last is None:
        r_prog = 0.0
    else:
        delta = self.distance_last - distance
        denom = max(self.distance_last, MIN_REF_DISTANCE)
        progress_ratio = delta / denom
        dist_gate = np.clip(distance / NEAR_BONUS_DISTANCE, 0.0, 1.0)  # 近距离→0
        r_prog = dist_gate * np.clip(progress_ratio * PROGRESS_RATIO_SCALE,
                                     -PROGRESS_RATIO_CLIP, PROGRESS_RATIO_CLIP)

    # 近距额外奖励：仅在“进一步靠近”时给
    near_bonus = 0.0
    if distance < NEAR_BONUS_DISTANCE and self.distance_last is not None:
        if distance < self.distance_last:
            proximity = (NEAR_BONUS_DISTANCE - distance) / NEAR_BONUS_DISTANCE
            near_bonus = NEAR_BONUS_SCALE * (proximity ** 2)

    self.distance_last = distance
    return float(r_abs + r_prog + near_bonus)

def grasp_reward(self):
    """主奖励函数"""
    info = {}
    total_reward = 0.0

    distance = get_distance(self)
    lift_height = get_target_lift_height(self)
    judge_success(self, lift_height)

    # 事件/终止奖励（小量级）
    success_reward = cal_success_reward_sac(self, distance)

    # 稠密距离奖励（主信号）
    distance_reward = cal_dense_distance_reward(self, distance)

    # 小姿态奖励（辅信号，整个轨迹全程启用）
    pose_reward = cal_pose_reward(self)

    total_reward = success_reward + distance_reward + pose_reward
    total_reward -= STEP_COST

    # 一圈结束但未成功：视作一次明确的失败终止事件
    failed_cycle_penalty = 0.0
    if getattr(self, "_cycle_completed", False) and not self.success:
        failed_cycle_penalty = FAILED_CYCLE_PENALTY
        total_reward -= failed_cycle_penalty
        self.terminated = True
    
    # —— 输出信息 —— #
    self.reward = float(total_reward)
    info['reward'] = self.reward
    info['is_success'] = bool(self.success)
    info['step_num'] = int(self.step_num)
    info['success_reward'] = float(success_reward)
    info['success_bonus'] = (SUCCESS_BONUS if self.success else 0.0)
    info['distance_reward'] = float(distance_reward)
    info['pose_reward'] = float(pose_reward)
    info['pose_orientation_score'] = float(getattr(self, 'pose_orientation_score', 0.0))
    info['pose_axis_alignment'] = float(getattr(self, 'pose_axis_alignment', 0.0))
    info['contact_soft_penalty'] = float(PENALTY_TOUCH_SOFT)  # 若发生触碰会体现在总奖励中
    info['conveyor_collision'] = bool(getattr(self, "conveyor_collision", False))
    info['touch_penalty_scale'] = float(getattr(self, "touch_penalty_scale", 1.0))
    info['lift_height'] = float(lift_height)
    info['lift_baseline'] = float(getattr(self, "target_lift_baseline", 0.0))
    info['max_lift_height'] = float(getattr(self, "max_lift_height", lift_height))
    info['target_shape'] = str(getattr(self, "current_target_shape", ""))

    info['failed_cycle_penalty'] = float(failed_cycle_penalty)

    pose_cfg = getattr(self, "target_grasp_pose", None)
    if pose_cfg is not None:
        info['target_grasp_euler'] = np.asarray(pose_cfg.get("target_euler"), dtype=np.float32).tolist()
        info['target_grasp_tolerance'] = np.asarray(pose_cfg.get("tolerance"), dtype=np.float32).tolist()
        info['target_grasp_axis'] = np.asarray(pose_cfg.get("approach_axis"), dtype=np.float32).tolist()

    return total_reward, info