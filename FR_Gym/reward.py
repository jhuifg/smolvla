# reward.py
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class RewardCfg:
    # Dense term: r_dense = - w_dis * distance
    w_dis: float = 5.0

    # Sparse terms: r_sparse = r_v + r_g + r_c + r_t + r_s
    bonus_grasp: float = 3.0            # 抓取事件奖励
    bonus_stable_grasp: float = 0.3     # 抓取后每步稳定奖励
    penalty_collision: float = -2.0     # 碰撞惩罚
    penalty_time: float = -0.005        # 每步时间惩罚
    bonus_velocity_smooth: float = 0.05 # 速度平滑奖励

    # 触发阈值
    lift_success_height: float = 0.02
    min_contact_to_grasp: bool = True   # 抓取事件是否要求 contact_ok&force_ok


class RewardShaper:
    """
    论文风格：r = r_dense + (r_v + r_g + r_c + r_t + r_s)
    依赖 env 的 diagnostics 字段（见 Fr5_env.py 中的 info['diagnostics']）。
    """
    def __init__(self, cfg: Optional[RewardCfg] = None, dt: float = 0.04):
        self.cfg = cfg or RewardCfg()
        self.dt = float(dt)
        # 内部状态（跨步）
        self._prev_is_grasped: bool = False
        self._prev_ee_pos: Optional[np.ndarray] = None
        self._prev_ee_vel: float = 0.0

    def reset(self):
        self._prev_is_grasped = False
        self._prev_ee_pos = None
        self._prev_ee_vel = 0.0

    def compute(self, diagnostics: Dict[str, Any], step_idx: int = 0) -> float:
        cfg = self.cfg

        # ------- 取诊断量（若无则默认）-------
        dist = float(diagnostics.get("gripper_center_distance", 0.0))     # 夹爪中心→目标距离
        is_grasped = bool(diagnostics.get("is_grasped", False))
        lift_h = float(diagnostics.get("lift_height", 0.0))
        contact_ok = bool(diagnostics.get("gripper_contact_ok", False))
        force_ok = bool(diagnostics.get("gripper_force_ok", False))

        any_collision = bool(
            diagnostics.get("conveyor_collision", False)
            or diagnostics.get("table_collision", False)
            or diagnostics.get("self_collision", False)
        )

        # ------- 1) Dense 距离奖励 -------
        r_dense = - cfg.w_dis * dist

        # ------- 2) Sparse -------
        r_v = 0.0     # 速度平滑奖励
        r_g = 0.0     # 抓取事件奖励（首次 is_grasped=True）
        r_c = 0.0     # 碰撞惩罚
        r_t = cfg.penalty_time
        r_s = 0.0     # 抓住并达到抬升阈值时的维持奖励

        # 速度平滑：惩罚加速度 → 转正奖励（越平滑越高）
        ee_pos = diagnostics.get("ee_position")  # 期望: [x,y,z]
        if ee_pos is not None:
            ee_pos = np.asarray(ee_pos, dtype=float)
            if self._prev_ee_pos is not None:
                vel = np.linalg.norm(ee_pos - self._prev_ee_pos) / max(self.dt, 1e-3)
                acc = abs(vel - self._prev_ee_vel) / max(self.dt, 1e-3)
                r_v = cfg.bonus_velocity_smooth * (1.0 / (1.0 + acc))
                self._prev_ee_vel = vel
            self._prev_ee_pos = ee_pos

        # 抓取事件奖励：从未抓住→抓住
        just_grasped = (not self._prev_is_grasped) and is_grasped
        if just_grasped:
            if (not cfg.min_contact_to_grasp) or (contact_ok and force_ok):
                r_g += cfg.bonus_grasp

        # 碰撞惩罚
        if any_collision:
            r_c += cfg.penalty_collision

        # 稳定保持奖励：抓住且抬升>阈值
        if is_grasped and (lift_h >= cfg.lift_success_height):
            r_s += cfg.bonus_stable_grasp

        # 记录状态
        self._prev_is_grasped = is_grasped

        r_sparse = r_v + r_g + r_c + r_t + r_s
        return float(r_dense + r_sparse)
