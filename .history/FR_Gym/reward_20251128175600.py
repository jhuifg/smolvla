# reward.py
"""
到达任务（Reach Task）奖励模块

任务目标：控制机械臂末端执行器到达目标物体位置
成功条件：夹爪中心与目标物体距离小于1cm
"""
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class RewardCfg:
    """到达任务奖励配置"""
    
    # Dense term: r_dense = - w_dis * distance
    w_dis: float = 2.0                 # 距离惩罚权重（越大惩罚越强）

    # 接近奖励阈值和奖励值
    proximity_threshold_1: float = 0.05  # 5cm
    proximity_bonus_1: float = 2.0
    proximity_threshold_2: float = 0.03  # 3cm
    proximity_bonus_2: float = 4.0
    proximity_threshold_3: float = 0.02  # 2cm
    proximity_bonus_3: float = 8.0
    proximity_threshold_4: float = 0.01  # 1cm（成功阈值）
    proximity_bonus_4: float = 16.0

    # 成功奖励
    bonus_success: float = 100.0         # 到达成功奖励

    # 惩罚项
    penalty_collision: float = -50.0     # 碰撞惩罚
    penalty_time: float = -0.001         # 每步时间惩罚（鼓励快速到达）

    # 速度平滑奖励
    bonus_velocity_smooth: float = 0.02 # 速度平滑奖励（减少抖动）

    # 成功阈值
    reach_success_threshold: float = 0.01  # 到达成功距离阈值（1cm）


class RewardShaper:
    """
    到达任务奖励计算器
    
    奖励结构：r = r_dense + r_proximity + r_smooth + r_collision + r_time + r_success
    - r_dense: 距离惩罚（越近越好）
    - r_proximity: 接近奖励（分层，越近奖励越多）
    - r_smooth: 速度平滑奖励（减少抖动）
    - r_collision: 碰撞惩罚
    - r_time: 时间惩罚（鼓励快速完成）
    - r_success: 成功奖励（到达目标时）
    """
    def __init__(self, cfg: Optional[RewardCfg] = None, dt: float = 0.04):
        self.cfg = cfg or RewardCfg()
        self.dt = float(dt)
        # 内部状态（跨步）
        self._prev_ee_pos: Optional[np.ndarray] = None
        self._prev_ee_vel: float = 0.0

    def reset(self):
        self._prev_ee_pos = None
        self._prev_ee_vel = 0.0

    def compute(
        self,
        diagnostics: Dict[str, Any],
        step_idx: int = 0,
        return_components: bool = False,
    ):
        cfg = self.cfg

        # ------- 取诊断量 -------
        dist = float(diagnostics.get("ee_target_distance", 0.0))  # 末端执行器→目标距离
        is_success = bool(diagnostics.get("is_success", False))

        # 1）真正危险的碰撞：桌子 / 传送带 / 自碰
        hard_collision = bool(
            diagnostics.get("conveyor_collision", False)
            or diagnostics.get("table_collision", False)
            or diagnostics.get("self_collision", False)
        )           

        # 2）和目标物体的接触：不再算灾难事件
        target_collision = bool(diagnostics.get("target_collision", False))

        any_collision = bool(
            diagnostics.get("conveyor_collision", False)
            or diagnostics.get("table_collision", False)
            or diagnostics.get("target_collision", False)
            or diagnostics.get("self_collision", False)
        )

        # ------- 1) Dense 距离奖励（越近越好）-------
        r_dense = -cfg.w_dis * dist

        # ------- 2) 接近奖励（分层）-------
        r_proximity = 0.0
        if dist < cfg.proximity_threshold_1:  # 5cm
            r_proximity = cfg.proximity_bonus_1
        if dist < cfg.proximity_threshold_2:  # 3cm
            r_proximity = cfg.proximity_bonus_2
        if dist < cfg.proximity_threshold_3:  # 2cm
            r_proximity = cfg.proximity_bonus_3
        if dist < cfg.proximity_threshold_4:  # 1cm
            r_proximity = cfg.proximity_bonus_4

        # ------- 3) 速度平滑奖励 -------
        r_smooth = 0.0
        ee_pos = diagnostics.get("ee_position")
        if ee_pos is not None:
            ee_pos = np.asarray(ee_pos, dtype=float)
            if self._prev_ee_pos is not None:
                vel = np.linalg.norm(ee_pos - self._prev_ee_pos) / max(self.dt, 1e-3)
                acc = abs(vel - self._prev_ee_vel) / max(self.dt, 1e-3)
                r_smooth = cfg.bonus_velocity_smooth * (1.0 / (1.0 + acc))
                self._prev_ee_vel = vel
            self._prev_ee_pos = ee_pos

        # ------- 4) 碰撞惩罚 -------
        r_collision = cfg.penalty_collision if any_collision else 0.0

        # ------- 5) 时间惩罚 -------
        r_time = cfg.penalty_time

        # ------- 6) 成功奖励 -------
        r_success = cfg.bonus_success if is_success else 0.0

        total_reward = r_dense + r_proximity + r_smooth + r_collision + r_time + r_success

        if not return_components:
            return float(total_reward)

        components = {
            "dense": float(r_dense),
            "proximity": float(r_proximity),
            "smooth": float(r_smooth),
            "collision": float(r_collision),
            "time": float(r_time),
            "success": float(r_success),
        }
        return float(total_reward), components