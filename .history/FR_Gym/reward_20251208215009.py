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
    """到达任务奖励配置（优化版）"""
    
    # Dense距离奖励：使用指数衰减，让奖励始终为正且更平滑
    # r_dense = w_dis * exp(-k * distance) - baseline
    # 优化建议：降低 scale，扩大吸引范围，避免过早进入负奖励区
    w_dis: float = 2.0                 # 距离奖励权重
    distance_scale: float = 2.0        # 从 5.0 降为 2.0，扩大正向梯度的范围

    # 接近奖励阈值和奖励值（分层递进）
    proximity_threshold_1: float = 0.05  # 5cm
    proximity_bonus_1: float = 0.1       # 基础接近奖励
    proximity_threshold_2: float = 0.04  # 4cm
    proximity_bonus_2: float = 0.2      # 继续接近
    proximity_threshold_3: float = 0.03  # 3cm
    proximity_bonus_3: float = 0.5      # 更接近目标
    proximity_threshold_4: float = 0.02  # 2cm（成功阈值）
    proximity_bonus_4: float = 1.0      # 最高接近奖励

    # 成功奖励
    bonus_success: float = 1000         # 提高成功奖励，强化成功信号

    # 惩罚项
    penalty_collision: float = -100.0    # 提高碰撞惩罚，避免危险行为
    penalty_time: float = -0.2           # 提高时间惩罚，鼓励高效完成

    # 速度平滑奖励
    bonus_velocity_smooth: float = 0.1   # 提高平滑奖励，减少抖动

    # 成功阈值（与最高接近奖励阈值一致）
    reach_success_threshold: float = 0.02  # 2cm判定成功，与proximity_threshold_4一致


class RewardShaper:
    """
    到达任务奖励计算器（优化版）
    
    奖励结构：r = r_dense + r_proximity + r_smooth + r_collision + r_time + r_success
    - r_dense: 指数距离奖励（越近奖励越高，范围：-1 ~ +3）
    - r_proximity: 分层接近奖励（5/10/20/40，越近越高）
    - r_smooth: 速度平滑奖励（0~0.1，鼓励平滑运动）
    - r_collision: 碰撞惩罚（-100）
    - r_time: 时间惩罚（-0.1/step，鼓励快速完成）
    - r_success: 成功奖励（+200）
    
    典型奖励范围：
    - 远离目标（0.5m）：约 -0.2 - 0.1×300 = -30
    - 接近目标（0.05m）：约 +2 + 5 - 0.1×100 = -3 ~ +7
    - 成功到达：约 +3 + 40 + 200 = +243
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


        # ------- 1) Dense 距离奖励（指数衰减，更平滑）-------
        # 使用指数函数：r = w * exp(-k * d) - baseline
        # 距离0m → +3分，距离0.1m → +1.8分，距离0.5m → -0.2分
        r_dense = cfg.w_dis * np.exp(-cfg.distance_scale * dist) - 1.0

        # ------- 2) 接近奖励（分层递进）-------
        r_proximity = 0.0
        if dist < cfg.proximity_threshold_1:  # 5cm
            r_proximity = cfg.proximity_bonus_1
        if dist < cfg.proximity_threshold_2:  # 4cm
            r_proximity = cfg.proximity_bonus_2
        if dist < cfg.proximity_threshold_3:  # 3cm
            r_proximity = cfg.proximity_bonus_3
        if dist < cfg.proximity_threshold_4:  # 2cm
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
        if hard_collision:
            r_collision = cfg.penalty_collision      # 例如 -50
        elif target_collision:
            # 和目标接触不给大罚，先设成 -2，有需要再微调
            r_collision = -20
        else:
            r_collision = 0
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