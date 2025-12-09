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
    """到达任务奖励配置（进度奖励版 - 修正后）
    
    核心思想：
    1. 只奖励距离减少（进步），不奖励停留
    2. 接近奖励仅在首次进入时给予，避免徘徊刷分
    3. 成功奖励远大于其他奖励之和，明确优化目标
    """
    
    # 距离减少奖励：奖励让距离变小的行为 (Potential-based)
    # 每减少1cm距离，获得+1分奖励
    # 优化：降低权重从100到20，减少梯度波动，避免模型过于保守
    w_distance_reduction: float = 20.0  # 从 100.0 降为 20.0
    
    # 距离增加惩罚：惩罚让距离变大的行为
    # 优化：从-20降低到-0.5，大幅减少远离惩罚，让模型敢于探索
    w_distance_increase: float = -0.5   # 从 -20.0 降为 -0.5
    
    # 接近奖励阈值和奖励值（分层递进，仅首次进入时给予）
    # 优化：大幅增强接近奖励，从5/10/20提升到20/50/100，激励探索
    proximity_threshold_1: float = 0.05  # 5cm
    proximity_bonus_1: float = 20.0      # 从 5.0 提升到 20.0
    proximity_threshold_2: float = 0.03  # 3cm
    proximity_bonus_2: float = 50.0      # 从 10.0 提升到 50.0
    proximity_threshold_3: float = 0.02  # 2cm
    proximity_bonus_3: float = 100.0     # 从 20.0 提升到 100.0

    # 成功奖励（远大于所有其他奖励之和）
    # 优化分析：过程奖励约55分(距离50+接近35-时间30)。
    # 若成功奖励1000，比例失调(18:1)，易导致梯度淹没和暴力策略。
    # 调整为200，比例约4:1，既突出目标又保持数值稳定。
    bonus_success: float = 200.0       # 成功奖励

    # 惩罚项
    # 配合成功奖励下调，碰撞惩罚设为-50（抵消所有过程收益），足够警示。
    penalty_collision: float = -50.0    # 碰撞惩罚
    penalty_time: float = -0.2           # 时间惩罚

    # 成功阈值
    reach_success_threshold: float = 0.02  # 2cm判定成功


class RewardShaper:
    """
    到达任务奖励计算器（进度奖励版）
    """
    def __init__(self, cfg: Optional[RewardCfg] = None, dt: float = 0.04):
        self.cfg = cfg or RewardCfg()
        self.dt = float(dt)
        # 内部状态（跨步）
        self._prev_distance: Optional[float] = None  # 记录上一步的距离
        self._entered_zones: set = set()  # 记录已进入的接近区域

    def reset(self):
        self._prev_distance = None
        self._entered_zones.clear()

    def compute(
        self,
        diagnostics: Dict[str, Any],
        step_idx: int = 0,
        return_components: bool = False,
    ):
        cfg = self.cfg

        # ------- 取诊断量 -------
        dist = float(diagnostics.get("ee_target_distance", 0.0))
        is_success = bool(diagnostics.get("is_success", False))

        # 1）真正危险的碰撞
        hard_collision = bool(
            diagnostics.get("conveyor_collision", False)
            or diagnostics.get("table_collision", False)
            or diagnostics.get("self_collision", False)
        )           

        # 2）和目标物体的接触
        target_collision = bool(diagnostics.get("target_collision", False))


        # ------- 1) 距离减少奖励 (Potential-based) -------
        # 核心逻辑：r = w * (d_prev - d_curr)
        # 这样保证了总奖励只与起点和终点有关，消除了循环刷分的可能性
        # 优化：使用不同的权重处理接近和远离
        if self._prev_distance is not None:
            distance_reduction = self._prev_distance - dist
            if distance_reduction > 0:
                # 接近：使用正常权重
                r_distance = cfg.w_distance_reduction * distance_reduction
            else:
                # 远离：使用较弱的惩罚权重
                r_distance = cfg.w_distance_increase * distance_reduction  # 注意：distance_reduction为负，所以结果为正惩罚
        else:
            r_distance = 0.0
        
        # 记录当前距离供下一步使用
        self._prev_distance = dist

        # ------- 2) 接近奖励（仅首次进入时给予）-------
        r_proximity = 0.0
        # 从最近的区域开始检查
        if dist < cfg.proximity_threshold_3 and 3 not in self._entered_zones:
            r_proximity = cfg.proximity_bonus_3
            self._entered_zones.update({1, 2, 3}) # 标记所有外层区域也已进入
        elif dist < cfg.proximity_threshold_2 and 2 not in self._entered_zones:
            r_proximity = cfg.proximity_bonus_2
            self._entered_zones.update({1, 2})
        elif dist < cfg.proximity_threshold_1 and 1 not in self._entered_zones:
            r_proximity = cfg.proximity_bonus_1
            self._entered_zones.add(1)

        # ------- 3) 碰撞惩罚 -------
        if hard_collision:
            r_collision = cfg.penalty_collision
        elif target_collision:
            r_collision = -5.0
        else:
            r_collision = 0.0
            
        # ------- 4) 时间惩罚 -------
        r_time = cfg.penalty_time

        # ------- 5) 成功奖励 -------
        r_success = cfg.bonus_success if is_success else 0.0

        # 总奖励
        total_reward = r_distance + r_proximity + r_collision + r_time + r_success

        if not return_components:
            return float(total_reward)

        components = {
            "distance": float(r_distance),
            "proximity": float(r_proximity),
            "collision": float(r_collision),
            "time": float(r_time),
            "success": float(r_success),
        }
        return float(total_reward), components