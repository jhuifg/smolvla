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
    """到达任务奖励配置（进度奖励版）
    
    核心思想：
    1. 只奖励距离减少（进步），不奖励停留
    2. 接近奖励仅在首次进入时给予，避免徘徊刷分
    3. 成功奖励远大于其他奖励之和，明确优化目标
    """
    
    # 距离减少奖励：奖励让距离变小的行为
    # 每减少1cm距离，获得+1分奖励
    w_distance_reduction: float = 100.0  # 距离减少权重（100 = 1cm减少获得1分）
    
    # 接近奖励阈值和奖励值（分层递进，仅首次进入时给予）
    proximity_threshold_1: float = 0.05  # 5cm
    proximity_bonus_1: float = 5.0       # 首次进入5cm区域
    proximity_threshold_2: float = 0.03  # 3cm
    proximity_bonus_2: float = 10.0      # 首次进入3cm区域
    proximity_threshold_3: float = 0.02  # 2cm
    proximity_bonus_3: float = 20.0      # 首次进入2cm区域（接近成功阈值）

    # 成功奖励（远大于所有其他奖励之和）
    bonus_success: float = 1000         # 成功奖励，确保成功策略占主导

    # 惩罚项
    penalty_collision: float = -100.0    # 碰撞惩罚
    penalty_time: float = -0.2           # 时间惩罚（每步-0.2，鼓励高效完成）
    penalty_distance_increase: float = -2.0  # 距离增大惩罚系数

    # 成功阈值
    reach_success_threshold: float = 0.02  # 2cm判定成功


class RewardShaper:
    """
    到达任务奖励计算器（进度奖励版）
    
    奖励结构：r = r_distance + r_proximity + r_collision + r_time + r_success
    - r_distance: 距离减少奖励（只奖励进步，减少1cm=+1分，增大有惩罚）
    - r_proximity: 分层接近奖励（仅首次进入时给予，避免徘徊刷分）
    - r_collision: 碰撞惩罚（-100）
    - r_time: 时间惩罚（-0.2/step，鼓励快速完成）
    - r_success: 成功奖励（+1000）
    
    典型奖励范围：
    - 成功策略（150步）：
      距离减少(0.5→0.01m) = +49
      接近奖励(首次进入) = +35
      时间惩罚(150步) = -30
      成功奖励 = +1000
      总计 ≈ +1,054分 ✅
    
    - 徘徊策略（300步）：
      靠近到0.03m = +47
      首次进入奖励 = +15
      徘徊无进步(200步) = 0
      时间惩罚(300步) = -60
      总计 ≈ +2分 ❌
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


        # ------- 1) 距离减少奖励（核心改进：只奖励进步）-------
        # 每减少1cm获得+1分，增大则有惩罚
        if self._prev_distance is not None:
            distance_reduction = self._prev_distance - dist  # 正值=靠近，负值=远离
            if distance_reduction > 0:
                # 靠近目标：正奖励
                r_distance = cfg.w_distance_reduction * distance_reduction
            else:
                # 远离目标：惩罚
                r_distance = cfg.penalty_distance_increase * distance_reduction
        else:
            # 第一步没有参考，奖励为0
            r_distance = 0.0
        
        # 记录当前距离供下一步使用
        self._prev_distance = dist

        # ------- 2) 接近奖励（仅首次进入时给予）-------
        r_proximity = 0.0
        # 从最近的区域开始检查（避免跳过中间区域）
        if dist < cfg.proximity_threshold_3 and 3 not in self._entered_zones:
            # 首次进入2cm区域
            r_proximity = cfg.proximity_bonus_3
            self._entered_zones.add(3)
            # 同时标记已进入外层区域
            self._entered_zones.add(1)
            self._entered_zones.add(2)
        elif dist < cfg.proximity_threshold_2 and 2 not in self._entered_zones:
            # 首次进入3cm区域
            r_proximity = cfg.proximity_bonus_2
            self._entered_zones.add(2)
            self._entered_zones.add(1)
        elif dist < cfg.proximity_threshold_1 and 1 not in self._entered_zones:
            # 首次进入5cm区域
            r_proximity = cfg.proximity_bonus_1
            self._entered_zones.add(1)

        # ------- 3) 碰撞惩罚 -------
        if hard_collision:
            r_collision = cfg.penalty_collision  # -100
        elif target_collision:
            # 和目标接触不算大错，允许轻微接触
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