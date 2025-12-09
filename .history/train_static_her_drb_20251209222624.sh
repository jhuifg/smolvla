#!/bin/bash

# 静态环境 + HER + DRB 训练脚本
# 使用方法: bash train_static_her_drb.sh

# 配置参数
SEED=42
TIMESTEPS=0  # 0表示使用默认的episode-based训练
HER_GOAL_SELECTION="future"
HER_N_SAMPLED_GOAL=8
HER_DISTANCE_THRESHOLD=0.02
HER_LIFT_TARGET=0.0
STATIC_TARGET_POS=0.0  # 静态目标在传送带中心位置

echo "========================================"
echo "开始静态环境 HER+DRB 训练"
echo "========================================"
echo "配置信息:"
echo "  - 环境模式: 静态目标"
echo "  - 目标位置: X=${STATIC_TARGET_POS}m"
echo "  - HER: 启用"
echo "  - DRB: 启用"
echo "  - HER策略: ${HER_GOAL_SELECTION}"
echo "  - HER采样数: ${HER_N_SAMPLED_GOAL}"
echo "  - 成功阈值: ${HER_DISTANCE_THRESHOLD}m"
echo "  - 随机种子: ${SEED}"
echo "========================================"

# 运行训练
python3 FR_Gym/Fr5_train.py \
    --use_her \
    --use_drb \
    --static-target \
    --static-target-pos ${STATIC_TARGET_POS} \
    --her_goal_selection ${HER_GOAL_SELECTION} \
    --her_n_sampled_goal ${HER_N_SAMPLED_GOAL} \
    --her_distance_threshold ${HER_DISTANCE_THRESHOLD} \
    --her_lift_target ${HER_LIFT_TARGET} \
    --seed ${SEED} \
    --timesteps ${TIMESTEPS}

echo "========================================"
echo "训练完成或中断"
echo "========================================"
