#!/bin/bash
# 基线SAC训练脚本（不使用HER和DRB）

echo "=========================================="
echo "启动基线SAC训练"
echo "配置："
echo "  - 算法: SAC (Soft Actor-Critic)"
echo "  - ReplayBuffer: 标准 ReplayBuffer"
echo "  - HER: 禁用"
echo "  - DRB: 禁用"
echo "  - 目标: 静态目标"
echo "=========================================="

cd "$(dirname "$0")"

python3 FR_Gym/Fr5_train.py \
    --static-target \
    --timesteps 0 \
    --seed 42

echo ""
echo "=========================================="
echo "训练启动完成！"
echo "查看训练进度："
echo "  tensorboard --logdir logs/SAC/"
echo "=========================================="
