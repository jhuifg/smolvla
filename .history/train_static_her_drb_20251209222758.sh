#!/bin/bash

# 确保脚本在错误时停止
set -e

# 获取当前时间作为运行ID
RUN_ID=$(date +"%m%d-%H%M%S")
LOG_DIR="logs/SAC/${RUN_ID}_static_her_drb"
MODEL_DIR="models/SAC/${RUN_ID}_static_her_drb"

echo "Starting training with Static Target, HER, and DRB..."
echo "Log directory: ${LOG_DIR}"
echo "Model directory: ${MODEL_DIR}"

# 运行训练脚本
# --static-target: 禁用传送带移动
# --use_her: 启用 Hindsight Experience Replay
# --use_drb: 启用 Dual Replay Buffer
# --her_n_sampled_goal 4: 每个真实 transition 生成 4 个虚拟 goal
# --her_goal_selection future: 使用 future 策略
python3 FR_Gym/Fr5_train.py \
    --static-target \
    --use_her \
    --use_drb \
    --her_n_sampled_goal 4 \
    --her_goal_selection future \
    --logs_dir "${LOG_DIR}" \
    --models_dir "${MODEL_DIR}" \
    --checkpoints "checkpoints/SAC/${RUN_ID}_static_her_drb" \
    --timesteps 2000000

echo "Training finished."
