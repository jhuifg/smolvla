#!/bin/bash
# 继续训练脚本 - 从上次中断的地方继续训练

echo "=========================================="
echo "FR5 继续训练工具"
echo "=========================================="
echo ""

# 检查是否提供了模型路径
if [ $# -eq 0 ]; then
    echo "用法: $0 <模型路径> [起始episode]"
    echo ""
    echo "示例:"
    echo "  $0 FR5_Reinforcement-learning/models/PPO/1022-143520/PPO-run-eposide50 50"
    echo "  $0 checkpoints/PPO/1022-143520/fr5_model_100000_steps 100"
    echo ""
    echo "提示: 查找最新的模型文件:"
    echo "  ls -lt FR5_Reinforcement-learning/models/PPO/*/PPO-run-eposide* | head -5"
    echo "  ls -lt FR5_Reinforcement-learning/checkpoints/PPO/*/fr5_model* | head -5"
    exit 1
fi

MODEL_PATH="$1"
START_EPISODE="${2:-0}"

# 检查模型文件是否存在
if [ ! -f "${MODEL_PATH}.zip" ]; then
    echo "错误: 模型文件不存在: ${MODEL_PATH}.zip"
    echo ""
    echo "可用的模型:"
    echo "--- 最新的episode模型 ---"
    find FR5_Reinforcement-learning/models/PPO -name "PPO-run-eposide*.zip" 2>/dev/null | sort -V | tail -5
    echo ""
    echo "--- 最新的checkpoint模型 ---"
    find FR5_Reinforcement-learning/checkpoints/PPO -name "fr5_model*.zip" 2>/dev/null | sort -V | tail -5
    exit 1
fi

echo "模型路径: ${MODEL_PATH}.zip"
echo "起始Episode: ${START_EPISODE}"
echo ""
echo "开始继续训练..."
echo "=========================================="
echo ""

# 运行训练
python FR_Gym/Fr5_train.py \
    --resume "${MODEL_PATH}" \
    --start_episode ${START_EPISODE}
