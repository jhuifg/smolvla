#!/bin/bash
# 在静态环境下使用HER+DRB训练

# 使用说明：
# 1. 从头训练：bash train_her_drb.sh
# 2. 恢复训练：bash train_her_drb.sh logs/SAC/1209-124853/best_model.zip

# 配置
RESUME_PATH="${1:-}"  # 第一个参数为恢复路径，可选

# 基础命令
CMD="python3 FR_Gym/Fr5_train.py"

# 启用HER和DRB
CMD="$CMD --use-her --use-drb"

# 静态目标
CMD="$CMD --static-target"

# HER参数（针对到达任务优化）
CMD="$CMD --her-goal-selection future"
CMD="$CMD --her-n-sampled-goal 4"
CMD="$CMD --her-distance-threshold 0.02"
CMD="$CMD --her-lift-target 0.0"

# 如果提供了恢复路径
if [ -n "$RESUME_PATH" ]; then
    echo "从模型恢复训练: $RESUME_PATH"
    CMD="$CMD --resume_path $RESUME_PATH"
else
    echo "从头开始训练（HER+DRB）"
fi

# 显示完整命令
echo "执行命令："
echo "$CMD"
echo ""
echo "=" | tr '=' '='{1..60}
echo ""

# 执行训练
$CMD
