#!/bin/bash
# 可视化训练结果的便捷脚本

# 设置默认参数
LOGS_DIR="checkpoints/PPO"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=========================================="
echo "FR5 训练结果可视化工具"
echo "=========================================="
echo ""

# 检查是否安装了matplotlib
python -c "import matplotlib" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "错误: 未安装 matplotlib"
    echo "请运行: pip install matplotlib"
    exit 1
fi

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --logs-dir)
            LOGS_DIR="$2"
            shift 2
            ;;
        --show)
            SHOW_FLAG="--show"
            shift
            ;;
        --help|-h)
            echo "用法: $0 [选项]"
            echo ""
            echo "选项:"
            echo "  --logs-dir DIR    指定日志目录 (默认: checkpoints/PPO)"
            echo "  --show            显示图表而不是保存"
            echo "  --help, -h        显示此帮助信息"
            echo ""
            echo "示例:"
            echo "  $0                              # 使用默认日志目录"
            echo "  $0 --logs-dir logs/custom       # 指定自定义日志目录"
            echo "  $0 --show                       # 显示图表"
            exit 0
            ;;
        *)
            echo "未知选项: $1"
            echo "使用 --help 查看帮助"
            exit 1
            ;;
    esac
done

# 检查日志目录是否存在
if [ ! -d "$LOGS_DIR" ]; then
    echo "错误: 日志目录不存在: $LOGS_DIR"
    exit 1
fi

# 查找训练历史文件
HISTORY_FILE=$(find "$LOGS_DIR" -name "training_history.json" -type f 2>/dev/null | head -n 1)

if [ -z "$HISTORY_FILE" ]; then
    echo "错误: 在 $LOGS_DIR 中未找到 training_history.json 文件"
    echo "请确保训练已经运行并生成了历史数据"
    exit 1
fi

echo "找到训练历史文件: $HISTORY_FILE"
echo ""

# 运行绘图脚本
echo "正在生成训练曲线..."
python "$SCRIPT_DIR/FR_Gym/plot_training_results.py" --history "$HISTORY_FILE" $SHOW_FLAG

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "可视化完成!"
    echo "=========================================="
    if [ -z "$SHOW_FLAG" ]; then
        SAVE_DIR=$(dirname "$HISTORY_FILE")
        echo "图表已保存到: $SAVE_DIR/training_results.png"
        echo "报告已保存到: $SAVE_DIR/training_report.txt"
    fi
else
    echo ""
    echo "错误: 生成训练曲线失败"
    exit 1
fi
