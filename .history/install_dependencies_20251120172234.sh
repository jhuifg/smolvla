#!/bin/bash

# SmolVLA 环境设置脚本
# 用于安装所有必需的依赖

echo "======================================================"
echo "SmolVLA + FR5 环境安装脚本"
echo "======================================================"

# 检查是否在 smolvla 环境中
if [ "$CONDA_DEFAULT_ENV" != "smolvla" ]; then
    echo ""
    echo "❌ 错误: 请先激活 smolvla 环境"
    echo ""
    echo "运行以下命令:"
    echo "  conda activate smolvla"
    echo "  bash install_dependencies.sh"
    echo ""
    exit 1
fi

echo ""
echo "当前环境: $CONDA_DEFAULT_ENV ✓"
echo ""

# 1. 安装基础依赖
echo "------------------------------------------------------"
echo "步骤 1: 安装基础依赖"
echo "------------------------------------------------------"

pip install gymnasium pybullet scipy loguru

if [ $? -eq 0 ]; then
    echo "✓ 基础依赖安装成功"
else
    echo "✗ 基础依赖安装失败"
    exit 1
fi

# 2. 安装 lerobot
echo ""
echo "------------------------------------------------------"
echo "步骤 2: 安装 lerobot"
echo "------------------------------------------------------"

# 检查 lerobot 仓库是否存在
if [ -d "/home/mortal/lerobot" ]; then
    echo "检测到 lerobot 仓库: /home/mortal/lerobot"
    cd /home/mortal/lerobot
    
    # 从源码安装
    echo "从源码安装 lerobot..."
    pip install -e .
    
    if [ $? -eq 0 ]; then
        echo "✓ lerobot 安装成功"
    else
        echo "✗ lerobot 安装失败"
        exit 1
    fi
else
    echo "❌ 未找到 lerobot 仓库"
    echo ""
    echo "请运行以下命令克隆 lerobot:"
    echo "  cd /home/mortal"
    echo "  git clone https://github.com/huggingface/lerobot.git"
    echo "  cd lerobot"
    echo "  pip install -e ."
    exit 1
fi

# 3. 验证安装
echo ""
echo "------------------------------------------------------"
echo "步骤 3: 验证安装"
echo "------------------------------------------------------"

cd /home/mortal/RLshiyan/smolvla

python3 test_import.py

if [ $? -eq 0 ]; then
    echo ""
    echo "======================================================"
    echo "✓ 所有依赖安装成功!"
    echo "======================================================"
    echo ""
    echo "您现在可以运行:"
    echo "  cd /home/mortal/RLshiyan/smolvla/FR_Gym"
    echo "  python3 smolvla_adapter.py"
    echo ""
    echo "或:"
    echo "  cd /home/mortal/RLshiyan/smolvla"
    echo "  python3 test_smolvla_fr5.py"
    echo ""
else
    echo ""
    echo "======================================================"
    echo "✗ 验证失败,请检查错误信息"
    echo "======================================================"
    exit 1
fi
