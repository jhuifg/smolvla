"""
测试 lerobot 导入是否正常
"""

import sys

print("=" * 60)
print("测试 lerobot 导入")
print("=" * 60)

# 测试1: 基础导入
print("\n测试1: 导入 lerobot")
try:
    import lerobot
    print(f"✓ lerobot 版本: {lerobot.__version__}")
except Exception as e:
    print(f"✗ 失败: {e}")
    sys.exit(1)

# 测试2: 导入 SmolVLA 配置
print("\n测试2: 导入 SmolVLAConfig")
try:
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    print("✓ SmolVLAConfig 导入成功")
except Exception as e:
    print(f"✗ 失败: {e}")
    sys.exit(1)

# 测试3: 导入 SmolVLA 策略
print("\n测试3: 导入 SmolVLAPolicy")
try:
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    print("✓ SmolVLAPolicy 导入成功")
except Exception as e:
    print(f"✗ 失败: {e}")
    sys.exit(1)

# 测试4: 从 HuggingFace 加载模型配置
print("\n测试4: 加载模型配置")
try:
    config = SmolVLAConfig.from_pretrained("lerobot/smolvla_base")
    print(f"✓ 配置加载成功")
    print(f"  输入特征: {config.input_features}")
    print(f"  输出特征: {config.output_features}")
except Exception as e:
    print(f"✗ 失败: {e}")
    print("  提示: 可能需要网络连接或模型不存在")

print("\n" + "=" * 60)
print("所有测试完成!")
print("=" * 60)
