#!/usr/bin/env python3
"""
简单的相机视角验证脚本
"""

import sys
import os
import cv2
import numpy as np

# 添加路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "FR_Gym"))

try:
    from smolvla_adapter import make_smolvla_env
    print("✓ 成功导入 smolvla_adapter")
except ImportError as e:
    print(f"✗ 导入失败: {e}")
    sys.exit(1)

def main():
    print("创建 SmolVLA 环境...")
    try:
        env = make_smolvla_env(gui=True, moving_target=False)
        print("✓ 环境创建成功")
    except Exception as e:
        print(f"✗ 环境创建失败: {e}")
        return

    print("重置环境...")
    try:
        obs, info = env.reset()
        print("✓ 环境重置成功")
    except Exception as e:
        print(f"✗ 环境重置失败: {e}")
        env.close()
        return

    print("检查观测数据...")
    camera_names = ["camera1", "camera2", "camera3"]
    for cam_name in camera_names:
        if cam_name in obs:
            img = obs[cam_name]
            print(f"✓ {cam_name}: 形状={img.shape}, 类型={img.dtype}, 范围=[{img.min()}, {img.max()}]")
        else:
            print(f"✗ {cam_name}: 未找到")

    print("\n保存相机图像...")
    os.makedirs("camera_test_images", exist_ok=True)

    for cam_name in camera_names:
        if cam_name in obs:
            img = obs[cam_name]
            filename = f"camera_test_images/{cam_name}.png"
            cv2.imwrite(filename, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            print(f"✓ 保存 {filename}")

    print("\n使用 OpenCV 显示图像...")
    for cam_name in camera_names:
        if cam_name in obs:
            img = obs[cam_name]
            cv2.imshow(f"{cam_name} - 相机视角验证", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    print("按任意键关闭窗口...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    env.close()
    print("✓ 测试完成")

if __name__ == "__main__":
    main()</content>
<parameter name="filePath">/home/mortal/RLshiyan/smolvla/camera_test.py