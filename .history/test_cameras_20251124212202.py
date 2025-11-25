"""
测试三个摄像头视角并保存图像
"""
import sys
from pathlib import Path

# 添加 FR_Gym 到路径
sys.path.insert(0, str(Path(__file__).parent / "FR_Gym"))

from smolvla_adapter import make_smolvla_env
import cv2
import numpy as np

print("=" * 60)
print("测试三个摄像头视角")
print("=" * 60)

# 创建环境
env = make_smolvla_env(gui=True, moving_target=False)
obs, _ = env.reset()

print("\n获取摄像头图像...")

# 保存三个摄像头的图像
for cam_name in ["camera1", "camera2", "camera3"]:
    img = obs[cam_name]
    print(f"\n{cam_name}:")
    print(f"  - 形状: {img.shape}")
    print(f"  - 数据类型: {img.dtype}")
    print(f"  - 像素范围: [{img.min()}, {img.max()}]")
    
    # 保存图像
    filename = f"{cam_name}_view.png"
    cv2.imwrite(filename, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print(f"  - 已保存到: {filename}")

print("\n" + "=" * 60)
print("✓ 所有摄像头图像已保存到当前目录")
print("  - camera1_view.png (顶部俯视)")
print("  - camera2_view.png (腕部摄像头)")
print("  - camera3_view.png (侧面视角)")
print("=" * 60)

# 创建合并视图
print("\n创建合并视图...")
h, w = obs["camera1"].shape[:2]

# 创建一个大画布，横向排列三个图像
combined = np.zeros((h, w * 3, 3), dtype=np.uint8)
combined[:, :w] = obs["camera1"]
combined[:, w:2*w] = obs["camera2"]
combined[:, 2*w:3*w] = obs["camera3"]

# 添加文字标签
font = cv2.FONT_HERSHEY_SIMPLEX
cv2.putText(combined, "Camera1 (Top)", (10, 30), font, 0.7, (255, 255, 255), 2)
cv2.putText(combined, "Camera2 (Wrist)", (w + 10, 30), font, 0.7, (255, 255, 255), 2)
cv2.putText(combined, "Camera3 (Side)", (2*w + 10, 30), font, 0.7, (255, 255, 255), 2)

cv2.imwrite("all_cameras_combined.png", cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
print("✓ 合并视图已保存到: all_cameras_combined.png")

env.close()
print("\n测试完成!")
