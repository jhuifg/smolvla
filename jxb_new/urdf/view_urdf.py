import os
import sys
import time
import math

import pybullet as p
import pybullet_data


def main(urdf_path: str):
    # 把相对路径转为绝对路径，方便从任何目录运行
    urdf_path = os.path.abspath(urdf_path)
    if not os.path.exists(urdf_path):
        print(f"[Error] URDF file not found: {urdf_path}")
        sys.exit(1)

    # 连接到 GUI
    physics_client = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())

    # 设置基础环境：重力 + 地面
    p.setGravity(0, 0, -9.81)
    plane_id = p.loadURDF("plane.urdf")

    # 加载 URDF 模型
    print(f"[Info] Loading URDF: {urdf_path}")
    robot_id = p.loadURDF(
        urdf_path,
        basePosition=[0, 0, 0.1],   # 模型初始位置
        baseOrientation=[0, 0, 0, 1],
        useFixedBase=True           # 如果是机器人底座固定，设为 True
    )

    # 打印关节信息，方便你调试
    num_joints = p.getNumJoints(robot_id)
    print(f"[Info] Number of joints: {num_joints}")
    for j in range(num_joints):
        info = p.getJointInfo(robot_id, j)
        name = info[1].decode("utf-8")
        joint_type = info[2]
        print(f"  joint {j}: name={name}, type={joint_type}")

    # 设置相机位置，让模型在视野中
    # yaw / pitch / distance 可以自己调
    p.resetDebugVisualizerCamera(
        cameraDistance=1.5,     # 相机距离模型中心
        cameraYaw=45,           # 左右旋转角度
        cameraPitch=-30,        # 上下俯仰角度（负数往下看）
        cameraTargetPosition=[0, 0, 0.5],  # 看向的目标点
    )

    # 主循环：不断刷新画面
    t = 0.0
    while p.isConnected():
        # 如果你想让某些关节动起来，可以在这里加简单动画
        # 示例：让第 0 号关节做一个简单的正弦摆动（如果存在）
        if num_joints > 0:
            target_pos = 0.5 * math.sin(t)
            p.setJointMotorControl2(
                bodyUniqueId=robot_id,
                jointIndex=0,
                controlMode=p.POSITION_CONTROL,
                targetPosition=target_pos,
                force=2.0,
            )

        p.stepSimulation()
        time.sleep(1.0 / 240.0)
        t += 1.0 / 240.0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python view_urdf.py <path_to_urdf>")
        print("Example: python view_urdf.py jxb_new.urdf")
        sys.exit(0)

    main(sys.argv[1])
