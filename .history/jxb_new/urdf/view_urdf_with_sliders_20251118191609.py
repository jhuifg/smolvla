import os
import sys
import time

import pybullet as p
import pybullet_data


def main(urdf_path: str):
    # 处理路径
    urdf_path = os.path.abspath(urdf_path)
    if not os.path.exists(urdf_path):
        print(f"[Error] URDF file not found: {urdf_path}")
        sys.exit(1)

    # 连接 GUI
    physics_client = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())

    # 基础环境
    p.setGravity(0, 0, -9.81)
    plane_id = p.loadURDF("plane.urdf")

    # 加载 URDF
    print(f"[Info] Loading URDF: {urdf_path}")
    robot_id = p.loadURDF(
        urdf_path,
        basePosition=[0, 0, 0.1],
        baseOrientation=[0, 0, 0, 1],
        useFixedBase=True,  # 机械臂一般是固定底座
        flags=p.URDF_USE_INERTIA_FROM_FILE
    )

    num_joints = p.getNumJoints(robot_id)
    print(f"[Info] Number of joints: {num_joints}")

    movable_joints = []   # 保存可动关节和对应的 slider id

    for j in range(num_joints):
        info = p.getJointInfo(robot_id, j)
        name = info[1].decode("utf-8")
        joint_type = info[2]
        lower_limit = info[8]
        upper_limit = info[9]

        print(f"joint {j}: name={name}, type={joint_type}, "
              f"limit=({lower_limit}, {upper_limit})")

        # 只对转动/滑动关节加滑块
        if joint_type in [p.JOINT_REVOLUTE, p.JOINT_PRISMATIC]:
            # 有些 URDF 没写上下限，会给 (0, -1) 之类的，需要自己设个合理范围
            if lower_limit > upper_limit:
                if joint_type == p.JOINT_REVOLUTE:
                    lower_limit, upper_limit = -3.14, 3.14   # -180° ~ 180°
                else:
                    lower_limit, upper_limit = -0.1, 0.1      # 线性关节默认 10cm

            slider_id = p.addUserDebugParameter(
                f"{j}:{name}",
                lower_limit,
                upper_limit,
                0.0,   # 初始值
            )
            movable_joints.append((j, slider_id, name))

    # 设置相机
    p.resetDebugVisualizerCamera(
        cameraDistance=1.5,
        cameraYaw=45,
        cameraPitch=-30,
        cameraTargetPosition=[0, 0, 0.5],
    )

    print("[Info] GUI sliders created. Drag sliders to move joints.")

    # 主循环：实时读取滑块 -> 设定关节角度
    while p.isConnected():
        for joint_index, slider_id, name in movable_joints:
            target_pos = p.readUserDebugParameter(slider_id)
            p.setJointMotorControl2(
                bodyUniqueId=robot_id,
                jointIndex=joint_index,
                controlMode=p.POSITION_CONTROL,
                targetPosition=target_pos,
                force=100.0,       # 力矩/力的上限，可以根据模型调大/调小
            )

        p.stepSimulation()
        time.sleep(1.0 / 240.0)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python view_urdf_with_sliders.py <path_to_urdf>")
        print("Example: python view_urdf_with_sliders.py jxb_new.urdf")
        sys.exit(0)

    main(sys.argv[1])
