import time
import numpy as np
from scipy.spatial.transform import Rotation as R 

from Fr5_env import FR5_Env


def ik_move_ee_to(env, target_pos, target_orn,
                  steps=60, max_deg_per_step=3.0,
                  max_translation_step=0.01,
                  gui: bool = True):
    """
    使用 IK 把"夹爪中心"移动到 target_pos / target_orn。
    target_pos: 期望的【夹爪中心】世界坐标
    target_orn: 期望的手爪姿态（四元数）
    """
    p = env.p
    arm_joint_indices = env.arm_joint_indices

    # 末端 link（hand_base_link）
    ee_index = getattr(env, "hand_base_link_index", None)
    if ee_index is None:
        ee_index = getattr(env, "hand_link_index", None)
    
    if ee_index is None:
        ee_index = env.arm_joint_indices[-1]

    # 夹爪中心在 hand_base_link 局部坐标系下的偏移
    local_offset = getattr(env, "hand_center_local_offset", None)
    if local_offset is None:
        local_offset = np.zeros(3, dtype=np.float32)
    local_offset = np.asarray(local_offset, dtype=np.float32)

    # 目标姿态旋转
    rot = R.from_quat(target_orn)

    # 把"夹爪中心目标点"换算成"link 位置目标点"
    target_pos = np.asarray(target_pos, dtype=np.float32)
    link_target_pos = target_pos - rot.apply(local_offset)

    if max_translation_step is None or max_translation_step <= 0:
        max_translation_step = np.inf

    print(f"[IK] Moving to target position: {target_pos}")
    
    for t in range(steps):
        # 当前真实的"夹爪中心"世界坐标
        current_center = np.asarray(env._get_gripper_center_position(), dtype=np.float32)
        delta_center = target_pos - current_center
        dist_center = np.linalg.norm(delta_center)

        if dist_center < 1e-4:
            waypoint_center = target_pos
        else:
            capped_step = min(dist_center, float(max_translation_step))
            waypoint_center = current_center + (delta_center / dist_center) * capped_step

        # 把"手心 waypoint"换算成"hand_link waypoint"
        waypoint_link_pos = waypoint_center - rot.apply(local_offset)

        # 当前关节角（rad）
        q_current = np.array(
            [p.getJointState(env.fr5, j)[0] for j in arm_joint_indices],
            dtype=np.float32
        )

        # IK 求解
        q_ik_full = p.calculateInverseKinematics(
            env.fr5,
            ee_index,
            waypoint_link_pos.tolist(),
            target_orn
        )
        q_ik = np.array(q_ik_full[:len(arm_joint_indices)], dtype=np.float32)

        # 关节增量（rad -> deg），再裁剪步长
        delta_q = q_ik - q_current
        action_deg = delta_q * 180.0 / np.pi
        action_deg = np.clip(action_deg, -max_deg_per_step, max_deg_per_step)

        obs, reward, terminated, truncated, info = env.step(action_deg)

        # 简化的进度显示
        if t % 10 == 0 or dist_center < 0.01:
            print(f"[IK] step={t:03d} | distance={dist_center:.4f}m | current_pos={current_center}")
        
        # 如果夹爪中心已经非常接近目标中心，则提前终止
        if dist_center < 5e-4:
            print(f"[IK] Reached target! Final distance: {dist_center:.6f}m")
            break

        if gui:
            time.sleep(env.pyb_time_step)

    final_center = np.asarray(env._get_gripper_center_position(), dtype=np.float32)
    final_dist = np.linalg.norm(target_pos - final_center)
    print(f"[IK] Finished. Final position: {final_center}, distance: {final_dist:.6f}m")
    
    return info


def main(gui=True):
    # 创建环境
    env = FR5_Env(gui=gui, moving_target=False, static_target_pos=0.0)
    obs, info = env.reset()
    p = env.p

    print("[INFO] Environment initialized")
    
    # 获取目标位置
    target_pos, target_orn = p.getBasePositionAndOrientation(env.target)
    target_pos = np.array(target_pos, dtype=np.float32)
    print(f"[INFO] Target position: {target_pos}")

    # 获取初始末端执行器位姿
    ee_pos0, ee_orn0 = env._get_hand_link_pose()
    ee_orn0 = np.array(ee_orn0, dtype=np.float32)
    print(f"[INFO] Initial end-effector position: {ee_pos0}")

    # 获取初始夹爪中心位置
    initial_center = np.asarray(env._get_gripper_center_position(), dtype=np.float32)
    print(f"[INFO] Initial gripper center: {initial_center}")
    
    # 计算初始距离
    initial_dist = np.linalg.norm(target_pos - initial_center)
    print(f"[INFO] Initial distance to target: {initial_dist:.4f}m")
    
    print("\n" + "="*60)
    print("Starting motion to target...")
    print("="*60 + "\n")

    # 直接移动到目标位置
    ik_move_ee_to(
        env,
        target_pos.tolist(),
        ee_orn0.tolist(),
        steps=100,
        max_deg_per_step=5.0,
        max_translation_step=0.01,
        gui=gui,
    )

    # 最终检查
    final_center = np.asarray(env._get_gripper_center_position(), dtype=np.float32)
    final_dist = np.linalg.norm(target_pos - final_center)
    
    print("\n" + "="*60)
    print("Motion completed!")
    print("="*60)
    print(f"Target position:        {target_pos}")
    print(f"Final gripper center:   {final_center}")
    print(f"Final distance:         {final_dist:.6f}m")
    print(f"Position error (X,Y,Z): {target_pos - final_center}")
    
    if final_dist < 0.005:  # 5mm
        print("\n✓ SUCCESS: Reached target within 5mm tolerance")
    else:
        print("\n✗ Target not reached within 5mm tolerance")

    if gui:
        print("\n[INFO] Visualization running. Press Ctrl+C to exit.")
        arm_action_dim = len(env.arm_joint_indices)
        zero_action = np.zeros(arm_action_dim, dtype=np.float32)
        try:
            while True:
                env.step(zero_action)
                time.sleep(env.pyb_time_step)
        except KeyboardInterrupt:
            print("\n[INFO] Exiting...")

    env.close()


if __name__ == "__main__":
    main(gui=True)
