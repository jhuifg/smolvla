import time
import numpy as np
from scipy.spatial.transform import Rotation as R 

from Fr5_env import FR5_Env


# 当此标志为 True 时，每次 env.step 后都会自动调用 debug_contacts，方便持续观察
DEBUG_CONTACTS_EVERY_STEP = False


def ik_move_ee_to(env, target_pos, target_orn,
                  steps=60, max_deg_per_step=10.0,
                  max_translation_step=0.01,
                  gui: bool = True):
    """
    使用 IK 把“夹爪中心”移动到 target_pos / target_orn。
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
    local_offset = getattr(env, "hand_center_local_offset", None)           # 环境中标定好的手心局部偏移
    if local_offset is None:                    # 如果没标定，则默认偏移为 0（即 link 原点就是手心）
        local_offset = np.zeros(3, dtype=np.float32)
    local_offset = np.asarray(local_offset, dtype=np.float32)

    # 目标姿态旋转
    rot = R.from_quat(target_orn)

    # ★ 关键：把“夹爪中心目标点”换算成“link 位置目标点”
    target_pos = np.asarray(target_pos, dtype=np.float32)           # 期望的夹爪中心世界坐标
    # link_target_pos = 目标手心位置 - 旋转后的局部偏移，得到 hand_link 目标位置
    link_target_pos = target_pos - rot.apply(local_offset)

    if max_translation_step is None or max_translation_step <= 0:
        max_translation_step = np.inf

    last_info = None

    # ================== 主循环：逐步用 IK 逼近目标 ==================
    for t in range(steps):
        # 当前真实的“夹爪中心”世界坐标
        current_center = np.asarray(env._get_gripper_center_position(), dtype=np.float32)
        delta_center = target_pos - current_center          # 目标中心 - 当前中心 的位移
        dist_center = np.linalg.norm(delta_center)          # 位移长度（距离）

        if dist_center < 1e-4:
            waypoint_center = target_pos
        else:
            capped_step = min(dist_center, float(max_translation_step))
            waypoint_center = current_center + (delta_center / dist_center) * capped_step

        # 把“手心 waypoint”换算成“hand_link waypoint”，同样要减去旋转后的局部偏移
        waypoint_link_pos = waypoint_center - rot.apply(local_offset)

        # 当前关节角（rad）
        q_current = np.array(
            [p.getJointState(env.fr5, j)[0] for j in arm_joint_indices],
            dtype=np.float32
        )

        # -------- 通过 IK 求解末端在 waypoint_link_pos 处的关节角 -------
        # IK：以 hand_base_link 为末端，使其位置 = link_target_pos
        q_ik_full = p.calculateInverseKinematics(
            env.fr5,
            ee_index,
            waypoint_link_pos.tolist(),
            target_orn
        )
        q_ik = np.array(q_ik_full[:len(arm_joint_indices)], dtype=np.float32)

        # 关节增量（rad -> deg），再裁剪步长
        delta_q = q_ik - q_current                  # IK 解 - 当前关节角 = 关节角度增量（弧度）
        action_deg = delta_q * 180.0 / np.pi
        action_deg = np.clip(action_deg, -max_deg_per_step, max_deg_per_step)

        obs, reward, terminated, truncated, info = env.step(action_deg)
        maybe_debug_contacts(env, tag=f"ik_step{t:03d}")
        last_info = info

        diag = info.get("diagnostics", {})
        is_grasped = diag.get("is_grasped", False)
        contact_ok = diag.get("gripper_contact_ok", False)
        force_ok = diag.get("gripper_force_ok", False)
        width = diag.get("applied_gripper_width", env.current_gripper_width)
        dist = diag.get("gripper_center_distance", None)
        x_delta = diag.get("gripper_center_x_abs_delta", None)
        y_delta = diag.get("gripper_center_y_abs_delta", None)
        z_delta = diag.get("gripper_center_z_delta", None)
        x_delta = float(x_delta) if x_delta is not None else float("nan")
        y_delta = float(y_delta) if y_delta is not None else float("nan")
        z_delta = float(z_delta) if z_delta is not None else float("nan")
        auto_close = diag.get("autoclose_active", False)

        print(
            f"[move] step={t:03d} | is_grasped={is_grasped} | "
            f"contact_ok={contact_ok} | force_ok={force_ok} | "
            f"width={width:.4f} | dist={dist:.4f} | "
            f"x={x_delta:.4f} | y={y_delta:.4f} | z={z_delta:.4f} | auto={auto_close}"
        )

        # 如果已经检测到抓取成功（is_grasped=True），提前退出 IK 循环
        if is_grasped:
            print("[INFO] Grasp detected during IK move.")
            break
        
        # 如果夹爪中心已经非常接近目标中心，则也可以提前终止
        if dist_center < 5e-4:
            break

        if gui:
            time.sleep(env.pyb_time_step)

    return last_info

def print_gripper_center(env, tag=""):
    center = np.asarray(env._get_gripper_center_position(), dtype=np.float32)
    print(f"[GRIP_CENTER{(' ' + tag) if tag else ''}] {center}")

def get_grip_center(env, finger_link_indices=None):
    """
    统一使用环境内部的“夹爪中心”定义，
    确保跟 diagnostics / gripper_close_distance 完全一致。
    """
    center = np.asarray(env._get_gripper_center_position(), dtype=np.float32)           # 同样通过 env._get_gripper_center_position 获得手心坐标
    return center

def _align_gripper_along_axes(env,
                              target_pos,
                              ee_orn,
                              axes,
                              max_iters,
                              tol,
                              gui):
    # 内部工具函数：在指定轴上对齐 gripper_center 和 target_pos
    axis_indices = {"x": 0, "y": 1, "z": 2}
    indices = [axis_indices[a] for a in axes]

    for i in range(max_iters):
        grip_center = get_grip_center(env)
        delta = target_pos - grip_center
        move = np.zeros(3, dtype=np.float32)
        move[indices] = delta[indices]
        dist = np.linalg.norm(move[indices])

        axes_str = "/".join(axes)
        print(
            f"[align-{axes_str}] iter={i:02d} | grip_center={grip_center} | "
            f"delta_axes={move} | dist={dist:.4f}"
        )

        if dist < tol:
            print(f"[align-{axes_str}] aligned within {tol} m along axes {axes_str}.")
            break

        ee_pos, _ = env._get_hand_link_pose()               # 获取当前手爪基座（hand_base_link）的位姿
        ee_pos = np.array(ee_pos, dtype=np.float32)         
        new_pos = ee_pos + move                         # 在指定轴方向上加上 move，得到新的末端目标位置

        ik_move_ee_to(                  # 调用 IK 让末端慢慢移动到 new_pos
            env,
            new_pos.tolist(),
            ee_orn,
            steps=40,
            max_deg_per_step=5.0,
            gui=gui,
        )


def align_gripper_xy_to_target(env,
                               target_pos,
                               ee_orn,
                               max_iters=5,
                               tol=0.003,
                               gui=True):
    """
    分两步对齐：先在 X/Z 平面修正，再在 Y 方向单独修正。
    """
    target_pos = np.array(target_pos, dtype=np.float32)

    _align_gripper_along_axes(                  # 第一步：在 X、Z 两个轴上对齐（高度和前后）
        env,
        target_pos,
        ee_orn,
        axes=("x", "z"),
        max_iters=max_iters,
        tol=tol,
        gui=gui,
    )

    _align_gripper_along_axes(                  # 第二步：在 Y 方向单独对齐（左右）
        env,
        target_pos,
        ee_orn,
        axes=("y",),
        max_iters=max_iters,
        tol=tol,
        gui=gui,
    )

def servo_track_target_xy(env,
                          ee_orn,
                          total_steps=150,
                          max_step_xy=0.004,
                          gui=True):
    """
    方案 A：在物体上方固定高度，用 gripper center 对齐 target xy，
    完全不参考接触点，gripper 保持张开。
    """
    p = env.p
    arm_action_dim = len(env.arm_joint_indices)             # 动作维度 = 机械臂控制关节数
    zero_action = np.zeros(arm_action_dim, dtype=np.float32)

    def get_target_pos():
        return np.array(p.getBasePositionAndOrientation(env.target)[0], dtype=np.float32)

    # 当前目标位置与安全高度
    target_pos = get_target_pos()
    safe_z = float(target_pos[2] + 0.005)

    # 将夹爪保持张开状态
    env.current_gripper_width = env.gripper_open_width          # 直接设置当前宽度为“张开宽度”

    for step in range(total_steps):
        # 运行过程中目标可能会移动，循环里实时刷新
        target_pos = get_target_pos()
        grip_center = get_grip_center(env)

        current_xy = grip_center[:2]
        delta_xy = target_pos[:2] - current_xy
        dist_xy = np.linalg.norm(delta_xy)

        print(
            f"[servo-XY] step={step:03d} | dist_xy={dist_xy:.4f} | "
            f"grip_xy={current_xy} | target_xy={target_pos[:2]}"
        )

        if dist_xy < 0.003:
            print("[servo-XY] XY aligned within threshold, stop servo.")
            break

        if dist_xy > max_step_xy:
            move_xy = delta_xy / dist_xy * max_step_xy
        else:
            move_xy = delta_xy

        new_ee_pos = np.array(
            [grip_center[0] + move_xy[0], grip_center[1] + move_xy[1], safe_z],
            dtype=np.float32,
        )

        ik_move_ee_to(
            env,
            new_ee_pos.tolist(),
            ee_orn,
            steps=1,
            max_deg_per_step=5.0,
            gui=gui,
        )

        # 发送零动作让自动夹爪逻辑与物体动态更新
        env.step(zero_action)
        maybe_debug_contacts(env, tag=f"servo_step{step:03d}")

        if gui:
            time.sleep(env.pyb_time_step)

def _resolve_body_name(env, body_unique_id):
    if body_unique_id == getattr(env, "fr5", None):
        return "fr5"
    if body_unique_id == getattr(env, "target", None):
        return "target"
    if body_unique_id == getattr(env, "table", None):
        return "table"
    conveyor_ids = getattr(env, "conveyor_body_ids", []) or []
    if body_unique_id in conveyor_ids:
        idx = conveyor_ids.index(body_unique_id)
        return f"conveyor[{idx}]"
    return f"body#{body_unique_id}"


def debug_contacts(env, tag=""):
    p = env.p
    print(f"[CONTACT{(' ' + tag) if tag else ''}] debug_contacts called")

    pts = p.getContactPoints(bodyA=env.fr5, bodyB=env.target)
    if not pts:
        print(f"[CONTACT{(' ' + tag) if tag else ''}] no fr5<->target contact")
        # 清理上一次的可视化线条
        for debug_id in getattr(env, "_contact_debug_ids", []):
            try:
                p.removeUserDebugItem(debug_id)
            except Exception:
                pass
        env._contact_debug_ids = []
    else:
        print(f"[CONTACT{(' ' + tag) if tag else ''}] {len(pts)} fr5<->target points:")
        # 清理旧的 debug 图元，避免残留
        for debug_id in getattr(env, "_contact_debug_ids", []):
            try:
                p.removeUserDebugItem(debug_id)
            except Exception:
                pass
        env._contact_debug_ids = []

        normal_scale = 0.05  # 5 cm 长度的法线箭头
        for cp in pts:
            linkA = cp[3]   # 机械臂这边的 link index
            linkB = cp[4]   # 目标这边的 link index（一般是 -1）
            pos_on_a = np.array(cp[5])  # bodyA 上的接触点坐标
            pos_on_b = np.array(cp[6])  # bodyB 上的接触点坐标
            contact_pos = (pos_on_a + pos_on_b) * 0.5
            normal = np.array(cp[7])    # 指向 bodyA 的法线方向
            dist = cp[8]                # penetration / distance
            normal_force = cp[9]        # 法向力

            print(
                f"  linkA={linkA}, linkB={linkB}, pos={contact_pos.tolist()}, "
                f"dist={dist:.5f}, normal={normal.tolist()}, force={normal_force:.4f}"
            )

            # 在 GUI 中绘制接触点和法线
            line_end = contact_pos + normal * normal_scale
            contact_id = p.addUserDebugLine(
                contact_pos.tolist(),
                line_end.tolist(),
                lineColorRGB=[1, 0, 0],
                lineWidth=2
            )
            env._contact_debug_ids.append(contact_id)

    # 额外检查：目标是否与其它 body 有接触
    other_contacts = p.getContactPoints(bodyB=env.target)
    summary = {}
    for cp in other_contacts:
        body_a = cp[1]
        if body_a == env.fr5:
            continue  # 已在上面输出
        body_name = _resolve_body_name(env, body_a)
        entry = summary.setdefault(body_name, {"count": 0, "max_force": 0.0})
        entry["count"] += 1
        entry["max_force"] = max(entry["max_force"], cp[9])

    if summary:
        print("[CONTACT] target touching other bodies:")
        for body_name, info in summary.items():
            print(f"  - {body_name}: {info['count']} pts, max_normal_force={info['max_force']:.4f}")
    else:
        print("[CONTACT] target has no other simultaneous contacts")


def maybe_debug_contacts(env, tag=""):
    if not DEBUG_CONTACTS_EVERY_STEP:
        return
    try:
        debug_contacts(env, tag=tag)
    except Exception as exc:
        print(f"[CONTACT] debug_contacts failed: {exc}")


def _draw_aabb(p_client, aabb_min, aabb_max, color, duration, line_width):
    aabb_min = np.array(aabb_min)
    aabb_max = np.array(aabb_max)
    corners = np.array([
        [aabb_min[0], aabb_min[1], aabb_min[2]],
        [aabb_max[0], aabb_min[1], aabb_min[2]],
        [aabb_max[0], aabb_max[1], aabb_min[2]],
        [aabb_min[0], aabb_max[1], aabb_min[2]],
        [aabb_min[0], aabb_min[1], aabb_max[2]],
        [aabb_max[0], aabb_min[1], aabb_max[2]],
        [aabb_max[0], aabb_max[1], aabb_max[2]],
        [aabb_min[0], aabb_max[1], aabb_max[2]],
    ])

    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),  # bottom square
        (4, 5), (5, 6), (6, 7), (7, 4),  # top square
        (0, 4), (1, 5), (2, 6), (3, 7),  # vertical edges
    ]

    ids = []
    for i, j in edges:
        line_id = p_client.addUserDebugLine(
            corners[i].tolist(),
            corners[j].tolist(),
            lineColorRGB=color,
            lineWidth=line_width,
            lifeTime=duration,
        )
        ids.append(line_id)
    return ids


def visualize_arm_collision_bodies(env, duration=0):
    """用 AABB 线框展示机械臂每个 link 的碰撞体范围。"""
    p = env.p
    old_ids = getattr(env, "_collision_viz_ids", [])
    for debug_id in old_ids:
        try:
            p.removeUserDebugItem(debug_id)
        except Exception:
            pass
    env._collision_viz_ids = []

    if not getattr(env, "fr5", None):
        return
 
    num_joints = p.getNumJoints(env.fr5)
    link_indices = [-1] + list(range(num_joints))
    colors = [
        [1.0, 0.0, 0.0],  # red
        [0.0, 1.0, 0.0],  # green
        [0.0, 0.6, 1.0],  # cyan-blue
        [1.0, 0.6, 0.0],  # orange
        [0.8, 0.0, 1.0],  # magenta
        [1.0, 1.0, 0.0],  # yellow
    ]

    viz_ids = []
    for idx, link_index in enumerate(link_indices):
        try:
            aabb_min, aabb_max = p.getAABB(env.fr5, link_index)
        except Exception:
            continue
        color = colors[idx % len(colors)]
    viz_ids.extend(_draw_aabb(p, aabb_min, aabb_max, color, duration, line_width=3.0))

    env._collision_viz_ids = viz_ids

def get_gripper_center_from_fingers(env):
    """
    用 fj1 / fj2（link 8 / 9）的世界坐标中点作为 gripper center。
    """
    import numpy as np
    p = env.p
    fr5 = env.fr5

    # 你已经确认 link8/9 分别为 fj1/fj2
    fj1_link = 8
    fj2_link = 9

    ls1 = p.getLinkState(fr5, fj1_link)
    ls2 = p.getLinkState(fr5, fj2_link)

    pos1 = np.array(ls1[0])  # world position
    pos2 = np.array(ls2[0])

    center = 0.5 * (pos1 + pos2)
    return center

def main(gui=True):
    env = FR5_Env(gui=gui, moving_target=False, static_target_pos=0.0)
    obs, info = env.reset()
    p = env.p

    if gui:
        visualize_arm_collision_bodies(env)

    print_gripper_center(env, "after reset")

    env.gripper_close_distance = 0.04
    env.gripper_close_x_threshold = 0.01
    env.gripper_close_y_threshold = 0.015
    env.gripper_close_z_threshold = 0.01
    print("[INFO] gripper_close_distance =", env.gripper_close_distance)
    print("[INFO] gripper_close_x_threshold =", env.gripper_close_x_threshold)
    print("[INFO] gripper_close_y_threshold =", env.gripper_close_y_threshold)
    print("[INFO] gripper_close_z_threshold =", env.gripper_close_z_threshold)

    finger_indices = env._get_finger_link_indices()
    print("[INFO] finger_link_names:", env.finger_link_names)
    print("[INFO] finger_link_indices:", finger_indices)

    target_pos, target_orn = p.getBasePositionAndOrientation(env.target)
    target_pos = np.array(target_pos, dtype=np.float32)
    print("[INFO] target_pos =", target_pos)

    ee_pos0, ee_orn0 = env._get_hand_link_pose()
    ee_orn0 = np.array(ee_orn0, dtype=np.float32)
    print("[INFO] initial ee_pos =", ee_pos0)

    # 1️⃣ 先在 X/Z 方向对齐，让夹爪中心和目标保持同一高度与 X 坐标
    target_pos_np = np.array(target_pos, dtype=np.float32)
    print("[INFO] Align gripper along X/Z axes before Y approach...")
    _align_gripper_along_axes(
        env,
        target_pos_np,
        ee_orn0.tolist(),
        axes=("x", "z"),            # 只在 X 和 Z 方向对齐
        max_iters=3,                # 最多迭代 3 次
        tol=0.0025,                 # X/Z 方向允许误差 2.5mm
        gui=gui,
    )

    print_gripper_center(env, "after XZ align")

    grip_center = np.asarray(env._get_gripper_center_position(), dtype=np.float32)
    delta_xz = target_pos_np[[0, 2]] - grip_center[[0, 2]]
    dist_xz = np.linalg.norm(delta_xz)
    print(f"[DEBUG] after XZ align: grip_center={grip_center}, "
          f"delta_xz={delta_xz}, dist_xz={dist_xz:.4f}")

    # 2️⃣ 保持 X/Z 不动，仅沿 Y 方向滑向目标，实现侧向抓取
    slide_center = grip_center.copy()
    slide_center[1] = target_pos_np[1]
    print("[INFO] Slide gripper along Y axis to target:", slide_center)
    ik_move_ee_to(
        env,
        slide_center.tolist(),
        ee_orn0.tolist(),
        steps=80,
        max_deg_per_step=5.0,
        gui=gui,
    )

    print_gripper_center(env, "after Y slide")

    # 3️⃣ 在当前高度对齐 Y 轴的小误差，确保夹爪完全贴合目标
    _align_gripper_along_axes(
        env,
        target_pos_np,
        ee_orn0.tolist(),
        axes=("y",),
        max_iters=2,
        tol=0.0015,
        gui=gui,
    )

    grip_center2 = np.asarray(env._get_gripper_center_position(), dtype=np.float32)
    delta2 = grip_center2 - target_pos_np
    dist2 = np.linalg.norm(delta2)
    print(f"[DEBUG] after Y align: grip_center={grip_center2}, "        # 打印 Y 对齐后的状态
          f"delta={delta2}, dist={dist2:.4f}")

    # 4️⃣ 在当前高度做一段 XY 伺服，让机械臂“追着”目标微调
    print("[INFO] Servo in XY and let gripper auto-close...")
    servo_track_target_xy(
        env,
        ee_orn0.tolist(),
        total_steps=150,   # 伺服步数，可以按需要调
        max_step_xy=0.004, # 单步 XY 最大位移 4mm，避免抖动太大
        gui=gui,
    )

    if gui:
        print("[INFO] Visualization running. Press Ctrl+C to terminate.")
        arm_action_dim = len(env.arm_joint_indices)
        zero_action = np.zeros(arm_action_dim, dtype=np.float32)
        try:
            while True:
                env.step(zero_action)
                maybe_debug_contacts(env, tag="idle_loop")
                time.sleep(env.pyb_time_step)
        except KeyboardInterrupt:
            print("\n[INFO] Visualization loop terminated by user.")

    env.close()


if __name__ == "__main__":
    main(gui=True)
