#!/usr/bin/env python3
"""Visualize the FR303 gripper opening and closing with a static arm."""

from __future__ import annotations

import argparse
import math
import os
import time
from typing import Dict, Iterable, Tuple

import pybullet as p
import pybullet_data

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
URDF_PATH = os.path.join(PROJECT_ROOT, "fr303-1", "arm_description", "urdf", "fr303_with_gripper.urdf")

ARM_JOINT_NAMES = ["J1", "J2", "J3", "J4", "J5", "J6"]
GRIPPER_JOINT_NAMES = ["fj1", "fj2"]
ARM_NEUTRAL_DEG = [-110, 20, 10, 0, 0, 0]
GRIPPER_DEFAULT = 0.02


def _format_joint_positions(values: Iterable[float]) -> str:
    return ", ".join(f"{v:.5f}" for v in values)


def _connect(gui: bool) -> int:
    connection_mode = p.GUI if gui else p.DIRECT
    client = p.connect(connection_mode)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.resetSimulation()
    p.setGravity(0, 0, 0)
    p.setRealTimeSimulation(0)
    if gui:
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    return client


def _build_joint_name_map(robot_id: int) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    for joint_index in range(p.getNumJoints(robot_id)):
        joint_info = p.getJointInfo(robot_id, joint_index)
        name = joint_info[1].decode("utf-8")
        mapping[name] = joint_index
    return mapping


def _set_joint_targets(robot_id: int, joint_indices: Iterable[int], targets: Iterable[float]) -> None:
    for joint_index, target in zip(joint_indices, targets):
        p.resetJointState(robot_id, joint_index, float(target))


def _step_simulation(steps: int, delay: float) -> None:
    for _ in range(steps):
        p.stepSimulation()
        if delay > 0:
            time.sleep(delay)


def _interpolate_joint_motion(
    robot_id: int,
    joint_indices: Iterable[int],
    target_positions: Iterable[float],
    steps: int,
    delay: float,
) -> Iterable[float]:
    current_positions = [p.getJointState(robot_id, idx)[0] for idx in joint_indices]
    target_positions = [float(val) for val in target_positions]
    steps = max(1, steps)

    for step in range(1, steps + 1):
        alpha = step / steps
        interp_positions = [
            curr + alpha * (target - curr)
            for curr, target in zip(current_positions, target_positions)
        ]
        for idx, value in zip(joint_indices, interp_positions):
            p.resetJointState(robot_id, idx, value)
        p.stepSimulation()
        if delay > 0:
            time.sleep(delay)

    return [p.getJointState(robot_id, idx)[0] for idx in joint_indices]


def _compute_joint_limits(robot_id: int, joint_indices: Iterable[int]) -> Tuple[float, float]:
    lowers = []
    uppers = []
    for index in joint_indices:
        info = p.getJointInfo(robot_id, index)
        lowers.append(info[8])
        uppers.append(info[9])
    lower = min(lowers)
    upper = max(uppers)
    return lower, upper


def run(gui: bool, dwell_steps: int, step_delay: float, cycles: int) -> None:
    client = _connect(gui=gui)
    try:
        robot_id = p.loadURDF(
            URDF_PATH,
            basePosition=[0, 0, 0],
            baseOrientation=p.getQuaternionFromEuler([0, 0, math.pi]),
            useFixedBase=True,
            flags=p.URDF_USE_SELF_COLLISION,
        )

        joint_map = _build_joint_name_map(robot_id)

        arm_indices = [joint_map[name] for name in ARM_JOINT_NAMES]
        gripper_indices = [joint_map[name] for name in GRIPPER_JOINT_NAMES]

        arm_targets = [math.radians(angle) for angle in ARM_NEUTRAL_DEG]
        _set_joint_targets(robot_id, arm_indices, arm_targets)

        gripper_lower, gripper_upper = _compute_joint_limits(robot_id, gripper_indices)
        default_position = float(min(max(GRIPPER_DEFAULT, gripper_lower), gripper_upper))
        _set_joint_targets(robot_id, gripper_indices, [default_position] * len(gripper_indices))

        if gui:
            p.resetDebugVisualizerCamera(
                cameraDistance=1.0,
                cameraYaw=90,
                cameraPitch=-7.6,
                cameraTargetPosition=[0.39, 0.45, 0.42],
            )

        _step_simulation(steps=120, delay=step_delay)

        open_target = [gripper_upper] * len(gripper_indices)
        close_target = [gripper_lower] * len(gripper_indices)

        baseline_positions = [p.getJointState(robot_id, idx)[0] for idx in gripper_indices]
        print("Initial finger joints: [{}]".format(_format_joint_positions(baseline_positions)))

        loop_info = "无限" if cycles < 0 else str(cycles)
        print(f"\n开始循环开合（循环次数：{loop_info}，Ctrl+C 可停止）")

        cycle_index = 0
        try:
            while cycles < 0 or cycle_index < cycles:
                cycle_index += 1
                print(f"\n第 {cycle_index} 次：关闭夹爪")
                closed_positions = list(_interpolate_joint_motion(
                    robot_id,
                    gripper_indices,
                    close_target,
                    dwell_steps,
                    step_delay,
                ))
                print("闭合指尖位置: [{}]".format(_format_joint_positions(closed_positions)))

                print(f"第 {cycle_index} 次：打开夹爪")
                opened_positions = list(_interpolate_joint_motion(
                    robot_id,
                    gripper_indices,
                    open_target,
                    dwell_steps,
                    step_delay,
                ))
                print("张开指尖位置: [{}]".format(_format_joint_positions(opened_positions)))

        except KeyboardInterrupt:
            print("\n已收到中断信号，停止循环。")

        if not gui:
            print("\n加上 --gui 参数可在窗口中观看夹爪动作。")

    finally:
        p.disconnect(client)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gui", dest="gui", action="store_true", help="Enable PyBullet GUI (default)")
    parser.add_argument("--no-gui", dest="gui", action="store_false", help="Disable GUI and run headless")
    parser.set_defaults(gui=True)
    parser.add_argument("--dwell-steps", type=int, default=60,
                        help="Simulation steps to dwell on each command (default: %(default)s)")
    parser.add_argument("--step-delay", type=float, default=0.0,
                        help="Optional sleep between steps in seconds (default: %(default)s)")
    parser.add_argument("--cycles", type=int, default=5,
                        help="Number of open/close cycles to run (-1 表示无限循环，默认: %(default)s)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(gui=args.gui, dwell_steps=args.dwell_steps, step_delay=args.step_delay, cycles=args.cycles)


if __name__ == "__main__":
    main()
