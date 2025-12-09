#!/usr/bin/env python3
"""Interactively control the FR5 arm joints and gripper angles.

This utility launches a PyBullet scene with the complete environment including
the FR5 manipulator, table, conveyor belt, and target objects. You can either 
provide explicit joint targets via command-line arguments or, when running with 
the GUI, use on-screen sliders to tweak every arm joint and the gripper fingers 
in real time.

Examples
--------
Launch with GUI sliders and full environment (default)::

    python manual_joint_control.py --gui

Launch without environment (robot only)::

    python manual_joint_control.py --gui --no-env

Set specific joint angles (degrees) without sliders and hold the pose for 5s::

    python manual_joint_control.py --no-sliders --arm -90 0 45 0 0 0 --gripper 15 --hold-time 5

Provide joint targets in radians::

    python manual_joint_control.py --units rad --arm 0 0.5 -1.2 0.3 0.0 0.0 --gripper 0.02
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pybullet as p
import pybullet_data

# ---------------------------------------------------------------------------
# Project-wide constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
URDF_PATH = os.path.join(
    PROJECT_ROOT, "jxb_new", "urdf", "jxb_new.urdf"
)

ARM_JOINT_INDICES: Tuple[int, ...] = (0, 1, 2, 3, 4, 5)
GRIPPER_JOINT_INDICES: Tuple[int, ...] = ()  # 夹爪由环境自动控制
CONTROL_JOINT_INDICES: Tuple[int, ...] = ARM_JOINT_INDICES + GRIPPER_JOINT_INDICES

PYBULLET_TIME_STEP = 1.0 / 240.0

# Default forces (empirically chosen for stable holding)
ARM_MAX_FORCE = 180.0
GRIPPER_MAX_FORCE = 120.0

# Environment constants
CONVEYOR_SPEED = 0.025  # m/s
CONVEYOR_START_X = -0.5
CONVEYOR_END_X = 0.5
CONVEYOR_Y = 0.65
CONVEYOR_WIDTH = 0.18
CONVEYOR_THICKNESS = 0.04
CONVEYOR_FRAME_HEIGHT = 0.12

# ---------------------------------------------------------------------------
# Environment loading functions
# ---------------------------------------------------------------------------


def load_environment(table_id=None, conveyor_body_ids=None):
    """Load the complete environment: table, conveyor belt, and target object.
    
    Returns:
        tuple: (table_id, conveyor_body_ids, target_id)
    """
    if table_id is None:
        # Create table
        table_id = p.loadURDF(
            "table/table.urdf",
            basePosition=[0, 0.5, -0.63],
            baseOrientation=p.getQuaternionFromEuler([0, 0, np.pi/2])
        )
        print(f"[INFO] Loaded table with ID: {table_id}")
    
    if conveyor_body_ids is None:
        conveyor_body_ids = []
        # Create conveyor belt
        conveyor_length = CONVEYOR_END_X - CONVEYOR_START_X
        conveyor_center_x = (CONVEYOR_START_X + CONVEYOR_END_X) / 2
        table_top_z = 0.0
        
        frame_height = CONVEYOR_FRAME_HEIGHT
        belt_half_thickness = CONVEYOR_THICKNESS / 2
        frame_top_z = table_top_z + frame_height
        belt_center_z = frame_top_z + belt_half_thickness
        belt_top_z = belt_center_z + belt_half_thickness
        
        # Conveyor belt surface
        belt_collision = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[conveyor_length/2, CONVEYOR_WIDTH/2, belt_half_thickness]
        )
        belt_visual = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[conveyor_length/2, CONVEYOR_WIDTH/2, belt_half_thickness],
            rgbaColor=[0.15, 0.15, 0.15, 1]
        )
        belt_surface = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=belt_collision,
            baseVisualShapeIndex=belt_visual,
            basePosition=[conveyor_center_x, CONVEYOR_Y, belt_center_z]
        )
        conveyor_body_ids.append(belt_surface)
        
        # Side rails
        rail_half_extents = [conveyor_length/2, 0.015, frame_height/2]
        rail_color = [0.3, 0.3, 0.32, 1]
        rail_visual = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=rail_half_extents,
            rgbaColor=rail_color
        )
        rail_collision = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=rail_half_extents
        )
        rail_y_offset = CONVEYOR_WIDTH/2 + rail_half_extents[1]
        for direction in (-1, 1):
            rail_body = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=rail_collision,
                baseVisualShapeIndex=rail_visual,
                basePosition=[conveyor_center_x, CONVEYOR_Y + direction * rail_y_offset, 
                             table_top_z + frame_height/2]
            )
            conveyor_body_ids.append(rail_body)
        
        # Front and back beams
        beam_half_extents = [0.02, CONVEYOR_WIDTH/2 + rail_half_extents[1], frame_height/2]
        beam_visual = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=beam_half_extents,
            rgbaColor=rail_color
        )
        beam_collision = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=beam_half_extents
        )
        for x_pos in [CONVEYOR_START_X, CONVEYOR_END_X]:
            beam_body = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=beam_collision,
                baseVisualShapeIndex=beam_visual,
                basePosition=[x_pos, CONVEYOR_Y, table_top_z + frame_height/2]
            )
            conveyor_body_ids.append(beam_body)
        
        print(f"[INFO] Loaded conveyor belt with {len(conveyor_body_ids)} body parts")
    
    # Create target object (cylinder)
    target_radius = 0.015
    target_height = 0.06
    target_mass = 0.05
    
    target_collision = p.createCollisionShape(
        shapeType=p.GEOM_CYLINDER,
        radius=target_radius,
        height=target_height
    )
    target_visual = p.createVisualShape(
        shapeType=p.GEOM_CYLINDER,
        radius=target_radius,
        length=target_height,
        rgbaColor=[0.8, 0.2, 0.2, 1]
    )
    
    # Place target on conveyor belt
    belt_top_z = table_top_z + CONVEYOR_FRAME_HEIGHT + CONVEYOR_THICKNESS
    target_z = belt_top_z + target_height/2
    target_x = CONVEYOR_START_X + 0.5  # Start position
    
    target_id = p.createMultiBody(
        baseMass=target_mass,
        baseCollisionShapeIndex=target_collision,
        baseVisualShapeIndex=target_visual,
        basePosition=[target_x, CONVEYOR_Y, target_z]
    )
    
    print(f"[INFO] Loaded target object with ID: {target_id}")
    
    return table_id, conveyor_body_ids, target_id


# ---------------------------------------------------------------------------
# Data containers and helpers
# ---------------------------------------------------------------------------


@dataclass
class JointConfig:
    index: int
    name: str
    joint_type: int
    lower: float
    upper: float
    default: float
    max_force: float


def _resolve_joint_configs(robot_id: int) -> List[JointConfig]:
    configs: List[JointConfig] = []
    for joint_index in CONTROL_JOINT_INDICES:
        info = p.getJointInfo(robot_id, joint_index)
        name = info[1].decode("utf-8") if info[1] else f"joint_{joint_index}"
        joint_type = info[2]
        lower, upper = float(info[8]), float(info[9])
        if lower > upper:
            # Unlimited joints report lower > upper. Fall back to sane defaults.
            if joint_type == p.JOINT_REVOLUTE:
                lower, upper = -np.pi, np.pi
            elif joint_type == p.JOINT_PRISMATIC:
                span = 0.05
                lower, upper = -span, span
            else:
                lower, upper = -1.0, 1.0
        state = p.getJointState(robot_id, joint_index)
        default = float(state[0])
        if joint_index == 6:
            max_force = 40.0
        elif joint_index in ARM_JOINT_INDICES:
            max_force = ARM_MAX_FORCE
        else:
            max_force = GRIPPER_MAX_FORCE
        configs.append(
            JointConfig(
                index=joint_index,
                name=name,
                joint_type=joint_type,
                lower=lower,
                upper=upper,
                default=default,
                max_force=max_force,
            )
        )
    return configs


def _convert_value(value: float, cfg: JointConfig, units: str) -> float:
    if cfg.joint_type == p.JOINT_REVOLUTE:
        if units == "deg":
            return float(np.deg2rad(value))
        return float(value)
    # For prismatic or other joints, the URDF already uses metres or radians.
    return float(value)


def _build_target_map(
    configs: Sequence[JointConfig],
    arm_values: Sequence[float] | None,
    gripper_value: float | None,
    units: str,
) -> Dict[int, float]:
    targets = {cfg.index: cfg.default for cfg in configs}
    if arm_values is not None:
        if len(arm_values) != len(ARM_JOINT_INDICES):
            raise ValueError(
                f"--arm expects {len(ARM_JOINT_INDICES)} values, got {len(arm_values)}"
            )
        for cfg, raw in zip(configs[: len(ARM_JOINT_INDICES)], arm_values):
            targets[cfg.index] = _convert_value(raw, cfg, units)
    if gripper_value is not None:
        for cfg in configs[len(ARM_JOINT_INDICES) :]:
            targets[cfg.index] = _convert_value(gripper_value, cfg, units)
    return targets


def _clamp_targets(
    configs: Sequence[JointConfig], targets: Dict[int, float]
) -> Dict[int, float]:
    clamped: Dict[int, float] = {}
    for cfg in configs:
        value = targets[cfg.index]
        clipped = float(np.clip(value, cfg.lower, cfg.upper))
        if not np.isclose(clipped, value):
            print(
                f"[WARN] Target {value:.4f} for joint '{cfg.name}' exceeds limits "
                f"[{cfg.lower:.4f}, {cfg.upper:.4f}]. Clamping to {clipped:.4f}.",
                file=sys.stderr,
            )
        clamped[cfg.index] = clipped
    return clamped


def _apply_joint_states(robot_id: int, targets: Dict[int, float]) -> None:
    for joint_index, angle in targets.items():
        p.resetJointState(robot_id, joint_index, angle)


def _apply_gripper_states(robot_id: int, targets: Dict[int, float]) -> None:
    """Apply gripper joint states (only if gripper joints exist)."""
    for joint_index in GRIPPER_JOINT_INDICES:
        if joint_index in targets:
            p.resetJointState(robot_id, joint_index, targets[joint_index])


def _command_all_joints(
    robot_id: int,
    configs: Sequence[JointConfig],
    targets: Dict[int, float],
) -> None:
    arm_configs = [cfg for cfg in configs if cfg.index in ARM_JOINT_INDICES]
    if not arm_configs:
        return
    indices = [cfg.index for cfg in arm_configs]
    positions = [targets[cfg.index] for cfg in arm_configs]
    forces = [cfg.max_force for cfg in arm_configs]
    _gain_map = {
        1: 0.06,  # J1
        2: 0.06,  # J2
        3: 0.05,  # J3
        4: 0.05,  # J4
        5: 0.03,  # J5
        6: 0.015, # J6（腕部旋转，最“软”）
    }
    pos_gains = [_gain_map.get(i, 0.05) for i in indices]
    vel_gains = [1.0 for _ in indices]  # 需要 PyBullet 支持 velocityGains
    
    p.setJointMotorControlArray(
        bodyUniqueId=robot_id,
        jointIndices=indices,
        controlMode=p.POSITION_CONTROL,
        targetPositions=positions,
        forces=forces,
        positionGains=pos_gains,
        velocityGains=vel_gains,
    )


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactively control FR5 arm joints and gripper with full environment",
    )
    parser.add_argument(
        "--gui",
        dest="gui",
        action="store_true",
        help="Launch with PyBullet GUI (default).",
    )
    parser.add_argument(
        "--no-gui",
        dest="gui",
        action="store_false",
        help="Run in DIRECT mode without rendering.",
    )
    parser.set_defaults(gui=True)

    parser.add_argument(
        "--env",
        dest="load_env",
        action="store_true",
        help="Load full environment (table, conveyor, target) - default.",
    )
    parser.add_argument(
        "--no-env",
        dest="load_env",
        action="store_false",
        help="Load robot only without environment.",
    )
    parser.set_defaults(load_env=True)

    parser.add_argument(
        "--sliders",
        dest="sliders",
        action="store_true",
        help="Enable user debug sliders (default when GUI is on).",
    )
    parser.add_argument(
        "--no-sliders",
        dest="sliders",
        action="store_false",
        help="Disable sliders and hold command-line specified joint targets.",
    )
    parser.set_defaults(sliders=None)

    parser.add_argument(
        "--arm",
        nargs=len(ARM_JOINT_INDICES),
        type=float,
        metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
        help="Target angles for arm joints. Units controlled by --units.",
    )
    parser.add_argument(
        "--gripper",
        type=float,
        help=(
            "Target for both gripper joints. For prismatic grippers this is metres;"
            " for revolute grippers the unit follows --units."
        ),
    )
    parser.add_argument(
        "--units",
        choices=("deg", "rad"),
        default="deg",
        help="Interpretation of --arm/--gripper values for revolute joints (default: deg).",
    )
    parser.add_argument(
        "--hold-time",
        type=float,
        default=5.0,
        help="Seconds to maintain the requested pose when sliders are disabled.",
    )
    parser.add_argument(
        "--time-step",
        type=float,
        default=PYBULLET_TIME_STEP,
        help="Physics step size in seconds (default: 1/240).",
    )
    parser.add_argument(
        "--gravity",
        type=float,
        default=-9.81,
        help="Gravity along Z axis in m/s^2 (default: -9.81).",
    )
    args = parser.parse_args()
    if not args.gui and args.sliders is None:
        args.sliders = False
    elif args.sliders is None:
        args.sliders = True
    return args


def main() -> None:
    args = parse_args()

    connection_mode = p.GUI if args.gui else p.DIRECT
    physics_id = p.connect(connection_mode)
    if physics_id < 0:
        raise RuntimeError("Failed to connect to PyBullet.")

    try:
        p.resetSimulation()

        p.setPhysicsEngineParameter(numSolverIterations=150) 

        p.setTimeStep(args.time_step)
        p.setGravity(0.0, 0.0, float(args.gravity))
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        # Load environment (table, conveyor, target) if requested
        table_id = None
        conveyor_body_ids = []
        target_id = None
        
        if args.load_env:
            table_id, conveyor_body_ids, target_id = load_environment()
        else:
            print("[INFO] Loading robot only (environment disabled)")

        # Load the FR5 manipulator
        flags = (p.URDF_USE_SELF_COLLISION |
                 p.URDF_USE_SELF_COLLISION_EXCLUDE_ALL_PARENTS)
        robot_id = p.loadURDF(
            URDF_PATH,
            useFixedBase=True,
            basePosition=[0.0, 0.0, 0.0],
            baseOrientation=p.getQuaternionFromEuler([0.0, 0.0, np.pi]),
            flags=flags,
        )
        print(f"[INFO] Loaded robot from: {URDF_PATH}")
        print(f"[INFO] Robot ID: {robot_id}")
        
        # Disable specific collision pairs
        pairs_to_disable = [(5, 7), (4, 7)]
        for a, b in pairs_to_disable:
            try:
                p.setCollisionFilterPair(robot_id, robot_id, a, b, enableCollision=0)
            except Exception as e:
                print(f"[WARN] setCollisionFilterPair({a},{b}) failed: {e}")

        configs = _resolve_joint_configs(robot_id)
        targets = _build_target_map(configs, args.arm, args.gripper, args.units)
        targets = _clamp_targets(configs, targets)

        targets_prev = targets.copy()
        
        _apply_joint_states(robot_id, targets)
        if GRIPPER_JOINT_INDICES:
            _apply_gripper_states(robot_id, targets)

        slider_controls: Dict[int, Tuple[int, int]] = {}
        if args.gui and args.sliders:
            for cfg in configs:
                if cfg.joint_type == p.JOINT_REVOLUTE:
                    lower = float(np.rad2deg(cfg.lower))
                    upper = float(np.rad2deg(cfg.upper))
                    default = float(np.rad2deg(targets[cfg.index]))
                    unit = "deg"
                    joint_type = p.JOINT_REVOLUTE
                else:
                    lower = cfg.lower
                    upper = cfg.upper
                    default = targets[cfg.index]
                    if cfg.joint_type == p.JOINT_PRISMATIC:
                        unit = "m"
                        joint_type = p.JOINT_PRISMATIC
                    else:
                        unit = "rad"
                        joint_type = cfg.joint_type
                label = f"{cfg.name} (idx {cfg.index}) [{unit}]"
                param_id = p.addUserDebugParameter(label, lower, upper, default)
                slider_controls[cfg.index] = (param_id, joint_type)
            print(
                "Sliders active. Adjust values to move the robot arm. Press Ctrl+C to exit."
            )
        else:
            if not (args.arm or args.gripper):
                print(
                    "No joint targets provided; using URDF defaults."
                    " Use --arm/--gripper to specify angles."
                )

        steps = 0
        max_steps = (
            int(np.ceil(max(args.hold_time, 0.0) / args.time_step))
            if not slider_controls
            else None
        )

        try:
            while True:
                if slider_controls:
                    for joint_index, (param_id, joint_type) in slider_controls.items():
                        raw_value = p.readUserDebugParameter(param_id)
                        if joint_type == p.JOINT_REVOLUTE:
                            targets[joint_index] = float(np.deg2rad(raw_value))
                        else:
                            targets[joint_index] = float(raw_value)

                        ALPHA = 0.15          # 平滑系数：越小越“稳”
                        DEADBAND = 0.003      # 死区：小于这个变化就忽略（弧度）
                        v_new = targets[joint_index]
                        v_old = targets_prev.get(joint_index, v_new)
                        if abs(v_new - v_old) < DEADBAND:
                            v_filt = v_old
                        else:
                            v_filt = (1 - ALPHA) * v_old + ALPHA * v_new
                        targets[joint_index] = v_filt

                if GRIPPER_JOINT_INDICES:
                    _apply_gripper_states(robot_id, targets)
                _command_all_joints(robot_id, configs, targets)
                p.stepSimulation()

                contacts = p.getContactPoints(robot_id, robot_id)
                hot = {(c[3], c[4]) for c in contacts if c[8] < 0.0 or c[9] > 1e-4}
                if hot:
                    print("Self contacts:", sorted(hot))

                targets_prev = targets.copy()

                if args.gui:
                    time.sleep(args.time_step)
                else:
                    # Sleep a little to avoid busy waiting even in DIRECT mode.
                    time.sleep(min(args.time_step, 0.01))
                if max_steps is not None:
                    steps += 1
                    if steps >= max_steps:
                        break
        except KeyboardInterrupt:
            print("Interrupted by user; shutting down...", file=sys.stderr)
    finally:
        p.disconnect()


if __name__ == "__main__":
    main()
