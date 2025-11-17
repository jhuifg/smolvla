#!/usr/bin/env python3
"""Utility script to inspect a URDF model's joints and links using PyBullet."""
from __future__ import annotations

import argparse
import os
import sys
from typing import Iterable

import pybullet as p
import pybullet_data

PROJECT_ROOT = os.path.dirname(os.path.abspath(os.path.join(__file__, os.pardir)))
DEFAULT_URDF = os.path.join(PROJECT_ROOT, "fr303-1", "arm_description", "urdf", "fr303_with_gripper.urdf")


def add_search_paths(additional_paths: Iterable[str]) -> None:
    """Register URDF search paths for PyBullet."""
    for path in additional_paths:
        if not os.path.isdir(path):
            continue
        p.setAdditionalSearchPath(path)


def connect(gui: bool) -> int:
    connection_mode = p.GUI if gui else p.DIRECT
    client_id = p.connect(connection_mode)
    if client_id < 0:
        raise RuntimeError("Failed to connect to PyBullet.")
    return client_id


def load_body(urdf_path: str, gui: bool) -> int:
    body_id = p.loadURDF(urdf_path, useFixedBase=True)
    if body_id < 0:
        raise RuntimeError(f"Failed to load URDF: {urdf_path}")
    return body_id


def print_model_info(body_id: int, urdf_path: str) -> None:
    print(f"Loaded URDF path : {urdf_path}")

    base_info = p.getBodyInfo(body_id)
    if base_info is not None and len(base_info) >= 2:
        model_name = base_info[0].decode("utf-8") if isinstance(base_info[0], bytes) else base_info[0]
        base_name = base_info[1].decode("utf-8") if isinstance(base_info[1], bytes) else base_info[1]
    else:
        model_name = "<unknown>"
        base_name = "<unknown>"

    print(f"Model name       : {model_name}")
    print(f"Base link name   : {base_name}")

    num_joints = p.getNumJoints(body_id)
    print(f"Joint count      : {num_joints}")
    print("\nIndex | Joint Name              | Link Name               | Parent Index | Joint Type")
    print("-" * 86)

    joint_type_lookup = {
        p.JOINT_FIXED: "FIXED",
        p.JOINT_REVOLUTE: "REVOLUTE",
        p.JOINT_PRISMATIC: "PRISMATIC",
        p.JOINT_PLANAR: "PLANAR",
        p.JOINT_SPHERICAL: "SPHERICAL",
    }

    for joint_index in range(num_joints):
        joint_info = p.getJointInfo(body_id, joint_index)
        joint_name = joint_info[1].decode("utf-8") if isinstance(joint_info[1], bytes) else joint_info[1]
        link_name = joint_info[12].decode("utf-8") if isinstance(joint_info[12], bytes) else joint_info[12]
        parent_index = joint_info[16]
        joint_type = joint_type_lookup.get(joint_info[2], str(joint_info[2]))

        print(
            f"{joint_index:5d} | {joint_name:<22} | {link_name:<22} | "
            f"{parent_index:12d} | {joint_type}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--urdf",
        type=str,
        default=DEFAULT_URDF,
        help="Path to the URDF file to inspect (default: %(default)s)",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Use PyBullet GUI instead of DIRECT mode.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    urdf_path = args.urdf
    if not os.path.isabs(urdf_path):
        urdf_path = os.path.abspath(os.path.join(PROJECT_ROOT, urdf_path))

    if not os.path.exists(urdf_path):
        print(f"URDF file not found: {urdf_path}", file=sys.stderr)
        return 1

    client_id = connect(gui=args.gui)
    try:
        add_search_paths([pybullet_data.getDataPath(), PROJECT_ROOT])
        body_id = load_body(urdf_path, gui=args.gui)
        print_model_info(body_id, urdf_path)
    finally:
        p.disconnect(client_id)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
