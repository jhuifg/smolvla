import argparse
import sys
import time
from pathlib import Path

import numpy as np

# Ensure the script can import the environment when executed from repository root
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from Fr5_env import FR5_Env  # noqa: E402


def _draw_marker(client, position, marker_ids, axis_length=0.05):
    """Create or refresh a debug marker at the specified position."""
    for marker_id in marker_ids:
        client.removeUserDebugItem(marker_id)
    marker_ids.clear()

    pos = np.asarray(position, dtype=np.float32)

    # Central point
    marker_ids.append(
        client.addUserDebugPoints(
            pointPositions=[pos.tolist()],
            pointColorsRGB=[[1.0, 0.1, 0.1]],
            pointSize=12,
        )
    )

    # Local axes cross for visual reference
    axes = [
        (np.array([axis_length, 0.0, 0.0]), [1.0, 0.0, 0.0]),
        (np.array([0.0, axis_length, 0.0]), [0.0, 1.0, 0.0]),
        (np.array([0.0, 0.0, axis_length]), [0.0, 0.0, 1.0]),
    ]

    for offset, color in axes:
        start = (pos - offset).tolist()
        end = (pos + offset).tolist()
        marker_ids.append(
            client.addUserDebugLine(start, end, lineColorRGB=color, lineWidth=2.0)
        )

    return pos


def run_visualization(gui: bool, duration: float, update_interval: float, log_only: bool):
    env = FR5_Env(gui=gui)

    try:
        try:
            env.reset()
        except TypeError:
            # Some versions of gym return tuple (obs, info)
            env.reset()

        client = env.p
        marker_ids = []
        next_log_time = 0.0
        end_time = None if duration <= 0 else time.time() + duration

        # Initial marker
        position = env._get_gripper_center_position()
        _draw_marker(client, position, marker_ids)
        print(f"Initial gripper center: {position}")

        print(
            "Press Ctrl+C to exit. Close the GUI window manually if running with --gui."
        )

        while True:
            client.stepSimulation()
            now = time.time()

            if now >= next_log_time:
                position = env._get_gripper_center_position()
                _draw_marker(client, position, marker_ids)
                if not log_only:
                    print(
                        f"[{now:.2f}] Gripper center: "
                        f"({position[0]:.4f}, {position[1]:.4f}, {position[2]:.4f})"
                    )
                next_log_time = now + max(0.01, update_interval)

            if end_time is not None and now >= end_time:
                break

            time.sleep(1.0 / 240.0)

    except KeyboardInterrupt:
        print("\nVisualization interrupted by user.")
    finally:
        try:
            env.p.disconnect()
        except Exception:
            pass


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize the FR5 gripper center position in PyBullet."
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch PyBullet with GUI for visual inspection (default: headless).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=15.0,
        help="Seconds to keep the simulation running (<=0 keeps it open until interrupted).",
    )
    parser.add_argument(
        "--update-interval",
        type=float,
        default=0.5,
        help="Seconds between marker refresh and console logging.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress recurring console logs and only print the initial position.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_visualization(
        gui=args.gui,
        duration=args.duration,
        update_interval=args.update_interval,
        log_only=args.quiet,
    )
