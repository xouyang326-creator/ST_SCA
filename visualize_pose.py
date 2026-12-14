"""Visualize one Human3.6M or COCO17 pose from a pose3d.npy file."""
import matplotlib
# 强制TkAgg交互式后端，必须放在plt import前面
matplotlib.use('TkAgg')



import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from structural_triangulation import create_human_tree


def draw_frame(ax, tree, pose, skeleton, frame_index, position=None, total=None):
    """Draw one pose with equal XYZ scale."""
    ax.clear()
    tree.draw_skeleton(ax, pose)
    center = (pose.min(axis=0) + pose.max(axis=0)) / 2
    radius = max(float(np.ptp(pose, axis=0).max()) / 2, 1e-6)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.view_init(elev=15, azim=-60)
    progress = f" | valid {position + 1}/{total}" if position is not None else ""
    ax.set_title(f"Structural Triangulation — {skeleton} — frame {frame_index}{progress}")


def camera_to_upright(poses):
    """Rotate this project's clockwise-mounted camera coordinates for display.

    Raw camera axes are mapped as (X_display, Y_display, Z_display) =
    (Y_camera, Z_camera, X_camera), so physical up is shown along +Z.
    """
    return poses[..., [1, 2, 0]]


def main():
    parser = argparse.ArgumentParser(
        description="Visualize a frame from an exported 3D pose array."
    )
    parser.add_argument(
        "--experiment-dir",
        required=True,
        help="Experiment directory containing pose3d.npy.",
    )
    parser.add_argument(
        "--frame", type=int,
        help="Zero-based array index; defaults to the first finite 3D frame.",
    )
    parser.add_argument(
        "--skeleton", choices=("human36m", "coco17"), default="human36m",
        help="Skeleton definition used to connect the 17 joints.",
    )
    parser.add_argument(
        "--output",
        help="Optional image path. When omitted, open an interactive Matplotlib window.",
    )
    parser.add_argument(
        "--browse", action="store_true",
        help="Browse finite poses with Left/Right keys, skipping invalid frames.",
    )
    parser.add_argument(
        "--upright", action="store_true",
        help="Display clockwise-mounted camera coordinates with physical up on +Z.",
    )
    args = parser.parse_args()
    if args.browse and args.output:
        parser.error("--browse cannot be combined with --output.")

    pose_path = Path(args.experiment_dir) / "pose3d.npy"
    poses = np.load(pose_path)
    if args.upright:
        poses = camera_to_upright(poses)
    finite_frames = np.all(np.isfinite(poses), axis=(1, 2))
    valid_indices = np.where(finite_frames)[0]
    if not len(valid_indices):
        parser.error("pose3d.npy contains no finite 3D frames.")
    if args.frame is None:
        frame_index = int(valid_indices[0])
    else:
        frame_index = args.frame
    if not 0 <= frame_index < len(poses):
        parser.error(f"--frame must be between 0 and {len(poses) - 1}.")
    if not finite_frames[frame_index]:
        parser.error(
            f"Frame {frame_index} is invalid (contains NaN); select an index from "
            "valid_pose3d_mask.npy."
        )

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")
    tree = create_human_tree(args.skeleton)
    draw_frame(ax, tree, poses[frame_index], args.skeleton, frame_index)
    fig.tight_layout()

    if args.browse:
        state = {"position": int(np.where(valid_indices == frame_index)[0][0])}

        def show_position(position):
            state["position"] = min(max(position, 0), len(valid_indices) - 1)
            index = int(valid_indices[state["position"]])
            draw_frame(ax, tree, poses[index], args.skeleton, index,
                       state["position"], len(valid_indices))
            fig.canvas.draw_idle()
            print(f"Showing frame {index} ({state['position'] + 1}/{len(valid_indices)})")

        def on_key(event):
            if event.key in ("right", "d", " "):
                show_position(state["position"] + 1)
            elif event.key in ("left", "a"):
                show_position(state["position"] - 1)
            elif event.key == "home":
                show_position(0)
            elif event.key == "end":
                show_position(len(valid_indices) - 1)

        fig.canvas.mpl_connect("key_press_event", on_key)
        print("Browse mode: Right/D/Space = next, Left/A = previous, Home/End = first/last")
        show_position(state["position"])
        plt.show()
    elif args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Written visualization to {output_path}")
    else:
        print(f"Showing frame {frame_index}")
        plt.show()


if __name__ == "__main__":
    main()
