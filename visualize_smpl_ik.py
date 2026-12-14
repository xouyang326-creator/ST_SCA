"""Render every valid SMPL IK result in smpl_params_ik.npz to an MP4 video."""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from fit_coco17_to_smpl import DEFAULT_J_REGRESSOR, DEFAULT_MODEL, resolve_device
from validate_smpl_ik import COCO_EDGES, SMPL_EDGES, load_smpl_joints


def draw_skeleton(axis, joints, coco_joints, frame_index, position, total, radius, elev, azim):
    axis.clear()
    for parent, child in SMPL_EDGES:
        axis.plot(*joints[[parent, child]].T, color="tab:orange", linewidth=2.5,
                  label="SMPL 24 joints" if (parent, child) == SMPL_EDGES[0] else None)
    axis.scatter(joints[:, 0], joints[:, 1], joints[:, 2], c="tab:orange", s=22)
    all_joints = joints
    if coco_joints is not None:
        for parent, child in COCO_EDGES:
            axis.plot(*coco_joints[[parent, child]].T, color="tab:blue", linewidth=2,
                      linestyle="--", label="Triangulated COCO17" if (parent, child) == COCO_EDGES[0] else None)
        axis.scatter(coco_joints[:, 0], coco_joints[:, 1], coco_joints[:, 2],
                     c="tab:blue", s=30, marker="x", linewidths=1.5)
        all_joints = np.concatenate((joints, coco_joints), axis=0)
        axis.legend(loc="upper right")
    center = (all_joints.min(axis=0) + all_joints.max(axis=0)) / 2
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)
    axis.set_xlabel("X (m)")
    axis.set_ylabel("Y (m)")
    axis.set_zlabel("Z (m)")
    axis.view_init(elev=elev, azim=azim)
    title = "SMPL IK + triangulated COCO17" if coco_joints is not None else "SMPL IK"
    axis.set_title(f"{title} | source array frame {frame_index} | valid {position}/{total}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smpl-params", required=True)
    parser.add_argument("--pose3d-dir",
                        help="Optional directory with pose3d.npy to overlay triangulated COCO17 joints.")
    parser.add_argument("--output", help="Output MP4 path; omit when using --browse.")
    parser.add_argument("--browse", action="store_true",
                        help="Open an interactive window and step through valid IK frames.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--h36m-jregressor", type=Path, default=DEFAULT_J_REGRESSOR)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=800)
    parser.add_argument("--upright", action="store_true",
                        help="Display camera coordinates as (Y, Z, X), with physical up on +Z.")
    parser.add_argument("--elev", type=float, default=15.0,
                        help="Initial Matplotlib elevation angle in degrees.")
    parser.add_argument("--azim", type=float, default=-60.0,
                        help="Initial Matplotlib azimuth angle in degrees.")
    args = parser.parse_args(argv)
    if args.fps <= 0 or args.width < 2 or args.height < 2:
        parser.error("--fps, --width and --height must be positive.")
    if not args.model_path.is_file() or not args.h36m_jregressor.is_file():
        parser.error("HybrIK SMPL model or H36M joint regressor is missing.")
    if not args.output and not args.browse:
        parser.error("provide --output to render an MP4 or use --browse for an interactive window.")

    params = np.load(args.smpl_params)
    joints = load_smpl_joints(params, args.model_path, args.h36m_jregressor,
                              resolve_device(args.device), args.batch_size)
    coco_joints = None
    if args.pose3d_dir:
        pose_path = Path(args.pose3d_dir) / "pose3d.npy"
        if not pose_path.is_file():
            parser.error(f"pose3d.npy does not exist: {pose_path}")
        coco_joints = np.load(pose_path).astype(np.float32) * 0.01
        if coco_joints.shape != (len(joints), 17, 3):
            parser.error(
                f"Expected pose3d.npy shape ({len(joints)}, 17, 3), got {coco_joints.shape}."
            )
    if args.upright:
        # Matches stereo_pose_pipeline.camera_to_upright(): raw camera axes
        # (X, Y, Z) become display axes (Y, Z, X).
        joints = joints[..., [1, 2, 0]]
        if coco_joints is not None:
            coco_joints = coco_joints[..., [1, 2, 0]]
    valid = params["valid_mask"].astype(bool) & np.all(np.isfinite(joints), axis=(1, 2))
    if coco_joints is not None:
        valid &= np.all(np.isfinite(coco_joints), axis=(1, 2))
    indices = np.flatnonzero(valid)
    if not len(indices):
        raise RuntimeError("No finite valid IK frames are available to render.")
    extent_joints = joints[valid]
    if coco_joints is not None:
        extent_joints = np.concatenate((extent_joints, coco_joints[valid]), axis=1)
    extents = np.ptp(extent_joints, axis=1)
    radius = max(float(np.percentile(extents.max(axis=1), 95) / 2), 0.5)

    if args.browse:
        figure = plt.figure(figsize=(8, 8))
        axis = figure.add_subplot(111, projection="3d")
        state = {"position": 0}

        def show(position):
            state["position"] = min(max(position, 0), len(indices) - 1)
            frame_index = int(indices[state["position"]])
            draw_skeleton(axis, joints[frame_index],
                          None if coco_joints is None else coco_joints[frame_index], frame_index,
                          state["position"] + 1, len(indices), radius,
                          args.elev, args.azim)
            figure.canvas.draw_idle()
            print(f"Showing source array frame {frame_index} "
                  f"({state['position'] + 1}/{len(indices)})")

        def on_key(event):
            if event.key in ("right", "d", " "):
                show(state["position"] + 1)
            elif event.key in ("left", "a"):
                show(state["position"] - 1)
            elif event.key == "home":
                show(0)
            elif event.key == "end":
                show(len(indices) - 1)

        figure.canvas.mpl_connect("key_press_event", on_key)
        print("Browse: Right/D/Space = next; Left/A = previous; Home/End = first/last; close window to exit.")
        show(0)
        plt.show()
        return

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
        (args.width, args.height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create video: {output_path}")
    figure = plt.figure(figsize=(args.width / 100, args.height / 100), dpi=100)
    axis = figure.add_subplot(111, projection="3d")
    try:
        for position, frame_index in enumerate(indices, start=1):
            draw_skeleton(axis, joints[frame_index],
                          None if coco_joints is None else coco_joints[frame_index],
                          int(frame_index), position, len(indices), radius,
                          args.elev, args.azim)
            figure.tight_layout()
            figure.canvas.draw()
            rgba = np.asarray(figure.canvas.buffer_rgba())
            bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
            writer.write(bgr)
    finally:
        writer.release()
        plt.close(figure)
    print(f"Rendered valid IK frames: {len(indices)}")
    print(f"Written: {output_path}")


if __name__ == "__main__":
    main()
