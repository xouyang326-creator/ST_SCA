"""Visualise and quantify a HybrIK-SMPL IK result against stereo COCO17 data."""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from coco17_to_hybrik import COCO
from fit_coco17_to_smpl import (
    DEFAULT_J_REGRESSOR,
    DEFAULT_MODEL,
    load_hybrik_smpl_layer,
    resolve_device,
)


# (COCO index, stock-SMPL joint index, human-readable name). Only these are
# directly observed by COCO and should influence the validation error.
OBSERVED_JOINTS = (
    (COCO["left_hip"], 1, "left_hip"), (COCO["right_hip"], 2, "right_hip"),
    (COCO["left_knee"], 4, "left_knee"), (COCO["right_knee"], 5, "right_knee"),
    (COCO["left_ankle"], 7, "left_ankle"), (COCO["right_ankle"], 8, "right_ankle"),
    (COCO["left_shoulder"], 16, "left_shoulder"), (COCO["right_shoulder"], 17, "right_shoulder"),
    (COCO["left_elbow"], 18, "left_elbow"), (COCO["right_elbow"], 19, "right_elbow"),
    (COCO["left_wrist"], 20, "left_wrist"), (COCO["right_wrist"], 21, "right_wrist"),
)
SMPL_EDGES = ((0, 1), (0, 2), (1, 4), (2, 5), (4, 7), (5, 8),
              (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),
              (9, 13), (9, 14), (13, 16), (14, 17), (16, 18),
              (17, 19), (18, 20), (19, 21))
COCO_EDGES = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11),
              (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))


def load_smpl_joints(params, model_path, h36m_jregressor, device, batch_size):
    valid = params["valid_mask"].astype(bool)
    indices = np.flatnonzero(valid)
    output = np.full((len(valid), 24, 3), np.nan, dtype=np.float32)
    layer_cls = load_hybrik_smpl_layer()
    layer = layer_cls(str(model_path), np.load(h36m_jregressor).astype(np.float32), gender="neutral").to(device).eval()
    betas = torch.from_numpy(params["betas"].astype(np.float32)).to(device)[None]
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            selected = indices[start:start + batch_size]
            pose = torch.from_numpy(params["body_pose"][selected].astype(np.float32)).to(device)
            orient = torch.from_numpy(params["global_orient"][selected].astype(np.float32)).to(device)
            transl = torch.from_numpy(params["transl"][selected].astype(np.float32)).to(device)
            result = layer(pose, betas.expand(len(selected), -1), orient, transl=transl, return_verts=False)
            output[selected] = result.joints.cpu().numpy()
    return output


def project(points, projection):
    homogeneous = np.concatenate((points, np.ones(points.shape[:-1] + (1,))), axis=-1)
    projected = homogeneous @ projection.T
    return projected[..., :2] / projected[..., 2:3]


def draw_3d(coco, smpl, output_path, frame_index):
    figure = plt.figure(figsize=(10, 5))
    axes = (figure.add_subplot(121, projection="3d"), figure.add_subplot(122, projection="3d"))
    for axis, points, edges, title, color in (
        (axes[0], coco, COCO_EDGES, "Triangulated COCO17", "tab:blue"),
        (axes[1], smpl, SMPL_EDGES, "HybrIK SMPL IK", "tab:orange"),
    ):
        axis.scatter(points[:, 0], points[:, 1], points[:, 2], c=color, s=24)
        for left, right in edges:
            axis.plot(*points[[left, right]].T, c=color, linewidth=2)
        center = points.mean(axis=0)
        radius = max(np.ptp(points, axis=0).max() / 2, 0.5)
        axis.set(xlim=(center[0] - radius, center[0] + radius),
                 ylim=(center[1] - radius, center[1] + radius),
                 zlim=(center[2] - radius, center[2] + radius), title=title)
        axis.set_xlabel("X (m)"); axis.set_ylabel("Y (m)"); axis.set_zlabel("Z (m)")
    figure.suptitle(f"Frame {frame_index}: COCO17 vs SMPL IK")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def draw_reprojection(observed, projected, output_path, frame_index):
    """Save left/right undistorted COCO versus SMPL projected joint plots."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for camera, axis in enumerate(axes):
        axis.scatter(observed[camera, :, 0], observed[camera, :, 1],
                     c="tab:blue", marker="o", label="COCO17 (undistorted)")
        axis.scatter(projected[camera, :, 0], projected[camera, :, 1],
                     c="tab:orange", marker="x", label="SMPL projection")
        for point_a, point_b in zip(observed[camera], projected[camera]):
            axis.plot((point_a[0], point_b[0]), (point_a[1], point_b[1]),
                      color="0.55", linewidth=0.8)
        axis.invert_yaxis()
        axis.set_aspect("equal", adjustable="box")
        axis.set_title(f"Camera {camera}")
        axis.set_xlabel("u (px)")
        axis.set_ylabel("v (px)")
        axis.legend(loc="best")
    figure.suptitle(f"Frame {frame_index}: COCO17 versus SMPL reprojection")
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose3d-dir", required=True)
    parser.add_argument("--smpl-params", required=True)
    parser.add_argument("--pose2d-dir", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--h36m-jregressor", type=Path, default=DEFAULT_J_REGRESSOR)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--swap-cameras", action="store_true",
        help="Treat stored view 1 as calibration camera0 and stored view 0 as camera1.",
    )
    args = parser.parse_args(argv)
    if not args.model_path.is_file() or not args.h36m_jregressor.is_file():
        parser.error("HybrIK SMPL model or H36M joint regressor is missing.")

    pose3d_dir = Path(args.pose3d_dir)
    coco_m = np.load(pose3d_dir / "hybrik_input.npz")["skeleton_world"].astype(np.float64)
    # skeleton_world is HybrIK29. Recover the native COCO measurements from
    # pose3d.npy then convert project units from centimetres to metres.
    coco = np.load(pose3d_dir / "pose3d.npy").astype(np.float64) * 0.01
    params = np.load(args.smpl_params)
    valid = params["valid_mask"].astype(bool)
    if valid.shape != (len(coco),):
        raise ValueError("SMPL valid mask and pose3d frame count differ.")
    smpl = load_smpl_joints(params, args.model_path, args.h36m_jregressor,
                            resolve_device(args.device), args.batch_size)

    coco_indices = np.array([item[0] for item in OBSERVED_JOINTS])
    smpl_indices = np.array([item[1] for item in OBSERVED_JOINTS])
    names = [item[2] for item in OBSERVED_JOINTS]
    joint_error_m = np.linalg.norm(smpl[:, smpl_indices] - coco[:, coco_indices], axis=-1)
    finite = valid & np.all(np.isfinite(joint_error_m), axis=1)
    if not finite.any():
        raise RuntimeError("No valid finite frames for validation.")

    with open(args.calibration, encoding="utf-8") as stream:
        calibration = yaml.safe_load(stream)
    k0 = np.asarray(calibration["camera0"]["camera_matrix"], dtype=np.float64)
    k1 = np.asarray(calibration["camera1"]["camera_matrix"], dtype=np.float64)
    d0 = np.asarray(calibration["camera0"]["distortion_coefficients"], dtype=np.float64)
    d1 = np.asarray(calibration["camera1"]["distortion_coefficients"], dtype=np.float64)
    rotation = np.asarray(calibration["stereo"]["rotation_camera0_to_camera1"], dtype=np.float64)
    translation = np.asarray(calibration["stereo"]["translation_camera0_to_camera1"], dtype=np.float64).reshape(3, 1)
    projections = (k0 @ np.hstack((np.eye(3), np.zeros((3, 1)))),
                   k1 @ np.hstack((rotation, translation)))
    keypoints = np.load(Path(args.pose2d_dir) / "keypoints_2d.npy")
    if args.swap_cameras:
        keypoints = keypoints[:, [1, 0]]
    undistorted = np.empty_like(keypoints, dtype=np.float64)
    undistorted[:, 0] = cv2.undistortPoints(keypoints[:, 0].reshape(-1, 1, 2), k0, d0, P=k0).reshape(keypoints.shape[0], 17, 2)
    undistorted[:, 1] = cv2.undistortPoints(keypoints[:, 1].reshape(-1, 1, 2), k1, d1, P=k1).reshape(keypoints.shape[0], 17, 2)

    # Calibration uses centimetres while SMPL data is in metres.
    smpl_cm = smpl * 100
    reprojection_px = []
    projected_points = []
    for camera, projection in enumerate(projections):
        estimated = project(smpl_cm[:, smpl_indices], projection)
        projected_points.append(estimated)
        reprojection_px.append(np.linalg.norm(estimated - undistorted[:, camera, coco_indices], axis=-1))
    reprojection_px = np.stack(reprojection_px, axis=1)
    projected_points = np.stack(projected_points, axis=1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_index = int(np.flatnonzero(finite)[0])
    draw_3d(coco[sample_index], smpl[sample_index], output_dir / f"frame_{sample_index:06d}_3d.png", sample_index)
    draw_reprojection(
        undistorted[sample_index][:, coco_indices], projected_points[sample_index],
        output_dir / f"frame_{sample_index:06d}_reprojection.png", sample_index,
    )
    report = {
        "frame_count": int(len(coco)), "valid_frames": int(finite.sum()), "sample_frame": sample_index,
        "mean_joint_error_mm": float(joint_error_m[finite].mean() * 1000),
        "median_joint_error_mm": float(np.median(joint_error_m[finite]) * 1000),
        "mean_reprojection_error_px": float(reprojection_px[finite].mean()),
        "median_reprojection_error_px": float(np.median(reprojection_px[finite])),
        "per_joint_mean_error_mm": {name: float(joint_error_m[finite, idx].mean() * 1000) for idx, name in enumerate(names)},
        "calibration_status": calibration.get("usage_status", {}),
        "cameras_swapped_before_calibration": bool(args.swap_cameras),
        "warning": "This calibration file marks safe_for_current_video_triangulation=false.",
    }
    with open(output_dir / "validation_report.json", "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))
    print(f"Written 3D comparison: {output_dir / f'frame_{sample_index:06d}_3d.png'}")
    print(f"Written reprojection: {output_dir / f'frame_{sample_index:06d}_reprojection.png'}")
    print(f"Written report: {output_dir / 'validation_report.json'}")


if __name__ == "__main__":
    main()
