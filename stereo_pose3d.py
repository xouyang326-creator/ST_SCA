"""Run COCO17 Structural Triangulation on saved stereo YOLO-Pose results."""

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import yaml

from structural_triangulation import Pose3D_inference, create_human_tree


def load_calibration(path):
    with open(path, "r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    k0 = np.asarray(data["camera0"]["camera_matrix"], dtype=np.float64)
    d0 = np.asarray(data["camera0"]["distortion_coefficients"], dtype=np.float64)
    k1 = np.asarray(data["camera1"]["camera_matrix"], dtype=np.float64)
    d1 = np.asarray(data["camera1"]["distortion_coefficients"], dtype=np.float64)
    rotation = np.asarray(
        data["stereo"]["rotation_camera0_to_camera1"], dtype=np.float64)
    translation = np.asarray(
        data["stereo"]["translation_camera0_to_camera1"], dtype=np.float64).reshape(3, 1)
    projections = np.stack((
        k0 @ np.hstack((np.eye(3), np.zeros((3, 1)))),
        k1 @ np.hstack((rotation, translation)),
    ))
    return k0, d0, k1, d1, projections


def undistort(points, camera_matrix, distortion):
    return cv2.undistortPoints(
        points.reshape(-1, 1, 2), camera_matrix, distortion, P=camera_matrix
    ).reshape(points.shape)


def main():
    parser = argparse.ArgumentParser(
        description="Recover COCO17 3D poses using measured bone lengths and ST."
    )
    parser.add_argument("--data-dir", required=True,
                        help="Directory containing keypoints_2d.npy and confidences.npy.")
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--bone-lengths", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--method", choices=("ST", "LS", "Lagrangian"), default="ST")
    parser.add_argument("--n-steps", type=int, default=3)
    parser.add_argument("--min-confidence", type=float, default=0.4,
                        help="Require every joint in both views to meet this threshold.")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int,
                        help="Optional maximum number of valid frames to process.")
    parser.add_argument(
        "--swap-cameras", action="store_true",
        help="Swap video view 0/1 before applying calibration camera0/1 parameters.",
    )
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be at least 1.")
    if args.n_steps < 1:
        parser.error("--n-steps must be at least 1.")

    data_dir = Path(args.data_dir)
    keypoints = np.load(data_dir / "keypoints_2d.npy")
    confidences = np.load(data_dir / "confidences.npy")
    source_indices_path = data_dir / "source_frame_indices.npy"
    source_indices = (np.load(source_indices_path) if source_indices_path.exists()
                      else np.arange(len(keypoints), dtype=np.int32))
    if keypoints.shape[1:] != (2, 17, 2):
        raise ValueError(f"Expected keypoints shape (frames, 2, 17, 2), got {keypoints.shape}.")
    if confidences.shape != keypoints.shape[:3]:
        raise ValueError(f"Confidence shape {confidences.shape} does not match keypoints.")
    if args.swap_cameras:
        keypoints = keypoints[:, [1, 0]].copy()
        confidences = confidences[:, [1, 0]].copy()

    lengths = np.load(args.bone_lengths).astype(np.float64).reshape(-1, 1)
    if lengths.shape != (16, 1) or np.any(~np.isfinite(lengths)) or np.any(lengths <= 0):
        raise ValueError("Bone lengths must be a finite, positive (16, 1) array.")

    k0, d0, k1, d1, projections = load_calibration(args.calibration)
    corrected = np.empty_like(keypoints, dtype=np.float64)
    corrected[:, 0] = undistort(keypoints[:, 0], k0, d0)
    corrected[:, 1] = undistort(keypoints[:, 1], k1, d1)

    candidates = np.where(np.min(confidences, axis=(1, 2)) >= args.min_confidence)[0]
    candidates = candidates[::args.stride]
    if args.max_frames is not None:
        candidates = candidates[:args.max_frames]
    if not len(candidates):
        raise RuntimeError("No frames meet --min-confidence; lower the threshold.")

    poses = np.full((len(keypoints), 17, 3), np.nan, dtype=np.float64)
    valid = np.zeros(len(keypoints), dtype=bool)
    tree = create_human_tree("coco17")
    failures = []
    start = time.time()
    for count, frame_index in enumerate(candidates, start=1):
        try:
            pose = Pose3D_inference(
                2, tree, corrected[frame_index], confidences[frame_index], lengths,
                projections, args.method, args.n_steps,
            )
            if np.all(np.isfinite(pose)):
                poses[frame_index] = pose
                valid[frame_index] = True
            else:
                failures.append(int(frame_index))
        except np.linalg.LinAlgError:
            failures.append(int(frame_index))
        if count % 100 == 0:
            print(f"Processed {count}/{len(candidates)} candidate frames")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "pose3d.npy", poses)
    np.save(output_dir / "valid_pose3d_mask.npy", valid)
    np.save(output_dir / "source_frame_indices.npy", source_indices)
    np.save(output_dir / "projections.npy", projections)
    np.save(output_dir / "bone_lengths.npy", lengths)
    np.save(output_dir / "failed_candidate_indices.npy",
            np.asarray(failures, dtype=np.int32))

    print(f"Input frames: {len(keypoints)}")
    print(f"Camera views swapped: {args.swap_cameras}")
    print(f"Candidate frames: {len(candidates)}")
    print(f"Successful 3D frames: {int(valid.sum())}")
    print(f"Failed candidate frames: {len(failures)}")
    print(f"Elapsed: {time.time() - start:.3f} s")
    print(f"Written: {output_dir / 'pose3d.npy'}")


if __name__ == "__main__":
    main()
