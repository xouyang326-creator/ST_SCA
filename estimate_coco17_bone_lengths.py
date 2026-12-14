"""Estimate one person's 16 COCO17 tree-edge lengths from stereo 2D poses."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from get_bone_lengths import bone_length_estimate
from structural_triangulation import create_human_tree


def matrix(values):
    return np.asarray(values, dtype=np.float64)


def undistort_keypoints(keypoints, camera_matrix, distortion):
    """Undistort pixel keypoints while retaining pixel coordinates via P=K."""
    output = np.empty_like(keypoints, dtype=np.float64)
    for frame_index in range(len(keypoints)):
        output[frame_index] = cv2.undistortPoints(
            keypoints[frame_index].reshape(-1, 1, 2),
            camera_matrix,
            distortion,
            P=camera_matrix,
        ).reshape(17, 2)
    return output


def main():
    parser = argparse.ArgumentParser(
        description="Estimate COCO17 bone lengths from stereo YOLO-Pose results."
    )
    parser.add_argument("--data-dir", default="data/stereo_yolo_640x480",
                        help="Directory containing keypoints_2d.npy and confidences.npy.")
    parser.add_argument("--calibration", default="data/stereo_yolo/stereo_calibration_640x480.yaml",
                        help="Stereo calibration YAML file.")
    parser.add_argument("--output", default="data/bone_lengths/my_subject_coco17_estimated.npy",
                        help="Output .npy path for the (16, 1) bone-length array.")
    parser.add_argument("--min-confidence", type=float, default=0.4,
                        help="Minimum confidence required for every joint in both views.")
    parser.add_argument("--max-samples", type=int, default=100,
                        help="Maximum number of uniformly selected calibration-pose frames.")
    parser.add_argument("--symmetric-reducer", choices=("max", "mean"), default="max",
                        help="How to make paired left/right bones equal (default: max).")
    parser.add_argument(
        "--swap-cameras", action="store_true",
        help="Swap video view 0/1 before applying calibration camera0/1 parameters.",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    keypoints = np.load(data_dir / "keypoints_2d.npy")
    confidences = np.load(data_dir / "confidences.npy")
    if keypoints.ndim != 4 or keypoints.shape[1:] != (2, 17, 2):
        raise ValueError(f"Expected keypoints shape (n_frames, 2, 17, 2), got {keypoints.shape}.")
    if confidences.shape != keypoints.shape[:3]:
        raise ValueError(f"Confidence shape {confidences.shape} does not match keypoints.")
    if args.swap_cameras:
        keypoints = keypoints[:, [1, 0]].copy()
        confidences = confidences[:, [1, 0]].copy()

    with open(args.calibration, "r", encoding="utf-8") as calibration_file:
        calibration = yaml.safe_load(calibration_file)

    K0 = matrix(calibration["camera0"]["camera_matrix"])
    K1 = matrix(calibration["camera1"]["camera_matrix"])
    D0 = matrix(calibration["camera0"]["distortion_coefficients"])
    D1 = matrix(calibration["camera1"]["distortion_coefficients"])
    R = matrix(calibration["stereo"]["rotation_camera0_to_camera1"])
    T = matrix(calibration["stereo"]["translation_camera0_to_camera1"])

    # The projection matrices use camera0 as the world-coordinate origin.
    P0 = K0 @ np.hstack((np.eye(3), np.zeros((3, 1))))
    P1 = K1 @ np.hstack((R, T))
    projections = np.stack((P0, P1))
    projections_per_frame = np.repeat(projections[None, ...], len(keypoints), axis=0)

    undistorted = np.empty_like(keypoints, dtype=np.float64)
    undistorted[:, 0] = undistort_keypoints(keypoints[:, 0], K0, D0)
    undistorted[:, 1] = undistort_keypoints(keypoints[:, 1], K1, D1)

    good_frames = np.where(
        np.min(confidences, axis=(1, 2)) >= args.min_confidence
    )[0]
    if not len(good_frames):
        raise RuntimeError("No frames satisfy --min-confidence; lower the threshold.")
    sample_count = min(args.max_samples, len(good_frames))
    samples = good_frames[np.linspace(0, len(good_frames) - 1, sample_count, dtype=int)]

    # COCO output remains in its native order; do not use the Human3.6M flip.
    tree = create_human_tree("coco17")
    print(args)
    lengths = bone_length_estimate(
        pts_2d=undistorted,
        confs=confidences,
        human_tree=tree,
        Projections=projections_per_frame,
        ORDER=np.arange(17),
        samples=samples,
        symmetric_reducer=args.symmetric_reducer,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, lengths)
    np.save(output_path.with_name(output_path.stem + "_projections.npy"), projections)

    print(f"Input frames: {len(keypoints)}")
    print(f"Selected frames: {len(samples)}")
    print(f"Camera views swapped: {args.swap_cameras}")
    print(f"Symmetric reducer: {args.symmetric_reducer}")
    print(f"Written bone lengths: {output_path}")
    print(f"Bone-length shape: {lengths.shape}")
    print(lengths)


if __name__ == "__main__":
    main()
