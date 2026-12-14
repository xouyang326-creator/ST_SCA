"""Validate stereo calibration with paired checkerboard images."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml


def load_calibration(path):
    with open(path, "r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    k0 = np.asarray(data["camera0"]["camera_matrix"], dtype=np.float64)
    d0 = np.asarray(data["camera0"]["distortion_coefficients"], dtype=np.float64)
    k1 = np.asarray(data["camera1"]["camera_matrix"], dtype=np.float64)
    d1 = np.asarray(data["camera1"]["distortion_coefficients"], dtype=np.float64)
    rotation = np.asarray(data["stereo"]["rotation_camera0_to_camera1"], dtype=np.float64)
    translation = np.asarray(data["stereo"]["translation_camera0_to_camera1"], dtype=np.float64)
    return k0, d0, k1, d1, rotation, translation


def skew(vector):
    x, y, z = np.asarray(vector).reshape(3)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--cols", type=int, default=6,
                        help="Checkerboard inner-corner columns.")
    parser.add_argument("--rows", type=int, default=8,
                        help="Checkerboard inner-corner rows.")
    args = parser.parse_args()

    frames_dir = Path(args.frames_dir)
    left_paths = sorted(frames_dir.glob("camera0_*.png"))
    if not left_paths:
        raise RuntimeError(f"No camera0_*.png images found in {frames_dir}.")

    k0, d0, k1, d1, rotation, translation = load_calibration(args.calibration)
    essential = skew(translation) @ rotation
    focal = 0.25 * (k0[0, 0] + k0[1, 1] + k1[0, 0] + k1[1, 1])
    errors = []
    pair_count = 0
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY

    for left_path in left_paths:
        suffix = left_path.name[len("camera0_"):] if left_path.name.startswith("camera0_") else left_path.name
        right_path = frames_dir / f"camera1_{suffix}"
        print("left_path:", left_path)
        print("right_path:", right_path)
        left_image = cv2.imread(str(left_path), cv2.IMREAD_GRAYSCALE)
        right_image = cv2.imread(str(right_path), cv2.IMREAD_GRAYSCALE)
        if left_image is None or right_image is None:
            continue
        ok0, corners0 = cv2.findChessboardCornersSB(
            left_image, (args.cols, args.rows), flags=flags)
        ok1, corners1 = cv2.findChessboardCornersSB(
            right_image, (args.cols, args.rows), flags=flags)
        if not (ok0 and ok1):
            continue

        points0 = cv2.undistortPoints(corners0, k0, d0).reshape(-1, 2)
        points1 = cv2.undistortPoints(corners1, k1, d1).reshape(-1, 2)
        homogeneous0 = np.column_stack((points0, np.ones(len(points0))))
        homogeneous1 = np.column_stack((points1, np.ones(len(points1))))
        lines1 = (essential @ homogeneous0.T).T
        lines0 = (essential.T @ homogeneous1.T).T
        numerator = np.abs(np.sum(homogeneous1 * lines1, axis=1))
        distance1 = numerator / np.linalg.norm(lines1[:, :2], axis=1)
        distance0 = numerator / np.linalg.norm(lines0[:, :2], axis=1)
        errors.extend((0.5 * (distance0 + distance1) * focal).tolist())
        pair_count += 1

    if not errors:
        raise RuntimeError("No checkerboard pairs were detected.")
    errors = np.asarray(errors)
    print(f"Detected checkerboard pairs: {pair_count}/{len(left_paths)}")
    print(f"Median epipolar error: {np.median(errors):.3f} px")
    print(f"Mean epipolar error: {np.mean(errors):.3f} px")
    print(f"95th percentile: {np.percentile(errors, 95):.3f} px")


if __name__ == "__main__":
    main()
