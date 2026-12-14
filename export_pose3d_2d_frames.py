"""Export source video frames corresponding to valid recovered 3D poses."""

import argparse
from pathlib import Path

import cv2
import numpy as np


COCO_EDGES = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),
)


def draw_pose(image, points, scores, threshold):
    valid = scores >= threshold
    for start, end in COCO_EDGES:
        if valid[start] and valid[end]:
            cv2.line(image, tuple(np.rint(points[start]).astype(int)),
                     tuple(np.rint(points[end]).astype(int)), (255, 180, 0), 2)
    for index, point in enumerate(points):
        if valid[index]:
            x, y = np.rint(point).astype(int)
            cv2.circle(image, (x, y), 4, (0, 0, 255), -1)
            cv2.putText(image, str(index), (x + 5, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1,
                        cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="Original side-by-side stereo video.")
    parser.add_argument("--data-dir", required=True,
                        help="YOLO result directory containing 2D arrays.")
    parser.add_argument("--pose3d-dir", required=True,
                        help="3D result directory containing valid_pose3d_mask.npy.")
    parser.add_argument("--keypoint-confidence", type=float, default=0.25)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    pose3d_dir = Path(args.pose3d_dir)
    keypoints = np.load(data_dir / "keypoints_2d.npy")
    confidences = np.load(data_dir / "confidences.npy")
    valid_3d = np.load(pose3d_dir / "valid_pose3d_mask.npy").astype(bool)
    source_indices_path = data_dir / "source_frame_indices.npy"
    source_indices = (np.load(source_indices_path) if source_indices_path.exists()
                      else np.arange(len(keypoints)))
    if len(valid_3d) != len(keypoints) or len(source_indices) != len(keypoints):
        raise ValueError("2D arrays, source indices and 3D valid mask have different lengths.")

    selected = np.where(valid_3d)[0]
    if not len(selected):
        raise RuntimeError("No valid 3D frames were found.")
    source_to_array = {int(source_indices[i]): int(i) for i in selected}
    wanted_sources = set(source_to_array)

    raw_dir = pose3d_dir / "frames_2d_raw"
    overlay_dir = pose3d_dir / "frames_2d_overlay"
    raw_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")
    written = 0
    source_frame = 0
    try:
        while wanted_sources:
            ok, frame = capture.read()
            if not ok:
                break
            if source_frame not in wanted_sources:
                source_frame += 1
                continue

            array_index = source_to_array[source_frame]
            height, width = frame.shape[:2]
            if width % 2:
                raise ValueError(f"Expected even side-by-side width, got {width}.")
            panel_width = width // 2
            annotated = frame.copy()
            left = annotated[:, :panel_width]
            right = annotated[:, panel_width:]
            draw_pose(left, keypoints[array_index, 0], confidences[array_index, 0],
                      args.keypoint_confidence)
            draw_pose(right, keypoints[array_index, 1], confidences[array_index, 1],
                      args.keypoint_confidence)
            label = f"pose3d index {array_index} | source frame {source_frame}"
            cv2.putText(annotated, label, (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2, cv2.LINE_AA)

            filename = f"frame_{source_frame:06d}.png"
            if not cv2.imwrite(str(raw_dir / filename), frame):
                raise RuntimeError(f"Failed to write {raw_dir / filename}.")
            if not cv2.imwrite(str(overlay_dir / filename), annotated):
                raise RuntimeError(f"Failed to write {overlay_dir / filename}.")
            wanted_sources.remove(source_frame)
            written += 1
            source_frame += 1
    finally:
        capture.release()

    if wanted_sources:
        missing = sorted(wanted_sources)
        raise RuntimeError(f"Video ended before source frames could be read: {missing[:10]}")
    print(f"Valid 3D frames: {len(selected)}")
    print(f"Written raw 2D frames: {written} -> {raw_dir}")
    print(f"Written overlay frames: {written} -> {overlay_dir}")


if __name__ == "__main__":
    main()
