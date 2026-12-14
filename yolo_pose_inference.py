"""Extract raw COCO-17 2D poses from a side-by-side stereo video.

The video is expected to contain the left camera in its left half and the
right camera in its right half. Each panel is rotated counter-clockwise only
for YOLO inference, then detected coordinates are mapped back to the original
panel coordinate system before being saved.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


COCO_EDGES = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),
)


def rotated_to_original(xy_rotated, original_width):
    """Map points from a 90-degree CCW-rotated panel back to its raw panel."""
    return np.column_stack((
        original_width - 1 - xy_rotated[:, 1],
        xy_rotated[:, 0],
    )).astype(np.float32)


def extract_person(result, original_width):
    """Return the highest-confidence person's raw-panel keypoints and scores."""
    points = np.zeros((17, 2), dtype=np.float32)
    scores = np.zeros(17, dtype=np.float32)

    if result.boxes is None or result.keypoints is None or len(result.boxes) == 0:
        return points, scores

    person_index = int(result.boxes.conf.argmax().item())
    xy_rotated = result.keypoints.xy[person_index].cpu().numpy()
    raw_keypoints = result.keypoints.data[person_index].cpu().numpy()

    points = rotated_to_original(xy_rotated, original_width)
    if raw_keypoints.shape[1] >= 3:
        scores = raw_keypoints[:, 2].astype(np.float32)
    else:
        scores.fill(float(result.boxes.conf[person_index].item()))
    return points, scores


def draw_pose(image, points, scores, threshold):
    """Draw one COCO-17 pose in the original panel coordinate system."""
    valid = scores >= threshold
    for start, end in COCO_EDGES:
        if valid[start] and valid[end]:
            cv2.line(image, tuple(np.round(points[start]).astype(int)),
                     tuple(np.round(points[end]).astype(int)), (255, 180, 0), 2)
    for index, point in enumerate(points):
        if valid[index]:
            x, y = np.round(point).astype(int)
            cv2.circle(image, (x, y), 4, (0, 0, 255), -1)
            cv2.putText(image, str(index), (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (0, 0, 255), 1, cv2.LINE_AA)


def process_video(video_path, output_dir, model_path, device, confidence, preview_threshold,
                  stride, start_frame=0, end_frame=None):
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if width % 2:
        raise ValueError(f"Expected an even video width, got {width}.")
    panel_width = width // 2
    if start_frame < 0:
        raise ValueError("start_frame must be non-negative.")
    if end_frame is None:
        end_frame = frame_count
    if not start_frame < end_frame <= frame_count:
        raise ValueError(
            f"Expected 0 <= start_frame < end_frame <= {frame_count}, got "
            f"{start_frame}, {end_frame}."
        )
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    model = YOLO(model_path)
    preview_path = output_dir / "stereo_pose_preview.mp4"
    writer = cv2.VideoWriter(
        str(preview_path), cv2.VideoWriter_fourcc(*"mp4v"), fps / stride,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create preview video: {preview_path}")

    all_points = []
    all_scores = []
    source_indices = []
    frame_index = start_frame
    try:
        while True:
            if frame_index >= end_frame:
                break
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % stride:
                frame_index += 1
                continue

            left_raw = frame[:, :panel_width].copy()
            right_raw = frame[:, panel_width:].copy()
            left_yolo = cv2.rotate(left_raw, cv2.ROTATE_90_COUNTERCLOCKWISE)
            right_yolo = cv2.rotate(right_raw, cv2.ROTATE_90_COUNTERCLOCKWISE)

            results = model([left_yolo, right_yolo], conf=confidence, device=device,
                            verbose=False)
            left_points, left_scores = extract_person(results[0], panel_width)
            right_points, right_scores = extract_person(results[1], panel_width)

            all_points.append(np.stack((left_points, right_points), axis=0))
            all_scores.append(np.stack((left_scores, right_scores), axis=0))
            source_indices.append(frame_index)

            draw_pose(left_raw, left_points, left_scores, preview_threshold)
            draw_pose(right_raw, right_points, right_scores, preview_threshold)
            cv2.putText(left_raw, f"Left | frame {frame_index}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(right_raw, f"Right | frame {frame_index}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            writer.write(np.hstack((left_raw, right_raw)))

            if len(all_points) % 50 == 0:
                print(f"Processed {len(all_points)} frames (source frame {frame_index})")
            frame_index += 1
    finally:
        capture.release()
        writer.release()

    if not all_points:
        raise RuntimeError("No frames were processed.")

    points_path = output_dir / "keypoints_2d.npy"
    scores_path = output_dir / "confidences.npy"
    indices_path = output_dir / "source_frame_indices.npy"
    np.save(points_path, np.stack(all_points).astype(np.float32))
    np.save(scores_path, np.stack(all_scores).astype(np.float32))
    np.save(indices_path, np.asarray(source_indices, dtype=np.int32))

    print(f"Written {points_path}")
    print(f"Written {scores_path}")
    print(f"Written {indices_path}")
    print(f"Written {preview_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Extract COCO-17 poses from a side-by-side stereo video."
    )
    parser.add_argument("--video", required=True, help="Side-by-side stereo video path.")
    parser.add_argument("--output-dir", default="data/stereo_yolo", help="Output directory.")
    parser.add_argument("--model", default="yolo26n-pose.pt", help="Ultralytics pose checkpoint.")
    parser.add_argument("--device", default="cpu", help="Ultralytics device, e.g. cpu or 0.")
    parser.add_argument("--conf", type=float, default=0.25, help="Person detection threshold.")
    parser.add_argument("--preview-conf", type=float, default=0.25,
                        help="Keypoint confidence threshold for preview drawing.")
    parser.add_argument("--stride", type=int, default=1, help="Process every Nth source frame.")
    parser.add_argument("--start-frame", type=int, default=0,
                        help="First source frame to process (inclusive).")
    parser.add_argument("--end-frame", type=int,
                        help="Last source-frame boundary (exclusive); defaults to video end.")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be at least 1.")

    process_video(args.video, args.output_dir, args.model, args.device, args.conf,
                  args.preview_conf, args.stride, args.start_frame, args.end_frame)


if __name__ == "__main__":
    main()
