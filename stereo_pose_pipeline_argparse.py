"""Extract raw COCO-17 2D poses from a side-by-side stereo video.

The video is expected to contain the left camera in its left half and the
right camera in its right half. Each panel is rotated counter-clockwise only
for YOLO inference, then detected coordinates are mapped back to the original
panel coordinate system before being saved.
"""
from pathlib import Path
import argparse
import matplotlib
# 强制TkAgg交互式后端，必须放在plt import前面
matplotlib.use('TkAgg')

import time

import cv2
import numpy as np
from ultralytics import YOLO
from structural_triangulation import Pose3D_inference, create_human_tree
import yaml


# 命令行参数只在入口解析一次，后续函数均接收同一个 cfg。
class Config(argparse.Namespace):
    @property
    def pose2d_dir(self):
        return self.output_root / "pose2d"

    @property
    def pose3d_dir(self):
        return self.output_root / "pose3d"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Stereo YOLO Pose -> 3D reconstruction")
    parser.add_argument("--video", type=Path, required=True, help="左右拼接的双目视频")
    parser.add_argument("--bone-lengths", type=Path, required=True, help="骨骼长度 .npy")
    parser.add_argument("--output-root", type=Path, default=Path("output/stereo_pose"))
    parser.add_argument("--calibration", type=Path, help="留空则按视频分辨率自动寻找")

    parser.add_argument("--model", default="yolo26n-pose.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--yolo-conf", type=float, default=0.25)
    parser.add_argument("--pose3d-conf", type=float, default=0.4)
    parser.add_argument("--n-steps", type=int, default=3)
    parser.add_argument("--method", choices=("ST", "LS", "Lagrangian"), default="ST")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int)
    parser.add_argument("--pose3d-stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--no-swap-cameras", dest="swap_cameras", action="store_false")
    parser.set_defaults(swap_cameras=True)

    parser.add_argument("--comparison-fps", type=float, default=5.0)
    parser.add_argument("--comparison-width", type=int, default=1280)
    parser.add_argument("--comparison-height", type=int, default=720)
    parser.add_argument("--comparison-output", type=Path)
    parser.add_argument("--browse", action="store_true")
    parser.add_argument("--frame", type=int)
    parser.add_argument("--skeleton", choices=("coco17", "human36m"), default="coco17")
    parser.add_argument("--no-upright", dest="upright", action="store_false")
    parser.set_defaults(upright=True)
    parser.add_argument("--pose-image-output", type=Path)
    return parser.parse_args(argv, namespace=Config())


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


def process_video(cfg):
    video_path = Path(cfg.video)
    output_dir = cfg.pose2d_dir
    start_frame, end_frame, stride = cfg.start_frame, cfg.end_frame, cfg.stride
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

    model = YOLO(cfg.model)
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

            start = time.perf_counter()
            left_raw = frame[:, :panel_width].copy()
            right_raw = frame[:, panel_width:].copy()
            left_yolo = cv2.rotate(left_raw, cv2.ROTATE_90_COUNTERCLOCKWISE)
            right_yolo = cv2.rotate(right_raw, cv2.ROTATE_90_COUNTERCLOCKWISE)

            results = model([left_yolo, right_yolo], conf=cfg.yolo_conf, device=cfg.device,
                            verbose=False)
            left_points, left_scores = extract_person(results[0], panel_width)
            right_points, right_scores = extract_person(results[1], panel_width)

            end = time.perf_counter()
            print(f"Processing frame {frame_index} in {end - start:.6f}s")

            all_points.append(np.stack((left_points, right_points), axis=0))
            all_scores.append(np.stack((left_scores, right_scores), axis=0))
            source_indices.append(frame_index)

            draw_pose(left_raw, left_points, left_scores, cfg.yolo_conf)
            draw_pose(right_raw, right_points, right_scores, cfg.yolo_conf)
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


def yolo_pose_main(cfg):
    process_video(cfg)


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


def stereo_pose3d_main(cfg):
    data_dir = Path(cfg.pose2d_dir)
    keypoints = np.load(data_dir / "keypoints_2d.npy")
    confidences = np.load(data_dir / "confidences.npy")
    source_indices_path = data_dir / "source_frame_indices.npy"
    source_indices = (np.load(source_indices_path) if source_indices_path.exists()
                      else np.arange(len(keypoints), dtype=np.int32))
    if keypoints.shape[1:] != (2, 17, 2):
        raise ValueError(f"Expected keypoints shape (frames, 2, 17, 2), got {keypoints.shape}.")
    if confidences.shape != keypoints.shape[:3]:
        raise ValueError(f"Confidence shape {confidences.shape} does not match keypoints.")
    if cfg.swap_cameras:
        keypoints = keypoints[:, [1, 0]].copy()
        confidences = confidences[:, [1, 0]].copy()

    lengths = np.load(cfg.bone_lengths).astype(np.float64).reshape(-1, 1)
    if lengths.shape != (16, 1) or np.any(~np.isfinite(lengths)) or np.any(lengths <= 0):
        raise ValueError("Bone lengths must be a finite, positive (16, 1) array.")

    k0, d0, k1, d1, projections = load_calibration(cfg.calibration)
    corrected = np.empty_like(keypoints, dtype=np.float64)
    corrected[:, 0] = undistort(keypoints[:, 0], k0, d0)
    corrected[:, 1] = undistort(keypoints[:, 1], k1, d1)

    candidates = np.where(np.min(confidences, axis=(1, 2)) >= cfg.pose3d_conf)[0]
    candidates = candidates[::cfg.pose3d_stride]
    if cfg.max_frames is not None:
        candidates = candidates[:cfg.max_frames]
    if not len(candidates):
        raise RuntimeError("没有满足 pose3d_conf 阈值的帧，请降低该参数。")

    poses = np.full((len(keypoints), 17, 3), np.nan, dtype=np.float64)
    valid = np.zeros(len(keypoints), dtype=bool)
    tree = create_human_tree("coco17")
    failures = []
    start = time.time()
    for count, frame_index in enumerate(candidates, start=1):
        try:
            start0 = time.perf_counter()
            pose = Pose3D_inference(
                2, tree, corrected[frame_index], confidences[frame_index], lengths,
                projections, cfg.method, cfg.n_steps,
            )
            end = time.perf_counter()
            print(f"Frame {frame_index} 3D took {end-start0:.6f} seconds.")
            if np.all(np.isfinite(pose)):
                poses[frame_index] = pose
                valid[frame_index] = True
            else:
                failures.append(int(frame_index))
        except np.linalg.LinAlgError:
            failures.append(int(frame_index))
        if count % 100 == 0:
            print(f"Processed {count}/{len(candidates)} candidate frames")

    output_dir = Path(cfg.pose3d_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "pose3d.npy", poses)
    np.save(output_dir / "valid_pose3d_mask.npy", valid)
    np.save(output_dir / "source_frame_indices.npy", source_indices)
    np.save(output_dir / "projections.npy", projections)
    np.save(output_dir / "bone_lengths.npy", lengths)
    np.save(output_dir / "failed_candidate_indices.npy",
            np.asarray(failures, dtype=np.int32))

    print(f"Input frames: {len(keypoints)}")
    print(f"Camera views swapped: {cfg.swap_cameras}")
    print(f"Candidate frames: {len(candidates)}")
    print(f"Successful 3D frames: {int(valid.sum())}")
    print(f"Failed candidate frames: {len(failures)}")
    print(f"Elapsed: {time.time() - start:.3f} s")
    print(f"Written: {output_dir / 'pose3d.npy'}")









def export_pose3d_2d_frames_main(cfg):
    data_dir = Path(cfg.pose2d_dir)
    pose3d_dir = Path(cfg.pose3d_dir)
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

    capture = cv2.VideoCapture(str(cfg.video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {cfg.video}")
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
                      cfg.yolo_conf)
            draw_pose(right, keypoints[array_index, 1], confidences[array_index, 1],
                      cfg.yolo_conf)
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





import matplotlib.pyplot as plt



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


def visualize_pose_main(cfg):
    pose_path = Path(cfg.pose3d_dir) / "pose3d.npy"
    poses = np.load(pose_path)
    if cfg.upright:
        poses = camera_to_upright(poses)
    finite_frames = np.all(np.isfinite(poses), axis=(1, 2))
    valid_indices = np.where(finite_frames)[0]
    if not len(valid_indices):
        raise ValueError("pose3d.npy contains no finite 3D frames.")
    if cfg.frame is None:
        frame_index = int(valid_indices[0])
    else:
        frame_index = cfg.frame
    if not 0 <= frame_index < len(poses):
        raise ValueError(f"--frame must be between 0 and {len(poses) - 1}.")
    if not finite_frames[frame_index]:
        raise ValueError(
            f"Frame {frame_index} is invalid (contains NaN); select an index from "
            "valid_pose3d_mask.npy."
        )

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")
    tree = create_human_tree(cfg.skeleton)
    draw_frame(ax, tree, poses[frame_index], cfg.skeleton, frame_index)
    fig.tight_layout()

    if cfg.browse:
        state = {"position": int(np.where(valid_indices == frame_index)[0][0])}

        def show_position(position):
            state["position"] = min(max(position, 0), len(valid_indices) - 1)
            index = int(valid_indices[state["position"]])
            draw_frame(ax, tree, poses[index], cfg.skeleton, index,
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
    elif cfg.pose_image_output:
        output_path = Path(cfg.pose_image_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Written visualization to {output_path}")
    else:
        print(f"Showing frame {frame_index}")
        plt.show()





from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure



def fit_center(image, target_width, target_height, background=255):
    scale = min(target_width / image.shape[1], target_height / image.shape[0])
    size = (max(1, round(image.shape[1] * scale)),
            max(1, round(image.shape[0] * scale)))
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    canvas = np.full((target_height, target_width, 3), background, dtype=np.uint8)
    x = (target_width - resized.shape[1]) // 2
    y = (target_height - resized.shape[0]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


def render_3d(canvas, axis, tree, pose, frame_index, width, height):
    draw_frame(axis, tree, camera_to_upright(pose), "coco17", frame_index)
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
    if bgr.shape[1] != width or bgr.shape[0] != height:
        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    return bgr


def visualize_2d_3d_comparison_main(cfg):
    data_dir = Path(cfg.pose2d_dir)
    pose3d_dir = Path(cfg.pose3d_dir)
    keypoints = np.load(data_dir / "keypoints_2d.npy")
    confidences = np.load(data_dir / "confidences.npy")
    poses = np.load(pose3d_dir / "pose3d.npy")
    valid = np.load(pose3d_dir / "valid_pose3d_mask.npy").astype(bool)
    indices_path = data_dir / "source_frame_indices.npy"
    source_indices = (np.load(indices_path) if indices_path.exists()
                      else np.arange(len(keypoints)))
    if not (len(keypoints) == len(confidences) == len(poses) == len(valid)
            == len(source_indices)):
        raise ValueError("2D, 3D, valid-mask and source-index lengths do not match.")

    selected = np.where(valid & np.all(np.isfinite(poses), axis=(1, 2)))[0]
    if not len(selected):
        raise RuntimeError("No valid finite 3D poses were found.")
    source_to_array = {int(source_indices[i]): int(i) for i in selected}
    wanted = set(source_to_array)

    output_path = (Path(cfg.comparison_output) if cfg.comparison_output
                   else pose3d_dir / "pose2d_pose3d_comparison.mp4")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = pose3d_dir / "frames_2d_3d_comparison"
    frames_dir.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), cfg.comparison_fps,
        (cfg.comparison_width, cfg.comparison_height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create comparison video: {output_path}")

    right_width = cfg.comparison_width // 2
    left_width = cfg.comparison_width - right_width
    figure = Figure(figsize=(right_width / 100, cfg.comparison_height / 100), dpi=100)
    figure.patch.set_facecolor("white")
    canvas = FigureCanvasAgg(figure)
    axis = figure.add_subplot(111, projection="3d")
    tree = create_human_tree("coco17")

    capture = cv2.VideoCapture(str(cfg.video))
    if not capture.isOpened():
        writer.release()
        raise RuntimeError(f"Cannot open video: {cfg.video}")
    source_frame = 0
    written = 0
    try:
        while wanted:
            ok, frame = capture.read()
            if not ok:
                break
            if source_frame not in wanted:
                source_frame += 1
                continue

            array_index = source_to_array[source_frame]
            panel_width = frame.shape[1] // 2
            panels = []
            for view in range(2):
                panel = frame[:, view * panel_width:(view + 1) * panel_width].copy()
                draw_pose(panel, keypoints[array_index, view], confidences[array_index, view],
                          cfg.yolo_conf)
                panel = cv2.rotate(panel, cv2.ROTATE_90_COUNTERCLOCKWISE)
                cv2.putText(panel, f"Video view {view}", (15, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 180, 0), 2,
                            cv2.LINE_AA)
                panels.append(panel)
            stereo_2d = np.hstack(panels)
            left_canvas = fit_center(stereo_2d, left_width, cfg.comparison_height)
            cv2.putText(left_canvas, f"2D COCO17 | frame {source_frame}", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2,
                        cv2.LINE_AA)
            right_canvas = render_3d(
                canvas, axis, tree, poses[array_index], array_index,
                right_width, cfg.comparison_height,
            )
            comparison = np.hstack((left_canvas, right_canvas))
            cv2.line(comparison, (left_width, 0), (left_width, cfg.comparison_height),
                     (80, 80, 80), 2)
            filename = frames_dir / f"frame_{source_frame:06d}.png"
            if not cv2.imwrite(str(filename), comparison):
                raise RuntimeError(f"Failed to write {filename}")
            writer.write(comparison)
            wanted.remove(source_frame)
            written += 1
            source_frame += 1
    finally:
        capture.release()
        writer.release()

    if wanted:
        raise RuntimeError(f"Video ended before frames were read: {sorted(wanted)[:10]}")
    print(f"Valid comparison frames: {written}")
    print(f"Written comparison frames: {frames_dir}")
    print(f"Written comparison video: {output_path}")


def get_stereo_panel_size(video_path):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    if width <= 0 or height <= 0 or width % 2:
        raise ValueError(f"Expected an even side-by-side video, got {width}x{height}.")
    return width // 2, height



def pipeline_main(argv=None):
    cfg = parse_args(argv)
    cfg.video = Path(cfg.video).resolve()
    cfg.bone_lengths = Path(cfg.bone_lengths).resolve()
    cfg.output_root = Path(cfg.output_root).resolve()
    for path in (cfg.video, cfg.bone_lengths):
        if not path.is_file():
            raise FileNotFoundError(f"文件不存在: {path}")
    if cfg.stride < 1 or cfg.pose3d_stride < 1 or cfg.n_steps < 1:
        raise ValueError("stride、pose3d_stride 和 n_steps 必须 >= 1")
    if cfg.comparison_width < 640 or cfg.comparison_height < 360 or cfg.comparison_fps <= 0:
        raise ValueError("对比视频尺寸或帧率无效")

    w, h = get_stereo_panel_size(cfg.video)
    if cfg.calibration is None:
        size = f"{w}x{h}"
        cfg.calibration = Path(__file__).resolve().parent / "data" / size / f"stereo_calibration_{size}.yaml"
    cfg.calibration = Path(cfg.calibration).resolve()
    if not cfg.calibration.is_file():
        raise FileNotFoundError(f"标定文件不存在: {cfg.calibration}")

    yolo_pose_main(cfg)
    stereo_pose3d_main(cfg)
    export_pose3d_2d_frames_main(cfg)
    visualize_2d_3d_comparison_main(cfg)
    if cfg.browse:
        visualize_pose_main(cfg)
    print(f"Pipeline complete: {cfg.output_root}")


if __name__ == "__main__":
    pipeline_main()
