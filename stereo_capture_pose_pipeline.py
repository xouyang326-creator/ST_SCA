"""双目在线推理：30对一批，保存2D/3D骨架和SMPL拟合参数。"""
import argparse
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import yaml

from stereo_camera_capture import parse_args, run_capture


def configure_parser(parser):
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--bone-lengths', type=Path, required=True)
    parser.add_argument('--model', default='yolo26n-pose.pt')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--save-yolo-video', action='store_true',
                        default=False, help='按批次保存YOLO骨架视频，左右目各逆时针90度后拼接')
    parser.add_argument('--rotation', choices=('none', 'ccw90'), default='ccw90',
                        help='默认与离线脚本一致，逆时针旋转90度后检测')
    parser.add_argument('--swap-cameras', action='store_true',
                        help='采集左/右对应标定camera1/camera0时启用；默认不交换')
    parser.add_argument('--yolo-conf', type=float, default=0.25)
    parser.add_argument('--pose3d-conf', type=float, default=0.4)
    parser.add_argument('--method', choices=('ST', 'LS', 'Lagrangian'), default='ST')
    parser.add_argument('--n-steps', type=int, default=3)
    parser.add_argument('--pose3d-backend', choices=('numpy', 'torch'), default='numpy',
                        help='numpy逐对求解；torch批量ST求解')
    parser.add_argument('--pose3d-device', default='cpu', help='Torch三维设备：cpu、cuda:0或0')
    parser.add_argument('--no-smpl', action='store_true', help='关闭默认启用的逐批SMPL拟合')
    parser.add_argument('--smpl-hybrik-root', type=Path, default=Path('third_party/HybrIK'))
    parser.add_argument('--smpl-model-path', type=Path)
    parser.add_argument('--smpl-h36m-jregressor', type=Path)
    parser.add_argument('--smpl-init-betas', type=Path, help='从SMPL参数NPZ读取初始betas，拟合时继续优化')
    parser.add_argument('--smpl-device', default='auto')
    parser.add_argument('--smpl-input-scale', type=float, default=0.01, help='三维坐标转米的比例，厘米用0.01')
    parser.add_argument('--smpl-iterations', type=int, default=50)
    parser.add_argument('--smpl-learning-rate', type=float, default=0.02)
    parser.add_argument('--smpl-spine-prior-weight', type=float, default=0.10)


class BatchSMPLFitter:
    """复用一个SMPL层，逐批初始化和拟合，保留全部输入行及有效掩码。"""

    def __init__(self, args):
        import torch
        import smpl_pipeline as smpl
        self.smpl = smpl
        self.device = smpl.resolve_device(args.smpl_device)
        for value in (args.smpl_input_scale, args.smpl_learning_rate):
            if not np.isfinite(value) or value <= 0:
                raise ValueError('SMPL单位比例和学习率必须是有限正数')
        if args.smpl_iterations < 1:
            raise ValueError('SMPL迭代次数必须>=1')
        self.scale = args.smpl_input_scale
        initial_betas = np.zeros(10, dtype=np.float32)
        if args.smpl_init_betas is not None:
            with np.load(args.smpl_init_betas, allow_pickle=False) as params:
                initial_betas = np.asarray(params['betas'], dtype=np.float32)
            if initial_betas.shape != (10,) or not np.isfinite(initial_betas).all():
                raise ValueError('初始betas必须是10个有限数值的一维数组')
        self.fit_args = SimpleNamespace(
            initial_betas=torch.as_tensor(initial_betas, device=self.device),
            iterations=args.smpl_iterations, learning_rate=args.smpl_learning_rate,
            batch_size=32, spine_prior_weight=args.smpl_spine_prior_weight,
            spine_cancel_tolerance_deg=15.0, spine_bend_limit_deg=45.0)
        smpl.spine_prior_config(self.fit_args)
        model_dir = args.smpl_hybrik_root / 'model_files'
        model_path = args.smpl_model_path or model_dir / 'basicModel_neutral_lbs_10_207_0_v1.0.0.pkl'
        regressor_path = args.smpl_h36m_jregressor or model_dir / 'J_regressor_h36m.npy'
        for path in (model_path, regressor_path):
            if not path.is_file():
                raise FileNotFoundError(f'缺少SMPL文件: {path}')
        layer_cls = smpl.load_hybrik_smpl_layer(args.smpl_hybrik_root)
        self.layer = layer_cls(str(model_path), np.load(regressor_path).astype(np.float32),
                               gender='neutral').to(self.device).eval()
        for parameter in self.layer.parameters():
            parameter.requires_grad_(False)
        self.output_dir = args.output / 'smpl_batches'
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.manifest = self.output_dir / 'manifest.jsonl'
        self.manifest.write_text('', encoding='utf-8')

    def __call__(self, poses, valid, pairs, batch_idx):
        import torch
        def clock():
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            return time.perf_counter()

        started = clock()
        stages = {}
        smpl = self.smpl
        poses = (poses * self.scale).astype(np.float32)
        world, skeleton, pelvis, valid = smpl.prepare_hybrik_input(poses, valid.copy())
        valid &= np.isfinite(poses).all(axis=(1, 2))
        selected = np.flatnonzero(valid)
        metadata = dict(
            capture_ids=np.asarray([p['capture_id'] for p in pairs], dtype=np.int64),
            source_frame_indices=np.asarray([p['video_frame_index'] for p in pairs], dtype=np.int64))
        self.fit_args.capture_ids = metadata['capture_ids']
        directory = self.output_dir / f'batch_{batch_idx:06d}'
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint = clock()
        stages['prepare_seconds'] = checkpoint - started
        np.savez_compressed(directory / 'hybrik_input.npz', skeleton_world=world,
            pose_skeleton=skeleton, transl=pelvis, valid_mask=valid,
            joint_names=np.asarray(smpl.HYBRIK_29_JOINT_NAMES), units='meters',
            coordinate_system='camera0', input_scale=self.scale, **metadata)
        end = clock()
        stages['save_input_seconds'] = end - checkpoint
        checkpoint = end
        errors = None
        stages['ik_seconds'] = 0.0
        stages['optimize_seconds'] = 0.0
        if len(selected):
            initial = smpl.solve_ik(self.layer, skeleton, pelvis, selected, self.device, self.fit_args)
            end = clock()
            stages['ik_seconds'] = end - checkpoint
            checkpoint = end
            smpl.save_parameters(directory / 'smpl_params_ik.npz',
                (*initial, self.fit_args.initial_betas), valid, self.fit_args, metadata=metadata)
            end = clock()
            stages['save_ik_seconds'] = end - checkpoint
            checkpoint = end
            fitted, errors = smpl.refine_sequence(self.layer, initial, poses, selected,
                                                 self.device, self.fit_args)
            end = clock()
            stages['optimize_seconds'] = end - checkpoint
            checkpoint = end
        else:
            # 空批也保存完整行数，所有逐帧参数为NaN，不进行IK或优化。
            fitted = tuple(torch.empty((0, size), device=self.device) for size in (3, 69, 3))
            fitted = (*fitted, self.fit_args.initial_betas)
            smpl.save_parameters(directory / 'smpl_params_ik.npz', fitted, valid,
                                 self.fit_args, metadata=metadata)
            end = clock()
            stages['save_ik_seconds'] = end - checkpoint
            checkpoint = end
        smpl.save_parameters(directory / 'smpl_params_fitted.npz', fitted, valid,
                             self.fit_args, errors, metadata=metadata)
        end = clock()
        stages['save_fitted_seconds'] = end - checkpoint
        record = dict(batch_id=batch_idx, directory=directory.name, pairs=len(pairs),
                      valid_smpl=int(valid.sum()), status='ok' if len(selected) else 'no_valid_3d',
                      device=str(self.device), timings=stages, seconds=end - started)
        with self.manifest.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')
        print(f'SMPL批次 {batch_idx}: 有效 {valid.sum()}/{len(pairs)}，耗时 {record["seconds"]:.3f}s')
        print(f'SMPL分段 {batch_idx} ({self.device}): '
              + '，'.join(f'{key}={value:.4f}s' for key, value in stages.items()))
        return record


class OnlinePoseProcessor:
    def __init__(self, args, model=None, solver=None):
        from stereo_pose3d import load_calibration, undistort
        from structural_triangulation import Pose3D_inference, create_human_tree
        self.args = args
        self.torch_solver = None
        if args.pose3d_backend == 'torch':
            import torch
            from structural_triangulation import structural_triangulation_torch
            if args.method != 'ST':
                raise ValueError('Torch后端仅支持--method ST；LS/Lagrangian请使用numpy后端')
            device = args.pose3d_device
            self.torch_device = torch.device(f'cuda:{device}' if device.isdigit() else device)
            if self.torch_device.type == 'cuda' and not torch.cuda.is_available():
                raise ValueError('请求了CUDA三维求解，但当前CUDA不可用')
            self.torch_solver = structural_triangulation_torch
        self.undistort = undistort
        self.solver = solver or Pose3D_inference
        if args.n_steps < 1 or not (0 < args.yolo_conf <= 1 and 0 < args.pose3d_conf <= 1):
            raise ValueError('迭代步数必须>=1，置信度必须在(0, 1]')
        with args.calibration.open(encoding='utf-8') as stream:
            calibration = yaml.safe_load(stream)
        size = calibration.get('image_size')
        if not size:
            raise ValueError('标定文件必须包含image_size.width和height，避免分辨率错配')
        self.size = (int(size['width']), int(size['height']))
        self.validate_size(args.width, args.height)
        self.k0, self.d0, self.k1, self.d1, self.projections = load_calibration(args.calibration)
        self.lengths = np.load(args.bone_lengths).astype(np.float64).reshape(-1, 1)
        if self.lengths.shape != (16, 1) or not np.all(np.isfinite(self.lengths)) or np.any(self.lengths <= 0):
            raise ValueError('骨长必须包含16个有限正数，顺序及单位应与标定/COCO17骨架一致')
        self.tree = create_human_tree('coco17')
        if model is None:
            from ultralytics import YOLO
            model = YOLO(args.model)
        self.model = model
        self.smpl_fitter = None if args.no_smpl else BatchSMPLFitter(args)
        self.output_dir = args.output / 'pose_batches'
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # 固定目录可能含上次遗留批次；本次结果仅以manifest所列文件为准。
        self.manifest = self.output_dir / 'manifest.jsonl'
        self.manifest.write_text('', encoding='utf-8')
        np.save(self.output_dir / 'projections.npy', self.projections)
        np.save(self.output_dir / 'bone_lengths.npy', self.lengths)
        self.owner_thread = None

    def validate_size(self, width, height):
        if (width, height) != self.size:
            raise ValueError(f'图像尺寸{width}x{height}与标定{self.size}不一致')

    def detect(self, images):
        """一次推理整批图像，顺序为左0、右0、左1、右1……。"""
        rotated = self.args.rotation == 'ccw90'
        inputs = [cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
                  if rotated else image for image in images]
        results = self.model(inputs, conf=self.args.yolo_conf,
                             device=self.args.device, verbose=False)
        if len(results) != len(images):
            raise ValueError(f'YOLO结果数量{len(results)}与输入图像数量{len(images)}不一致')
        points = np.zeros((len(images), 17, 2), dtype=np.float32)
        scores = np.zeros((len(images), 17), dtype=np.float32)
        for view, result in enumerate(results):
            if result.boxes is None or result.keypoints is None or len(result.boxes) == 0:
                continue
            person = int(result.boxes.conf.argmax().item())
            xy = result.keypoints.xy[person].cpu().numpy()
            data = result.keypoints.data[person].cpu().numpy()
            if xy.shape != (17, 2):
                raise ValueError(f'需要COCO17模型，实际关键点形状为{xy.shape}')
            if rotated:
                xy = np.column_stack((images[view].shape[1] - 1 - xy[:, 1], xy[:, 0]))
            points[view] = xy
            scores[view] = data[:, 2] if data.shape[1] >= 3 else float(result.boxes.conf[person].item())
        return points, scores

    def save_yolo_video(self, pairs, points, scores, batch_idx):
        """使用原图坐标绘制，再按实时预览方向旋转；不修改推理输入。"""
        edges = ((0, 1), (0, 2), (1, 3), (2, 4), (5, 6),
                 (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
                 (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))
        directory = self.args.output / 'yolo_videos'
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f'batch_{batch_idx:06d}.mp4'
        height, width = pairs[0]['left'].shape[:2]
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'),
                                 self.args.fps, (height * 2, width))
        try:
            if not writer.isOpened():
                raise RuntimeError(f'无法创建YOLO骨架视频: {path}')
            for index, pair in enumerate(pairs):
                panels = []
                for view, side in enumerate(('left', 'right')):
                    panel = pair[side].copy()
                    xy = points[index, view]
                    visible = (scores[index, view] >= self.args.yolo_conf) & np.isfinite(xy).all(axis=1)
                    for first, last in edges:
                        if visible[first] and visible[last]:
                            cv2.line(panel, tuple(np.round(xy[first]).astype(int)),
                                     tuple(np.round(xy[last]).astype(int)), (255, 180, 0), 2)
                    for joint in np.flatnonzero(visible):
                        cv2.circle(panel, tuple(np.round(xy[joint]).astype(int)), 4, (0, 0, 255), -1)
                    panel = cv2.rotate(panel, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    cv2.putText(panel, f"{side} | capture {pair['capture_id']}", (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    panels.append(panel)
                writer.write(np.hstack(panels))
        finally:
            writer.release()
        return str(path.relative_to(self.args.output))

    def solve_numpy(self, index, xy, conf, poses, valid, status):
        try:
            pose = self.solver(2, self.tree, xy, conf, self.lengths,
                               self.projections, self.args.method, self.args.n_steps)
            if np.all(np.isfinite(pose)):
                poses[index], valid[index], status[index] = pose, True, 'ok'
            else:
                status[index] = 'nonfinite_3d'
        except np.linalg.LinAlgError:
            status[index] = 'solver_failed'

    def __call__(self, pairs, batch_idx):
        # 整个模型由一个消费者串行调用。
        owner = threading.get_ident()
        if self.owner_thread is not None and self.owner_thread != owner:
            raise RuntimeError('同一推理对象不能由多个线程并发使用')
        self.owner_thread = owner
        started = time.perf_counter()
        count = len(pairs)
        if count == 0:
            raise ValueError('推理批次不能为空')
        images = [pair[side] for pair in pairs for side in ('left', 'right')]
        for image in images:
            self.validate_size(image.shape[1], image.shape[0])
        detection_start = time.perf_counter()
        flat_points, flat_scores = self.detect(images)
        points = flat_points.reshape(count, 2, 17, 2)
        scores = flat_scores.reshape(count, 2, 17)
        detection_time = time.perf_counter() - detection_start
        poses = np.full((count, 17, 3), np.nan)
        valid = np.zeros(count, dtype=bool)
        status = np.full(count, 'low_confidence', dtype='<U24')
        reconstruction_start = time.perf_counter()
        candidates = []
        corrected = []
        candidate_scores = []
        for index in range(count):
            if not np.all(np.isfinite(points[index])) or not np.all(np.isfinite(scores[index])):
                status[index] = 'nonfinite_2d'
                continue
            if np.any(scores[index].max(axis=1) == 0):
                status[index] = 'no_person'
                continue
            if np.min(scores[index]) < self.args.pose3d_conf:
                continue
            order = [1, 0] if self.args.swap_cameras else [0, 1]
            xy = points[index, order].astype(np.float64)
            xy[0] = self.undistort(xy[0], self.k0, self.d0)
            xy[1] = self.undistort(xy[1], self.k1, self.d1)
            candidates.append(index)
            corrected.append(xy)
            candidate_scores.append(scores[index, order])
        fallback_count = 0
        if candidates:
            corrected = np.stack(corrected)
            candidate_scores = np.stack(candidate_scores)
            if self.torch_solver is None:
                for offset, index in enumerate(candidates):
                    self.solve_numpy(index, corrected[offset], candidate_scores[offset], poses, valid, status)
            else:
                import torch
                # 原Torch函数使用float32中间矩阵，所有输入统一精度和设备。
                def tensor(array):
                    return torch.as_tensor(array, dtype=torch.float32, device=self.torch_device).contiguous()
                size = len(candidates)
                xy_tensor = tensor(corrected)
                conf_tensor = tensor(candidate_scores)
                lengths_tensor = tensor(np.repeat(self.lengths[None], size, axis=0))
                projections_tensor = tensor(np.repeat(self.projections[None], size, axis=0))
                with torch.inference_mode():
                    try:
                        batch_poses = self.torch_solver(2, self.tree, xy_tensor, conf_tensor,
                            lengths_tensor, projections_tensor, self.args.n_steps).cpu().numpy()
                    except torch.linalg.LinAlgError:
                        # 矩阵奇异时拆成单帧Torch求解，再失败则NumPy回退。
                        batch_poses = np.full((size, 17, 3), np.nan)
                        for offset in range(size):
                            try:
                                batch_poses[offset] = self.torch_solver(2, self.tree,
                                    xy_tensor[offset:offset+1], conf_tensor[offset:offset+1],
                                    lengths_tensor[offset:offset+1], projections_tensor[offset:offset+1],
                                    self.args.n_steps).cpu().numpy()[0]
                            except torch.linalg.LinAlgError:
                                pass
                for offset, index in enumerate(candidates):
                    pose = batch_poses[offset]
                    if np.all(np.isfinite(pose)):
                        poses[index], valid[index], status[index] = pose, True, 'ok'
                    else:
                        fallback_count += 1
                        self.solve_numpy(index, corrected[offset], candidate_scores[offset], poses, valid, status)
        reconstruction_time = time.perf_counter() - reconstruction_start
        elapsed = time.perf_counter() - started
        path = self.output_dir / f'batch_{batch_idx:06d}.npz'
        temporary = path.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream,
                capture_ids=np.array([p['capture_id'] for p in pairs], dtype=np.int64),
                source_frame_indices=np.array([p['video_frame_index'] for p in pairs], dtype=np.int64),
                left_grab_time_ns=np.array([p['left_grab_time_ns'] for p in pairs], dtype=np.int64),
                right_grab_time_ns=np.array([p['right_grab_time_ns'] for p in pairs], dtype=np.int64),
                keypoints_2d=points, confidences=scores, pose3d=poses,
                valid_pose3d_mask=valid, status=status)
        temporary.replace(path)
        video_path = None
        video_seconds = 0.0
        if self.args.save_yolo_video:
            video_start = time.perf_counter()
            video_path = self.save_yolo_video(pairs, points, scores, batch_idx)
            video_seconds = time.perf_counter() - video_start
        smpl_record = None
        if self.smpl_fitter is not None:
            smpl_record = self.smpl_fitter(poses, valid, pairs, batch_idx)
        smpl_seconds = smpl_record['seconds'] if smpl_record is not None else 0.0
        # 总推理耗时包含2D、3D及SMPL，排除YOLO视频导出和2D/3D文件保存。
        elapsed += smpl_seconds
        record = dict(yolo_video=video_path, yolo_video_seconds=video_seconds,
                      smpl=smpl_record, smpl_seconds=smpl_seconds,
                      pose3d_backend=self.args.pose3d_backend, numpy_fallback_frames=fallback_count,
                      batch_id=batch_idx, file=path.name, pairs=count,
                      valid_3d=int(valid.sum()), inference_seconds=elapsed,
                      detection_seconds=detection_time, reconstruction_seconds=reconstruction_time)
        with self.manifest.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')
        print(f'推理批次 {batch_idx}: {count} 对，2D {detection_time:.3f}s，'
              f'3D {reconstruction_time:.3f}s，SMPL {smpl_seconds:.3f}s，总耗时 {elapsed:.3f}s，'
              f'有效3D {valid.sum()}/{count}')


def main(argv=None):
    args = parse_args(argv, configure_parser)
    processor = OnlinePoseProcessor(args)
    return run_capture(args, processor=processor, frame_validator=processor.validate_size)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(f'在线推理失败: {exc}')
