"""双目实时预览、拼接视频录制与30对分批。

python stereo_camera_capture.py --left 0 --right 2 --save
读取时间戳是主机时间，不代表相机曝光同步。
"""
import argparse
import csv
import json
from pathlib import Path
from queue import Empty, Full, Queue
import threading
import time

import cv2
import numpy as np


def parse_args(argv=None, configure_parser=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--left', type=int, default=0, help='左目设备编号')
    parser.add_argument('--right', type=int, default=2, help='右目设备编号')
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--fps', type=float, default=30)
    parser.add_argument('--save', action='store_true', help='额外保存分批左右目图片')
    parser.add_argument('--no-save-video', action='store_true', help='不录制视频')
    parser.add_argument('--output', type=Path, default=Path('data/stereo_capture'))
    if configure_parser is not None:
        configure_parser(parser)
    args = parser.parse_args(argv)
    if args.left == args.right:
        parser.error('左右目必须使用不同设备')
    if args.width < 1 or args.height < 1 or not np.isfinite(args.fps) or args.fps <= 0:
        parser.error('分辨率和FPS必须为正数')
    return args


def process_stereo_batch(pairs, batch_idx, output_dir=None):
    """每个元素含capture_id与左右图像，后续可在此接入姿态推理。"""
    if output_dir is not None:
        batch_dir = output_dir / f'batch_{batch_idx:06d}'
        batch_dir.mkdir(parents=True, exist_ok=True)
        for pair in pairs:
            for side in ('left', 'right'):
                path = batch_dir / f"{side}_{pair['capture_id']:06d}.jpg"
                if not cv2.imwrite(str(path), pair[side]):
                    raise RuntimeError(f'保存图像失败: {path}')
    print(f"批次 {batch_idx}: {len(pairs)} 对，采集编号 "
          f"{pairs[0]['capture_id']}～{pairs[-1]['capture_id']}")


def processing_worker(queue, finished, errors, output_dir, processor=None):
    try:
        while True:
            try:
                batch_idx, pairs = queue.get(timeout=0.05)
            except Empty:
                if finished.is_set():
                    return
                continue
            process_stereo_batch(pairs, batch_idx, output_dir)
            if processor is not None:
                processor(pairs, batch_idx)
    except Exception as exc:
        errors.put(exc)


def run_capture(args, processor=None, frame_validator=None):
    # 固定输出目录；再次运行覆盖同名视频、日志和配置文件。
    run_dir = args.output
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f'本次输出目录: {run_dir.resolve()}')
    queue = Queue(maxsize=2)
    errors = Queue()
    finished = threading.Event()
    consumer = threading.Thread(target=processing_worker, args=(
        queue, finished, errors, run_dir / 'batches' if args.save else None, processor))
    captures = []
    writer = None
    pending = []
    batch_idx = 0
    dropped = 0
    count = 0
    video_count = 0
    actual_size = None
    reported_fps = []
    failure = None
    started_ns = time.monotonic_ns()
    batch_started_ns = None
    consumer.start()
    try:
        with (run_dir / 'events.jsonl').open('w', encoding='utf-8') as events:
            def submit(pairs):
                nonlocal batch_idx, dropped, batch_started_ns
                elapsed = (time.monotonic_ns() - batch_started_ns) / 1e9
                fps = len(pairs) / elapsed if elapsed > 0 else 0.0
                print(f'采集批次 {batch_idx}: {len(pairs)} 对，'
                      f'耗时 {elapsed:.3f} 秒，平均 {fps:.1f} 对/秒')
                events.write(json.dumps({
                    'event': 'batch_capture_timing', 'batch_id': batch_idx,
                    'pair_count': len(pairs), 'elapsed_seconds': elapsed,
                    'pairs_per_second': fps,
                    'first_capture_id': pairs[0]['capture_id'],
                    'last_capture_id': pairs[-1]['capture_id'],
                }) + '\n')
                events.flush()
                batch_started_ns = None
                try:
                    queue.put_nowait((batch_idx, pairs))
                except Full:
                    dropped += 1
                    events.write(json.dumps({
                        'event': 'batch_dropped', 'batch_id': batch_idx,
                        'capture_ids': [p['capture_id'] for p in pairs],
                    }) + '\n')
                    events.flush()
                    print(f'批次队列已满，丢弃批次 {batch_idx}；原始视频继续录制')
                batch_idx += 1

            try:
                for side, device in (('左', args.left), ('右', args.right)):
                    cap = cv2.VideoCapture(device)
                    captures.append(cap)
                    if not cap.isOpened():
                        raise RuntimeError(f'无法打开{side}目设备 {device}')
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
                    cap.set(cv2.CAP_PROP_FPS, args.fps)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    reported_fps.append(cap.get(cv2.CAP_PROP_FPS))
                with (run_dir / 'capture_log.csv').open('w', newline='', encoding='utf-8') as stream:
                    log = csv.writer(stream)
                    log.writerow(('capture_id', 'video_frame_index', 'left_grab_time_ns',
                                  'right_grab_time_ns', 'host_grab_gap_ms'))
                    while True:
                        if not errors.empty():
                            raise errors.get()
                        if batch_started_ns is None:
                            batch_started_ns = time.monotonic_ns()
                        left_grab = captures[0].grab()
                        left_ns = time.monotonic_ns()
                        right_grab = captures[1].grab()
                        right_ns = time.monotonic_ns()
                        if not (left_grab and right_grab):
                            raise RuntimeError('双目抓帧失败')
                        left_ok, left = captures[0].retrieve()
                        right_ok, right = captures[1].retrieve()
                        if not (left_ok and right_ok) or left is None or right is None:
                            raise RuntimeError('双目读取图像失败')
                        if left.shape != right.shape or left.ndim != 3 or left.shape[2] != 3:
                            raise RuntimeError('左右目必须输出尺寸相同的三通道BGR图像')
                        height, width = left.shape[:2]
                        if frame_validator is not None:
                            frame_validator(width, height)
                        if actual_size is None:
                            actual_size = (width, height)
                            print(f'实际单目分辨率: {width}×{height}；设备报告FPS: {reported_fps}')
                            if actual_size != (args.width, args.height):
                                print('设备实际分辨率与请求值不同，按实际尺寸录制；重建需使用对应标定')
                            if not args.no_save_video:
                                video_path = run_dir / 'stereo_raw.mp4'
                                writer = cv2.VideoWriter(str(video_path),
                                    cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (width * 2, height))
                                if not writer.isOpened():
                                    raise RuntimeError(f'无法创建视频: {video_path}')
                        elif actual_size != (width, height):
                            raise RuntimeError('采集中图像尺寸发生变化')
                        # 在主线程录制，推理/图片批次丢弃不影响视频。
                        # 写盘耗时会影响采集速率，真实读取时间另存CSV。
                        video_index = ''
                        if writer is not None:
                            writer.write(np.hstack((left, right)))
                            video_index = video_count
                            video_count += 1
                        log.writerow((count, video_index, left_ns, right_ns,
                                      (right_ns - left_ns) / 1e6))
                        stream.flush()
                        pending.append({'capture_id': count, 'left': left, 'right': right,
                                        'left_grab_time_ns': left_ns, 'right_grab_time_ns': right_ns,
                                        'video_frame_index': video_index if video_index != '' else -1})
                        count += 1
                        if len(pending) == 30:
                            submit(pending)
                            pending = []
                        # cv2.imshow('Left Camera Preview', left)
                        # cv2.imshow('Right Camera Preview', right)
                        left_preview = cv2.rotate(left,cv2.ROTATE_90_COUNTERCLOCKWISE)
                        right_preview = cv2.rotate(right,cv2.ROTATE_90_COUNTERCLOCKWISE)
                        cv2.imshow('Stereo Camera Preview:left-right', np.hstack((left_preview, right_preview)))
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            break
            finally:
                if pending:
                    submit(pending)
    except KeyboardInterrupt:
        print('收到退出信号，正在完成剩余批次…')
    except Exception as exc:
        failure = str(exc)
    finally:
        for cap in captures:
            cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        finished.set()
        consumer.join()
        if not errors.empty():
            failure = str(errors.get())
        elapsed = (time.monotonic_ns() - started_ns) / 1e9
        config = vars(args).copy()
        config = {key: str(value) if isinstance(value, Path) else value
                  for key, value in config.items()}
        config.update(actual_size=actual_size, reported_fps=reported_fps,
                      captured_pairs=count, video_frames=video_count,
                      dropped_batches=dropped, elapsed_seconds=elapsed,
                      error=failure, timestamp_clock='monotonic_ns; host grab return time')
        (run_dir / 'run_config.json').write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    if failure:
        raise RuntimeError(failure)
    print(f'完成：采集 {count} 对，录制 {video_count} 帧，丢弃 {dropped} 个处理批次')
    return run_dir


if __name__ == '__main__':
    try:
        run_capture(parse_args())
    except RuntimeError as exc:
        raise SystemExit(f'采集失败: {exc}')
