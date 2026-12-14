"""直接浏览在线COCO17批次结果；默认按manifest读取本次运行的全部批次。"""
import argparse
import json
from pathlib import Path

import numpy as np


def load_batches(source):
    source = Path(source)
    if source.is_file():
        files = [source]
    elif source.is_dir():
        manifest = source / 'manifest.jsonl'
        if not manifest.is_file():
            raise ValueError('目录缺少manifest.jsonl；请指定单个batch_XXXXXX.npz文件')
        files = []
        for line in manifest.read_text(encoding='utf-8').splitlines():
            if line.strip():
                name = json.loads(line)['file']
                if Path(name).name != name:
                    raise ValueError(f'清单中不是批次文件名: {name}')
                files.append(source / name)
    else:
        raise FileNotFoundError(source)
    poses, captures, labels = [], [], []
    total = 0
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            xyz = data['pose3d']
            ids = data['capture_ids']
            mask = data['valid_pose3d_mask'].astype(bool)
            if xyz.ndim != 3 or xyz.shape[1:] != (17, 3):
                raise ValueError(f'{path}: pose3d必须为(N,17,3)')
            if ids.shape != (len(xyz),) or mask.shape != (len(xyz),):
                raise ValueError(f'{path}: 编号或有效掩码长度不匹配')
            valid = mask & np.isfinite(xyz).all(axis=(1, 2))
            total += len(xyz)
            poses.extend(xyz[valid])
            captures.extend(ids[valid])
            labels.extend([path.name] * int(valid.sum()))
    if not poses:
        raise ValueError('没有有效三维帧；请检查三维重建日志和置信度阈值')
    print(f'加载{len(files)}个批次，有效帧{len(poses)}/{total}')
    return np.stack(poses), np.asarray(captures), labels


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('data/stereo_capture/pose_batches'),
                        help='批次目录或单个.npz文件')
    parser.add_argument('--upright', action='store_true', help='显示时将XYZ映射为YZX')
    parser.add_argument('--capture-id', type=int, help='初始显示的采集编号')
    parser.add_argument('--output', type=Path, help='保存当前帧PNG，不打开窗口')
    args = parser.parse_args(argv)
    poses, captures, labels = load_batches(args.input)
    if args.upright:
        poses = poses[..., [1, 2, 0]]
    position = 0
    if args.capture_id is not None:
        matching = np.flatnonzero(captures == args.capture_id)
        if not len(matching):
            raise ValueError(f'采集编号{args.capture_id}没有有效三维结果')
        position = int(matching[0])
    import matplotlib
    if args.output:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from visualize_pose import draw_frame
    from structural_triangulation import create_human_tree
    tree = create_human_tree('coco17')
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection='3d')
    state = {'position': position}

    def show(index):
        state['position'] = min(max(index, 0), len(poses) - 1)
        i = state['position']
        elev, azim = ax.elev, ax.azim
        draw_frame(ax, tree, poses[i], 'coco17', int(captures[i]), i, len(poses))
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(f'{labels[i]} | capture {captures[i]} | valid {i+1}/{len(poses)}')
        fig.canvas.draw_idle()

    def on_key(event):
        i = state['position']
        if event.key in ('right', 'd', ' '):
            show(i + 1)
        elif event.key in ('left', 'a'):
            show(i - 1)
        elif event.key == 'home':
            show(0)
        elif event.key == 'end':
            show(len(poses) - 1)
        elif event.key in ('q', 'escape'):
            plt.close(fig)

    ax.view_init(elev=15, azim=-60)
    show(position)
    fig.tight_layout()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=150)
        plt.close(fig)
        print(f'已保存: {args.output}')
    else:
        fig.canvas.mpl_connect('key_press_event', on_key)
        print('右/D/空格：下一帧；左/A：上一帧；Home/End：首末帧；Q：退出')
        plt.show()


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(f'可视化失败: {exc}')