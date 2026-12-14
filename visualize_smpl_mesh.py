"""读取SMPL参数NPZ，使用Open3D逐帧浏览人体表面网格。

示例：python visualize_smpl_mesh.py --smpl-params data/smpl_output/smpl_params_fitted.npz --upright
输入旋转为轴角，参数中的平移单位为米；无需COCO17输入或重新拟合。
"""
import argparse
from pathlib import Path


def parse_args(argv=None):
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smpl-params', type=Path, required=True,
                        help='smpl_params_fitted.npz、smpl_params_ik.npz或在线SMPL批次NPZ')
    parser.add_argument('--hybrik-root', type=Path, default=root / 'third_party/HybrIK')
    parser.add_argument('--model-path', type=Path, help='可选：指定中性SMPL模型.pkl')
    parser.add_argument('--h36m-jregressor', type=Path, help='可选：指定J_regressor_h36m.npy')
    parser.add_argument('--device', default='auto', help='auto、cpu、cuda:0或0')
    parser.add_argument('--default-betas', action='store_true',
                        help='使用全零betas（平均体型），替代文件中的拟合体型')
    parser.add_argument('--upright', '--display-upright', dest='display_upright',
                        action='store_true', help='显示坐标由XYZ转换为YZX，使Z朝上')
    args = parser.parse_args(argv)
    directory = args.hybrik_root / 'model_files'
    if args.model_path is None:
        args.model_path = directory / 'basicModel_neutral_lbs_10_207_0_v1.0.0.pkl'
    if args.h36m_jregressor is None:
        args.h36m_jregressor = directory / 'J_regressor_h36m.npy'
    if args.device.isdigit():
        args.device = f'cuda:{args.device}'
    return args


def main(argv=None):
    args = parse_args(argv)
    for path in (args.smpl_params, args.model_path, args.h36m_jregressor):
        if not path.is_file():
            raise FileNotFoundError(f'找不到输入或模型文件: {path}')
    # 复用相同的参数校验、SMPL正向计算和Open3D浏览逻辑。
    from smpl_pipeline import export_mesh_from_params
    args.mesh_from_params = args.smpl_params
    args.export_mesh = 'none'
    args.browse_mesh = True
    args.output_dir = args.smpl_params.parent
    export_mesh_from_params(args)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        raise SystemExit(f'SMPL网格可视化失败: {exc}')
