"""COCO17 → HybrIK IK → SMPL 序列优化 → 骨架视频及可选人体网格。
直接运行：python smpl_pipeline.py；查看参数：python smpl_pipeline.py --help
已有参数时：python smpl_pipeline.py --mesh-from-params smpl_params_fitted.npz --export-mesh both
依赖：numpy、torch、matplotlib、opencv-python，以及本地 HybrIK/SMPL 模型。
输入支持 pose3d.npy目录、在线pose_batches清单目录或单批COCO17 NPZ。
COCO17形状为(帧数,17,3)；保留有效掩码、采集编号与原视频帧号。
视频只导出有效帧；fps 指有效帧播放速度。
"""
from pathlib import Path
import importlib.util
import sys
from types import ModuleType
import argparse
import json
import copy
import time
import numpy as np
import torch
import torch.nn.functional as functional

def parse_args():
    parser = argparse.ArgumentParser(description="COCO17 → HybrIK IK → SMPL 优化 → 视频/可选网格")
    parser.add_argument("--pose3d-dir", type=Path, default=Path("./pose3d"),
                        help="COCO17输入：pose3d.npy目录、在线pose_batches目录或单个批次.npz")
    parser.add_argument("--output-dir", type=Path, default=Path("./smpl_output"), help="输出目录")
    parser.add_argument('--per-batch', action='store_true', help='逐个NPZ批次独立拟合并保存，优先使用manifest.jsonl清单')
    parser.add_argument("--mesh-from-params", type=Path,
                        help="直接从已有 SMPL 参数 .npz 导出 mesh，不重新运行 IK 或拟合")
    parser.add_argument("--hybrik-root", type=Path, default=Path("./third_party/HybrIK"), help="HybrIK 源码目录")
    parser.add_argument("--model-path", type=Path, help="SMPL 模型文件，默认使用 HybrIK 目录下的模型")
    parser.add_argument("--h36m-jregressor", type=Path, help="关节回归文件，默认使用 HybrIK 目录下的文件")
    parser.add_argument("--input-scale", type=float, default=0.01, help="输入转米的比例：厘米 0.01，米 1，毫米 0.001")
    parser.add_argument("--init-betas", type=Path, help="从 SMPL 参数 NPZ 的 betas 字段读取初始体型，优化时继续更新")
    parser.add_argument("--iterations", type=int, default=500, help="优化迭代次数")
    parser.add_argument("--learning-rate", type=float, default=0.02, help="优化学习率")
    parser.add_argument('--spine-prior-weight', type=float, default=0.02,
                        help='脊柱反向补偿先验权重；0关闭')
    parser.add_argument('--spine-cancel-tolerance-deg', type=float, default=15.0,
                        help='相邻及整条脊柱弯曲相互抵消的容许量，单位度')
    parser.add_argument('--spine-bend-limit-deg', type=float, default=45.0,
                        help='单节脊柱弯曲软阈值，单位度，不限制整条脊柱总弯曲')
    parser.add_argument("--device", default="auto", help="auto、cpu、cuda 或 cuda:0")
    parser.add_argument('--cpu-threads', type=int, default=16,
                        help='CPU模式下PyTorch计算线程数，默认16')
    parser.add_argument('--full-mesh-fit', action='store_true',
                        help='优化时使用原始完整网格前向计算，便于性能和结果对照')
    parser.add_argument("--batch-size", type=int, default=32, help="IK 和渲染计算的批大小")
    parser.add_argument("--fps", type=float, default=5.0, help="有效帧视频播放帧率")
    parser.add_argument("--display-upright", action="store_true", help="仅显示时将 (X,Y,Z) 换为 (Y,Z,X)")
    parser.add_argument("--skip-video", action="store_true", help="跳过骨架对照视频生成")
    parser.add_argument("--export-mesh", choices=("none", "obj", "npz", "both"),
                        default="none", help="导出优化后的人体网格；默认不导出")
    parser.add_argument("--mesh-upright", action="store_true",
                        help="仅导出 mesh 时将坐标从 (X,Y,Z) 转为 (Y,Z,X)，使 Z 轴朝上")
    parser.add_argument("--browse-mesh", action="store_true",
                        help="使用Open3D打开人体网格窗口，用左右方向键逐帧浏览有效帧")
    args = parser.parse_args()
    model_dir = args.hybrik_root / "model_files"
    if args.model_path is None:
        args.model_path = model_dir / "basicModel_neutral_lbs_10_207_0_v1.0.0.pkl"
    if args.h36m_jregressor is None:
        args.h36m_jregressor = model_dir / "J_regressor_h36m.npy"
    return args


HYBRIK_29_JOINT_NAMES = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "jaw", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_thumb", "right_thumb", "head", "left_middle", "right_middle",
    "left_bigtoe", "right_bigtoe",
)

HYBRIK_INDEX = {name: index for index, name in enumerate(HYBRIK_29_JOINT_NAMES)}

COCO = {
    "nose": 0,
    "left_shoulder": 5, "right_shoulder": 6,
    "left_elbow": 7, "right_elbow": 8,
    "left_wrist": 9, "right_wrist": 10,
    "left_hip": 11, "right_hip": 12,
    "left_knee": 13, "right_knee": 14,
    "left_ankle": 15, "right_ankle": 16,
}

def _lerp(start, end, amount):
    return start + amount * (end - start)

def coco17_to_hybrik29(coco17):
    """Convert ``(..., 17, 3)`` native COCO locations to HybrIK's 29 joints.

    Directly observed limb joints are copied. COCO has no pelvis, spine,
    collar, toe, hand-tip, jaw, or SMPL head joints, so those are deterministic
    geometric estimates. They are appropriate as IK scaffolding only and must
    not be treated as measured joints in later fitting losses.

    NaNs deliberately propagate: an invalid input frame remains invalid.
    """
    coco17 = np.asarray(coco17)
    if coco17.ndim < 2 or coco17.shape[-2:] != (17, 3):
        raise ValueError(
            "Expected COCO positions with shape (..., 17, 3), got "
            f"{coco17.shape}."
        )

    output = np.empty(coco17.shape[:-2] + (29, 3), dtype=coco17.dtype)
    get = lambda name: coco17[..., COCO[name], :]
    put = lambda name, value: output.__setitem__((..., HYBRIK_INDEX[name], slice(None)), value)

    left_hip, right_hip = get("left_hip"), get("right_hip")
    left_shoulder, right_shoulder = get("left_shoulder"), get("right_shoulder")
    pelvis = (left_hip + right_hip) / 2
    neck = (left_shoulder + right_shoulder) / 2

    put("pelvis", pelvis)
    put("left_hip", left_hip)
    put("right_hip", right_hip)
    put("spine1", _lerp(pelvis, neck, 0.25))
    put("spine2", _lerp(pelvis, neck, 0.50))
    put("spine3", _lerp(pelvis, neck, 0.75))
    put("neck", neck)
    put("left_collar", _lerp(neck, left_shoulder, 0.50))
    put("right_collar", _lerp(neck, right_shoulder, 0.50))

    for side in ("left", "right"):
        shoulder = get(f"{side}_shoulder")
        elbow = get(f"{side}_elbow")
        wrist = get(f"{side}_wrist")
        hip = get(f"{side}_hip")
        knee = get(f"{side}_knee")
        ankle = get(f"{side}_ankle")
        put(f"{side}_shoulder", shoulder)
        put(f"{side}_elbow", elbow)
        put(f"{side}_wrist", wrist)
        put(f"{side}_hip", hip)
        put(f"{side}_knee", knee)
        put(f"{side}_ankle", ankle)

        # COCO does not observe hand tips or feet. These extensions preserve
        # each terminal-bone direction for HybrIK's IK initialisation only.
        hand_tip = wrist + 0.20 * (wrist - elbow)
        foot = ankle + 0.25 * (ankle - knee)
        put(f"{side}_thumb", hand_tip)
        put(f"{side}_middle", hand_tip)
        put(f"{side}_foot", foot)
        put(f"{side}_bigtoe", foot)

    # COCO nose is the only head-related observation. HybrIK's jaw and head
    # are leaf / weakly constrained joints; later fitting must not weight them.
    put("jaw", get("nose"))
    put("head", get("nose"))
    return output

def prepare_hybrik_input(poses, valid_mask=None):
    """Return extended world skeleton, root-relative skeleton and translation."""
    poses = np.asarray(poses)
    if poses.ndim != 3 or poses.shape[1:] != (17, 3):
        raise ValueError(f"Expected pose3d shape (frames, 17, 3), got {poses.shape}.")
    if valid_mask is None:
        valid_mask = np.all(np.isfinite(poses), axis=(1, 2))
    valid_mask = np.asarray(valid_mask, dtype=bool)
    if valid_mask.shape != (len(poses),):
        raise ValueError(f"Expected valid mask shape ({len(poses)},), got {valid_mask.shape}.")

    skeleton_world = coco17_to_hybrik29(poses)
    transl = skeleton_world[:, HYBRIK_INDEX["pelvis"]].copy()
    skeleton_root_relative = skeleton_world - transl[:, None, :]
    return skeleton_world, skeleton_root_relative, transl, valid_mask

def rotation_matrix_to_axis_angle(rotation_matrices, eps=1e-6):
    """Convert ``(..., 3, 3)`` rotations to axis-angle without PyTorch3D."""
    trace = rotation_matrices[..., 0, 0] + rotation_matrices[..., 1, 1] + rotation_matrices[..., 2, 2]
    cosine = ((trace - 1) / 2).clamp(-1, 1)
    angle = torch.acos(cosine)
    vector = torch.stack((
        rotation_matrices[..., 2, 1] - rotation_matrices[..., 1, 2],
        rotation_matrices[..., 0, 2] - rotation_matrices[..., 2, 0],
        rotation_matrices[..., 1, 0] - rotation_matrices[..., 0, 1],
    ), dim=-1)
    sine = torch.sin(angle)
    axis = vector / (2 * sine[..., None].clamp_min(eps))
    axis_angle = axis * angle[..., None]

    # For near-zero rotations the correct axis-angle vector is zero. This is
    # common in an initial T-pose and avoids arbitrary numerical axes.
    axis_angle = torch.where((angle < eps)[..., None], torch.zeros_like(axis_angle), axis_angle)

    # Near pi, sin(angle) is unstable. The diagonal route produces a stable
    # axis for valid rotation matrices; choose its signs using off-diagonals.
    near_pi = torch.abs(torch.pi - angle) < 1e-4
    if near_pi.any():
        diagonal = torch.diagonal(rotation_matrices, dim1=-2, dim2=-1)
        pi_axis = torch.sqrt(((diagonal + 1) / 2).clamp_min(0))
        pi_axis_x = torch.copysign(pi_axis[..., 0], vector[..., 0])
        pi_axis_y = torch.copysign(pi_axis[..., 1], vector[..., 1])
        pi_axis_z = torch.copysign(pi_axis[..., 2], vector[..., 2])
        pi_axis = torch.stack((pi_axis_x, pi_axis_y, pi_axis_z), dim=-1)
        pi_axis = pi_axis / pi_axis.norm(dim=-1, keepdim=True).clamp_min(eps)
        axis_angle = torch.where(near_pi[..., None], pi_axis * angle[..., None], axis_angle)
    return axis_angle

def resolve_device(value):
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
    return device

def load_hybrik_smpl_layer(hybrik_root):
    """Load HybrIK's SMPL-only layer without importing its SMPL-X models.

    ``hybrik.models.__init__`` eagerly imports the optional SMPL-X stack, which
    requires PyTorch3D.  This project only needs ``layers/smpl/SMPL.py`` and
    its local ``lbs.py`` dependency, so load that small package directly.
    """
    smpl_dir = Path(hybrik_root) / "hybrik/models/layers/smpl"
    smpl_file = smpl_dir / "SMPL.py"
    lbs_file = smpl_dir / "lbs.py"
    if not smpl_file.is_file() or not lbs_file.is_file():
        raise RuntimeError(f"Cannot locate HybrIK SMPL layer under {smpl_dir}.")

    package_name = "_hybrik_smpl_direct"
    package = ModuleType(package_name)
    package.__path__ = [str(smpl_dir)]
    sys.modules[package_name] = package
    for module_name, path in ((f"{package_name}.lbs", lbs_file),
                              (f"{package_name}.SMPL", smpl_file)):
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load HybrIK module: {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return sys.modules[f"{package_name}.SMPL"].SMPL_layer

OBSERVED_JOINTS = (
    (COCO["left_hip"], 1), (COCO["right_hip"], 2),
    (COCO["left_knee"], 4), (COCO["right_knee"], 5),
    (COCO["left_ankle"], 7), (COCO["right_ankle"], 8),
    (COCO["left_shoulder"], 16), (COCO["right_shoulder"], 17),
    (COCO["left_elbow"], 18), (COCO["right_elbow"], 19),
    (COCO["left_wrist"], 20), (COCO["right_wrist"], 21),
)

def joint_error_mm(predicted, target):
    """Mean Euclidean observed-joint error, returned as a Python mm value."""
    return float(torch.linalg.vector_norm(predicted - target, dim=-1).mean().detach().cpu() * 1000)

def solve_ik(layer, skeleton, pelvis, selected, device, args):
    """用零扭转初始化姿态，并将模型骨盆对齐到观测骨盆。"""
    orient, pose, translation = [], [], []
    with torch.no_grad():
        for start in range(0, len(selected), args.batch_size):
            indices = selected[start:start + args.batch_size]
            target = torch.as_tensor(pelvis[indices], device=device)
            phis = torch.zeros(len(indices), 23, 2, device=device)
            phis[..., 0] = 1
            output = layer.hybrik(
                pose_skeleton=torch.as_tensor(skeleton[indices], device=device),
                betas=args.initial_betas[None].expand(len(indices), -1),
                phis=phis, global_orient=None, transl=target,
                return_verts=False, naive=False,
            )
            angles = rotation_matrix_to_axis_angle(output.rot_mats.reshape(-1, 24, 3, 3))
            orient.append(angles[:, 0])
            pose.append(angles[:, 1:].reshape(-1, 69))
            translation.append(target + target - output.joints[:, 0])
    return tuple(torch.cat(values) for values in (orient, pose, translation))


def spine_pose_prior(body_pose, tolerance_deg=15.0, bend_limit_deg=45.0):
    """惩罚邻节及整链弯曲的过度抵消；共同弯腰不受抵消项惩罚。

    SMPL关节3/6/9对应body_pose索引2/5/8。先将各局部轴角的弯曲
    分量转到骨盆参考系，再比较；用局部轴角X/Z分量近似弯曲，模板Y轴
    视为脊柱长轴。这是几何正则，并非精确的摆动扭转分解或学习姿态模型。
    """
    rotations = body_pose.reshape(-1, 23, 3)[:, [2, 5, 8]]
    parent = torch.eye(3, dtype=body_pose.dtype, device=body_pose.device).expand(len(rotations), 3, 3)
    bends = []
    for index in range(3):
        vector = rotations[:, index]
        local_bend = vector * vector.new_tensor([1., 0., 1.])
        bends.append((parent @ local_bend.unsqueeze(-1)).squeeze(-1))
        # Rodrigues使用sinc形式，零旋转处数值和梯度保持有限。
        x, y, z = vector.unbind(-1)
        zero = torch.zeros_like(x)
        skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(-1, 3, 3)
        angle = torch.linalg.vector_norm(vector, dim=-1)
        a = torch.sinc(angle / torch.pi)[:, None, None]
        b = (0.5 * torch.sinc(angle / (2 * torch.pi)).square())[:, None, None]
        rotation = torch.eye(3, dtype=vector.dtype, device=vector.device) + a * skew + b * (skew @ skew)
        parent = parent @ rotation
    bends = torch.stack(bends, dim=1)
    magnitude = torch.linalg.vector_norm(bends, dim=-1)
    combined = torch.linalg.vector_norm(bends[:, :-1] + bends[:, 1:], dim=-1)
    cancelled = magnitude[:, :-1] + magnitude[:, 1:] - combined
    # 仅检查邻节会把补偿移到spine1和spine3，中间节趋零后逃避惩罚。
    # 整链项约束所有节的相互抵消，同向共同弯曲仍为零。
    chain_cancelled = magnitude.sum(dim=1) - torch.linalg.vector_norm(bends.sum(dim=1), dim=-1)
    tolerance = np.deg2rad(tolerance_deg)
    limit = np.deg2rad(bend_limit_deg)
    return (torch.relu(cancelled - tolerance).square().mean()
            + torch.relu(chain_cancelled - tolerance).square().mean()
            + 0.25 * torch.relu(magnitude - limit).square().mean())


def spine_prior_config(args):
    values = (getattr(args, 'spine_prior_weight', 0.02),
              getattr(args, 'spine_cancel_tolerance_deg', 15.0),
              getattr(args, 'spine_bend_limit_deg', 45.0))
    if not all(np.isfinite(v) for v in values) or values[0] < 0 or values[1] < 0 or values[2] <= 0:
        raise ValueError('脊柱先验权重、容许量必须有限且非负，单节弯曲软阈值必须为正数')
    return values


def refine_sequence(layer, initial, poses, selected, device, args):
    """优化共享体型和逐帧姿态；仅对连续有效帧施加平滑约束。"""
    initial_orient, initial_pose, initial_transl = initial
    prior_weight, cancel_tolerance, bend_limit = spine_prior_config(args)
    orient, pose, transl = [torch.nn.Parameter(value.clone()) for value in initial]
    betas = torch.nn.Parameter(args.initial_betas.clone())
    optimizer = torch.optim.Adam((orient, pose, transl, betas), lr=args.learning_rate)
    coco_indices, smpl_indices = zip(*OBSERVED_JOINTS)
    target = torch.as_tensor(poses[selected][:, list(coco_indices)], device=device)
    joint_only = not getattr(args, 'full_mesh_fit', False)
    if joint_only:
        # SMPL关节由体型决定的静止关节和逐关节刚体变换确定。
        # 拟合损失只用关节，预先把6890个顶点的体型基投影到24个关节，
        # 避免每次优化都计算姿态形变、蒙皮和完整网格。
        lbs_module = sys.modules['_hybrik_smpl_direct.lbs']
        with torch.no_grad():
            base_joints = torch.einsum('jv,vc->jc', layer.J_regressor, layer.v_template)
            shape_joints = torch.einsum('jv,vck->jck', layer.J_regressor, layer.shapedirs)
    capture_ids = getattr(args, 'capture_ids', np.arange(len(poses)))
    adjacent = torch.as_tensor(np.diff(capture_ids[selected]) == 1, device=device)
    has_adjacent = bool(adjacent.any())

    def predict():
        if joint_only:
            rest_joints = base_joints[None] + torch.einsum('k,jck->jc', betas, shape_joints)[None]
            rest_joints = rest_joints.expand(len(selected), -1, -1)
            full_pose = torch.cat((orient, pose), dim=1)
            rotations = lbs_module.batch_rodrigues(full_pose.reshape(-1, 3),
                dtype=layer.dtype).reshape(-1, 24, 3, 3)
            joints, _ = lbs_module.batch_rigid_transform(rotations, rest_joints,
                layer.parents[:24], dtype=layer.dtype)
            return (joints + transl[:, None, :])[:, list(smpl_indices)]
        return layer(pose, betas[None].expand(len(selected), -1), orient,
                     transl=transl, return_verts=False).joints[:, list(smpl_indices)]

    with torch.no_grad():
        before = joint_error_mm(predict(), target)
        prior_before = float(spine_pose_prior(pose, cancel_tolerance, bend_limit).cpu())
    for step in range(1, args.iterations + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = functional.smooth_l1_loss(predict(), target, beta=0.05)
        loss = loss + 0.02 * ((pose - initial_pose).square().mean()
                             + (orient - initial_orient).square().mean())
        loss = loss + 0.10 * (transl - initial_transl).square().mean()
        loss = loss + 0.001 * betas.square().mean()
        if prior_weight:
            loss = loss + prior_weight * spine_pose_prior(pose, cancel_tolerance, bend_limit)
        if has_adjacent:
            loss = loss + 0.01 * (pose[1:][adjacent] - pose[:-1][adjacent]).square().mean()
            loss = loss + 0.05 * (transl[1:][adjacent] - transl[:-1][adjacent]).square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"第 {step} 次优化出现非有限损失，请检查输入数据。")
        loss.backward()
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == args.iterations:
            print(f"优化 {step}/{args.iterations}: loss={loss.item():.6f}")
    with torch.no_grad():
        after = joint_error_mm(predict(), target)
        prior_after = float(spine_pose_prior(pose, cancel_tolerance, bend_limit).cpu())
    print(f"观测关节平均误差: {before:.2f} → {after:.2f} mm")
    print(f'脊柱先验: {prior_before:.6f} → {prior_after:.6f}，权重 {prior_weight:g}')
    return tuple(value.detach() for value in (orient, pose, transl, betas)), (before, after)


def save_parameters(path, values, valid, args, errors=None, metadata=None):
    orient, pose, transl, betas = values
    data = dict(valid_mask=valid, betas=betas.detach().cpu().numpy(),
                units="meters", coordinate_system="camera0")
    if metadata is not None:
        data.update(metadata)
    for name, value in zip(("global_orient", "body_pose", "transl"), (orient, pose, transl)):
        full = np.full((len(valid), value.shape[1]), np.nan, dtype=np.float32)
        full[valid] = value.detach().cpu().numpy()
        data[name] = full
    if errors is not None:
        weight, tolerance, limit = spine_prior_config(args)
        data.update(sequence_fit=True, sequence_fit_iterations=args.iterations,
                    spine_prior_version=2,
                    spine_prior_weight=weight, spine_cancel_tolerance_deg=tolerance,
                    spine_bend_limit_deg=limit,
                    sequence_fit_initial_joint_error_mm=errors[0],
                    sequence_fit_final_joint_error_mm=errors[1])
    np.savez_compressed(path, **data)


def export_meshes(layer, values, selected, args):
    """Export fitted SMPL surfaces for valid frames only, in metres."""
    orient, pose, transl, betas = values
    faces = layer.faces_tensor.detach().cpu().numpy().astype(np.int32)
    mesh_dir = args.output_dir / "smpl_meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    export_obj = args.export_mesh in ("obj", "both")
    export_npz = args.export_mesh in ("npz", "both")
    vertices_by_batch = []
    coordinate_system = "camera0_upright" if args.mesh_upright else "camera0"

    with torch.no_grad():
        for start in range(0, len(selected), args.batch_size):
            stop = min(start + args.batch_size, len(selected))
            output = layer(pose[start:stop], betas[None].expand(stop - start, -1),
                           orient[start:stop], transl=transl[start:stop],
                           return_verts=True)
            vertices = output.vertices.detach().cpu().numpy().astype(np.float32)
            if args.mesh_upright:
                vertices = vertices[..., [1, 2, 0]]
            if not np.isfinite(vertices).all():
                raise RuntimeError("优化结果包含非有限 mesh 顶点坐标。")
            if export_npz:
                vertices_by_batch.append(vertices)
            if export_obj:
                for frame_index, frame_vertices in zip(selected[start:stop], vertices):
                    path = mesh_dir / f"frame_{int(frame_index):06d}.obj"
                    with path.open("w", encoding="utf-8") as stream:
                        stream.write(f"# SMPL mesh; array frame {int(frame_index)}; "
                                     f"units: meters; coordinates: {coordinate_system}\n")
                        np.savetxt(stream, frame_vertices, fmt="v %.6f %.6f %.6f")
                        np.savetxt(stream, faces + 1, fmt="f %d %d %d")

    if export_npz:
        path = mesh_dir / "mesh_sequence.npz"
        np.savez_compressed(path, vertices=np.concatenate(vertices_by_batch),
                            faces=faces, frame_indices=np.asarray(selected, dtype=np.int32),
                            units="meters", coordinate_system=coordinate_system)
        print(f"mesh 序列已保存: {path}")
    if export_obj:
        print(f"已保存 {len(selected)} 帧 OBJ mesh: {mesh_dir}")


def browse_smpl_mesh(layer, values, selected, args, capture_ids=None, show=True):
    """Open3D逐帧网格浏览，仅计算当前帧，切帧不重置相机。"""
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError('网格浏览需要Open3D，请在当前环境运行 python -m pip install open3d') from exc

    orient, pose, transl, betas = values
    selected = np.asarray(selected)
    if not len(selected):
        raise ValueError('没有可浏览的有效SMPL帧。')
    if capture_ids is not None:
        capture_ids = np.asarray(capture_ids)
        if capture_ids.ndim != 1 or np.max(selected) >= len(capture_ids):
            raise ValueError('capture_ids必须是一维数组，并覆盖全部选中帧。')
    faces = layer.faces_tensor.detach().cpu().numpy().astype(np.int32)
    mesh = o3d.geometry.TriangleMesh()
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    viewer = o3d.visualization.VisualizerWithKeyCallback()
    if not viewer.create_window(window_name='SMPL Mesh | Left/Right: frame | Q: close',
                                width=1000, height=800):
        raise RuntimeError('无法创建Open3D窗口，请在支持图形显示与OpenGL的桌面环境运行。')
    state = {'position': 0, 'added': False, 'error': None}

    def draw(position):
        position = min(max(position, 0), len(selected) - 1)
        with torch.no_grad():
            result = layer(pose[position:position+1], betas[None],
                           orient[position:position+1], transl=transl[position:position+1],
                           return_verts=True)
        vertices = result.vertices[0].detach().cpu().numpy()
        if not np.isfinite(vertices).all():
            raise RuntimeError(f'第{selected[position]}帧包含非有限网格顶点。')
        if args.display_upright:
            vertices = vertices[:, [1, 2, 0]]
        mesh.vertices = o3d.utility.Vector3dVector(vertices.astype(np.float64))
        mesh.compute_vertex_normals()
        mesh.paint_uniform_color([0.55, 0.72, 0.88])
        if not state['added']:
            viewer.add_geometry(mesh, reset_bounding_box=True)
            state['added'] = True
            control = viewer.get_view_control()
            control.set_lookat(mesh.get_center())
            control.set_up([0, 0, 1] if args.display_upright else [0, -1, 0])
            control.set_front([0.4, -1, 0.3] if args.display_upright else [0, 0, -1])
            control.set_zoom(0.75)
        else:
            viewer.update_geometry(mesh)
        state['position'] = position
        frame = int(selected[position])
        capture = f' | capture {capture_ids[frame]}' if capture_ids is not None else ''
        print(f'SMPL mesh | array frame {frame}{capture} | valid {position+1}/{len(selected)}')
        viewer.update_renderer()

    def step(target):
        def callback(vis):
            try:
                draw(target())
            except Exception as exc:
                state['error'] = exc
                vis.close()
            return False
        return callback

    def close(vis):
        vis.close()
        return False

    for key in (262, 68, 32):  # GLFW RIGHT / D / SPACE
        viewer.register_key_callback(key, step(lambda: state['position'] + 1))
    for key in (263, 65):  # LEFT / A
        viewer.register_key_callback(key, step(lambda: state['position'] - 1))
    viewer.register_key_callback(268, step(lambda: 0))  # HOME
    viewer.register_key_callback(269, step(lambda: len(selected) - 1))  # END
    for key in (81, 256):  # Q / ESCAPE
        viewer.register_key_callback(key, close)
    try:
        option = viewer.get_render_option()
        option.background_color = np.asarray([0.95, 0.96, 0.98])
        option.mesh_show_back_face = True
        option.light_on = True
        draw(0)
        print('Open3D网格浏览：右/D/空格下一帧；左/A上一帧；Home/End首末帧；Q退出。')
        print('鼠标拖动旋转，滚轮缩放；当前采集编号显示在终端。')
        if show:
            viewer.run()
            if state['error'] is not None:
                raise state['error']
    except Exception:
        viewer.destroy_window()
        raise
    if show:
        viewer.destroy_window()
    return viewer


def export_mesh_from_params(args):
    """Load fitted axis-angle parameters and export their final meshes."""
    if args.export_mesh == "none" and not args.browse_mesh:
        raise ValueError("请设置 --export-mesh obj、npz、both，或 --browse-mesh。")
    if not args.mesh_from_params.is_file():
        raise FileNotFoundError(f"找不到 SMPL 参数文件: {args.mesh_from_params}")
    params = np.load(args.mesh_from_params)
    required = {"global_orient", "body_pose", "transl", "betas", "valid_mask"}
    missing = required.difference(params.files)
    if missing:
        raise ValueError(f"SMPL 参数文件缺少字段: {sorted(missing)}")
    valid = params["valid_mask"].astype(bool)
    selected = np.flatnonzero(valid)
    if not len(selected):
        raise ValueError("SMPL 参数文件没有有效帧。")
    coordinate_system = str(params["coordinate_system"]) if "coordinate_system" in params.files else "camera0"
    if coordinate_system != "camera0":
        raise ValueError(f"只支持 camera0 坐标的参数文件，当前为: {coordinate_system}")
    if (params["global_orient"].shape != (len(valid), 3) or
            params["body_pose"].shape != (len(valid), 69) or
            params["transl"].shape != (len(valid), 3) or
            params["betas"].shape != (10,)):
        raise ValueError("SMPL 参数形状应为 (T,3)、(T,69)、(T,3) 和 (10,)。")

    device = resolve_device(args.device)
    layer_cls = load_hybrik_smpl_layer(args.hybrik_root)
    layer = layer_cls(str(args.model_path), np.load(args.h36m_jregressor).astype(np.float32),
                      gender="neutral").to(device).eval()
    values = tuple(torch.as_tensor(params[name][selected], dtype=torch.float32, device=device)
                   for name in ("global_orient", "body_pose", "transl"))
    if getattr(args, 'default_betas', False):
        betas = torch.zeros(10, dtype=torch.float32, device=device)
        print('使用默认体型：betas = 0')
    else:
        betas = torch.as_tensor(params["betas"], dtype=torch.float32, device=device)
    if not all(torch.isfinite(value).all() for value in (*values, betas)):
        raise ValueError("有效帧中的 SMPL 参数包含 NaN 或 Inf。")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.export_mesh != "none":
        export_meshes(layer, (*values, betas), selected, args)
    if args.browse_mesh:
        capture_ids = params['capture_ids'] if 'capture_ids' in params.files else None
        if capture_ids is not None and capture_ids.shape != valid.shape:
            raise ValueError('capture_ids长度与valid_mask不一致。')
        browse_smpl_mesh(layer, (*values, betas), selected, args, capture_ids=capture_ids)


def render_video(layer, values, poses, selected, args):
    """用优化后的参数重新计算关节，导出 COCO/SMPL 对照视频。"""
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    orient, pose, transl, betas = values
    joint_batches = []
    with torch.no_grad():
        for start in range(0, len(selected), args.batch_size):
            stop = min(start + args.batch_size, len(selected))
            output = layer(pose[start:stop], betas[None].expand(stop - start, -1),
                           orient[start:stop], transl=transl[start:stop], return_verts=False)
            joint_batches.append(output.joints[:, :24].cpu().numpy())
    joints = np.concatenate(joint_batches)
    coco = poses[selected]
    if not np.isfinite(joints).all():
        raise RuntimeError("优化结果包含非有限关节坐标。")
    if args.display_upright:
        joints, coco = joints[..., [1, 2, 0]], coco[..., [1, 2, 0]]
    parents = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8,
               9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)
    smpl_edges = [(parent, child) for child, parent in enumerate(parents) if parent >= 0]
    coco_edges = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11),
                  (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
    radius = max(float(np.ptp(np.concatenate((joints, coco), axis=1), axis=1).max()) / 2, 0.5)
    path = args.output_dir / "smpl_preview.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (800, 800))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"无法创建视频: {path}")
    figure = plt.figure(figsize=(8, 8), dpi=100)
    axis = figure.add_subplot(111, projection="3d")
    try:
        for position, frame in enumerate(selected):
            axis.clear()
            for points, edges, color, label in ((joints[position], smpl_edges, "tab:orange", "SMPL"),
                                               (coco[position], coco_edges, "tab:blue", "COCO17")):
                for index, (parent, child) in enumerate(edges):
                    axis.plot(*points[[parent, child]].T, color=color,
                              label=label if index == 0 else None)
                axis.scatter(*points.T, color=color, s=18)
            center = np.mean(joints[position], axis=0)
            axis.set(xlim=(center[0]-radius, center[0]+radius),
                     ylim=(center[1]-radius, center[1]+radius),
                     zlim=(center[2]-radius, center[2]+radius),
                     xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)",
                     title=f"SMPL fitted | source frame {frame}")
            axis.set_box_aspect((1, 1, 1))
            axis.view_init(elev=15, azim=-60)
            axis.legend()
            figure.tight_layout()
            figure.canvas.draw()
            writer.write(cv2.cvtColor(np.asarray(figure.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR))
    finally:
        writer.release()
        plt.close(figure)
    print(f"视频已保存: {path}")


def load_coco17_input(source):
    """读取离线NPY或在线批次；保留无效行和原采集/视频编号。"""
    source = Path(source)
    if source.is_dir() and (source / 'manifest.jsonl').is_file():
        files = []
        for line in (source / 'manifest.jsonl').read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            name = json.loads(line)['file']
            if Path(name).name != name or not name.endswith('.npz'):
                raise ValueError(f'无效批次文件名: {name}')
            files.append(source / name)
    elif source.is_file() and source.suffix == '.npz':
        files = [source]
    elif source.is_dir() and (source / 'pose3d.npy').is_file():
        poses = np.load(source / 'pose3d.npy', allow_pickle=False)
        mask_path = source / 'valid_pose3d_mask.npy'
        mask = np.load(mask_path, allow_pickle=False) if mask_path.is_file() else np.ones(len(poses), bool)
        metadata = {}
        for key in ('capture_ids', 'source_frame_indices'):
            path = source / f'{key}.npy'
            metadata[key] = np.load(path, allow_pickle=False) if path.is_file() else np.arange(len(poses))
        return validate_coco17_input(poses, mask, metadata)
    else:
        raise FileNotFoundError(f'找不到COCO17输入: {source}；需要NPY目录、带manifest的批次目录或批次NPZ')
    if not files:
        raise ValueError('批次清单为空，没有可拟合的COCO17结果')
    chunks, masks, ids, sources = [], [], [], []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            required = {'pose3d', 'valid_pose3d_mask', 'capture_ids', 'source_frame_indices'}
            if not required.issubset(data.files):
                raise ValueError(f'{path}缺少COCO17批次字段: {sorted(required.difference(data.files))}')
            pose, mask, meta = validate_coco17_input(data['pose3d'], data['valid_pose3d_mask'],
                {key: data[key] for key in ('capture_ids', 'source_frame_indices')})
            chunks.append(pose)
            masks.append(mask)
            ids.append(meta['capture_ids'])
            sources.append(meta['source_frame_indices'])
    return validate_coco17_input(np.concatenate(chunks), np.concatenate(masks),
        dict(capture_ids=np.concatenate(ids), source_frame_indices=np.concatenate(sources)))


def validate_coco17_input(poses, mask, metadata):
    poses = np.asarray(poses, dtype=np.float32)
    if poses.ndim != 3 or poses.shape[1:] != (17, 3):
        raise ValueError(f'COCO17坐标必须是(N,17,3)，实际为{poses.shape}')
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (len(poses),):
        raise ValueError('COCO17有效掩码长度与帧数不一致')
    for key, value in metadata.items():
        if value.shape != (len(poses),) or not np.issubdtype(value.dtype, np.integer):
            raise ValueError(f'{key}必须是长度为{len(poses)}的整数数组')
    if np.any(np.diff(metadata['capture_ids']) <= 0):
        raise ValueError('capture_ids必须按采集时间严格递增，不能重复或乱序')
    return poses, mask & np.isfinite(poses).all(axis=(1, 2)), metadata


def run_per_batch(args):
    if args.mesh_from_params is not None:
        raise ValueError('--per-batch不能与--mesh-from-params同时使用')
    source = args.pose3d_dir
    if source.is_file() and source.suffix == '.npz':
        files = [source]
    elif source.is_dir():
        manifest = source / 'manifest.jsonl'
        if manifest.is_file():
            files = []
            for line in manifest.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                name = json.loads(line)['file']
                if Path(name).name != name or not name.endswith('.npz'):
                    raise ValueError(f'无效批次文件名: {name}')
                files.append(source / name)
        else:
            files = sorted(source.glob('batch_*.npz'))
    else:
        files = []
    if not files or len(set(files)) != len(files):
        raise ValueError('没有可处理的NPZ批次，或清单中存在重复批次')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    context = None
    with (args.output_dir / 'batch_timings.jsonl').open('w', encoding='utf-8') as stream:
        for path in files:
            print(f'\n开始处理批次: {path.name}', flush=True)
            batch_args = copy.copy(args)
            batch_args.per_batch = False
            batch_args.pose3d_dir = path
            batch_args.output_dir = args.output_dir / path.stem
            context, record = main(batch_args, context)
            stream.write(json.dumps(dict(file=path.name, **record)) + '\n')
            stream.flush()


def main(args, context=None):
    if getattr(args, 'per_batch', False):
        return run_per_batch(args)
    cpu_threads = getattr(args, 'cpu_threads', 16)
    if cpu_threads < 1:
        raise ValueError('CPU计算线程数必须为正数')
    spine_prior_config(args)
    if args.batch_size < 1:
        raise ValueError("批大小必须为正数。")
    if args.mesh_from_params is None and (args.iterations < 1 or args.learning_rate <= 0 or
                                          args.fps <= 0 or args.input_scale <= 0):
        raise ValueError("迭代次数、学习率、批大小、帧率和单位比例必须为正数。")
    required_paths = (args.model_path, args.h36m_jregressor)
    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(f"缺少文件，请检查命令行参数: {path}")
    if args.mesh_from_params is not None:
        export_mesh_from_params(args)
        return
    poses, mask, metadata = load_coco17_input(args.pose3d_dir)
    poses = poses * args.input_scale
    args.capture_ids = metadata['capture_ids']
    world, skeleton, pelvis, valid = prepare_hybrik_input(poses, mask)
    valid &= np.isfinite(poses).all(axis=(1, 2))
    selected = np.flatnonzero(valid)
    if not len(selected):
        args.output_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output_dir / 'valid_mask.npz', valid_mask=valid, **metadata)
        print('此批次没有有效3D帧，跳过SMPL拟合。')
        return context, dict(status='no_valid_3d', valid_frames=0)
    device = resolve_device(args.device)
    if device.type == 'cpu' and torch.get_num_threads() != cpu_threads:
        torch.set_num_threads(cpu_threads)
        print(f'PyTorch CPU计算线程数: {torch.get_num_threads()}')
    initial_betas = np.zeros(10, dtype=np.float32)
    if getattr(args, 'init_betas', None) is not None:
        with np.load(args.init_betas, allow_pickle=False) as params:
            initial_betas = np.asarray(params['betas'], dtype=np.float32)
        if initial_betas.shape != (10,) or not np.isfinite(initial_betas).all():
            raise ValueError('初始 betas 必须是包含10个有限数值的一维数组。')
        print(f'初始体型来源: {args.init_betas}')
    args.initial_betas = torch.as_tensor(initial_betas, device=device)
    if context is None:
        layer_cls = load_hybrik_smpl_layer(args.hybrik_root)
        layer = layer_cls(str(args.model_path), np.load(args.h36m_jregressor).astype(np.float32),
                          gender="neutral").to(device).eval()
        for parameter in layer.parameters():
            parameter.requires_grad_(False)
        context = layer
    else:
        layer = context
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "hybrik_input.npz", skeleton_world=world,
                        pose_skeleton=skeleton, transl=pelvis, valid_mask=valid,
                        joint_names=np.asarray(HYBRIK_29_JOINT_NAMES),
                        coordinate_system="camera0", units="meters", input_scale=args.input_scale,
                        **metadata)
    print(f"设备: {device}，有效帧: {len(selected)}/{len(poses)}")
    def clock():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        return time.perf_counter()

    started = clock()
    initial = solve_ik(layer, skeleton, pelvis, selected, device, args)
    ik_seconds = clock() - started
    save_parameters(args.output_dir / "smpl_params_ik.npz",
                    (*initial, args.initial_betas), valid, args, metadata=metadata)
    started = clock()
    fitted, errors = refine_sequence(layer, initial, poses, selected, device, args)
    optimize_seconds = clock() - started
    record = dict(status='ok', device=str(device), valid_frames=len(selected),
                  iterations=args.iterations, ik_seconds=ik_seconds,
                  optimize_seconds=optimize_seconds,
                  compute_seconds=ik_seconds + optimize_seconds)
    print(f'HybrIK IK 耗时: {ik_seconds:.6f} s')
    print(f'联合优化耗时（{args.iterations} 次迭代）: {optimize_seconds:.6f} s')
    print(f'IK + 联合优化合计: {record["compute_seconds"]:.6f} s')
    save_parameters(args.output_dir / "smpl_params_fitted.npz", fitted, valid, args, errors,
                    metadata=metadata)
    if args.export_mesh != "none":
        export_meshes(layer, fitted, selected, args)
    if args.browse_mesh:
        browse_smpl_mesh(layer, fitted, selected, args, capture_ids=metadata['capture_ids'])
    if not args.skip_video:
        render_video(layer, fitted, poses, selected, args)
    print(f"完整流程完成: {args.output_dir.resolve()}")
    return context, record


if __name__ == "__main__":
    main(parse_args())
