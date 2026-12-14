"""Run HybrIK inverse kinematics on prepared stereo COCO-17 3D poses.

This is the first, non-iterative fitting stage. It converts the prepared
29-joint, root-relative HybrIK skeleton into SMPL rotation matrices and
axis-angle pose parameters. The source COCO17 skeleton does not observe twist
about individual bones, so this stage uses zero twist by default. Its output is
an IK initialisation for later temporal / SMPL fitting, not a final mesh fit.

Required local assets (not included in this repository):
  * HybrIK's basicModel_neutral_lbs_10_207_0_v1.0.0.pkl
  * HybrIK's J_regressor_h36m.npy
"""

import argparse
import importlib.util
from pathlib import Path
import sys
import time
from types import ModuleType

import numpy as np
import torch


DEFAULT_HYBRIK_ROOT = Path("third_party/HybrIK")
DEFAULT_MODEL = DEFAULT_HYBRIK_ROOT / "model_files/basicModel_neutral_lbs_10_207_0_v1.0.0.pkl"
DEFAULT_J_REGRESSOR = DEFAULT_HYBRIK_ROOT / "model_files/J_regressor_h36m.npy"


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


def load_hybrik_smpl_layer(hybrik_root=DEFAULT_HYBRIK_ROOT):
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


def load_prepared_input(path):
    data = np.load(path)
    required = {"pose_skeleton", "transl", "valid_mask"}
    missing = required.difference(data.files)
    if missing:
        raise ValueError(f"Prepared input is missing keys: {sorted(missing)}")
    skeleton = data["pose_skeleton"].astype(np.float32)
    transl = data["transl"].astype(np.float32)
    valid = data["valid_mask"].astype(bool)
    if skeleton.ndim != 3 or skeleton.shape[1:] != (29, 3):
        raise ValueError(f"Expected pose_skeleton shape (frames, 29, 3), got {skeleton.shape}.")
    if transl.shape != (len(skeleton), 3) or valid.shape != (len(skeleton),):
        raise ValueError("transl or valid_mask does not match pose_skeleton frame count.")
    finite = np.all(np.isfinite(skeleton), axis=(1, 2)) & np.all(np.isfinite(transl), axis=1)
    valid &= finite
    return skeleton, transl, valid


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="hybrik_input.npz from coco17_to_hybrik.py.")
    parser.add_argument("--output", required=True, help="Output smpl_params.npz path.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--h36m-jregressor", type=Path, default=DEFAULT_J_REGRESSOR)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--upright-input", action="store_true",
        help="Rotate input camera coordinates from (X, Y, Z) to display-upright (Y, Z, X) before IK.",
    )
    parser.add_argument(
        "--align-pelvis-translation", action="store_true",
        help=("After IK, shift each frame so SMPL joint 0 (pelvis) matches the "
              "triangulated COCO left/right-hip midpoint. Pose rotations are unchanged."),
    )
    parser.add_argument("--save-vertices", action="store_true",
                        help="Also save the 6890-vertex SMPL mesh for every valid frame.")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    for asset in (args.model_path, args.h36m_jregressor):
        if not asset.is_file():
            parser.error(
                f"Required HybrIK asset is missing: {asset}\n"
                "Download HybrIK's official model-files archive, extract it under "
                "third_party/HybrIK/, or pass the corresponding explicit path."
            )

    # Import after asset validation. The direct loader avoids HybrIK's optional
    # SMPL-X/PyTorch3D import path, which ordinary SMPL IK does not need.
    SMPL_layer = load_hybrik_smpl_layer()

    device = resolve_device(args.device)
    skeleton, transl, valid = load_prepared_input(args.input)
    if args.upright_input:
        # Same proper rotation used by camera_to_upright() in the stereo
        # pipeline. Transform translation as well so all SMPL parameters are
        # expressed in the same upright coordinate system.
        skeleton = skeleton[..., [1, 2, 0]]
        transl = transl[..., [1, 2, 0]]
    frame_count = len(skeleton)
    valid_indices = np.flatnonzero(valid)
    if not len(valid_indices):
        raise RuntimeError("Prepared input contains no finite valid frames.")

    h36m_jregressor = np.load(args.h36m_jregressor).astype(np.float32)
    smpl = SMPL_layer(
        model_path=str(args.model_path), h36m_jregressor=h36m_jregressor, gender="neutral"
    ).to(device).eval()

    global_orient = np.full((frame_count, 3), np.nan, dtype=np.float32)
    body_pose = np.full((frame_count, 69), np.nan, dtype=np.float32)
    rotation_matrices = np.full((frame_count, 24, 3, 3), np.nan, dtype=np.float32)
    vertices = (np.full((frame_count, 6890, 3), np.nan, dtype=np.float32)
                if args.save_vertices else None)
    # ``transl`` initially is the triangulated midpoint of the two COCO hips.
    # SMPL's rest-pose root is not necessarily (0, 0, 0), so a normal SMPL
    # forward pass can retain a constant whole-body offset despite this input
    # translation.  Keep a separate output translation when pelvis alignment
    # is requested; this preserves the unmodified IK input for every frame.
    output_transl = transl.copy()
    pelvis_translation_correction = np.zeros_like(transl)
    betas = torch.zeros((1, 10), dtype=torch.float32, device=device)
    started = time.perf_counter()

    with torch.inference_mode():
        for offset in range(0, len(valid_indices), args.batch_size):
            indices = valid_indices[offset:offset + args.batch_size]
            batch_skeleton = torch.from_numpy(skeleton[indices]).to(device)
            batch_transl = torch.from_numpy(transl[indices]).to(device)
            batch_size = len(indices)

            # phis=(1, 0) means no bone-axis twist. A later stage may replace
            # this with HybrIK RGB-network predictions or optimise it.
            phis = torch.zeros((batch_size, 23, 2), dtype=torch.float32, device=device)
            phis[..., 0] = 1
            output = smpl.hybrik(
                pose_skeleton=batch_skeleton,
                betas=betas.expand(batch_size, -1),
                phis=phis,
                global_orient=None,
                transl=batch_transl,
                return_verts=args.save_vertices,
                naive=False,
            )
            matrices = output.rot_mats.reshape(batch_size, 24, 3, 3)
            axis_angle = rotation_matrix_to_axis_angle(matrices)
            rotation_matrices[indices] = matrices.cpu().numpy()
            global_orient[indices] = axis_angle[:, 0].cpu().numpy()
            body_pose[indices] = axis_angle[:, 1:].reshape(batch_size, 69).cpu().numpy()
            if args.save_vertices:
                vertices[indices] = output.vertices.cpu().numpy()
            if args.align_pelvis_translation:
                # output.joints already includes batch_transl.  Adding this
                # correction to transl moves every SMPL joint by exactly the
                # amount needed to put SMPL joint 0 at the observed pelvis.
                smpl_pelvis = output.joints[:, 0].cpu().numpy()
                target_pelvis = batch_transl.cpu().numpy()
                correction = target_pelvis - smpl_pelvis
                output_transl[indices] = target_pelvis + correction
                pelvis_translation_correction[indices] = correction

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_data = {
        "global_orient": global_orient,
        "body_pose": body_pose,
        "betas": betas.cpu().numpy()[0],
        "transl": output_transl,
        "rotation_matrices": rotation_matrices,
        "valid_mask": valid,
        "coordinate_system": "camera0_upright" if args.upright_input else "camera0",
        "units": "meters",
        "input_coordinate_transform": "(X,Y,Z)->(Y,Z,X)" if args.upright_input else "identity",
        "twist_initialization": "zero_twist_phis_cos_1_sin_0",
        "pelvis_translation_aligned": bool(args.align_pelvis_translation),
        "pelvis_translation_correction": pelvis_translation_correction,
        "source": str(Path(args.input).resolve()),
    }
    if vertices is not None:
        save_data["vertices"] = vertices
    np.savez_compressed(output_path, **save_data)
    print(f"Device: {device}")
    print(f"Valid frames: {len(valid_indices)}/{frame_count}")
    print(f"Elapsed: {elapsed:.3f} s ({len(valid_indices) / elapsed:.2f} valid frames/s)")
    print(f"Written: {output_path}")


if __name__ == "__main__":
    main()
