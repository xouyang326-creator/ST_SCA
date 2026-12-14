"""Refine HybrIK IK parameters against triangulated COCO17 3D observations.

This is a small, differentiable second fitting stage.  It starts from the
non-iterative HybrIK IK result, learns one SMPL shape vector (``betas``) shared
by the whole sequence, and refines per-frame orientation, body pose and global
translation.  Only twelve directly observed COCO limb joints are used in the
3D data loss; interpolated HybrIK-29 joints are deliberately not fitted.
"""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as functional

from coco17_to_hybrik import COCO
from fit_coco17_to_smpl import DEFAULT_J_REGRESSOR, DEFAULT_MODEL, load_hybrik_smpl_layer, resolve_device


# (COCO17 index, stock SMPL index).  Keep this local so this script has no
# dependency on validation / plotting modules.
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smpl-params", required=True,
                        help="Pelvis-aligned HybrIK IK .npz used as the initialisation.")
    parser.add_argument("--pose3d-dir", required=True,
                        help="Directory containing camera0-coordinate pose3d.npy.")
    parser.add_argument("--output", required=True, help="Output refined SMPL .npz path.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--h36m-jregressor", type=Path, default=DEFAULT_J_REGRESSOR)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--huber-delta-m", type=float, default=0.05,
                        help="Huber transition for 3D joint residuals, in metres.")
    parser.add_argument("--pose-prior", type=float, default=0.02,
                        help="Weight keeping pose near the HybrIK IK initialisation.")
    parser.add_argument("--translation-prior", type=float, default=0.10,
                        help="Weight keeping per-frame translation near the IK initialisation.")
    parser.add_argument("--shape-prior", type=float, default=0.001,
                        help="L2 regularisation weight on shared betas.")
    parser.add_argument("--temporal-pose", type=float, default=0.01,
                        help="Weight for body-pose differences between consecutive valid frames.")
    parser.add_argument("--temporal-translation", type=float, default=0.05,
                        help="Weight for translation differences between consecutive valid frames.")
    args = parser.parse_args(argv)
    if args.iterations < 1 or args.learning_rate <= 0 or args.huber_delta_m <= 0:
        parser.error("--iterations, --learning-rate and --huber-delta-m must be positive.")
    for asset in (args.model_path, args.h36m_jregressor):
        if not asset.is_file():
            parser.error(f"Missing SMPL asset: {asset}")

    initial = np.load(args.smpl_params)
    coordinate_system = str(initial["coordinate_system"])
    if coordinate_system != "camera0":
        parser.error(
            "This fitter expects camera0 coordinates. Re-run IK without --upright-input "
            "and use that .npz as --smpl-params."
        )
    required = {"global_orient", "body_pose", "transl", "betas", "valid_mask"}
    missing = required.difference(initial.files)
    if missing:
        parser.error(f"SMPL parameter file is missing keys: {sorted(missing)}")

    poses = np.load(Path(args.pose3d_dir) / "pose3d.npy").astype(np.float32) * 0.01
    valid = initial["valid_mask"].astype(bool)
    if poses.shape != (len(valid), 17, 3):
        parser.error(f"Expected pose3d.npy shape ({len(valid)}, 17, 3), got {poses.shape}.")
    valid &= np.all(np.isfinite(poses), axis=(1, 2))
    selected = np.flatnonzero(valid)
    if not len(selected):
        parser.error("No finite valid frames are available for sequence fitting.")

    device = resolve_device(args.device)
    layer_cls = load_hybrik_smpl_layer()
    layer = layer_cls(str(args.model_path), np.load(args.h36m_jregressor).astype(np.float32),
                      gender="neutral").to(device).eval()
    for parameter in layer.parameters():
        parameter.requires_grad_(False)

    coco_indices = np.asarray([item[0] for item in OBSERVED_JOINTS])
    smpl_indices = np.asarray([item[1] for item in OBSERVED_JOINTS])
    target = torch.from_numpy(poses[selected][:, coco_indices]).to(device)
    initial_orient = torch.from_numpy(initial["global_orient"][selected].astype(np.float32)).to(device)
    initial_pose = torch.from_numpy(initial["body_pose"][selected].astype(np.float32)).to(device)
    initial_transl = torch.from_numpy(initial["transl"][selected].astype(np.float32)).to(device)
    initial_betas = torch.from_numpy(initial["betas"].astype(np.float32)).to(device)

    global_orient = torch.nn.Parameter(initial_orient.clone())
    body_pose = torch.nn.Parameter(initial_pose.clone())
    transl = torch.nn.Parameter(initial_transl.clone())
    betas = torch.nn.Parameter(initial_betas.clone())
    optimiser = torch.optim.Adam((global_orient, body_pose, transl, betas), lr=args.learning_rate)

    # Only smooth parameters across truly adjacent source frames.  Do not pull
    # poses together across gaps caused by failed 3D reconstruction.
    adjacent = torch.from_numpy(np.diff(selected) == 1).to(device)

    def forward_observed():
        result = layer(body_pose, betas[None].expand(len(selected), -1), global_orient,
                       transl=transl, return_verts=False)
        return result.joints[:, smpl_indices]

    with torch.no_grad():
        initial_error = joint_error_mm(forward_observed(), target)
    started = time.perf_counter()
    for iteration in range(1, args.iterations + 1):
        optimiser.zero_grad(set_to_none=True)
        predicted = forward_observed()
        data_loss = functional.smooth_l1_loss(predicted, target, beta=args.huber_delta_m)
        pose_prior = ((body_pose - initial_pose).square().mean() +
                      (global_orient - initial_orient).square().mean())
        translation_prior = (transl - initial_transl).square().mean()
        shape_prior = betas.square().mean()
        temporal_pose = torch.zeros((), device=device)
        temporal_translation = torch.zeros((), device=device)
        if adjacent.any():
            temporal_pose = (body_pose[1:][adjacent] - body_pose[:-1][adjacent]).square().mean()
            temporal_translation = (transl[1:][adjacent] - transl[:-1][adjacent]).square().mean()
        loss = (data_loss + args.pose_prior * pose_prior +
                args.translation_prior * translation_prior + args.shape_prior * shape_prior +
                args.temporal_pose * temporal_pose + args.temporal_translation * temporal_translation)
        loss.backward()
        optimiser.step()
        if iteration == 1 or iteration % 50 == 0 or iteration == args.iterations:
            print(f"Iteration {iteration:4d}/{args.iterations}: loss={loss.item():.6f}, "
                  f"data={data_loss.item():.6f}")

    with torch.no_grad():
        final_error = joint_error_mm(forward_observed(), target)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    output = {name: initial[name] for name in initial.files}
    output["global_orient"] = initial["global_orient"].copy()
    output["body_pose"] = initial["body_pose"].copy()
    output["transl"] = initial["transl"].copy()
    output["global_orient"][selected] = global_orient.detach().cpu().numpy()
    output["body_pose"][selected] = body_pose.detach().cpu().numpy()
    output["transl"][selected] = transl.detach().cpu().numpy()
    output["betas"] = betas.detach().cpu().numpy()
    output["sequence_fit"] = np.asarray(True)
    output["sequence_fit_initial_joint_error_mm"] = np.asarray(initial_error, dtype=np.float32)
    output["sequence_fit_final_joint_error_mm"] = np.asarray(final_error, dtype=np.float32)
    output["sequence_fit_iterations"] = np.asarray(args.iterations, dtype=np.int32)
    output["sequence_fit_source"] = np.asarray(str(Path(args.smpl_params).resolve()))
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **output)
    elapsed = time.perf_counter() - started
    print(f"Device: {device}")
    print(f"Valid frames: {len(selected)}/{len(valid)}")
    print(f"Observed joint mean error: {initial_error:.2f} mm -> {final_error:.2f} mm")
    print(f"Elapsed: {elapsed:.3f} s")
    print(f"Written: {output_path}")


if __name__ == "__main__":
    main()
