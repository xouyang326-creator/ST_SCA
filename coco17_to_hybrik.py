"""Prepare triangulated COCO-17 3D poses for HybrIK's SMPL IK layer.

HybrIK's ``SMPL_layer.hybrik`` expects its extended 29-joint skeleton, whereas
this project produces native COCO-17 joint locations.  This module performs
only the deterministic, documented skeleton conversion; it does not require
HybrIK, SMPL model files, or a GPU.

The output skeleton uses camera-0 coordinates. Its pelvis is then subtracted
for the HybrIK input, while the original pelvis is saved as ``transl`` for
reconstructing camera-space SMPL output. The command-line interface converts
the project input unit to metres, which HybrIK's IK implementation expects.
"""

import argparse
from pathlib import Path

import numpy as np


# The order used by HybrIK's ``SMPL_layer.JOINT_NAMES``.  Keep this list local
# and explicit: it is deliberately not the same order as COCO or stock SMPL.
HYBRIK_29_JOINT_NAMES = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "jaw", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_thumb", "right_thumb", "head", "left_middle", "right_middle",
    "left_bigtoe", "right_bigtoe",
)
HYBRIK_INDEX = {name: index for index, name in enumerate(HYBRIK_29_JOINT_NAMES)}

# Native COCO keypoint indices, documented here to prevent left/right swaps.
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose3d-dir", required=True,
                        help="Directory containing pose3d.npy and valid_pose3d_mask.npy.")
    parser.add_argument("--output", required=True,
                        help="Output .npz path for the prepared HybrIK skeleton.")
    parser.add_argument(
        "--input-units", choices=("meters", "centimeters", "millimeters"),
        default="centimeters",
        help=("Unit used by pose3d.npy. This project currently stores its measured "
              "COCO bone lengths in centimetres; output is always metres."),
    )
    args = parser.parse_args(argv)

    pose3d_dir = Path(args.pose3d_dir)
    poses = np.load(pose3d_dir / "pose3d.npy")
    mask_path = pose3d_dir / "valid_pose3d_mask.npy"
    valid_mask = np.load(mask_path).astype(bool) if mask_path.exists() else None
    skeleton_world, skeleton_rel, transl, valid_mask = prepare_hybrik_input(poses, valid_mask)
    unit_scale = {"meters": 1.0, "centimeters": 0.01, "millimeters": 0.001}[args.input_units]
    skeleton_world *= unit_scale
    skeleton_rel *= unit_scale
    transl *= unit_scale

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        skeleton_world=skeleton_world.astype(np.float32),
        pose_skeleton=skeleton_rel.astype(np.float32),
        transl=transl.astype(np.float32),
        valid_mask=valid_mask,
        joint_names=np.asarray(HYBRIK_29_JOINT_NAMES),
        coordinate_system="camera0",
        units="meters",
        input_units=args.input_units,
    )
    print(f"Input frames: {len(poses)}")
    print(f"Valid frames: {int(valid_mask.sum())}")
    print(f"Written: {output_path}")
    print("Coordinate system: camera0 (unchanged from pose3d.npy)")
    print(f"Unit conversion: {args.input_units} -> meters (scale {unit_scale:g})")


if __name__ == "__main__":
    main()
