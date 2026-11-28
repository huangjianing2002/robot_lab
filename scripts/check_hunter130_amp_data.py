"""第一步：独立检查Hunter130完整动作，基于当前USD重新生成AMP参考特征。

不启动训练、不改变原始数据；生成的质量掩码供之后加载器筛选连续帧。
运行：env -u PYTHONPATH .venv/bin/python scripts/check_hunter130_amp_data.py
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from hjn_lab.amp.reference import (
    FEATURE_SLICES,
    FOREARM_OFFSET_LOCAL,
    SCHEMA_VERSION,
    differentiate_poses,
    load_pose_clip,
    make_features,
)
from hjn_lab.assets import HJN_LAB_ASSETS_DIR
from hjn_lab.assets.robots.hunter130 import HUNTER130_DOF_ORDER, HUNTER130_USD_PATH
from hjn_lab.utils.retargeting import UsdKinematics

SIDES = ("left", "right")
# 当前23自由度模型没有实体手掌。这个点仅表示前臂的虚拟延长端，不冒充手掌中心。
FOREARM_OFFSET = np.array(FOREARM_OFFSET_LOCAL)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def process_clip(path, output_dir, model, max_speed, max_penetration):
    metadata, frames, dt = load_pose_clip(path)
    q = frames[:, 6:29]
    roots = frames[:, :3]
    rotations = Rotation.from_euler("XYZ", frames[:, 3:6])
    linear, angular, dq = differentiate_poses(roots, rotations, q, dt)
    gravity = rotations.inv().apply(np.tile([0.0, 0.0, -1.0], (len(q), 1)))
    feet_names = [f"{side}_ankle_roll_link" for side in SIDES]
    feet_geometry = [model.foot_box(name) for name in feet_names]
    feet, arms, bottom_world = [], [], []
    for i, row in enumerate(q):
        model.forward(row)
        feet.append([model.position(name, center) for name, (center, _) in zip(feet_names, feet_geometry, strict=True)])
        arms.append([model.position(f"{side}_elbow_link", FOREARM_OFFSET) for side in SIDES])
        bottom_world.append(
            [
                np.min(rotations[i].apply(corners @ model.rotation(name).T + model.position(name))[:, 2] + roots[i, 2])
                for name, (_, corners) in zip(feet_names, feet_geometry, strict=True)
            ]
        )
    feet, arms, bottom_world = np.asarray(feet), np.asarray(arms), np.asarray(bottom_world)
    # 平地假设下，用脚底低点的5%分位估计地面；保存估计值，不能视作真实接触标注。
    floor = float(np.percentile(bottom_world, 5))
    heights = roots[:, 2] - floor
    features = make_features(q, dq, feet, arms, linear, angular, gravity, heights)
    joint_violation = np.maximum(model.limits[:, 0] - q, q - model.limits[:, 1])
    reasons = {
        "joint_limit": np.any(joint_violation > 0.01, axis=1),
        "joint_speed": np.any(np.abs(dq) > max_speed, axis=1),
        "foot_below_estimated_floor": np.min(bottom_world - floor, axis=1) < -max_penetration,
    }
    valid = ~np.logical_or.reduce(list(reasons.values()))
    # 只允许同一个片段中的相邻有效帧配对；不跨异常帧，也不跨片段首尾。
    transitions = valid[:-1] & valid[1:]
    warnings = [f"{name}: {int(mask.sum())}帧" for name, mask in reasons.items() if mask.any()]
    if not transitions.any():
        warnings.append("没有可用相邻帧，禁止直接用于训练")
    report = {
        "schema_version": SCHEMA_VERSION,
        "source_file": path.name,
        "source_sha256": sha256(path),
        "source_commit": metadata.get("SourceCommit"),
        "frames": len(q),
        "frame_dt": dt,
        "duration_between_endpoints_s": (len(q) - 1) * dt,
        "feature_dim": 68,
        "feature_slices": FEATURE_SLICES,
        "joint_names": list(HUNTER130_DOF_ORDER),
        "reference_frame": "pelvis local; velocities and gravity in instantaneous root body frame",
        "rotation_convention": "input intrinsic XYZ radians; stored quaternion xyzw",
        "units": "metres, radians, seconds; gravity is a unit direction",
        "sole_offsets_local": [center.tolist() for center, _ in feet_geometry],
        "forearm_offset_local": FOREARM_OFFSET.tolist(),
        "floor_estimate_world_z_m": floor,
        "floor_assumption": "flat ground; 5th percentile of foot bottom corner heights",
        "quality_thresholds": {
            "joint_limit_tolerance_rad": 0.01,
            "joint_speed_rad_s": max_speed,
            "foot_penetration_m": max_penetration,
        },
        "valid_frames": int(valid.sum()),
        "valid_transitions": int(transitions.sum()),
        "flagged_frame_indices": {name: np.flatnonzero(mask).tolist() for name, mask in reasons.items()},
        "max_joint_limit_violation_rad": float(max(0.0, joint_violation.max())),
        "joint_limit_violation_by_joint_rad": {
            name: float(max(0.0, joint_violation[:, j].max()))
            for j, name in enumerate(HUNTER130_DOF_ORDER)
            if joint_violation[:, j].max() > 0
        },
        "max_abs_recomputed_joint_velocity_rad_s": float(np.max(np.abs(dq))),
        "max_adjacent_joint_step_rad": float(np.max(np.abs(np.diff(q, axis=0)))),
        "max_stored_vs_recomputed_joint_velocity_difference_rad_s": float(np.max(np.abs(frames[:, 35:58] - dq))),
        "minimum_foot_height_relative_estimated_floor_m": float(np.min(bottom_world - floor)),
        "feature_min": features.min(axis=0).tolist(),
        "feature_max": features.max(axis=0).tolist(),
        "warnings": warnings,
        "training_ready": False,
        "remaining": (
            "requires matching simulator observations, temporal sampling and AMP/PPO integration; "
            "no dynamic feasibility guarantee"
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = path.stem.replace("preview_", "")
    np.savez_compressed(
        output_dir / f"{stem}.npz",
        features=features,
        joint_positions=q.astype(np.float32),
        joint_velocities=dq.astype(np.float32),
        root_positions=roots.astype(np.float32),
        root_quaternions_xyzw=rotations.as_quat().astype(np.float32),
        frame_dt=np.array(dt),
        joint_names=np.array(HUNTER130_DOF_ORDER),
        valid_frames=valid,
        valid_transitions=transitions,
        floor_world_z=np.array(floor),
        schema_version=np.array(SCHEMA_VERSION),
    )
    (output_dir / f"{stem}_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"{path.name}: {len(q)}帧，68维，{valid.sum()}有效帧，{transitions.sum()}有效相邻帧对")
    for warning in warnings:
        print(f"  检查提示：{warning}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=int, choices=(1, 2), help="不指定时处理两段")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-joint-speed", type=float, default=40.0, help="质量筛查阈值，不是电机硬限位")
    parser.add_argument("--max-foot-penetration", type=float, default=0.03)
    args = parser.parse_args()
    if not all(np.isfinite(v) and v > 0 for v in [args.max_joint_speed, args.max_foot_penetration]):
        parser.error("筛查阈值必须为有限正数")
    folder = HJN_LAB_ASSETS_DIR / "motions/hunter130_amp"
    output = args.output_dir or folder / "processed"
    model = UsdKinematics(HUNTER130_USD_PATH, HUNTER130_DOF_ORDER)
    zero_error = model.validate_zero_pose()
    reports = [
        process_clip(
            folder / f"preview_part{part}.json", output, model, args.max_joint_speed, args.max_foot_penetration
        )
        for part in ([args.part] if args.part else [1, 2])
    ]
    # 所有参与组成模型的USD层都记录哈希，便于以后发现模型变化后重新生成。
    layers = {str(layer.realPath): sha256(layer.realPath) for layer in model.stage.GetUsedLayers() if layer.realPath}
    summary = {
        "schema_version": SCHEMA_VERSION,
        "usd_layer_sha256": layers,
        "zero_pose_validation_max": zero_error,
        "producer_sha256": {
            "scripts/check_hunter130_amp_data.py": sha256(__file__),
            "src/hjn_lab/amp/reference.py": sha256(Path(__file__).parents[1] / "src/hjn_lab/amp/reference.py"),
        },
        "clips": [
            {k: r[k] for k in ["source_file", "frames", "valid_frames", "valid_transitions", "warnings"]}
            for r in reports
        ],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"输出目录：{output}\n仅生成参考特征和检查报告；尚未启动AMP训练。")


if __name__ == "__main__":
    main()
