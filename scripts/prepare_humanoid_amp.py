"""将 Humanoid (27-DOF) 重定向动作生成 76 维 AMP 参考特征，并计算左右腿镜像对称动作范围。

输入：src/hjn_lab/assets/data/motions/humanoid_retarget/part{1,2}.npz
输出：src/hjn_lab/assets/data/motions/humanoid_amp/processed/
运行：env -u PYTHONPATH .venv/bin/python scripts/prepare_humanoid_amp.py
"""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from hjn_lab.amp.observations import HUMANOID_POINT_BODY_NAMES
from hjn_lab.amp.reference import (
    HUMANOID_AMP_SCHEMA_VERSION,
    HUMANOID_HAND_OFFSET_LOCAL,
    differentiate_poses,
    make_feature_slices,
    make_features,
)
from hjn_lab.assets import HJN_LAB_ASSETS_DIR
from hjn_lab.assets.robots.humanoid import (
    HUMANOID_CFG,
    HUMANOID_DOF_ORDER,
    HUMANOID_URDF_PATH,
    HUMANOID_USD_PATH,
)
from hjn_lab.utils.retargeting import UsdKinematics

HAND_OFFSET = np.array(HUMANOID_HAND_OFFSET_LOCAL)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def process_clip(path, output_dir, model, max_speed, max_penetration):
    dof = len(HUMANOID_DOF_ORDER)
    feature_dim = 2 * dof + 22
    with np.load(path, allow_pickle=False) as archive:
        names = tuple(archive["joint_names"].tolist())
        if names != HUMANOID_DOF_ORDER:
            raise ValueError(f"重定向动作关节顺序与 Humanoid 27-DOF 不匹配: {path}")
        q = np.asarray(archive["joint_positions"], dtype=float)
        roots = np.asarray(archive["root_positions"], dtype=float)
        quats = np.asarray(archive["root_quaternions_xyzw"], dtype=float)
        dt = float(archive["frame_dt"])

    if len(q) < 3 or q.shape[1] != dof or not np.isfinite(q).all():
        raise ValueError(f"关节轨迹格式无效: {path}")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(f"帧间隔无效: {path}")

    rotations = Rotation.from_quat(quats)
    linear, angular, dq = differentiate_poses(roots, rotations, q, dt)
    gravity = rotations.inv().apply(np.tile([0.0, 0.0, -1.0], (len(q), 1)))

    feet_names = list(HUMANOID_POINT_BODY_NAMES[:2])
    hand_names = list(HUMANOID_POINT_BODY_NAMES[2:])
    feet_geometry = [model.foot_box(name) for name in feet_names]

    feet, hands, bottom_world = [], [], []
    for i, row in enumerate(q):
        model.forward(row)
        feet.append([model.position(name, center) for name, (center, _) in zip(feet_names, feet_geometry, strict=True)])
        hands.append([model.position(name, HAND_OFFSET) for name in hand_names])
        bottom_world.append(
            [
                np.min(rotations[i].apply(corners @ model.rotation(name).T + model.position(name))[:, 2] + roots[i, 2])
                for name, (_, corners) in zip(feet_names, feet_geometry, strict=True)
            ]
        )
    feet, hands, bottom_world = np.asarray(feet), np.asarray(hands), np.asarray(bottom_world)

    # 重定向轨迹已按世界 z=0 锚定支撑脚；保留实测5%分位地面估计以与 Hunter130 管线一致。
    floor = float(np.percentile(bottom_world, 5))
    heights = roots[:, 2] - floor
    features = make_features(q, dq, feet, hands, linear, angular, gravity, heights)

    joint_violation = np.maximum(model.limits[:, 0] - q, q - model.limits[:, 1])
    reasons = {
        "joint_limit": np.any(joint_violation > 0.01, axis=1),
        "joint_speed": np.any(np.abs(dq) > max_speed, axis=1),
        "foot_below_estimated_floor": np.min(bottom_world - floor, axis=1) < -max_penetration,
    }
    valid = ~np.logical_or.reduce(list(reasons.values()))
    transitions = valid[:-1] & valid[1:]
    warnings = [f"{name}: {int(mask.sum())}帧" for name, mask in reasons.items() if mask.any()]
    if not transitions.any():
        warnings.append("没有可用相邻帧，禁止直接用于训练")

    report = {
        "schema_version": HUMANOID_AMP_SCHEMA_VERSION,
        "source_file": path.name,
        "source_sha256": sha256(path),
        "frames": len(q),
        "frame_dt": dt,
        "duration_between_endpoints_s": (len(q) - 1) * dt,
        "feature_dim": feature_dim,
        "feature_slices": make_feature_slices(dof),
        "joint_names": list(HUMANOID_DOF_ORDER),
        "point_body_names": list(HUMANOID_POINT_BODY_NAMES),
        "reference_frame": "pelvis local; velocities and gravity in instantaneous root body frame",
        "rotation_convention": "quaternion xyzw",
        "units": "metres, radians, seconds; gravity is a unit direction",
        "sole_offsets_local": [center.tolist() for center, _ in feet_geometry],
        "hand_offset_local": HAND_OFFSET.tolist(),
        "floor_estimate_world_z_m": floor,
        "quality_thresholds": {
            "joint_limit_tolerance_rad": 0.01,
            "joint_speed_rad_s": max_speed,
            "foot_penetration_m": max_penetration,
        },
        "valid_frames": int(valid.sum()),
        "valid_transitions": int(transitions.sum()),
        "flagged_frame_indices": {name: np.flatnonzero(mask).tolist() for name, mask in reasons.items()},
        "max_joint_limit_violation_rad": float(max(0.0, joint_violation.max())),
        "max_abs_recomputed_joint_velocity_rad_s": float(np.max(np.abs(dq))),
        "max_adjacent_joint_step_rad": float(np.max(np.abs(np.diff(q, axis=0)))),
        "minimum_foot_height_relative_estimated_floor_m": float(np.min(bottom_world - floor)),
        "warnings": warnings,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_npz = output_dir / path.name
    np.savez_compressed(
        out_npz,
        features=features,
        joint_positions=q.astype(np.float32),
        joint_velocities=dq.astype(np.float32),
        root_positions=roots.astype(np.float32),
        root_quaternions_xyzw=rotations.as_quat().astype(np.float32),
        frame_dt=np.array(dt),
        joint_names=np.array(HUMANOID_DOF_ORDER),
        valid_frames=valid,
        valid_transitions=transitions,
        floor_world_z=np.array(floor),
        schema_version=np.array(HUMANOID_AMP_SCHEMA_VERSION),
    )
    (output_dir / f"{path.stem}_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"{path.name}: {len(q)}帧，{feature_dim}维，{valid.sum()}有效帧，{transitions.sum()}有效相邻帧对")
    for warning in warnings:
        print(f"  检查提示：{warning}")
    return report, q[valid], out_npz


def build_preparation(poses, hashes, output_dir):
    joints = {joint.attrib["name"]: joint for joint in ET.parse(HUMANOID_URDF_PATH).getroot().findall("joint")}
    ranges, coverage, soft_limits = {}, {}, {}
    for index, name in enumerate(HUMANOID_DOF_ORDER):
        limit = joints[name].find("limit")
        lower, upper = float(limit.attrib["lower"]), float(limit.attrib["upper"])
        center, half = (lower + upper) / 2, (upper - lower) * HUMANOID_CFG.soft_joint_pos_limit_factor / 2
        soft_lower, soft_upper = center - half, center + half
        soft_limits[name] = (soft_lower, soft_upper)
        q01, q99 = np.quantile(poses[:, index], [0.01, 0.99])
        initial = HUMANOID_CFG.init_state.joint_pos[name]
        # 包含默认站姿和参考 1%-99% 区间，并留 0.05 rad 余量，严格限制在 URDF 0.9 软限位内。
        low = max(soft_lower, min(q01, initial) - 0.05)
        high = min(soft_upper, max(q99, initial) + 0.05)
        if low >= high:
            raise ValueError(f"无有效动作范围: {name}")
        ranges[name] = [float(low), float(high)]

    # 腿部关节关于 XZ 平面镜像对称：pitch/knee 同号，roll/yaw 反号；髋偏航中心回零。
    for suffix, sign in (
        ("hip_pitch", 1),
        ("hip_roll", -1),
        ("hip_yaw", -1),
        ("knee", 1),
        ("ankle_pitch", 1),
        ("ankle_roll", -1),
    ):
        left, right = f"left_{suffix}_joint", f"right_{suffix}_joint"
        reflected = sorted(sign * np.array(ranges[right]))
        reflected_limits = sorted(sign * np.array(soft_limits[right]))
        low = max(min(ranges[left][0], reflected[0]), soft_limits[left][0], reflected_limits[0])
        high = min(max(ranges[left][1], reflected[1]), soft_limits[left][1], reflected_limits[1])
        if suffix == "hip_yaw":
            extent = min(
                max(abs(low), abs(high)),
                -soft_limits[left][0],
                soft_limits[left][1],
                -reflected_limits[0],
                reflected_limits[1],
            )
            low, high = -extent, extent
        if low >= high:
            raise ValueError(f"左右共同范围为空: {suffix}")
        ranges[left] = [float(low), float(high)]
        ranges[right] = [float(x) for x in sorted(sign * np.array([low, high]))]

    for index, name in enumerate(HUMANOID_DOF_ORDER):
        low, high = ranges[name]
        coverage[name] = float(np.mean((poses[:, index] >= low) & (poses[:, index] <= high)))

    prep = {
        "schema_version": HUMANOID_AMP_SCHEMA_VERSION,
        "speed_factor": 1.0,
        "source_sha256": hashes,
        "target_ranges": ranges,
        "reference_coverage": coverage,
        "note": "Humanoid 27-DOF 原速参考，左右腿动作范围按 URDF 轴镜像匹配。",
    }
    (output_dir / "preparation.json").write_text(json.dumps(prep, ensure_ascii=False, indent=2) + "\n")
    print(f"已生成 {output_dir / 'preparation.json'}；平均逐关节覆盖率 {np.mean(list(coverage.values())):.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=int, choices=(1, 2), help="不指定时处理两段并生成 preparation.json")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-joint-speed", type=float, default=40.0)
    parser.add_argument("--max-foot-penetration", type=float, default=0.03)
    args = parser.parse_args()
    if not all(np.isfinite(v) and v > 0 for v in [args.max_joint_speed, args.max_foot_penetration]):
        parser.error("筛查阈值必须为有限正数")

    source_dir = HJN_LAB_ASSETS_DIR / "motions/humanoid_retarget"
    output_dir = args.output_dir or (HJN_LAB_ASSETS_DIR / "motions/humanoid_amp/processed")
    model = UsdKinematics(HUMANOID_USD_PATH, HUMANOID_DOF_ORDER)
    zero_error = model.validate_zero_pose()

    parts = [args.part] if args.part else [1, 2]
    reports, poses, hashes = [], [], {}
    for part in parts:
        report, valid_q, out_npz = process_clip(
            source_dir / f"part{part}.npz", output_dir, model, args.max_joint_speed, args.max_foot_penetration
        )
        reports.append(report)
        poses.append(valid_q)
        hashes[out_npz.name] = sha256(out_npz)

    layers = {str(layer.realPath): sha256(layer.realPath) for layer in model.stage.GetUsedLayers() if layer.realPath}
    summary = {
        "schema_version": HUMANOID_AMP_SCHEMA_VERSION,
        "usd_layer_sha256": layers,
        "zero_pose_validation_max": zero_error,
        "producer_sha256": {
            "scripts/prepare_humanoid_amp.py": sha256(__file__),
            "src/hjn_lab/amp/reference.py": sha256(Path(__file__).parents[1] / "src/hjn_lab/amp/reference.py"),
        },
        "clips": [
            {k: r[k] for k in ["source_file", "frames", "valid_frames", "valid_transitions", "warnings"]}
            for r in reports
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    build_preparation(np.concatenate(poses, axis=0), hashes, output_dir)


if __name__ == "__main__":
    main()
