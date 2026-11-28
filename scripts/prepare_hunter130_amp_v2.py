"""生成AMP V2原速参考与左右腿镜像目标范围；保留原始processed数据。"""

import hashlib
import json
import xml.etree.ElementTree as ET

import numpy as np

from hjn_lab.assets import HJN_LAB_ASSETS_DIR
from hjn_lab.assets.robots.hunter130 import HUNTER130_CFG, HUNTER130_DOF_ORDER, HUNTER130_URDF_PATH


def retime(data, speed=1.0):
    """同一姿态序列放慢：时间除以speed，所有一阶速度乘以speed。"""
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("speed必须为有限正数")
    out = {key: np.array(value, copy=True) for key, value in data.items()}
    out["frame_dt"] = np.array(float(data["frame_dt"]) / speed)
    out["features"][:, 23:46] *= speed  # 关节角速度
    out["features"][:, 58:64] *= speed  # 身体坐标系线速度和角速度
    out["joint_velocities"] *= speed
    # q、根位姿、相对末端位置、重力方向和高度不变；原有质量掩码保守保留。
    return out


def main():
    source = HJN_LAB_ASSETS_DIR / "motions/hunter130_amp/processed"
    target = source.parent / "processed_v2"
    target.mkdir(parents=True, exist_ok=True)
    poses, hashes = [], {}
    for part in (1, 2):
        path = source / f"part{part}.npz"
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        if tuple(data["joint_names"]) != HUNTER130_DOF_ORDER:
            raise ValueError("关节顺序不匹配")
        np.savez_compressed(target / path.name, **retime(data))
        poses.append(data["joint_positions"][data["valid_frames"]])
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    poses = np.concatenate(poses)
    joints = {joint.attrib["name"]: joint for joint in ET.parse(HUNTER130_URDF_PATH).getroot().findall("joint")}
    ranges, coverage, soft_limits = {}, {}, {}
    for index, name in enumerate(HUNTER130_DOF_ORDER):
        limit = joints[name].find("limit")
        lower, upper = float(limit.attrib["lower"]), float(limit.attrib["upper"])
        center, half = (lower + upper) / 2, (upper - lower) * HUNTER130_CFG.soft_joint_pos_limit_factor / 2
        soft_lower, soft_upper = center - half, center + half
        soft_limits[name] = (soft_lower, soft_upper)
        q01, q99 = np.quantile(poses[:, index], [0.01, 0.99])
        initial = HUNTER130_CFG.init_state.joint_pos[name]
        # 包含默认站姿和参考1%-99%区间，再留0.05rad余量；限制在URDF软限位内。
        low = max(soft_lower, min(q01, initial) - 0.05)
        high = min(soft_upper, max(q99, initial) + 0.05)
        if low >= high:
            raise ValueError(f"无有效动作范围: {name}")
        ranges[name] = [float(low), float(high)]
        coverage[name] = float(np.mean((poses[:, index] >= low) & (poses[:, index] <= high)))
    # 当前URDF腿部关节origin的rpy均为0，左右轴方向相同。
    # 关于身体XZ平面镜像：绕Y的pitch/knee同号，绕X/Z的roll/yaw反号。
    # 合并左右参考范围，并取两侧软限位的公共可行区间。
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
            # 偏航中心回到0，避免默认目标就偏向某一侧旋转。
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
    for index, name in enumerate(HUNTER130_DOF_ORDER):
        low, high = ranges[name]
        coverage[name] = float(np.mean((poses[:, index] >= low) & (poses[:, index] <= high)))
    report = {
        "speed_factor": 1.0,
        "source_sha256": hashes,
        "target_ranges": ranges,
        "reference_coverage": coverage,
        "note": "原速参考，左右腿动作范围按URDF轴镜像匹配；不保证学习结果严格对称。",
    }
    (target / "preparation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"已生成 {target}；平均逐关节覆盖率 {np.mean(list(coverage.values())):.2%}")


if __name__ == "__main__":
    main()
