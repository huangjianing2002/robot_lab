"""教学版：将 Hunter130 的完整行走参考姿态，通过有界 IK 重定向到 G1 29DOF。

输出是运动学参考，不是经过物理验证的控制策略；不修改任一机器人的训练任务。
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from hjn_lab.assets import HJN_LAB_ASSETS_DIR
from hjn_lab.assets.robots.g1 import G1_CFG, G1_DOF_ORDER, G1_USD_PATH
from hjn_lab.assets.robots.hunter130 import HUNTER130_DOF_ORDER, HUNTER130_USD_PATH
from hjn_lab.utils.retargeting import UsdKinematics

FEET = ["left_ankle_roll_link", "right_ankle_roll_link"]
SIDES = ["left", "right"]
SOURCE_HAND_OFFSET = np.array([0.13015, 0.0, 0.0])


def capsule_clearance(points, start, end, radius):
    """采样点至胶囊表面的距离；负值表示侵入近似碰撞体。"""
    axis = end - start
    t = np.clip((points - start) @ axis / max(float(axis @ axis), 1e-12), 0.0, 1.0)
    return np.linalg.norm(points - start - t[:, None] * axis, axis=1) - radius


def arm_clearances(model, side):
    """前臂/手与躯干和大腿的近似避碰，不替代网格自碰撞检测。"""
    elbow = model.position(f"{side}_elbow_link")
    hand = model.position(f"{side}_wrist_yaw_link", [0.12, 0, 0])
    points = elbow + np.linspace(0, 1, 6)[:, None] * (hand - elbow)
    distances = [
        capsule_clearance(
            points, model.position("torso_link", [0, 0, -0.08]), model.position("torso_link", [0, 0, 0.26]), 0.16
        )
    ]
    for leg in SIDES:
        distances.append(
            capsule_clearance(points, model.position(f"{leg}_hip_roll_link"), model.position(f"{leg}_knee_link"), 0.115)
        )
    return np.concatenate(distances)


def default_pose():
    """仅作初值/正则项；关节名相同不代表肩肘角度可以直接复制。"""
    q = np.zeros(29)
    for i, name in enumerate(G1_DOF_ORDER):
        matches = [value for pattern, value in G1_CFG.init_state.joint_pos.items() if re.fullmatch(pattern, name)]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous default pose: {name}")
        q[i] = matches[0] if matches else 0.0
    return q


def clean_contacts(mask):
    """去除不足3帧的短接触段，避免噪声导致频繁切换约束。"""
    for side in range(2):
        ids = np.flatnonzero(np.diff(np.r_[False, mask[:, side], False]))
        for start, end in zip(ids[::2], ids[1::2], strict=True):
            if end - start < 3:
                mask[start:end, side] = False
    return mask


def retarget(part, max_frames, max_nfev, output):
    path = HJN_LAB_ASSETS_DIR / f"motions/hunter130_amp/preview_part{part}.json"
    source_data = json.loads(path.read_text())
    frames = np.asarray(source_data["Frames"], dtype=float)
    if max_frames:
        frames = frames[:max_frames]
    if len(frames) < 3:
        raise ValueError("At least three frames are required.")
    dt = float(source_data["FrameDuration"])
    source = UsdKinematics(HUNTER130_USD_PATH, HUNTER130_DOF_ORDER)
    target = UsdKinematics(G1_USD_PATH, G1_DOF_ORDER)
    zero_checks = {"hunter130": source.validate_zero_pose(), "g1": target.validate_zero_pose()}
    source_centers, source_corners = zip(*(source.foot_box(name) for name in FEET), strict=True)
    target_centers, target_corners = zip(*(target.foot_box(name) for name in FEET), strict=True)
    source_zero_feet = np.array(
        [source.position(name, center) for name, center in zip(FEET, source_centers, strict=True)]
    )
    target_zero_feet = np.array(
        [target.position(name, center) for name, center in zip(FEET, target_centers, strict=True)]
    )
    leg_scale = float(target_zero_feet[:, 2].mean() / source_zero_feet[:, 2].mean())
    width_scale = float(np.diff(target_zero_feet[:, 1])[0] / np.diff(source_zero_feet[:, 1])[0])
    foot_correction = [source.rotation(name).T @ target.rotation(name) for name in FEET]
    torso_correction = source.rotation("torso_link").T @ target.rotation("torso_link")
    arm_scales = []
    for side in SIDES:
        upper_src = np.linalg.norm(
            source.position(f"{side}_elbow_link") - source.position(f"{side}_shoulder_pitch_link")
        )
        upper_tgt = np.linalg.norm(
            target.position(f"{side}_elbow_link") - target.position(f"{side}_shoulder_pitch_link")
        )
        fore_src = float(np.linalg.norm(SOURCE_HAND_OFFSET))  # 当前URDF肘局部+X沿前臂；零位绕Y转90度后朝下。
        fore_tgt = np.linalg.norm(
            target.position(f"{side}_wrist_yaw_link", [0.04, 0, 0]) - target.position(f"{side}_elbow_link")
        )
        arm_scales.append([upper_tgt / upper_src, fore_tgt / fore_src])

    root_rot = Rotation.from_euler("XYZ", frames[:, 3:6]).as_matrix()
    source_feet = []
    source_lowest = []
    goals = []
    for frame, rotation in zip(frames, root_rot, strict=True):
        source.forward(frame[6:29])
        feet_local = np.array(
            [source.position(name, center) for name, center in zip(FEET, source_centers, strict=True)]
        )
        world = feet_local @ rotation.T + frame[:3]
        source_feet.append(world)
        lowest = []
        for name, corners in zip(FEET, source_corners, strict=True):
            points = corners @ source.rotation(name).T + source.position(name)
            lowest.append(np.min((points @ rotation.T + frame[:3])[:, 2]))
        source_lowest.append(lowest)
        arms = []
        for side, scales in zip(SIDES, arm_scales, strict=True):
            shoulder = source.position(f"{side}_shoulder_pitch_link")
            elbow = source.position(f"{side}_elbow_link")
            hand = source.position(f"{side}_elbow_link", SOURCE_HAND_OFFSET)
            arms.extend([(elbow - shoulder) * scales[0], (hand - elbow) * scales[1]])
        goals.append(
            {
                "feet_local": feet_local * [leg_scale, width_scale, leg_scale],
                "foot_rot": [source.rotation(name) @ corr for name, corr in zip(FEET, foot_correction, strict=True)],
                "torso_rot": source.rotation("torso_link") @ torso_correction,
                "arms": arms,
            }
        )
    source_feet = np.asarray(source_feet)
    source_lowest = np.asarray(source_lowest)
    floor = float(np.percentile(source_lowest, 5))
    speed = np.linalg.norm(np.gradient(source_feet, dt, axis=0)[:, :, :2], axis=-1)
    contacts = clean_contacts((source_lowest < floor + 0.025) & (speed < 0.35))
    roots = frames[:, :3].copy()
    roots[:, :2] = (roots[:, :2] - roots[0, :2].copy()) * leg_scale
    roots[:, 2] = (roots[:, 2] - floor) * leg_scale
    # 把每个连续支撑段的脚底目标固定到地面，减少重定向引入的支撑脚漂移。
    anchors = [None, None]
    for i, (goal, rotation) in enumerate(zip(goals, root_rot, strict=True)):
        world = goal["feet_local"] @ rotation.T + roots[i]
        for side in range(2):
            if contacts[i, side]:
                if i == 0 or not contacts[i - 1, side]:
                    anchors[side] = world[side].copy()
                    anchors[side][2] = 0.0
                world[side] = anchors[side]
                # 平地支撑时保持脚底水平，保留该帧脚尖的朝向。
                r = rotation @ goal["foot_rot"][side]
                yaw = np.arctan2(r[1, 0], r[0, 0])
                goal["foot_rot"][side] = rotation.T @ Rotation.from_euler("z", yaw).as_matrix()
            else:
                r = rotation @ goal["foot_rot"][side]
                relative_corners = target_corners[side] - target_centers[side]
                minimum_center_height = -np.min((relative_corners @ r.T)[:, 2]) + 0.001
                world[side, 2] = max(world[side, 2], minimum_center_height)
        goal["feet_local"] = (world - roots[i]) @ rotation

    # 支撑/摆动切换原先直接改脚位置和朝向，会在一帧内产生突变。
    # 先平滑任务空间目标，再求IK；不在输出端盲目滤波关节角破坏脚底约束。
    for key in ["feet_local", "arms"]:
        smooth = gaussian_filter1d(np.asarray([g[key] for g in goals]), sigma=1.5, axis=0, mode="nearest")
        for goal, value in zip(goals, smooth, strict=True):
            goal[key] = value
    for side in range(2):
        rotations = Rotation.from_matrix(np.asarray([g["foot_rot"][side] for g in goals]))
        quats = rotations.as_quat()
        for k in range(1, len(quats)):
            if quats[k] @ quats[k - 1] < 0:
                quats[k] *= -1
        quats = gaussian_filter1d(quats, sigma=1.5, axis=0, mode="nearest")
        smoothed_rot = Rotation.from_quat(quats).as_matrix()
        for goal, value in zip(goals, smoothed_rot, strict=True):
            goal["foot_rot"][side] = value

    lower, upper = target.limits[:, 0] + 0.01, target.limits[:, 1] - 0.01
    for name in ["left_knee_joint", "right_knee_joint"]:
        lower[G1_DOF_ORDER.index(name)] = max(0.01, lower[G1_DOF_ORDER.index(name)])
    # 步行示例的姿态范围，限制冗余腕扭转；不是电机硬件限位。
    wrist_ids = [i for i, name in enumerate(G1_DOF_ORDER) if "wrist" in name]
    for j in wrist_ids:
        lower[j], upper[j] = max(lower[j], -0.35), min(upper[j], 0.35)
    for side in SIDES:
        j = G1_DOF_ORDER.index(f"{side}_shoulder_yaw_joint")
        lower[j], upper[j] = max(lower[j], -0.7), min(upper[j], 0.7)
    neutral = np.clip(default_pose(), lower + 1e-6, upper - 1e-6)
    # 允许骨盆高度在原缩放轨迹附近小幅修正，避免不同腿比例造成脚无法同时落地。
    previous = np.r_[neutral, 0.0]
    bounds = (np.r_[lower, -0.12], np.r_[upper, 0.05])
    output_q, foot_errors, arm_errors, ground_min, hand_errors = [], [], [], [], []
    statuses = []
    clearances = []
    speed_caps = np.array([3.0 if "wrist" in name else 5.0 if i >= 15 else 8.0 for i, name in enumerate(G1_DOF_ORDER)])
    previous_previous = previous.copy()
    for i, (goal, rotation) in enumerate(zip(goals, root_rot, strict=True)):

        def residual(
            parameters, goal=goal, rotation=rotation, previous=previous, older=previous_previous, root_z=roots[i, 2]
        ):
            q, height_delta = parameters[:29], parameters[29]
            root_delta_local = rotation.T @ np.array([0.0, 0.0, height_delta])
            target.forward(q)
            values = []
            for side, name in enumerate(FEET):
                values.extend(
                    3.0 * (target.position(name, target_centers[side]) + root_delta_local - goal["feet_local"][side])
                )
                values.extend(0.35 * Rotation.from_matrix(goal["foot_rot"][side].T @ target.rotation(name)).as_rotvec())
                # 脚底包围盒的非穿透软约束，防止脚边缘因残余倾斜而穿地。
                points = target_corners[side] @ target.rotation(name).T + target.position(name)
                lowest_world = float(np.min((points @ rotation.T)[:, 2])) + root_z + height_delta
                values.append(10.0 * min(0.0, lowest_world - 0.001))
            values.extend(0.25 * Rotation.from_matrix(goal["torso_rot"].T @ target.rotation("torso_link")).as_rotvec())
            for side, side_name in enumerate(SIDES):
                shoulder = target.position(f"{side_name}_shoulder_pitch_link")
                elbow = target.position(f"{side_name}_elbow_link")
                hand = target.position(f"{side_name}_wrist_yaw_link", [0.04, 0, 0])
                values.extend(1.0 * (elbow - shoulder - goal["arms"][side * 2]))
                values.extend(0.8 * (hand - shoulder - goal["arms"][side * 2] - goal["arms"][side * 2 + 1]))
                values.extend(0.4 * (hand - elbow - goal["arms"][side * 2 + 1]))
                values.extend(6.0 * np.minimum(arm_clearances(target, side_name) - 0.01, 0.0))
            values.extend(0.12 * q[wrist_ids])  # 放松腕部，避免手掌翻折来补偿肩肘误差。
            # 冗余自由度由任务误差、自然姿态和时间平滑共同决定，不简单补零。
            values.extend(0.004 * (q - neutral))
            values.extend(0.025 * (q - previous[:29]))
            values.extend(0.04 * (q - 2 * previous[:29] + older[:29]))
            values.extend([0.2 * height_delta, 0.05 * (height_delta - previous[29])])
            return np.asarray(values)

        # 限制相邻帧关节变化；首帧没有前一帧，不施加轨迹速度上限。
        frame_bounds = (
            bounds
            if i == 0
            else (
                np.maximum(bounds[0], previous - np.r_[speed_caps * dt, 0.8 * dt]),
                np.minimum(bounds[1], previous + np.r_[speed_caps * dt, 0.8 * dt]),
            )
        )
        result = least_squares(
            residual,
            previous,
            bounds=frame_bounds,
            max_nfev=max(100, max_nfev) if i == 0 else max_nfev,
            ftol=1e-5,
            xtol=1e-5,
            gtol=1e-5,
        )
        previous_previous = previous.copy()
        previous = result.x.copy()
        output_q.append(previous[:29].copy())
        roots[i, 2] += previous[29]
        root_delta_local = rotation.T @ np.array([0.0, 0.0, previous[29]])
        statuses.append(int(result.status))
        target.forward(previous[:29])
        per_foot = []
        for side, name in enumerate(FEET):
            per_foot.append(
                np.linalg.norm(
                    target.position(name, target_centers[side]) + root_delta_local - goal["feet_local"][side]
                )
            )
            points = target_corners[side] @ target.rotation(name).T + target.position(name)
            ground_min.append(float(np.min((points @ rotation.T + roots[i])[:, 2])))
        foot_errors.append(per_foot)
        errors, hands = [], []
        for side, side_name in enumerate(SIDES):
            elbow = target.position(f"{side_name}_elbow_link")
            shoulder = target.position(f"{side_name}_shoulder_pitch_link")
            hand = target.position(f"{side_name}_wrist_yaw_link", [0.04, 0, 0])
            hands.append(np.linalg.norm(hand - shoulder - goal["arms"][side * 2] - goal["arms"][side * 2 + 1]))
            errors.extend(
                [
                    np.linalg.norm(elbow - shoulder - goal["arms"][side * 2]),
                    np.linalg.norm(hand - elbow - goal["arms"][side * 2 + 1]),
                ]
            )
        clearances.extend(np.concatenate([arm_clearances(target, side) for side in SIDES]))
        arm_errors.append(errors)
        hand_errors.append(hands)
        if i % 100 == 0 or i == len(frames) - 1:
            print(f"frame {i + 1}/{len(frames)}; max foot target error {max(per_foot) * 1000:.1f} mm", flush=True)
    output_q = np.asarray(output_q)
    report = {
        "revision": "v2_arm_frames_continuity",
        "source_hand_offset_local": SOURCE_HAND_OFFSET.tolist(),
        "minimum_sampled_arm_clearance_m": float(np.min(clearances)),
        "max_adjacent_joint_step_rad": float(np.max(np.abs(np.diff(output_q, axis=0)))),
        "loop_seam_max_joint_step_rad": float(np.max(np.abs(output_q[-1] - output_q[0]))),
        "source": str(path.relative_to(HJN_LAB_ASSETS_DIR)),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "frames": len(frames),
        "frame_dt": dt,
        "source_dof": 23,
        "target_dof": 29,
        "method": "USD FK -> dimension-scaled task targets -> contact anchoring -> bounded whole-body IK",
        "leg_root_height_scale": leg_scale,
        "hip_width_scale": width_scale,
        "arm_segment_scales": arm_scales,
        "source_floor_estimate_m": floor,
        "zero_pose_validation_max": zero_checks,
        "foot_target_mean_error_m": float(np.mean(foot_errors)),
        "foot_target_max_error_m": float(np.max(foot_errors)),
        "worst_foot_target_frame": int(np.argmax(np.max(foot_errors, axis=1))),
        "arm_segment_mean_error_m": float(np.mean(arm_errors)),
        "hand_relative_shoulder_mean_error_m": float(np.mean(hand_errors)),
        "lowest_foot_box_z_m": float(np.min(ground_min)),
        "max_joint_velocity_rad_s": float(np.max(np.abs(np.gradient(output_q, dt, axis=0)))),
        "contact_fraction": np.mean(contacts, axis=0).tolist(),
        "solver_evaluation_budget_reached_frames": statuses.count(0),
        "limitations": (
            "Kinematic demonstration only; no torque, balance, self-collision or dynamic feasibility guarantee."
        ),
    }
    if not np.isfinite(output_q).all() or np.any(output_q < lower - 1e-7) or np.any(output_q > upper + 1e-7):
        raise ValueError("Invalid output angles or violated bounds")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        root_positions=roots.astype(np.float32),
        root_quaternions_xyzw=Rotation.from_matrix(root_rot).as_quat().astype(np.float32),
        joint_positions=output_q.astype(np.float32),
        joint_velocities=np.gradient(output_q, dt, axis=0).astype(np.float32),
        joint_names=np.array(G1_DOF_ORDER),
        frame_dt=np.array(dt),
        contacts=contacts,
    )
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    print(f"Saved: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=int, choices=(1, 2), default=1)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--max-nfev", type=int, default=60)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or HJN_LAB_ASSETS_DIR / f"motions/g1_retarget/part{args.part}.npz"
    retarget(args.part, args.max_frames, args.max_nfev, output)


if __name__ == "__main__":
    main()
