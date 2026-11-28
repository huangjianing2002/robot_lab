"""将 Hunter130 的完整行走参考姿态，通过有界全身 IK 重定向到 Humanoid (mini_humanoid) 27DOF。

输出为运动学参考轨迹与质量报告，保存至 motions/humanoid_retarget/。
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
from hjn_lab.assets.robots.humanoid import HUMANOID_CFG, HUMANOID_DOF_ORDER, HUMANOID_USD_PATH
from hjn_lab.assets.robots.hunter130 import HUNTER130_DOF_ORDER, HUNTER130_USD_PATH
from hjn_lab.utils.retargeting import UsdKinematics

FEET = ["left_ankle_roll_link", "right_ankle_roll_link"]
SIDES = ["left", "right"]
SOURCE_HAND_OFFSET = np.array([0.13015, 0.0, 0.0])
TARGET_HAND_OFFSET = np.array([0.0, 0.0, -0.05])
TARGET_TIP_OFFSET = np.array([0.0, 0.0, -0.14])
# 限制内收跨中线目标，匹配 humanoid 髋横滚内收机械限位(0.14 rad)，防止 IK 为够内侧落脚而深蹲。
MIN_MEDIAL_FOOT_Y = 0.095
# 在按腿长等比缩放的骨盆高度基础上微调，使自然屈膝弯度与 Hunter130 一致（不打直也不过度下蹲）。
WALK_Z_OFFSET = -0.003
MIN_KNEE_FLEXION_RAD = 0.18


def target_elbow_center(model, side):
    """humanoid 肘关节原点位于外壳外侧(±29mm)，取回上臂/前臂轴线中心。"""
    y_offset = -0.029 if side == "left" else 0.029
    return model.position(f"{side}_elbow_link", [0.0, y_offset, 0.0])


def capsule_clearance(points, start, end, radius):
    """采样点至胶囊表面的距离；负值表示侵入近似碰撞体。"""
    axis = end - start
    t = np.clip((points - start) @ axis / max(float(axis @ axis), 1e-12), 0.0, 1.0)
    return np.linalg.norm(points - start - t[:, None] * axis, axis=1) - radius


def arm_clearances(model, side):
    """前臂/手与躯干和大腿的近似避碰，不替代网格自碰撞检测。"""
    elbow = target_elbow_center(model, side)
    hand = model.position(f"{side}_wrist_pitch_link", TARGET_TIP_OFFSET)
    points = elbow + np.linspace(0, 1, 6)[:, None] * (hand - elbow)
    distances = [
        capsule_clearance(
            points, model.position("torso_link", [0, 0, -0.08]), model.position("torso_link", [0, 0, 0.24]), 0.145
        )
    ]
    for leg in SIDES:
        distances.append(
            capsule_clearance(points, model.position(f"{leg}_hip_roll_link"), model.position(f"{leg}_knee_link"), 0.10)
        )
    return np.concatenate(distances)


def default_pose():
    """读取 HUMANOID_CFG 默认站姿作为 IK 初值与弱正则项。"""
    q = np.zeros(len(HUMANOID_DOF_ORDER))
    for i, name in enumerate(HUMANOID_DOF_ORDER):
        matches = [value for pattern, value in HUMANOID_CFG.init_state.joint_pos.items() if re.fullmatch(pattern, name)]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous default pose: {name}")
        q[i] = matches[0] if matches else 0.0
    # 腿部保持与 HUMANOID_CFG / Hunter130 一致的微屈膝站姿(0.50 rad)，上臂保持自然微收
    q[HUMANOID_DOF_ORDER.index("left_shoulder_pitch_joint")] = 0.08
    q[HUMANOID_DOF_ORDER.index("right_shoulder_pitch_joint")] = 0.08
    return q


def clean_contacts(mask):
    """去除不足3帧的短接触段，避免噪声导致频繁切换约束。"""
    for side in range(2):
        ids = np.flatnonzero(np.diff(np.r_[False, mask[:, side], False]))
        for start, end in zip(ids[::2], ids[1::2], strict=True):
            if end - start < 3:
                mask[start:end, side] = False
    return mask


def align_vector_rotation(v_src, v_tgt):
    """求将源零位连杆向量方向旋转到目标零位连杆向量方向的最小旋转矩阵，消除零位结构偏置导致的肘前移。"""
    u1 = v_src / np.linalg.norm(v_src)
    u2 = v_tgt / np.linalg.norm(v_tgt)
    cross = np.cross(u1, u2)
    norm_c = np.linalg.norm(cross)
    if norm_c < 1e-8:
        return np.eye(3)
    angle = np.arctan2(norm_c, float(np.dot(u1, u2)))
    return Rotation.from_rotvec(cross / norm_c * angle).as_matrix()


def retarget(part, max_frames, max_nfev, output):
    dof = len(HUMANOID_DOF_ORDER)
    path = HJN_LAB_ASSETS_DIR / f"motions/hunter130_amp/preview_part{part}.json"
    source_data = json.loads(path.read_text())
    frames = np.asarray(source_data["Frames"], dtype=float)
    if max_frames:
        frames = frames[:max_frames]
    if len(frames) < 3:
        raise ValueError("At least three frames are required.")
    dt = float(source_data["FrameDuration"])

    source = UsdKinematics(HUNTER130_USD_PATH, HUNTER130_DOF_ORDER)
    target = UsdKinematics(HUMANOID_USD_PATH, HUMANOID_DOF_ORDER)
    zero_checks = {"hunter130": source.validate_zero_pose(), "humanoid": target.validate_zero_pose()}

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
    foot_lateral_offset = np.array(
        [[0.0, float(target_zero_feet[s, 1] - source_zero_feet[s, 1] * leg_scale), 0.0] for s in range(2)]
    )
    foot_correction = [source.rotation(name).T @ target.rotation(name) for name in FEET]
    torso_correction = source.rotation("torso_link").T @ target.rotation("torso_link")

    # 以 shoulder_pitch_link 为肩基准，并用零位方向对齐消除 humanoid shoulder_roll->yaw 的 -33mm 前后结构偏置
    arm_scales = []
    upper_align = []
    fore_align = []
    # 让上臂基准略微向后收 0.08 rad (~4.5°)，避免手肘视觉前探
    elbow_back_rot = Rotation.from_euler("y", 0.08).as_matrix()
    for side in SIDES:
        u_src_vec = source.position(f"{side}_elbow_link") - source.position(f"{side}_shoulder_pitch_link")
        u_tgt_vec = target_elbow_center(target, side) - target.position(f"{side}_shoulder_pitch_link")
        f_src_vec = source.position(f"{side}_elbow_link", SOURCE_HAND_OFFSET) - source.position(f"{side}_elbow_link")
        f_tgt_vec = target.position(f"{side}_wrist_pitch_link", TARGET_HAND_OFFSET) - target_elbow_center(target, side)
        upper_src, upper_tgt = np.linalg.norm(u_src_vec), np.linalg.norm(u_tgt_vec)
        fore_src, fore_tgt = np.linalg.norm(f_src_vec), np.linalg.norm(f_tgt_vec)
        arm_scales.append([float(upper_tgt / upper_src), float(fore_tgt / fore_src)])
        upper_align.append(elbow_back_rot @ align_vector_rotation(u_src_vec, u_tgt_vec))
        fore_align.append(elbow_back_rot @ align_vector_rotation(f_src_vec, f_tgt_vec))

    root_rot = Rotation.from_euler("XYZ", frames[:, 3:6]).as_matrix()
    source_feet = []
    source_lowest = []
    source_stance_sole_z = []
    goals = []
    src_knee_ids = [HUNTER130_DOF_ORDER.index("left_knee_joint"), HUNTER130_DOF_ORDER.index("right_knee_joint")]
    for frame, rotation in zip(frames, root_rot, strict=True):
        source.forward(frame[6:29])
        feet_local = np.array(
            [source.position(name, center) for name, center in zip(FEET, source_centers, strict=True)]
        )
        world = feet_local @ rotation.T + frame[:3]
        source_feet.append(world)
        source_stance_sole_z.append(np.min(world[:, 2]))
        lowest = []
        for name, corners in zip(FEET, source_corners, strict=True):
            points = corners @ source.rotation(name).T + source.position(name)
            lowest.append(np.min((points @ rotation.T + frame[:3])[:, 2]))
        source_lowest.append(lowest)
        arms = []
        for idx, (side, scales) in enumerate(zip(SIDES, arm_scales, strict=True)):
            shoulder = source.position(f"{side}_shoulder_pitch_link")
            elbow = source.position(f"{side}_elbow_link")
            hand = source.position(f"{side}_elbow_link", SOURCE_HAND_OFFSET)
            arms.extend(
                [
                    (upper_align[idx] @ (elbow - shoulder)) * scales[0],
                    (fore_align[idx] @ (hand - elbow)) * scales[1],
                ]
            )
        scaled_feet = feet_local * leg_scale + foot_lateral_offset
        scaled_feet[0, 1] = max(scaled_feet[0, 1], MIN_MEDIAL_FOOT_Y)
        scaled_feet[1, 1] = min(scaled_feet[1, 1], -MIN_MEDIAL_FOOT_Y)
        goals.append(
            {
                "feet_local": scaled_feet,
                "foot_rot": [source.rotation(name) @ corr for name, corr in zip(FEET, foot_correction, strict=True)],
                "torso_rot": source.rotation("torso_link") @ torso_correction,
                "arms": arms,
                "src_knees": frame[6:29][src_knee_ids].copy(),
            }
        )

    source_feet = np.asarray(source_feet)
    source_lowest = np.asarray(source_lowest)
    floor = float(np.percentile(source_lowest, 5))
    sole_floor = float(np.median(source_stance_sole_z))
    speed = np.linalg.norm(np.gradient(source_feet, dt, axis=0)[:, :, :2], axis=-1)
    contacts = clean_contacts((source_lowest < floor + 0.025) & (speed < 0.35))

    # 以实际支撑脚底中位高度作为零面等比缩放骨盆高度，保留与 Hunter130 一致的自然屈膝余量
    roots = frames[:, :3].copy()
    roots[:, :2] = (roots[:, :2] - roots[0, :2].copy()) * leg_scale
    roots[:, 2] = np.clip((roots[:, 2] - sole_floor) * leg_scale + WALK_Z_OFFSET, 0.560, 0.605)

    anchors = [None, None]
    for i, (goal, rotation) in enumerate(zip(goals, root_rot, strict=True)):
        world = goal["feet_local"] @ rotation.T + roots[i]
        for side in range(2):
            if contacts[i, side]:
                if i == 0 or not contacts[i - 1, side]:
                    anchors[side] = world[side].copy()
                    anchors[side][2] = 0.0
                # 若长支撑转身导致锚点在当前骨盆局部跨过内收限位，平滑跟随到可达走廊边缘，防止深蹲硬够
                cand_local = (anchors[side] - roots[i]) @ rotation
                if side == 0 and cand_local[1] < MIN_MEDIAL_FOOT_Y - 0.015:
                    cand_local[1] = MIN_MEDIAL_FOOT_Y - 0.015
                    anchors[side] = cand_local @ rotation.T + roots[i]
                    anchors[side][2] = 0.0
                elif side == 1 and cand_local[1] > -(MIN_MEDIAL_FOOT_Y - 0.015):
                    cand_local[1] = -(MIN_MEDIAL_FOOT_Y - 0.015)
                    anchors[side] = cand_local @ rotation.T + roots[i]
                    anchors[side][2] = 0.0
                world[side] = anchors[side]
                r = rotation @ goal["foot_rot"][side]
                yaw = np.arctan2(r[1, 0], r[0, 0])
                goal["foot_rot"][side] = rotation.T @ Rotation.from_euler("z", yaw).as_matrix()
            else:
                r = rotation @ goal["foot_rot"][side]
                relative_corners = target_corners[side] - target_centers[side]
                minimum_center_height = -np.min((relative_corners @ r.T)[:, 2]) + 0.001
                world[side, 2] = max(world[side, 2], minimum_center_height)
        goal["feet_local"] = (world - roots[i]) @ rotation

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
    knee_ids = [HUMANOID_DOF_ORDER.index("left_knee_joint"), HUMANOID_DOF_ORDER.index("right_knee_joint")]
    for idx in knee_ids:
        lower[idx] = max(MIN_KNEE_FLEXION_RAD, lower[idx])
    wrist_ids = [i for i, name in enumerate(HUMANOID_DOF_ORDER) if "wrist" in name]
    for j in wrist_ids:
        lower[j], upper[j] = max(lower[j], -0.35), min(upper[j], 0.35)
    for side in SIDES:
        j = HUMANOID_DOF_ORDER.index(f"{side}_shoulder_yaw_joint")
        lower[j], upper[j] = max(lower[j], -0.7), min(upper[j], 0.7)

    neutral = np.clip(default_pose(), lower + 1e-6, upper - 1e-6)
    previous = np.r_[neutral, 0.0]
    # 限制骨盆高度微调范围，防止过度下蹲或把腿拉直锁死
    bounds = (np.r_[lower, -0.025], np.r_[upper, 0.008])
    output_q, foot_errors, arm_errors, ground_min, hand_errors = [], [], [], [], []
    statuses = []
    clearances = []
    speed_caps = np.array(
        [3.0 if "wrist" in name else 5.0 if i >= 15 else 8.0 for i, name in enumerate(HUMANOID_DOF_ORDER)]
    )
    previous_previous = previous.copy()

    for i, (goal, rotation) in enumerate(zip(goals, root_rot, strict=True)):

        def residual(
            parameters, goal=goal, rotation=rotation, previous=previous, older=previous_previous, root_z=roots[i, 2]
        ):
            q, height_delta = parameters[:dof], parameters[dof]
            root_delta_local = rotation.T @ np.array([0.0, 0.0, height_delta])
            target.forward(q)
            values = []
            for side, name in enumerate(FEET):
                values.extend(
                    3.0 * (target.position(name, target_centers[side]) + root_delta_local - goal["feet_local"][side])
                )
                values.extend(0.35 * Rotation.from_matrix(goal["foot_rot"][side].T @ target.rotation(name)).as_rotvec())
                points = target_corners[side] @ target.rotation(name).T + target.position(name)
                lowest_world = float(np.min((points @ rotation.T)[:, 2])) + root_z + height_delta
                values.append(10.0 * min(0.0, lowest_world - 0.001))
            values.extend(0.25 * Rotation.from_matrix(goal["torso_rot"].T @ target.rotation("torso_link")).as_rotvec())
            for side, side_name in enumerate(SIDES):
                shoulder = target.position(f"{side_name}_shoulder_pitch_link")
                elbow = target_elbow_center(target, side_name)
                hand = target.position(f"{side_name}_wrist_pitch_link", TARGET_HAND_OFFSET)
                values.extend(1.2 * (elbow - shoulder - goal["arms"][side * 2]))
                values.extend(0.7 * (hand - shoulder - goal["arms"][side * 2] - goal["arms"][side * 2 + 1]))
                values.extend(0.4 * (hand - elbow - goal["arms"][side * 2 + 1]))
                values.extend(6.0 * np.minimum(arm_clearances(target, side_name) - 0.01, 0.0))
            values.extend(0.15 * q[wrist_ids])
            # 轻权重引导膝关节弯度贴合 Hunter130 原动作曲线，既保留自然弯度又不牺牲脚底精度
            values.extend(0.05 * (q[knee_ids] - goal["src_knees"]))
            values.extend(0.01 * (q - neutral))
            values.extend(0.025 * (q - previous[:dof]))
            values.extend(0.04 * (q - 2 * previous[:dof] + older[:dof]))
            values.extend([2.5 * height_delta, 0.2 * (height_delta - previous[dof])])
            return np.asarray(values)

        frame_bounds = (
            bounds
            if i == 0
            else (
                np.maximum(bounds[0], previous - np.r_[speed_caps * dt, 0.5 * dt]),
                np.minimum(bounds[1], previous + np.r_[speed_caps * dt, 0.5 * dt]),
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
        output_q.append(previous[:dof].copy())
        roots[i, 2] += previous[dof]
        root_delta_local = rotation.T @ np.array([0.0, 0.0, previous[dof]])
        statuses.append(int(result.status))
        target.forward(previous[:dof])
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
            elbow = target_elbow_center(target, side_name)
            shoulder = target.position(f"{side_name}_shoulder_pitch_link")
            hand = target.position(f"{side_name}_wrist_pitch_link", TARGET_HAND_OFFSET)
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
            print(
                f"[part {part}] frame {i + 1}/{len(frames)}; max foot target error {max(per_foot) * 1000:.1f} mm",
                flush=True,
            )

    output_q = np.asarray(output_q)
    report = {
        "revision": "v3_hunter130_matched_knee_bend_aligned_elbows",
        "source_hand_offset_local": SOURCE_HAND_OFFSET.tolist(),
        "target_hand_offset_local": TARGET_HAND_OFFSET.tolist(),
        "minimum_sampled_arm_clearance_m": float(np.min(clearances)),
        "max_adjacent_joint_step_rad": float(np.max(np.abs(np.diff(output_q, axis=0)))),
        "loop_seam_max_joint_step_rad": float(np.max(np.abs(output_q[-1] - output_q[0]))),
        "source": str(path.relative_to(HJN_LAB_ASSETS_DIR)),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "frames": len(frames),
        "frame_dt": dt,
        "source_dof": 23,
        "target_dof": dof,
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
            "Kinematic retargeting reference; dynamic feasibility will be learned via AMP + PPO simulation."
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
        joint_names=np.array(HUMANOID_DOF_ORDER),
        frame_dt=np.array(dt),
        contacts=contacts,
    )
    output.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    print(f"Saved: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=int, choices=(1, 2), help="不指定时依次重定向 part1 和 part2")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--max-nfev", type=int, default=60)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    out_dir = args.output_dir or (HJN_LAB_ASSETS_DIR / "motions/humanoid_retarget")
    parts = [args.part] if args.part else [1, 2]
    for p in parts:
        retarget(p, args.max_frames, args.max_nfev, out_dir / f"part{p}.npz")


if __name__ == "__main__":
    main()
