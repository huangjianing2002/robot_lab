"""从完整参考姿态重新计算 AMP 特征，不读取厂家的 AMP 特征列。

本文件定义数据合同，后续仿真观测必须使用相同的顺序、单位和参考点。
"""

import json
from pathlib import Path

import numpy as np

SCHEMA_VERSION = "hunter130_amp_v1"
HUMANOID_AMP_SCHEMA_VERSION = "humanoid_amp_v1"
FOREARM_OFFSET_LOCAL = (0.13015, 0.0, 0.0)
HUMANOID_HAND_OFFSET_LOCAL = (0.0, 0.0, -0.05)


def make_feature_slices(dof=23):
    """按自由度数生成统一布局的 AMP 特征切片（总维度 = 2*dof + 22）。"""
    return {
        "joint_position": [0, dof],
        "joint_velocity": [dof, 2 * dof],
        "feet_sole_position_root": [2 * dof, 2 * dof + 6],
        "forearm_endpoint_position_root": [2 * dof + 6, 2 * dof + 12],
        "root_linear_velocity_body": [2 * dof + 12, 2 * dof + 15],
        "root_angular_velocity_body": [2 * dof + 15, 2 * dof + 18],
        "projected_gravity_body": [2 * dof + 18, 2 * dof + 21],
        "root_height_above_floor": [2 * dof + 21, 2 * dof + 22],
    }


FEATURE_SLICES = make_feature_slices(23)


def load_pose_clip(path):
    """只接受有明确格式标记的完整姿态，避免把另一种58列数组误当姿态。"""
    data = json.loads(Path(path).read_text())
    frames = np.asarray(data["Frames"], dtype=float)
    dt = float(data["FrameDuration"])
    if frames.ndim != 2 or frames.shape[1] != 58 or len(frames) < 3 or not np.isfinite(frames).all():
        raise ValueError("完整姿态必须为至少3帧的有限数值(N,58)数组")
    expected = "root_pos_xyz(3), root_intrinsic_XYZ_euler_rad(3), L_leg(6), R_leg(6), waist(3), L_arm(4), R_arm(4)"
    if not data.get("DataLayout", "").startswith(expected):
        raise ValueError("格式标记不匹配；不接受无列定义的原始AMP特征文件")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("帧间隔必须为有限正数")
    return data, frames, dt


def differentiate_poses(root_positions, rotations, joints, dt):
    """用姿态重算速度。角速度在当前根坐标系表达，不直接差分欧拉角。

    内部帧用中心差分，首尾用单边差分，不把片段末尾和开头拼接。
    """
    linear_world = np.gradient(root_positions, dt, axis=0, edge_order=2)
    joint_velocity = np.gradient(joints, dt, axis=0, edge_order=2)
    angular_body = np.empty((len(joints), 3))
    for i in range(len(joints)):
        if i == 0:
            angular_body[i] = (rotations[i].inv() * rotations[i + 1]).as_rotvec() / dt
        elif i == len(joints) - 1:
            angular_body[i] = -(rotations[i].inv() * rotations[i - 1]).as_rotvec() / dt
        else:
            forward = (rotations[i].inv() * rotations[i + 1]).as_rotvec()
            backward = (rotations[i].inv() * rotations[i - 1]).as_rotvec()
            angular_body[i] = (forward - backward) / (2 * dt)
    return rotations.inv().apply(linear_world), angular_body, joint_velocity


def make_features(joints, velocities, feet_local, forearm_local, linear_body, angular_body, gravity_body, heights):
    """固定(2*DOF+22)维顺序。左右各点按left、right排列；米、弧度、秒，重力方向无量纲。"""
    joints = np.asarray(joints)
    n, dof = joints.shape
    expected_dim = 2 * dof + 22
    arrays = [
        joints,
        velocities,
        np.asarray(feet_local).reshape(n, 6),
        np.asarray(forearm_local).reshape(n, 6),
        linear_body,
        angular_body,
        gravity_body,
        np.asarray(heights).reshape(n, 1),
    ]
    features = np.concatenate(arrays, axis=1).astype(np.float32)
    if features.shape != (n, expected_dim) or not np.isfinite(features).all():
        raise ValueError(f"AMP特征必须是有限数值(N,{expected_dim})数组")
    return features
