# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


def energy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG) -> torch.Tensor:
    """Penalize mechanical work at the selected joints."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_vel = asset.data.joint_vel.torch[:, asset_cfg.joint_ids]
    applied_torque = asset.data.applied_torque.torch[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(joint_vel) * torch.abs(applied_torque), dim=-1)


def foot_clearance_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    std: float,
    tanh_mult: float,
) -> torch.Tensor:
    """Reward moving feet through a target clearance height."""
    asset: Articulation = env.scene[asset_cfg.name]
    foot_z_error = torch.square(asset.data.body_pos_w.torch[:, asset_cfg.body_ids, 2] - target_height)
    foot_speed = torch.linalg.norm(asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2], dim=2)
    return torch.exp(-torch.sum(foot_z_error * torch.tanh(tanh_mult * foot_speed), dim=1) / std)


def feet_gait(
    env: ManagerBasedRLEnv,
    period: float,
    offset: list[float],
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.5,
    command_name: str | None = None,
) -> torch.Tensor:
    """Reward contact phases that follow the requested alternating gait."""
    sensor = env.scene.sensors[sensor_cfg.name]
    contact = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0
    phase = ((env.episode_length_buf * env.step_dt) % period / period).unsqueeze(1)
    phases = torch.cat([((phase + value) % 1.0) for value in offset], dim=-1)
    reward = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
    for index in range(len(sensor_cfg.body_ids)):
        reward += (phases[:, index] < threshold) == contact[:, index]
    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        reward *= torch.linalg.norm(command, dim=1) > 0.1
    return reward


def anchor_track_lin_vel_xy_yaw_frame_exp(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward tracking of linear velocity commands for one specified body."""
    asset: Articulation = env.scene[asset_cfg.name]
    body_quat_w = asset.data.body_quat_w.torch[:, asset_cfg.body_ids].squeeze(1)
    body_lin_vel_w = asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids].squeeze(1)
    vel_yaw = quat_apply_inverse(yaw_quat(body_quat_w), body_lin_vel_w)
    lin_vel_error = torch.sum(
        torch.square(env.command_manager.get_command(command_name)[:, :2] - vel_yaw[:, :2]), dim=1
    )
    return torch.exp(-lin_vel_error / std**2)


def anchor_track_ang_vel_z_world_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward tracking of yaw velocity commands for one specified body."""
    asset: Articulation = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(
        env.command_manager.get_command(command_name)[:, 2]
        - asset.data.body_ang_vel_w.torch[:, asset_cfg.body_ids, 2].squeeze(1)
    )
    return torch.exp(-ang_vel_error / std**2)


def feet_too_near(
    env: ManagerBasedRLEnv, threshold: float = 0.2, asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    feet_pos = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, :]
    distance = torch.linalg.norm(feet_pos[:, 0] - feet_pos[:, 1], dim=-1)
    return (threshold - distance).clamp(min=0.0)


def body_upright_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize selected bodies' tilt from vertical, independently of root tilt and heading."""
    asset: Articulation = env.scene[asset_cfg.name]
    quats = asset.data.body_quat_w.torch[:, asset_cfg.body_ids]
    gravity_w = torch.zeros_like(quats[..., :3])
    gravity_w[..., 2] = -1.0
    gravity_b = quat_apply_inverse(quats, gravity_w)
    return gravity_b[..., :2].square().sum(dim=-1).mean(dim=-1)


def selected_action_l1(env: ManagerBasedRLEnv, action_name: str, action_indices: list[int]) -> torch.Tensor:
    """Penalize selected raw action channels within a named action term."""
    actions = env.action_manager.get_term(action_name).raw_actions
    return actions[:, action_indices].abs().sum(dim=-1)


def feet_width_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_width: float = 0.26,
    tolerance: float = 0.04,
) -> torch.Tensor:
    """Penalize excessive or crossed stance width in the root yaw frame, with a deadband."""
    asset: Articulation = env.scene[asset_cfg.name]
    feet = asset.data.body_pos_w.torch[:, asset_cfg.body_ids]
    delta = quat_apply_inverse(yaw_quat(asset.data.root_quat_w.torch), feet[:, 0] - feet[:, 1])
    return (torch.abs(delta[:, 1] - target_width) - tolerance).clamp(min=0.0)


def swing_foot_clearance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    period: float,
    offset: list[float],
    stance_ratio: float,
    target_height: float = 0.08,
    std: float = 0.035,
) -> torch.Tensor:
    """Reward swing-phase ankle origins near a clearance height above the flat z=0 ground."""
    asset: Articulation = env.scene[asset_cfg.name]
    phase = (env.episode_length_buf * env.step_dt / period).unsqueeze(1)
    offsets = torch.tensor(offset, device=env.device)
    swing = ((phase + offsets) % 1.0) >= stance_ratio
    height = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, 2]
    score = torch.exp(-torch.square((height - target_height) / std))
    command = env.command_manager.get_command(command_name)
    walking = torch.linalg.vector_norm(command, dim=1) > 0.1
    return (score * swing).mean(dim=1) * walking


def _walking_mask(env: ManagerBasedRLEnv, command_name: str = "base_velocity", threshold: float = 0.1) -> torch.Tensor:
    command = env.command_manager.get_command(command_name)
    return (torch.linalg.vector_norm(command[:, :2], dim=1) + command[:, 2].abs()) >= threshold


def gait_clock(
    phase: torch.Tensor, air_ratio: torch.Tensor, delta_t: float = 0.02
) -> tuple[torch.Tensor, torch.Tensor]:
    """平滑可微的摆动/支撑相位掩码，返回 (swing_mask, stance_mask)。"""
    swing_flag = (phase >= delta_t) & (phase <= (air_ratio - delta_t))
    stand_flag = (phase >= (air_ratio + delta_t)) & (phase <= (1.0 - delta_t))
    trans_flag1 = phase < delta_t
    trans_flag2 = (phase > (air_ratio - delta_t)) & (phase < (air_ratio + delta_t))
    trans_flag3 = phase > (1.0 - delta_t)

    swing_mask = (
        1.0 * swing_flag
        + (0.5 + phase / (2.0 * delta_t)) * trans_flag1
        - (phase - air_ratio - delta_t) / (2.0 * delta_t) * trans_flag2
        + 0.0 * stand_flag
        + (phase - 1.0 + delta_t) / (2.0 * delta_t) * trans_flag3
    ).clamp(0.0, 1.0)
    stance_mask = 1.0 - swing_mask
    return swing_mask, stance_mask


def adaptive_gait_swing_force(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    delta_t: float = 0.02,
    force_scale: float = 0.02,
) -> torch.Tensor:
    """速度自适应步态：摆动相足底法向力应趋近 0（站立时关闭）。"""
    if hasattr(env, "_ensure_gait_buffers"):
        env._ensure_gait_buffers()
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids, :]
    avg_force = torch.linalg.norm(forces, dim=-1).mean(dim=1)
    left_swing = gait_clock(env.gait_phase[:, 0], env.phase_ratio[:, 0], delta_t)[0]
    right_swing = gait_clock(env.gait_phase[:, 1], env.phase_ratio[:, 1], delta_t)[0]
    score = left_swing * torch.exp(-force_scale * avg_force[:, 0].square()) + right_swing * torch.exp(
        -force_scale * avg_force[:, 1].square()
    )
    return score * _walking_mask(env, command_name)


def adaptive_gait_stance_force(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    delta_t: float = 0.02,
    force_scale: float = 0.002,
) -> torch.Tensor:
    """速度自适应步态：支撑相足底应有稳定承重力（站立时关闭）。"""
    if hasattr(env, "_ensure_gait_buffers"):
        env._ensure_gait_buffers()
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids, :]
    avg_force = torch.linalg.norm(forces, dim=-1).mean(dim=1)
    left_stance = gait_clock(env.gait_phase[:, 0], env.phase_ratio[:, 0], delta_t)[1]
    right_stance = gait_clock(env.gait_phase[:, 1], env.phase_ratio[:, 1], delta_t)[1]
    score = left_stance * (1.0 - torch.exp(-force_scale * avg_force[:, 0].square())) + right_stance * (
        1.0 - torch.exp(-force_scale * avg_force[:, 1].square())
    )
    return score * _walking_mask(env, command_name)


def adaptive_gait_stance_speed(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    delta_t: float = 0.02,
    speed_scale: float = 25.0,
) -> torch.Tensor:
    """速度自适应步态：支撑相脚底相对地面应保持静止不拖地（站立时关闭）。"""
    if hasattr(env, "_ensure_gait_buffers"):
        env._ensure_gait_buffers()
    asset: Articulation = env.scene[asset_cfg.name]
    foot_speed = torch.linalg.norm(asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :], dim=-1)
    left_stance = gait_clock(env.gait_phase[:, 0], env.phase_ratio[:, 0], delta_t)[1]
    right_stance = gait_clock(env.gait_phase[:, 1], env.phase_ratio[:, 1], delta_t)[1]
    score = left_stance * torch.exp(-speed_scale * foot_speed[:, 0].square()) + right_stance * torch.exp(
        -speed_scale * foot_speed[:, 1].square()
    )
    return score * _walking_mask(env, command_name)


def adaptive_swing_clearance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    target_height: float = 0.08,
    std: float = 0.035,
    delta_t: float = 0.02,
) -> torch.Tensor:
    """速度自适应步态：摆动相脚踝高度接近目标抬脚离地高度（站立时关闭）。"""
    if hasattr(env, "_ensure_gait_buffers"):
        env._ensure_gait_buffers()
    asset: Articulation = env.scene[asset_cfg.name]
    height = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, 2]
    left_swing = gait_clock(env.gait_phase[:, 0], env.phase_ratio[:, 0], delta_t)[0]
    right_swing = gait_clock(env.gait_phase[:, 1], env.phase_ratio[:, 1], delta_t)[0]
    score = torch.exp(-torch.square((height - target_height) / std))
    return 0.5 * (left_swing * score[:, 0] + right_swing * score[:, 1]) * _walking_mask(env, command_name)


def both_feet_airborne(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float = 1.0) -> torch.Tensor:
    """惩罚双脚同时离地（直接抑制双脚蹦跳步态）。"""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids, :]
    in_contact = torch.max(torch.linalg.norm(forces, dim=-1), dim=1)[0] > threshold
    return (in_contact.sum(dim=-1) == 0).float()


def feet_both_contact_standing(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    threshold: float = 1.0,
) -> torch.Tensor:
    """零速站立指令下若抬起任意一只脚则惩罚（抑制原地小碎步踏步）。"""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids, :]
    in_contact = torch.max(torch.linalg.norm(forces, dim=-1), dim=1)[0] > threshold
    standing = ~_walking_mask(env, command_name)
    return (in_contact.sum(dim=-1) < len(sensor_cfg.body_ids)).float() * standing


def default_pose_standing_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """零速站立指令下回归默认自然站姿的 L2 惩罚。"""
    asset: Articulation = env.scene[asset_cfg.name]
    q = asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
    q0 = asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    return (q - q0).square().sum(dim=-1) * (~_walking_mask(env, command_name))


def joint_deviation_standing_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """零速站立指令下对指定关节偏离默认角的 L1 惩罚。"""
    asset: Articulation = env.scene[asset_cfg.name]
    q = asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
    q0 = asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    return (q - q0).abs().sum(dim=-1) * (~_walking_mask(env, command_name))


def joint_deviation_walking_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """行走指令下对指定关节偏离默认角的 L1 惩罚。"""
    asset: Articulation = env.scene[asset_cfg.name]
    q = asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
    q0 = asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    return (q - q0).abs().sum(dim=-1) * _walking_mask(env, command_name)


def flat_orientation_standing_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """零速站立时额外加强骨盆水平度约束。"""
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.projected_gravity_b.torch[:, :2].square().sum(dim=-1) * (~_walking_mask(env, command_name))


def joint_velocity_walking_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """行走时抑制指定关节（如 hip_roll）高频抖动速度。"""
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.joint_vel.torch[:, asset_cfg.joint_ids].square().sum(dim=-1) * _walking_mask(env, command_name)


def hip_roll_inward_walking_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    margin: float = 0.03,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """惩罚左右髋滚转内收（+X 轴约定：左负/右正为内收），保护 8° 机械限位并防打腿。"""
    asset: Articulation = env.scene[asset_cfg.name]
    q = asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
    left_q, right_q = q[:, 0], q[:, 1]
    inward = (-left_q - margin).clamp(min=0.0).square() + (right_q - margin).clamp(min=0.0).square()
    return inward * _walking_mask(env, command_name)


def feet_impact_force(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 420.0,
    max_reward: float = 400.0,
) -> torch.Tensor:
    """惩罚过大的足底落地冲击力（保护真机脚踝减速器与结构，防止重跺脚）。"""
    sensor = env.scene.sensors[sensor_cfg.name]
    fz = sensor.data.net_normal_forces_w.torch[:, sensor_cfg.body_ids, 2]
    force_norm = torch.linalg.norm(fz, dim=-1)
    return (force_norm - threshold).clamp(min=0.0, max=max_reward)


def feet_stumble(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    ratio: float = 5.0,
) -> torch.Tensor:
    """惩罚足底水平碰撞/绊脚（水平接触力 > ratio * 垂直接触力）。"""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :]
    horiz = torch.linalg.norm(forces[..., :2], dim=-1)
    vert = forces[..., 2].abs()
    return torch.any((horiz > ratio * vert) & (horiz > 1.0), dim=-1).float()


def feet_width_low_vy_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    target_width: float = 0.28,
    tolerance: float = 0.05,
    vy_threshold: float = 0.1,
) -> torch.Tensor:
    """低横移指令时维持合理双脚横向间距，允许大幅横移时自然跨步。"""
    low_vy = env.command_manager.get_command(command_name)[:, 1].abs() < vy_threshold
    return feet_width_l1(env, asset_cfg, target_width=target_width, tolerance=tolerance) * low_vy
