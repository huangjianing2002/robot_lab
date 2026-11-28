from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor


def gait_phase(env: ManagerBasedRLEnv, period: float) -> torch.Tensor:
    if not hasattr(env, "episode_length_buf"):
        env.episode_length_buf = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    global_phase = (env.episode_length_buf * env.step_dt) % period / period

    phase = torch.zeros(env.num_envs, 2, device=env.device)
    phase[:, 0] = torch.sin(global_phase * torch.pi * 2.0)
    phase[:, 1] = torch.cos(global_phase * torch.pi * 2.0)
    return phase


def adaptive_gait_state(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Critic 特权步态相位观测：[sin(2πφ_L), sin(2πφ_R), cos(2πφ_L), cos(2πφ_R), air_L, air_R]。"""
    if hasattr(env, "_ensure_gait_buffers"):
        env._ensure_gait_buffers()
    phase = env.gait_phase
    ratio = env.phase_ratio
    angles = 2.0 * torch.pi * phase
    return torch.cat((torch.sin(angles), torch.cos(angles), ratio), dim=-1)


def feet_contact_state(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float = 1.0) -> torch.Tensor:
    """Critic 特权足底接触状态（0/1），不暴露给部署端 Actor。"""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids, :]
    in_contact = torch.max(torch.linalg.norm(forces, dim=-1), dim=1)[0] > threshold
    return in_contact.float()
