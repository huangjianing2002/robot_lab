"""AMP专用环境：在自动重置前捕获真实末状态，不改Isaac Lab的物理步进。"""

import math

import torch

from isaaclab.envs import ManagerBasedRLEnv

from hjn_lab.amp.observations import HumanoidAmpObservation, Hunter130AmpObservation


class BaseAmpEnv(ManagerBasedRLEnv):
    """通用 AMP 环境基类；子类只需指定观测适配器。"""

    amp_observer_cls = None

    def amp_features(self):
        if not hasattr(self, "_amp_observer"):
            self._amp_observer = self.amp_observer_cls(self.scene["robot"])
        return self._amp_observer(floor_world_z=self.scene.env_origins[:, 2])

    def _reset_idx(self, env_ids):
        # 初次reset没有前一动作；只有正在执行step时才需要截获末状态。
        if getattr(self, "_amp_inside_step", False):
            terminal = self.amp_features()
            self._amp_terminal[env_ids] = terminal[env_ids]
            self._amp_terminal_mask[env_ids] = True
        return super()._reset_idx(env_ids)

    def step(self, action):
        current = self.amp_features().clone()
        self._amp_terminal = torch.empty_like(current)
        self._amp_terminal_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._amp_inside_step = True
        try:
            observations, rewards, terminated, truncated, extras = super().step(action)
        finally:
            self._amp_inside_step = False
        # 非终止环境读step后的真实状态；终止环境用reset前截获的状态替代。
        following = self.amp_features().clone()
        following[self._amp_terminal_mask] = self._amp_terminal[self._amp_terminal_mask]
        dones = terminated | truncated
        if torch.any(dones & ~self._amp_terminal_mask):
            raise RuntimeError("检测到未捕获末状态的AMP回合边界")
        extras["amp_transition"] = {
            "current": current,
            "next": following,
            "pair_dt": self.step_dt,
            "terminal_captured": self._amp_terminal_mask.clone(),
        }
        return observations, rewards, terminated, truncated, extras


class Hunter130AmpEnv(BaseAmpEnv):
    amp_observer_cls = Hunter130AmpObservation


class HumanoidAmpEnv(BaseAmpEnv):
    """Humanoid (27-DOF) AMP 环境：内置速度自适应步态时钟（供 Critic 与步态奖励使用）与前进门控。"""

    amp_observer_cls = HumanoidAmpObservation

    # 基于 27-DOF mini_humanoid 腿长 (~0.56 m) 推算的步态参数：
    # cycle = round(3.6/2.6 * sqrt(L/g) / 0.02) * 0.02 -> (0.86, 0.62) s
    GAIT_CYCLE_RANGE = (0.86, 0.62)
    GAIT_SPEED_RANGE = (0.1, 1.0)
    GAIT_AIR_RATIO_RANGE = (0.34, 0.42)
    GAIT_PHASE_OFFSET = (0.40, 0.90)
    GAIT_TURN_RADIUS = 0.139
    GAIT_SMOOTHING_TIME = 0.25

    def _ensure_gait_buffers(self):
        if hasattr(self, "gait_progress"):
            return
        self.gait_progress = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.gait_phase = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
        self.gait_cycle = torch.full(
            (self.num_envs,), self.GAIT_CYCLE_RANGE[0], dtype=torch.float32, device=self.device
        )
        self.phase_ratio = torch.full(
            (self.num_envs, 2), self.GAIT_AIR_RATIO_RANGE[0], dtype=torch.float32, device=self.device
        )
        self.phase_offset = torch.tensor(self.GAIT_PHASE_OFFSET, dtype=torch.float32, device=self.device).repeat(
            self.num_envs, 1
        )
        self.gait_phase[:] = self.phase_offset % 1.0

    def _update_gait_state(self, env_ids=None):
        self._ensure_gait_buffers()
        ids = slice(None) if env_ids is None else env_ids
        cmd = self.command_manager.get_command("base_velocity")[ids]
        speed = torch.linalg.vector_norm(cmd[:, :2], dim=1) + self.GAIT_TURN_RADIUS * cmd[:, 2].abs()
        lo_s, hi_s = self.GAIT_SPEED_RANGE
        blend = ((speed - lo_s) / (hi_s - lo_s)).clamp(0.0, 1.0)
        lo_c, hi_c = self.GAIT_CYCLE_RANGE
        lo_r, hi_r = self.GAIT_AIR_RATIO_RANGE
        cycle = lo_c + blend * (hi_c - lo_c)
        ratio = lo_r + blend * (hi_r - lo_r)
        if env_ids is not None:
            self.gait_progress[ids] = 0.0
            self.gait_cycle[ids] = cycle
            self.phase_ratio[ids] = ratio[:, None]
        else:
            alpha = 1.0 - math.exp(-self.step_dt / self.GAIT_SMOOTHING_TIME)
            self.gait_cycle.lerp_(cycle, alpha)
            self.phase_ratio.lerp_(ratio[:, None].expand_as(self.phase_ratio), alpha)
            walking = (torch.linalg.vector_norm(cmd[:, :2], dim=1) + cmd[:, 2].abs()) >= 0.1
            self.gait_progress[:] = (self.gait_progress + walking.float() * self.step_dt / self.gait_cycle) % 1.0
        self.gait_phase[ids] = (self.gait_progress[ids, None] + self.phase_offset[ids]) % 1.0

    def _reset_idx(self, env_ids):
        result = super()._reset_idx(env_ids)
        if hasattr(self, "command_manager"):
            self._update_gait_state(env_ids)
        return result

    def step(self, action):
        # 先按当前指令推进步态相位，让本步 reward_manager 与观测读取到一致的步态周期；
        # 回合终止的环境会在 super().step() 内的 _reset_idx 中自动归零相位。
        cmd_before_step = None
        if hasattr(self, "command_manager"):
            cmd_before_step = self.command_manager.get_command("base_velocity").clone()
            self._update_gait_state(env_ids=None)
        observations, rewards, terminated, truncated, extras = super().step(action)
        if cmd_before_step is not None and "amp_transition" in extras:
            walking = (torch.linalg.vector_norm(cmd_before_step[:, :2], dim=1) + cmd_before_step[:, 2].abs()) >= 0.1
            not_backward = cmd_before_step[:, 0] >= -0.05
            extras["amp_transition"]["amp_active_mask"] = walking & not_backward
        return observations, rewards, terminated, truncated, extras
