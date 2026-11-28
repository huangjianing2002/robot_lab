"""独立AMP任务沿用V2任务目标与安全约束；风格奖励由AmpPPO明确叠加。"""

from isaaclab.utils import configclass

from .velocity_env_cfg import Hunter130FlatEnvCfg


@configclass
class Hunter130AmpEnvCfg(Hunter130FlatEnvCfg):
    pass


@configclass
class Hunter130AmpV2EnvCfg(Hunter130AmpEnvCfg):
    """AMP V2专用覆盖：动作范围来自参考数据，步态节奏交给AMP。"""

    def __post_init__(self):
        super().__post_init__()
        import json

        from hjn_lab.assets import HJN_LAB_ASSETS_DIR

        path = HJN_LAB_ASSETS_DIR / "motions/hunter130_amp/processed_v2_slow/preparation.json"
        if not path.is_file():
            raise FileNotFoundError("请先运行 uv run python scripts/prepare_hunter130_amp_v2.py")
        ranges = json.loads(path.read_text())["target_ranges"]
        # target = offset + scale * clip(action,-1,1)，这里offset与机器人初始姿态独立。
        action = self.actions.joint_position
        action.use_default_offset = False
        action.offset = {name: (lo + hi) / 2 for name, (lo, hi) in ranges.items()}
        action.scale = {name: (hi - lo) / 2 for name, (lo, hi) in ranges.items()}
        action.clip = {name: (lo, hi) for name, (lo, hi) in ranges.items()}

        command = self.commands.base_velocity
        command.ranges.lin_vel_x = (0.25, 0.45)
        command.ranges.lin_vel_y = (0.0, 0.0)
        command.ranges.ang_vel_z = (0.0, 0.0)
        command.limit_ranges = command.ranges.copy()
        command.rel_standing_envs = 0.0

        # 固定0.8秒步频/相位观测与半速参考可能冲突，V2由AMP学习节奏。
        self.observations.policy.gait_phase = None
        self.observations.critic.gait_phase = None
        self.rewards.alternating_contacts = None
        self.rewards.swing_clearance = None
        self.rewards.feet_air_time.weight = 0.5
        self.rewards.feet_width.weight = -1.0
        # 静态姿态正则不能压制参考中的摆臂、髋部运动；保留限位/接触/平衡约束。
        self.rewards.arms_posture = None
        self.rewards.hip_posture = None
        self.rewards.hip_yaw_posture = None
        self.rewards.hip_yaw_action = None
        self.rewards.waist_posture.weight = -0.1
