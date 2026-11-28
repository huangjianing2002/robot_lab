"""Humanoid (27-DOF) AMP 平地行走环境配置（速度自适应交替步态 + Sim2Real 域随机化 + 实机保护）。"""

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from hjn_lab.assets.robots.humanoid import HUMANOID_DOF_ORDER, HUMANOID_FOOT_LINK_NAMES
from hjn_lab.tasks.locomotion import mdp

from .velocity_env_cfg import HumanoidFlatEnvCfg

_NON_FOOT_BODY_REGEX = (
    "^(?!(?:left_ankle_roll_link|right_ankle_roll_link|left_ankle_pitch_link|right_ankle_pitch_link)$).*"
)
# 27-DOF mini_humanoid 的小腿外壳 (*_knee_link) 最低点距脚底仅 2.8 cm，落地踝滚转易短暂擦地；
# 故将 *_knee_link 保留在 undesired_contacts 惩罚中，而 illegal_contact 仅对骨盆/躯干/髋/手臂碰地触发终止。
_TERMINATION_CONTACT_BODY_REGEX = (
    "^(?:pelvis|torso_link|waist_.*_link|.*_hip_.*_link|.*_shoulder_.*_link|.*_elbow_link|.*_wrist_.*_link)$"
)


@configclass
class HumanoidAmpObservationsCfg:
    """Actor 仅看纯本体感知（无步态时钟，便于实机部署）；Critic 额外看速度自适应步态相位与足底接触。"""

    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            noise=Unoise(n_min=-0.01, n_max=0.01),
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(HUMANOID_DOF_ORDER), preserve_order=True)},
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            scale=0.05,
            noise=Unoise(n_min=-1.5, n_max=1.5),
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(HUMANOID_DOF_ORDER), preserve_order=True)},
        )
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.history_length = 5
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(HUMANOID_DOF_ORDER), preserve_order=True)},
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            scale=0.05,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(HUMANOID_DOF_ORDER), preserve_order=True)},
        )
        last_action = ObsTerm(func=mdp.last_action)
        feet_contact = ObsTerm(
            func=mdp.feet_contact_state,
            params={
                "sensor_cfg": SceneEntityCfg(
                    "contact_forces", body_names=list(HUMANOID_FOOT_LINK_NAMES), preserve_order=True
                ),
                "threshold": 1.0,
            },
        )
        adaptive_gait = ObsTerm(func=mdp.adaptive_gait_state)

        def __post_init__(self):
            self.history_length = 5
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class HumanoidAmpRewardsCfg:
    """面向 27-DOF 实机平地行走的奖励：全向速度跟踪 + 速度自适应交替步态 + 防蹦跳 + 站立锁姿 + 硬件保护。"""

    # 1. 全向速度跟踪（覆盖 -0.5~1.0 m/s，std=0.4 保证高速指令起步仍有充足梯度）
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": 0.4},
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_world_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    alive = RewTerm(func=mdp.is_alive, weight=0.1)
    # 固定摔倒一次性代价 -4.0（等效因克斯 is_terminated * -200 * 0.02）
    termination = RewTerm(func=mdp.terminated_penalty, weight=-4.0)

    # 2. 躯干与骨盆稳定性
    base_height = RewTerm(func=mdp.base_height_l2, weight=-3.0, params={"target_height": 0.60})
    flat_orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    flat_orientation_standing = RewTerm(
        func=mdp.flat_orientation_standing_l2,
        weight=-1.5,
        params={"command_name": "base_velocity"},
    )
    torso_orientation = RewTerm(
        func=mdp.body_upright_l2,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["torso_link"])},
    )
    vertical_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.0)
    roll_pitch_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)

    # 3. 动作平滑、能耗与关节/脚踝硬件保护
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    energy = RewTerm(func=mdp.energy, weight=-5e-4)
    joint_limits = RewTerm(func=mdp.joint_pos_limits, weight=-3.0)
    ankle_torque = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-5e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_.*"])},
    )
    ankle_action = RewTerm(
        func=mdp.selected_action_l1,
        weight=-0.005,
        params={
            "action_name": "joint_position",
            "action_indices": [
                HUMANOID_DOF_ORDER.index("left_ankle_pitch_joint"),
                HUMANOID_DOF_ORDER.index("left_ankle_roll_joint"),
                HUMANOID_DOF_ORDER.index("right_ankle_pitch_joint"),
                HUMANOID_DOF_ORDER.index("right_ankle_roll_joint"),
            ],
        },
    )

    # 4. 速度自适应交替步态 + 直接抑制双脚蹦跳（全部对站立指令门控）
    both_feet_airborne = RewTerm(
        func=mdp.both_feet_airborne,
        weight=-2.5,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=list(HUMANOID_FOOT_LINK_NAMES), preserve_order=True
            ),
            "threshold": 1.0,
        },
    )
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=1.5,
        params={
            "command_name": "base_velocity",
            "threshold": 0.35,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=list(HUMANOID_FOOT_LINK_NAMES), preserve_order=True
            ),
        },
    )
    adaptive_gait_swing_force = RewTerm(
        func=mdp.adaptive_gait_swing_force,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "delta_t": 0.02,
            "force_scale": 0.02,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=list(HUMANOID_FOOT_LINK_NAMES), preserve_order=True
            ),
        },
    )
    adaptive_gait_stance_force = RewTerm(
        func=mdp.adaptive_gait_stance_force,
        weight=0.6,
        params={
            "command_name": "base_velocity",
            "delta_t": 0.02,
            "force_scale": 0.002,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=list(HUMANOID_FOOT_LINK_NAMES), preserve_order=True
            ),
        },
    )
    adaptive_gait_stance_speed = RewTerm(
        func=mdp.adaptive_gait_stance_speed,
        weight=0.6,
        params={
            "command_name": "base_velocity",
            "delta_t": 0.02,
            "speed_scale": 25.0,
            "asset_cfg": SceneEntityCfg("robot", body_names=list(HUMANOID_FOOT_LINK_NAMES), preserve_order=True),
        },
    )
    adaptive_swing_clearance = RewTerm(
        func=mdp.adaptive_swing_clearance,
        weight=0.6,
        params={
            "command_name": "base_velocity",
            "target_height": 0.08,
            "std": 0.035,
            "delta_t": 0.02,
            "asset_cfg": SceneEntityCfg("robot", body_names=list(HUMANOID_FOOT_LINK_NAMES), preserve_order=True),
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.35,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=list(HUMANOID_FOOT_LINK_NAMES), preserve_order=True
            ),
            "asset_cfg": SceneEntityCfg("robot", body_names=list(HUMANOID_FOOT_LINK_NAMES), preserve_order=True),
        },
    )

    # 5. 零速站立专属约束（防原地小碎步）
    default_pose_standing = RewTerm(
        func=mdp.default_pose_standing_l2,
        weight=-1.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=list(HUMANOID_DOF_ORDER), preserve_order=True),
        },
    )
    waist_standing = RewTerm(
        func=mdp.joint_deviation_standing_l1,
        weight=-2.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=["waist_.*_joint"]),
        },
    )
    feet_both_contact_standing = RewTerm(
        func=mdp.feet_both_contact_standing,
        weight=-1.5,
        params={
            "command_name": "base_velocity",
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=list(HUMANOID_FOOT_LINK_NAMES), preserve_order=True
            ),
        },
    )

    # 6. 防打腿、防重跺脚、防绊脚与上半身适度约束
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=_NON_FOOT_BODY_REGEX),
        },
    )
    feet_impact_force = RewTerm(
        func=mdp.feet_impact_force,
        weight=-3e-3,
        params={
            "threshold": 420.0,
            "max_reward": 400.0,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=list(HUMANOID_FOOT_LINK_NAMES), preserve_order=True
            ),
        },
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=-2.0,
        params={
            "ratio": 5.0,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=list(HUMANOID_FOOT_LINK_NAMES), preserve_order=True
            ),
        },
    )
    feet_too_near = RewTerm(
        func=mdp.feet_too_near,
        weight=-2.0,
        params={
            "threshold": 0.20,
            "asset_cfg": SceneEntityCfg("robot", body_names=list(HUMANOID_FOOT_LINK_NAMES), preserve_order=True),
        },
    )
    feet_width = RewTerm(
        func=mdp.feet_width_low_vy_l1,
        weight=-1.5,
        params={
            "command_name": "base_velocity",
            "target_width": 0.28,
            "tolerance": 0.05,
            "vy_threshold": 0.1,
            "asset_cfg": SceneEntityCfg("robot", body_names=list(HUMANOID_FOOT_LINK_NAMES), preserve_order=True),
        },
    )
    hip_roll_inward = RewTerm(
        func=mdp.hip_roll_inward_walking_l2,
        weight=-4.0,
        params={
            "command_name": "base_velocity",
            "margin": 0.03,
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["left_hip_roll_joint", "right_hip_roll_joint"],
                preserve_order=True,
            ),
        },
    )
    hip_roll_velocity = RewTerm(
        func=mdp.joint_velocity_walking_l2,
        weight=-0.05,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint"]),
        },
    )
    waist_walking = RewTerm(
        func=mdp.joint_deviation_walking_l1,
        weight=-0.3,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=["waist_.*_joint"]),
        },
    )
    wrist_posture = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_wrist_.*_joint"])},
    )


@configclass
class HumanoidAmpTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_height = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.32})
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})
    illegal_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=_TERMINATION_CONTACT_BODY_REGEX),
            "threshold": 1.0,
        },
    )


@configclass
class HumanoidAmpEnvCfg(HumanoidFlatEnvCfg):
    """27-DOF Humanoid 平地 AMP 强化版环境：默认面向 96GB RTX PRO 6000（4096 并行环境）。"""

    observations: HumanoidAmpObservationsCfg = HumanoidAmpObservationsCfg()
    rewards: HumanoidAmpRewardsCfg = HumanoidAmpRewardsCfg()
    terminations: HumanoidAmpTerminationsCfg = HumanoidAmpTerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4096
        self.scene.contact_forces.history_length = self.decimation

        # 以自然微屈站姿为中心、统一 0.25 缩放（避免 (lo+hi)/2 导致的开局外八字深蹲与暴摔锁死）。
        action = self.actions.joint_position
        action.use_default_offset = True
        action.offset = 0.0
        action.scale = 0.25
        action.clip = None

        # 全向指令范围（含倒退、横移、大转向、20% 原地站立）
        command = self.commands.base_velocity
        command.resampling_time_range = (10.0, 10.0)
        command.rel_standing_envs = 0.2
        command.rel_heading_envs = 1.0
        command.heading_command = True
        command.heading_control_stiffness = 0.5
        command.ranges = mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.5, 1.0),
            lin_vel_y=(-0.4, 0.4),
            ang_vel_z=(-1.2, 1.2),
            heading=(-math.pi, math.pi),
        )
        command.limit_ranges = command.ranges.copy()

        # Sim2Real 域随机化（按 31 kg 机体比例设定质量、摩擦、初速与抗推扰动）
        self.events.physics_material.params["static_friction_range"] = (0.6, 1.0)
        self.events.physics_material.params["dynamic_friction_range"] = (0.4, 0.8)
        self.events.physics_material.params["restitution_range"] = (0.0, 0.005)
        self.events.add_base_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="pelvis"),
                "mass_distribution_params": (-2.5, 2.5),
                "operation": "add",
                "recompute_inertia": True,
                "min_mass": 0.1,
            },
        )
        self.events.reset_base.params["pose_range"] = {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)}
        self.events.reset_base.params["velocity_range"] = {
            "x": (-0.25, 0.25),
            "y": (-0.25, 0.25),
            "z": (-0.1, 0.1),
            "roll": (-0.15, 0.15),
            "pitch": (-0.15, 0.15),
            "yaw": (-0.25, 0.25),
        }
        self.events.reset_robot_joints.params["position_range"] = (0.8, 1.2)
        self.events.reset_robot_joints.params["velocity_range"] = (-0.15, 0.15)
        self.events.push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(10.0, 15.0),
            params={"velocity_range": {"x": (-0.8, 0.8), "y": (-0.8, 0.8)}},
        )

    def play_mode(self):
        super().play_mode()
        self.events.add_base_mass = None
        self.events.push_robot = None
        self.events.reset_base.params["velocity_range"] = {
            axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        self.commands.base_velocity.rel_standing_envs = 0.1
        self.commands.base_velocity.heading_command = False
