"""Flat-ground walking reward configuration for the 27-DOF Humanoid (mini_humanoid)."""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from hjn_lab.assets.robots.humanoid import HUMANOID_DOF_ORDER, HUMANOID_FOOT_LINK_NAMES
from hjn_lab.tasks.locomotion import mdp

HUMANOID_GAIT_PERIOD = 0.8


@configclass
class HumanoidFlatRewardsCfg:
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": 0.35},
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_world_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    alive = RewTerm(func=mdp.is_alive, weight=0.1)
    termination = RewTerm(func=mdp.terminated_penalty, weight=-2.0)

    # Standing pelvis height when soles touch flat ground (z=0) is ~0.604 m.
    base_height = RewTerm(func=mdp.base_height_l2, weight=-5.0, params={"target_height": 0.61})
    flat_orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-2.0)
    torso_orientation = RewTerm(
        func=mdp.body_upright_l2,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["torso_link"])},
    )
    vertical_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.0)
    roll_pitch_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)

    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-1.25e-7)
    energy = RewTerm(func=mdp.energy, weight=-2e-5)
    joint_limits = RewTerm(func=mdp.joint_pos_limits, weight=-5.0)

    arms_posture = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_shoulder_.*", ".*_elbow_joint", ".*_wrist_.*"])},
    )
    waist_posture = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="waist_.*")},
    )
    hip_posture = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint"])},
    )
    hip_yaw_posture = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.3,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_yaw_joint"])},
    )
    hip_yaw_action = RewTerm(
        func=mdp.selected_action_l1,
        weight=-0.5,
        params={
            "action_name": "joint_position",
            "action_indices": [
                HUMANOID_DOF_ORDER.index("left_hip_yaw_joint"),
                HUMANOID_DOF_ORDER.index("right_hip_yaw_joint"),
            ],
        },
    )

    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=2.0,
        params={
            "command_name": "base_velocity",
            "threshold": 0.35,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=list(HUMANOID_FOOT_LINK_NAMES), preserve_order=True
            ),
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.5,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=list(HUMANOID_FOOT_LINK_NAMES), preserve_order=True
            ),
            "asset_cfg": SceneEntityCfg("robot", body_names=list(HUMANOID_FOOT_LINK_NAMES), preserve_order=True),
        },
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names="^(?!(?:left_ankle_roll_link|right_ankle_roll_link)$).*"
            ),
        },
    )
    # Neutral foot lateral spacing in URDF standing pose is ~0.278 m.
    feet_width = RewTerm(
        func=mdp.feet_width_l1,
        weight=-4.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=list(HUMANOID_FOOT_LINK_NAMES), preserve_order=True),
            "target_width": 0.28,
            "tolerance": 0.04,
        },
    )
    alternating_contacts = RewTerm(
        func=mdp.feet_gait,
        weight=1.5,
        params={
            "period": HUMANOID_GAIT_PERIOD,
            "offset": [0.0, 0.5],
            "threshold": 0.6,
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=list(HUMANOID_FOOT_LINK_NAMES), preserve_order=True
            ),
        },
    )
    swing_clearance = RewTerm(
        func=mdp.swing_foot_clearance,
        weight=1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=list(HUMANOID_FOOT_LINK_NAMES), preserve_order=True),
            "command_name": "base_velocity",
            "period": HUMANOID_GAIT_PERIOD,
            "offset": [0.0, 0.5],
            "stance_ratio": 0.6,
            "target_height": 0.08,
            "std": 0.035,
        },
    )
