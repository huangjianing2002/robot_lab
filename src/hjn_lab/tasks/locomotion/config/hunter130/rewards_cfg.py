"""Initial reward design for Hunter130 23-DOF flat-ground walking.

These are starting weights, not tuned walking results or manufacturer reward settings.
Requires the 23-DOF robot, base_velocity command and a contact_forces sensor with air-time tracking.
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from hjn_lab.assets.robots.hunter130 import HUNTER130_FOOT_LINK_NAMES
from hjn_lab.tasks.locomotion import mdp


@configclass
class Hunter130FlatRewardsCfg:
    # Follow commanded planar velocity and yaw rate. Each tracking score is in (0, 1].
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=1.5,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_world_exp,
        weight=0.75,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    alive = RewTerm(func=mdp.is_alive, weight=0.1)
    # Fixed failure cost; terminated_penalty cancels RewardManager's dt scaling.
    # Episodic timeout is not a failure.
    termination = RewTerm(func=mdp.terminated_penalty, weight=-2.0)

    # Pelvis height is measured above the flat ground, not robot total height.
    # 0.68 m is a tunable target near the manufacturer's crouched standing pose.
    base_height = RewTerm(func=mdp.base_height_l2, weight=-5.0, params={"target_height": 0.68})
    flat_orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-2.0)
    vertical_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.0)
    roll_pitch_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)

    # Avoid jitter, excess power and violating the robot's soft joint limits.
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.02)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    energy = RewTerm(func=mdp.energy, weight=-2e-5)
    joint_limits = RewTerm(func=mdp.joint_pos_limits, weight=-5.0)

    # Penalize deviations from the manufacturer's default posture, not from all-zero angles.
    arms_posture = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_shoulder_.*", ".*_elbow_joint"])},
    )
    waist_posture = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="waist_.*")},
    )
    hip_posture = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint", ".*_hip_yaw_joint"])},
    )

    # A bounded single-support incentive, gated off for near-zero planar commands.
    # Do not prescribe a fixed stepping frequency in this initial reward version.
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "threshold": 0.35,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=list(HUNTER130_FOOT_LINK_NAMES), preserve_order=True
            ),
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=list(HUNTER130_FOOT_LINK_NAMES), preserve_order=True
            ),
            "asset_cfg": SceneEntityCfg("robot", body_names=list(HUNTER130_FOOT_LINK_NAMES), preserve_order=True),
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
