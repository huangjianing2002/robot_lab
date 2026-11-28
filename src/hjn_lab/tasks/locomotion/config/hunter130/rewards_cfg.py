"""V2 reward candidate for Hunter130 23-DOF flat-ground walking.

Encourage stepping and tracking; improvement must be verified by new training runs.
Requires the 23-DOF robot, base_velocity command and a contact_forces sensor with air-time tracking.
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from hjn_lab.assets.robots.hunter130 import HUNTER130_DOF_ORDER, HUNTER130_FOOT_LINK_NAMES
from hjn_lab.tasks.locomotion import mdp

HUNTER130_GAIT_PERIOD = 0.8


@configclass
class Hunter130FlatRewardsCfg:
    # Follow commanded planar velocity and yaw rate. Each tracking score is in (0, 1].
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
    # Fixed failure cost; terminated_penalty cancels RewardManager's dt scaling.
    # Episodic timeout is not a failure.
    termination = RewTerm(func=mdp.terminated_penalty, weight=-2.0)

    # Pelvis height is measured above the flat ground, not robot total height.
    # 0.68 m is a tunable target near the manufacturer's crouched standing pose.
    base_height = RewTerm(func=mdp.base_height_l2, weight=-5.0, params={"target_height": 0.68})
    flat_orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-2.0)
    # Constrain the actual chest: pelvis uprightness alone allows the waist to bend back.
    torso_orientation = RewTerm(
        func=mdp.body_upright_l2,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["torso_link"])},
    )
    vertical_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.0)
    roll_pitch_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)

    # Avoid jitter, excess power and violating the robot's soft joint limits.
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-1.25e-7)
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
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="waist_.*")},
    )
    hip_posture = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint"])},
    )

    # Separate yaw from roll so excessive leg twisting can be tuned independently.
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
            # Action order is explicitly HUNTER130_DOF_ORDER, not USD joint order.
            "action_indices": [
                HUNTER130_DOF_ORDER.index("left_hip_yaw_joint"),
                HUNTER130_DOF_ORDER.index("right_hip_yaw_joint"),
            ],
        },
    )

    # A bounded single-support incentive, gated off for near-zero planar commands.
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=2.0,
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
        weight=-0.5,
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

    feet_width = RewTerm(
        func=mdp.feet_width_l1,
        weight=-4.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=list(HUNTER130_FOOT_LINK_NAMES), preserve_order=True),
            "target_width": 0.26,
            "tolerance": 0.04,
        },
    )
    alternating_contacts = RewTerm(
        func=mdp.feet_gait,
        weight=1.5,
        params={
            "period": HUNTER130_GAIT_PERIOD,
            "offset": [0.0, 0.5],
            "threshold": 0.6,
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=list(HUNTER130_FOOT_LINK_NAMES), preserve_order=True
            ),
        },
    )
    swing_clearance = RewTerm(
        func=mdp.swing_foot_clearance,
        weight=1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=list(HUNTER130_FOOT_LINK_NAMES), preserve_order=True),
            "command_name": "base_velocity",
            "period": HUNTER130_GAIT_PERIOD,
            "offset": [0.0, 0.5],
            "stance_ratio": 0.6,
            "target_height": 0.08,
            "std": 0.035,
        },
    )
