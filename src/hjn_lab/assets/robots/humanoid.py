"""Configuration for the 27-DOF Humanoid (mini_humanoid) adapted to Isaac Lab 3.0."""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from hjn_lab.assets import HJN_LAB_ASSETS_DIR

HUMANOID_ASSET_DIR = HJN_LAB_ASSETS_DIR / "models" / "humanoid"
HUMANOID_URDF_PATH = HUMANOID_ASSET_DIR / "source" / "mini_humanoid.urdf"
HUMANOID_USD_PATH = HUMANOID_ASSET_DIR / "mini_humanoid" / "mini_humanoid.usda"
HUMANOID_ROOT_LINK_NAME = "pelvis"
HUMANOID_FOOT_LINK_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")

HUMANOID_DOF_ORDER = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
)

HUMANOID_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(HUMANOID_USD_PATH),
        fix_root_link=False,
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.63),
        joint_pos={
            "left_hip_pitch_joint": -0.25,
            "left_hip_roll_joint": 0.0,
            "left_hip_yaw_joint": 0.0,
            "left_knee_joint": 0.5,
            "left_ankle_pitch_joint": -0.25,
            "left_ankle_roll_joint": 0.0,
            "right_hip_pitch_joint": -0.25,
            "right_hip_roll_joint": 0.0,
            "right_hip_yaw_joint": 0.0,
            "right_knee_joint": 0.5,
            "right_ankle_pitch_joint": -0.25,
            "right_ankle_roll_joint": 0.0,
            "waist_yaw_joint": 0.0,
            "waist_roll_joint": 0.0,
            "waist_pitch_joint": 0.0,
            "left_shoulder_pitch_joint": -0.1,
            "left_shoulder_roll_joint": 0.2,
            "left_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": -0.5,
            "left_wrist_roll_joint": 0.0,
            "left_wrist_pitch_joint": 0.0,
            "right_shoulder_pitch_joint": -0.1,
            "right_shoulder_roll_joint": -0.2,
            "right_shoulder_yaw_joint": 0.0,
            "right_elbow_joint": -0.5,
            "right_wrist_roll_joint": 0.0,
            "right_wrist_pitch_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_pitch_joint", ".*_hip_roll_joint", ".*_hip_yaw_joint", ".*_knee_joint"],
            joint_effort_limit={
                ".*_hip_pitch_joint": 150.0,
                ".*_hip_roll_joint": 90.0,
                ".*_hip_yaw_joint": 90.0,
                ".*_knee_joint": 150.0,
            },
            joint_velocity_limit={
                ".*_hip_pitch_joint": 14.66,
                ".*_hip_roll_joint": 16.44,
                ".*_hip_yaw_joint": 16.44,
                ".*_knee_joint": 14.66,
            },
            stiffness={
                ".*_hip_pitch_joint": 300.0,
                ".*_hip_roll_joint": 200.0,
                ".*_hip_yaw_joint": 150.0,
                ".*_knee_joint": 300.0,
            },
            damping={
                ".*_hip_pitch_joint": 15.0,
                ".*_hip_roll_joint": 10.0,
                ".*_hip_yaw_joint": 8.0,
                ".*_knee_joint": 15.0,
            },
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            joint_effort_limit={".*_ankle_pitch_joint": 80.0, ".*_ankle_roll_joint": 38.0},
            joint_velocity_limit={".*_ankle_pitch_joint": 27.25, ".*_ankle_roll_joint": 57.37},
            stiffness={".*_ankle_pitch_joint": 100.0, ".*_ankle_roll_joint": 100.0},
            damping={".*_ankle_pitch_joint": 5.0, ".*_ankle_roll_joint": 5.0},
        ),
        "waist": ImplicitActuatorCfg(
            joint_names_expr=["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
            joint_effort_limit={"waist_yaw_joint": 130.0, "waist_roll_joint": 140.0, "waist_pitch_joint": 112.5},
            joint_velocity_limit={"waist_yaw_joint": 14.66, "waist_roll_joint": 12.22, "waist_pitch_joint": 15.21},
            stiffness={"waist_yaw_joint": 250.0, "waist_roll_joint": 250.0, "waist_pitch_joint": 250.0},
            damping={"waist_yaw_joint": 5.0, "waist_roll_joint": 5.0, "waist_pitch_joint": 5.0},
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
            ],
            joint_effort_limit={
                ".*_shoulder_pitch_joint": 36.0,
                ".*_shoulder_roll_joint": 36.0,
                ".*_shoulder_yaw_joint": 36.0,
                ".*_elbow_joint": 36.0,
            },
            joint_velocity_limit={
                ".*_shoulder_pitch_joint": 17.49,
                ".*_shoulder_roll_joint": 17.49,
                ".*_shoulder_yaw_joint": 17.49,
                ".*_elbow_joint": 17.49,
            },
            stiffness={
                ".*_shoulder_pitch_joint": 50.0,
                ".*_shoulder_roll_joint": 50.0,
                ".*_shoulder_yaw_joint": 50.0,
                ".*_elbow_joint": 50.0,
            },
            damping={
                ".*_shoulder_pitch_joint": 1.5,
                ".*_shoulder_roll_joint": 1.5,
                ".*_shoulder_yaw_joint": 1.5,
                ".*_elbow_joint": 1.5,
            },
        ),
        "wrists": ImplicitActuatorCfg(
            joint_names_expr=[".*_wrist_roll_joint", ".*_wrist_pitch_joint"],
            joint_effort_limit={".*_wrist_roll_joint": 12.0, ".*_wrist_pitch_joint": 12.0},
            joint_velocity_limit={".*_wrist_roll_joint": 23.04, ".*_wrist_pitch_joint": 23.04},
            stiffness={".*_wrist_roll_joint": 20.0, ".*_wrist_pitch_joint": 20.0},
            damping={".*_wrist_roll_joint": 1.0, ".*_wrist_pitch_joint": 1.0},
        ),
    },
)
