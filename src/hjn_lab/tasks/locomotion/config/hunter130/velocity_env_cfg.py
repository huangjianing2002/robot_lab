"""Hunter130 23-DOF flat-ground velocity-tracking environment."""

import isaaclab.sim as sim_utils
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from hjn_lab.assets.robots.hunter130 import HUNTER130_CFG, HUNTER130_DOF_ORDER
from hjn_lab.tasks.locomotion import mdp
from hjn_lab.tasks.locomotion.locomotion_env_cfg import LocomotionEnvCfg, ObservationsCfg

from .rewards_cfg import HUNTER130_GAIT_PERIOD, Hunter130FlatRewardsCfg


@configclass
class Hunter130ObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": HUNTER130_GAIT_PERIOD})

    @configclass
    class CriticCfg(ObservationsCfg.CriticCfg):
        gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": HUNTER130_GAIT_PERIOD})

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class Hunter130FlatEnvCfg(LocomotionEnvCfg):
    rewards: Hunter130FlatRewardsCfg = Hunter130FlatRewardsCfg()
    observations: Hunter130ObservationsCfg = Hunter130ObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1024
        self.scene.robot = HUNTER130_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.terrain.max_init_terrain_level = None
        self.scene.terrain.visual_material = None
        self.scene.sky_light.spawn = sim_utils.DomeLightCfg(intensity=750.0, color=(0.8, 0.85, 1.0))
        # No terrain height observation is used on flat ground.
        self.scene.height_scanner = None

        # Actor output and joint observations share the explicit 23-DOF order.
        self.actions.joint_position.joint_names = list(HUNTER130_DOF_ORDER)
        self.actions.joint_position.preserve_order = True
        # V2: give sagittal leg joints room to step while retaining smaller
        # offsets for ankles, lateral joints, waist and arms. Patterns are disjoint.
        self.actions.joint_position.scale = {
            ".*_hip_pitch_joint": 0.5,
            ".*_knee_joint": 0.5,
            ".*_hip_roll_joint": 0.12,
            ".*_ankle_roll_joint": 0.15,
            "^(?!.*_(?:hip_pitch|hip_roll|knee|ankle_roll)_joint$).*": 0.25,
        }
        self.actions.joint_position.use_default_offset = True
        for group in (self.observations.policy, self.observations.critic):
            for term in (group.joint_pos_rel, group.joint_vel_rel):
                term.params["asset_cfg"] = SceneEntityCfg(
                    "robot", joint_names=list(HUNTER130_DOF_ORDER), preserve_order=True
                )

        command = self.commands.base_velocity
        command.debug_vis = False
        command.rel_standing_envs = 0.05
        command.rel_heading_envs = 0.0
        command.heading_command = False
        command.ranges = mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.6), lin_vel_y=(-0.15, 0.15), ang_vel_z=(-0.3, 0.3)
        )
        command.limit_ranges = command.ranges.copy()
        # Fixed command ranges for this first training baseline.
        self.curriculum.terrain_levels = None
        self.curriculum.lin_vel_cmd_levels = None
        self.curriculum.ang_vel_cmd_levels = None

        # Avoid applying additive mass noise to every small limb and avoid pushes
        # before establishing a walking baseline. Add domain randomization later.
        self.events.add_base_mass = None
        self.events.push_robot = None
        self.events.base_external_force_torque = None
        self.events.physics_material.params["static_friction_range"] = (0.6, 1.0)
        self.events.physics_material.params["dynamic_friction_range"] = (0.6, 1.0)
        self.events.physics_material.params["restitution_range"] = (0.0, 0.0)
        self.events.reset_robot_joints.params["position_range"] = (0.95, 1.05)
        self.events.reset_robot_joints.params["velocity_range"] = (-0.1, 0.1)
        self.terminations.base_height.params["minimum_height"] = 0.35
        self.terminations.bad_orientation.params["limit_angle"] = 0.8

    def play_mode(self):
        super().play_mode()
        self.scene.num_envs = min(self.scene.num_envs, 16)
        self.events.physics_material = None
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        self.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
