"""Validate the reduced task package without launching GPU simulation."""

from pathlib import Path

import gymnasium as gym
from pxr import Usd, UsdPhysics

import hjn_lab.tasks  # noqa: F401
from hjn_lab.assets.robots.g1 import G1_DOF_ORDER
from hjn_lab.tasks.locomotion.config.g1.velocity_env_cfg import UnitreeG1VelocityEnvCfg


def test_only_g1_task_is_registered():
    task_ids = {name for name in gym.registry if name.startswith("ZLab-")}
    assert task_ids == {"ZLab-Velocity-Unitree-G1"}
    spec = gym.spec("ZLab-Velocity-Unitree-G1")
    assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"


def test_flat_ground_and_local_robot_model():
    cfg = UnitreeG1VelocityEnvCfg()
    assert cfg.scene.terrain.terrain_type == "plane"
    assert cfg.curriculum.terrain_levels is None
    assert len(G1_DOF_ORDER) == 29
    assert cfg.actions.joint_position.joint_names == list(G1_DOF_ORDER)
    project = Path(__file__).resolve().parents[1]
    model_path = Path(cfg.scene.robot.spawn.usd_path).resolve()
    assert model_path.is_relative_to(project / "src/hjn_lab/assets/data/models/g1")
    stage = Usd.Stage.Open(str(model_path))
    assert stage is not None
    # All four USD composition layers must be present in the copied project.
    layers = stage.GetUsedLayers()
    local_layers = [layer for layer in layers if not layer.anonymous]
    assert len(local_layers) == 4
    assert all(Path(layer.realPath).is_relative_to(project) for layer in local_layers)
    joint_names = {prim.GetName() for prim in stage.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)}
    assert set(G1_DOF_ORDER) <= joint_names


def test_hunter130_training_task_and_joint_order():
    from hjn_lab.assets.robots.hunter130 import HUNTER130_DOF_ORDER
    from hjn_lab.tasks.locomotion.config.hunter130.agents.rsl_rl_ppo_cfg import Hunter130FlatPPORunnerCfg
    from hjn_lab.tasks.locomotion.config.hunter130.velocity_env_cfg import Hunter130FlatEnvCfg

    spec = gym.spec("HJN-Velocity-Hunter130")
    assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    assert spec.kwargs["env_cfg_entry_point"].endswith(":Hunter130FlatEnvCfg")
    assert spec.kwargs["rsl_rl_cfg_entry_point"].endswith(":Hunter130FlatPPORunnerCfg")
    cfg = Hunter130FlatEnvCfg()
    assert cfg.scene.terrain.terrain_type == "plane"
    assert cfg.scene.height_scanner is None
    assert cfg.actions.joint_position.joint_names == list(HUNTER130_DOF_ORDER)
    assert cfg.actions.joint_position.preserve_order
    for group in (cfg.observations.policy, cfg.observations.critic):
        for term in (group.joint_pos_rel, group.joint_vel_rel):
            entity = term.params["asset_cfg"]
            assert entity.joint_names == list(HUNTER130_DOF_ORDER)
            assert entity.preserve_order
    assert cfg.curriculum.terrain_levels is None
    assert cfg.events.add_base_mass is None
    assert cfg.events.push_robot is None
    ppo = Hunter130FlatPPORunnerCfg()
    assert ppo.clip_actions == 1.0
    assert ppo.experiment_name == "hunter130_flat"
    assert ppo.obs_groups == {"actor": ["policy"], "critic": ["critic"]}
    # New robot-specific settings must not mutate the existing G1 config.
    g1 = UnitreeG1VelocityEnvCfg()
    assert g1.scene.height_scanner is not None
    assert g1.events.push_robot is not None
    cfg.play_mode()
    assert not cfg.observations.policy.enable_corruption
    assert cfg.events.physics_material is None
