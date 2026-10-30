"""Validate the reduced task package without launching GPU simulation."""

from pathlib import Path

import gymnasium as gym
from pxr import Usd, UsdPhysics

import z_lab.tasks  # noqa: F401
from z_lab.assets.robots.g1 import G1_DOF_ORDER
from z_lab.tasks.locomotion.config.g1.velocity_env_cfg import UnitreeG1VelocityEnvCfg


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
    assert model_path.is_relative_to(project / "src/z_lab/assets/data/models/g1")
    stage = Usd.Stage.Open(str(model_path))
    assert stage is not None
    # All four USD composition layers must be present in the copied project.
    layers = stage.GetUsedLayers()
    local_layers = [layer for layer in layers if not layer.anonymous]
    assert len(local_layers) == 4
    assert all(Path(layer.realPath).is_relative_to(project) for layer in local_layers)
    joint_names = {
        prim.GetName() for prim in stage.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)
    }
    assert set(G1_DOF_ORDER) <= joint_names
