"""Check the converted 27-DOF Humanoid asset and registered task without GPU simulation."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import gymnasium as gym
from pxr import Usd, UsdPhysics, UsdUtils

import hjn_lab.tasks  # noqa: F401
from hjn_lab.assets.robots.humanoid import (
    HUMANOID_ASSET_DIR,
    HUMANOID_CFG,
    HUMANOID_DOF_ORDER,
    HUMANOID_URDF_PATH,
    HUMANOID_USD_PATH,
)
from hjn_lab.tasks.locomotion.config.humanoid.agents.rsl_rl_ppo_cfg import HumanoidFlatPPORunnerCfg
from hjn_lab.tasks.locomotion.config.humanoid.velocity_env_cfg import HumanoidFlatEnvCfg


def test_humanoid_model_and_actuator_coverage():
    assert len(HUMANOID_DOF_ORDER) == 27
    assert set(HUMANOID_CFG.init_state.joint_pos) == set(HUMANOID_DOF_ORDER)

    coverage = {name: 0 for name in HUMANOID_DOF_ORDER}
    for cfg in HUMANOID_CFG.actuators.values():
        assert cfg.effort_limit_sim is None and cfg.velocity_limit_sim is None
        for name in coverage:
            coverage[name] += int(any(re.fullmatch(p, name) for p in cfg.joint_names_expr))
    assert all(count == 1 for count in coverage.values())

    robot = ET.parse(HUMANOID_URDF_PATH).getroot()
    joints = {j.get("name"): j for j in robot.findall("joint") if j.get("type") != "fixed"}
    assert set(joints) == set(HUMANOID_DOF_ORDER)

    factor = HUMANOID_CFG.soft_joint_pos_limit_factor
    for name, joint in joints.items():
        lo = float(joint.find("limit").get("lower"))
        hi = float(joint.find("limit").get("upper"))
        mid, span = 0.5 * (lo + hi), hi - lo
        soft_lo, soft_hi = mid - 0.5 * factor * span, mid + 0.5 * factor * span
        assert soft_lo <= HUMANOID_CFG.init_state.joint_pos[name] <= soft_hi, name

    if (HUMANOID_URDF_PATH.parent / "meshes").is_dir():
        for mesh in robot.iter("mesh"):
            path = HUMANOID_URDF_PATH.parent / mesh.get("filename")
            assert path.is_file()
            with path.open("rb") as stream:
                assert not stream.read(64).startswith(b"version https://git-lfs.github.com/spec/")

    layers, assets, missing = UsdUtils.ComputeAllDependencies(str(HUMANOID_USD_PATH))
    assert not missing
    assert all(Path(layer.realPath).is_relative_to(HUMANOID_ASSET_DIR) for layer in layers)
    assert all(Path(str(asset)).is_relative_to(HUMANOID_ASSET_DIR) for asset in assets)
    for layer in layers:
        with Path(layer.realPath).open("rb") as stream:
            assert not stream.read(64).startswith(b"version https://git-lfs.github.com/spec/")

    stage = Usd.Stage.Open(str(HUMANOID_USD_PATH))
    actual = {prim.GetName() for prim in stage.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)}
    assert actual == set(HUMANOID_DOF_ORDER)


def test_humanoid_training_task_and_joint_order():
    spec = gym.spec("HJN-Velocity-Humanoid")
    assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    assert spec.kwargs["env_cfg_entry_point"].endswith(":HumanoidFlatEnvCfg")
    assert spec.kwargs["rsl_rl_cfg_entry_point"].endswith(":HumanoidFlatPPORunnerCfg")

    cfg = HumanoidFlatEnvCfg()
    assert cfg.scene.terrain.terrain_type == "plane"
    assert cfg.scene.height_scanner is None
    assert cfg.actions.joint_position.joint_names == list(HUMANOID_DOF_ORDER)
    assert cfg.actions.joint_position.preserve_order

    for name in HUMANOID_DOF_ORDER:
        matches = [p for p in cfg.actions.joint_position.scale if re.fullmatch(p, name)]
        assert len(matches) == 1, (name, matches)

    for group in (cfg.observations.policy, cfg.observations.critic):
        for term in (group.joint_pos_rel, group.joint_vel_rel):
            entity = term.params["asset_cfg"]
            assert entity.joint_names == list(HUMANOID_DOF_ORDER)
            assert entity.preserve_order

    ppo = HumanoidFlatPPORunnerCfg()
    assert ppo.clip_actions == 1.0
    assert ppo.experiment_name == "humanoid_flat"
    assert ppo.obs_groups == {"actor": ["policy"], "critic": ["critic"]}

    cfg.play_mode()
    assert not cfg.observations.policy.enable_corruption
    assert cfg.events.physics_material is None
