"""Validate the Hunter130 articulation and actuator settings on GPU without training."""

import re

import torch

from isaaclab.app import launch_simulation
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import GroundPlaneCfg, SimulationCfg, SimulationContext
from isaaclab.utils import configclass, instantiate

from hjn_lab.assets.robots.hunter130 import HUNTER130_CFG, HUNTER130_DOF_ORDER
from hjn_lab.tasks.locomotion.mdp.physics import SimplePhysicsCfg


@configclass
class Hunter130CheckSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=GroundPlaneCfg())
    robot = HUNTER130_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


def _expected(name, attribute):
    matches = [
        cfg
        for cfg in HUNTER130_CFG.actuators.values()
        if any(re.fullmatch(pattern, name) for pattern in cfg.joint_names_expr)
    ]
    assert len(matches) == 1, name
    value = getattr(matches[0], attribute)
    if isinstance(value, dict):
        found = [v for pattern, v in value.items() if re.fullmatch(pattern, name)]
        assert len(found) == 1, (name, attribute)
        return found[0]
    return value


def main():
    cfg = SimulationCfg(dt=0.005, physics=SimplePhysicsCfg().default)
    with launch_simulation(cfg, {"visualizer": "none"}):
        sim = SimulationContext(cfg)
        scene = instantiate(Hunter130CheckSceneCfg(num_envs=1, env_spacing=2.5))
        sim.reset()
        robot = scene["robot"]
        assert robot.num_joints == 23
        assert set(robot.joint_names) == set(HUNTER130_DOF_ORDER)
        fields = {
            "stiffness": robot.data.joint_stiffness.torch,
            "damping": robot.data.joint_damping.torch,
            "joint_effort_limit": robot.data.joint_effort_limits.torch,
            "joint_velocity_limit": robot.data.joint_vel_limits.torch,
        }
        for attribute, actual in fields.items():
            expected = torch.tensor([_expected(name, attribute) for name in robot.joint_names], device=robot.device)
            torch.testing.assert_close(actual[0], expected)
        target = robot.data.default_joint_pos.torch.clone()
        for _ in range(100):
            robot.actuators.target_command.set_position_index(value=target)
            scene.write_data_to_sim()
            sim.step()
            scene.update(cfg.dt)
            assert torch.isfinite(robot.data.joint_pos.torch).all()
            assert torch.isfinite(robot.data.root_link_pose_w.torch).all()
            assert torch.isfinite(robot.data.root_com_vel_w.torch).all()
        print("PASS: 23 DOF, exact runtime PD/effort/velocity settings, 100 finite GPU simulation steps.")
        print("This checks asset/control integration, not learned standing or walking.")
        sim.stop()
        sim.clear_instance()


if __name__ == "__main__":
    main()
