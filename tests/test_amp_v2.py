"""检查V2与旧任务隔离，以及半速参考的时间/速度一致性。"""

import numpy as np
import torch

from hjn_lab.amp.sampler import MotionTimeSampler
from hjn_lab.tasks.locomotion.config.hunter130.agents.rsl_rl_amp_v2_slow_cfg import (
    Hunter130AmpRunnerCfg,
    Hunter130AmpV2RunnerCfg,
)
from hjn_lab.tasks.locomotion.config.hunter130.amp_v2_slow_env_cfg import Hunter130AmpEnvCfg, Hunter130AmpV2EnvCfg


def test_v2_configuration_does_not_mutate_v1():
    before = Hunter130AmpRunnerCfg().to_dict()
    v2 = Hunter130AmpV2RunnerCfg()
    assert Hunter130AmpRunnerCfg().to_dict() == before
    assert v2.actor.distribution_cfg.std_range == (0.05, 0.6)
    env = Hunter130AmpV2EnvCfg()
    old = Hunter130AmpEnvCfg()
    assert old.actions.joint_position.use_default_offset
    assert old.rewards.alternating_contacts is not None
    assert old.observations.policy.gait_phase is not None
    assert old.commands.base_velocity.ranges.lin_vel_x == (0.0, 0.6)
    assert env.rewards.alternating_contacts is None
    assert env.actions.joint_position.offset["left_elbow_joint"] < -0.5
    assert set(env.actions.joint_position.scale) == set(env.actions.joint_position.joint_names)


def test_retiming_preserves_poses_and_scales_all_velocities():
    old = Hunter130AmpRunnerCfg().algorithm.amp["reference_files"]
    new = Hunter130AmpV2RunnerCfg().algorithm.amp["reference_files"]
    for source, target in zip(old, new, strict=True):
        with np.load(source) as a, np.load(target) as b:
            assert float(b["frame_dt"]) == 2 * float(a["frame_dt"])
            for key in ("joint_positions", "root_positions", "root_quaternions_xyzw", "valid_transitions"):
                np.testing.assert_array_equal(a[key], b[key])
            np.testing.assert_allclose(b["joint_velocities"], a["joint_velocities"] * 0.5)
            expected = a["features"].copy()
            expected[:, 23:46] *= 0.5
            expected[:, 58:64] *= 0.5
            np.testing.assert_array_equal(expected, b["features"])
    sampler = MotionTimeSampler(new, pair_dt=0.02)
    pairs = sampler.sample(256)
    torch.testing.assert_close(pairs.next_times - pairs.times, torch.full_like(pairs.times, 0.02))
    assert torch.isfinite(pairs.pairs).all()


def test_current_v2_original_speed_and_mirrored_leg_targets():
    from hjn_lab.tasks.locomotion.config.hunter130.agents.rsl_rl_amp_cfg import Hunter130AmpV2RunnerCfg as CurrentRunner
    from hjn_lab.tasks.locomotion.config.hunter130.amp_env_cfg import Hunter130AmpV2EnvCfg as CurrentEnv

    cfg = CurrentEnv()
    assert cfg.commands.base_velocity.ranges.lin_vel_x == (0.0, 0.6)
    assert cfg.commands.base_velocity.ranges.lin_vel_y == (-0.15, 0.15)
    assert cfg.commands.base_velocity.ranges.ang_vel_z == (-0.3, 0.3)
    ranges = cfg.actions.joint_position.clip
    for suffix, sign in (
        ("hip_pitch", 1),
        ("hip_roll", -1),
        ("hip_yaw", -1),
        ("knee", 1),
        ("ankle_pitch", 1),
        ("ankle_roll", -1),
    ):
        np.testing.assert_allclose(
            ranges[f"left_{suffix}_joint"], sorted(sign * np.array(ranges[f"right_{suffix}_joint"]))
        )
    assert cfg.actions.joint_position.offset["left_hip_yaw_joint"] == 0
    assert cfg.actions.joint_position.offset["right_hip_yaw_joint"] == 0
    for source, target in zip(
        Hunter130AmpRunnerCfg().algorithm.amp["reference_files"],
        CurrentRunner().algorithm.amp["reference_files"],
        strict=True,
    ):
        with np.load(source) as a, np.load(target) as b:
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])
