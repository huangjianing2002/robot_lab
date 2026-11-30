"""Humanoid (27-DOF) 76维 AMP 特征、组件、任务注册与对称动作范围单元测试。"""

import copy
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from rsl_rl.algorithms import PPO
from scipy.spatial.transform import Rotation

from isaaclab.managers import SceneEntityCfg

import hjn_lab.tasks  # noqa: F401
from hjn_lab.amp.discriminator import AmpDiscriminatorConfig, AmpDiscriminatorTrainer
from hjn_lab.amp.observations import compute_amp_features
from hjn_lab.amp.ppo import AmpPPO, _resolve_feature_indices
from hjn_lab.amp.reference import HUMANOID_AMP_SCHEMA_VERSION, make_feature_slices, make_features
from hjn_lab.amp.replay import AmpReplayBuffer
from hjn_lab.amp.sampler import MotionTimeSampler
from hjn_lab.assets.robots.humanoid import HUMANOID_DOF_ORDER
from hjn_lab.tasks.locomotion.config.humanoid.agents.rsl_rl_amp_cfg import HumanoidAmpRunnerCfg
from hjn_lab.tasks.locomotion.config.humanoid.agents.rsl_rl_ppo_cfg import HumanoidFlatPPORunnerCfg
from hjn_lab.tasks.locomotion.config.humanoid.amp_env_cfg import HumanoidAmpEnvCfg
from hjn_lab.tasks.locomotion.config.humanoid.velocity_env_cfg import HumanoidFlatEnvCfg
from hjn_lab.tasks.locomotion.mdp.rewards import (
    both_feet_airborne,
    default_pose_standing_l2,
    feet_both_contact_standing,
    feet_impact_force,
    feet_stumble,
    hip_roll_inward_walking_l2,
)


def test_humanoid_76dim_observation_matches_independent_numpy():
    rng = np.random.default_rng(7)
    n, dof = 4, len(HUMANOID_DOF_ORDER)
    root_rot = Rotation.random(n, random_state=rng)
    local_rot = Rotation.random(n * 4, random_state=rng)
    root = rng.normal(size=(n, 3))
    local_bodies = rng.normal(size=(n, 4, 3))
    offsets = rng.normal(size=(4, 3)) / 10
    body_world = np.stack([r.apply(p) for r, p in zip(root_rot, local_bodies, strict=True)]) + root[:, None, :]
    root_rep = Rotation.from_quat(np.repeat(root_rot.as_quat(), 4, axis=0))
    body_quats = (root_rep * local_rot).as_quat().reshape(n, 4, 4)
    local_points = local_bodies + local_rot.apply(np.tile(offsets, (n, 1))).reshape(n, 4, 3)
    linear, angular = rng.normal(size=(2, n, 3))
    joints, dq = rng.normal(size=(2, n, dof))
    floor = np.array([0.0, 0.2, -0.1, 0.5])

    expected = make_features(
        joints,
        dq,
        local_points[:, :2],
        local_points[:, 2:],
        linear,
        angular,
        root_rot.inv().apply(np.tile([0, 0, -1], (n, 1))),
        root[:, 2] - floor,
    )
    assert expected.shape == (n, 76)
    slices = make_feature_slices(dof)
    assert slices["projected_gravity_body"] == [72, 75]
    assert slices["root_height_above_floor"] == [75, 76]

    def t(a):
        return torch.tensor(a, dtype=torch.float32)

    observed = compute_amp_features(
        t(joints),
        t(dq),
        t(root),
        t(root_rot.as_quat()),
        t(root_rot.apply(linear)),
        t(root_rot.apply(angular)),
        t(body_world),
        t(body_quats),
        t(offsets),
        t(floor),
    )
    assert observed.shape == (n, 76)
    np.testing.assert_allclose(observed.numpy(), expected, atol=2e-6)


def test_humanoid_amp_sampler_discriminator_and_replay_76dim():
    runner = HumanoidAmpRunnerCfg()
    ref_files = runner.algorithm.amp["reference_files"]
    sampler = MotionTimeSampler(
        ref_files,
        pair_dt=0.02,
        joint_names=HUMANOID_DOF_ORDER,
        schema_version=HUMANOID_AMP_SCHEMA_VERSION,
    )
    assert sampler.feature_dim == 76
    batch = sampler.sample(64, generator=torch.Generator().manual_seed(42))
    assert batch.current.shape == (64, 76)
    assert batch.pairs.shape == (64, 152)
    torch.testing.assert_close(torch.linalg.vector_norm(batch.current[:, 72:75], dim=-1), torch.ones(64))

    replay = AmpReplayBuffer(128, "cpu", feature_dim=76)
    replay.add(batch.current, batch.next)
    assert replay.size == 64
    restored_replay = AmpReplayBuffer(128, "cpu", feature_dim=76)
    restored_replay.load_state_dict(replay.state_dict())
    assert restored_replay.size == 64

    cfg = AmpDiscriminatorConfig(hidden_dims=(32, 16))
    trainer = AmpDiscriminatorTrainer(cfg, feature_dim=76, schema_version=HUMANOID_AMP_SCHEMA_VERSION)
    metrics = trainer.update(batch.current, batch.next, batch.current + 0.05, batch.next + 0.05, pair_dt=0.02)
    assert all(np.isfinite(v) for v in metrics.values())
    restored = AmpDiscriminatorTrainer(cfg, feature_dim=76, schema_version=HUMANOID_AMP_SCHEMA_VERSION)
    restored.load_checkpoint(copy.deepcopy(trainer.checkpoint()))
    with pytest.raises(ValueError, match="版本"):
        AmpDiscriminatorTrainer(cfg, feature_dim=68).load_checkpoint(trainer.checkpoint())


def test_humanoid_amp_registration_adaptive_gait_and_sim2real_cfg():
    spec = gym.spec("HJN-AMP-Humanoid")
    assert spec.entry_point == "hjn_lab.amp.environment:HumanoidAmpEnv"
    assert spec.kwargs["env_cfg_entry_point"].endswith(":HumanoidAmpEnvCfg")
    assert spec.kwargs["rsl_rl_cfg_entry_point"].endswith(":HumanoidAmpRunnerCfg")
    assert gym.spec("HJN-Velocity-Humanoid").entry_point == "isaaclab.envs:ManagerBasedRLEnv"

    env_cfg = HumanoidAmpEnvCfg()
    flat_cfg = HumanoidFlatEnvCfg()
    assert flat_cfg.observations.policy.gait_phase is not None
    assert flat_cfg.actions.joint_position.use_default_offset
    assert not hasattr(env_cfg.observations.policy, "gait_phase")
    assert env_cfg.observations.critic.adaptive_gait is not None
    assert env_cfg.observations.critic.feet_contact is not None
    assert env_cfg.scene.num_envs == 4096
    assert env_cfg.scene.contact_forces.history_length == env_cfg.decimation
    assert env_cfg.actions.joint_position.use_default_offset
    assert env_cfg.actions.joint_position.scale == {
        ".*_wrist_.*_joint": 0.05,
        "^(?!.*_wrist_.*_joint$).*": 0.25,
    }
    assert env_cfg.actions.joint_position.clip is None

    # Sim2Real 域随机化、全向指令、20% 站立与非脚碰地终止
    assert env_cfg.commands.base_velocity.ranges.lin_vel_x[0] < 0.0
    assert env_cfg.commands.base_velocity.ranges.lin_vel_x[1] >= 1.0
    assert env_cfg.commands.base_velocity.rel_standing_envs == pytest.approx(0.2)
    assert env_cfg.events.add_base_mass is not None
    assert env_cfg.events.push_robot is not None
    assert env_cfg.terminations.illegal_contact is not None
    assert env_cfg.rewards.both_feet_airborne is not None
    assert env_cfg.rewards.hip_roll_inward is not None
    assert env_cfg.rewards.default_pose_standing is not None
    assert not hasattr(env_cfg.rewards, "adaptive_swing_clearance")

    env_cfg.play_mode()
    assert env_cfg.events.add_base_mass is None
    assert env_cfg.events.push_robot is None
    assert env_cfg.events.reset_base.params["velocity_range"]["x"] == (0.0, 0.0)

    amp_runner = HumanoidAmpRunnerCfg()
    ppo_runner = HumanoidFlatPPORunnerCfg()
    assert ppo_runner.algorithm.class_name == "PPO"
    assert amp_runner.algorithm.class_name == "hjn_lab.amp.ppo:AmpPPO"
    assert amp_runner.experiment_name == "humanoid_amp"
    assert amp_runner.clip_actions == 100.0
    assert amp_runner.actor.hidden_dims == [512, 256, 128]
    assert amp_runner.critic.hidden_dims == [512, 256, 128]
    assert amp_runner.algorithm.entropy_coef == pytest.approx(0.0015)
    assert amp_runner.algorithm.amp["schema_version"] == HUMANOID_AMP_SCHEMA_VERSION
    assert amp_runner.algorithm.amp["joint_names"] == list(HUMANOID_DOF_ORDER)
    assert amp_runner.algorithm.amp["style_weight"] == pytest.approx(6.0)
    assert amp_runner.algorithm.amp["exclude_feature_groups"] == ["root_linear_velocity_body"]
    assert len(amp_runner.algorithm.amp["exclude_joint_names"]) == 4
    assert amp_runner.algorithm.amp["style_active_gate"] is True


def test_discriminator_head_weight_decay_and_feature_exclusion_and_active_gate(monkeypatch):
    wrists = (
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
    )
    indices = _resolve_feature_indices(HUMANOID_DOF_ORDER, ("root_linear_velocity_body",), wrists)
    assert len(indices) == 65
    slices = make_feature_slices(27)
    excluded = set(range(*slices["root_linear_velocity_body"]))
    for w in wrists:
        j = HUMANOID_DOF_ORDER.index(w)
        excluded.update((j, 27 + j))
    assert excluded.isdisjoint(set(indices.tolist()))

    cfg = AmpDiscriminatorConfig(
        hidden_dims=(64, 32),
        learning_rate=5e-5,
        gradient_penalty=10.0,
        weight_decay=1e-3,
        head_weight_decay=1e-1,
        input_noise_std=0.05,
    )
    trainer = AmpDiscriminatorTrainer(cfg, feature_dim=65, schema_version=HUMANOID_AMP_SCHEMA_VERSION)
    assert len(trainer.optimizer.param_groups) == 2
    assert trainer.optimizer.param_groups[0]["weight_decay"] == pytest.approx(1e-3)
    assert trainer.optimizer.param_groups[1]["weight_decay"] == pytest.approx(1e-1)
    exp = torch.randn(16, 65)
    pol = torch.randn(16, 65)
    metrics = trainer.update(exp, exp + 0.1, pol, pol + 0.1, pair_dt=0.02)
    assert all(np.isfinite(v) for v in metrics.values())
    # style_reward 推理时应为确定性无噪声结果
    torch.testing.assert_close(trainer.model.style_reward(exp, exp + 0.1), trainer.model.style_reward(exp, exp + 0.1))
    restored = AmpDiscriminatorTrainer(cfg, feature_dim=65, schema_version=HUMANOID_AMP_SCHEMA_VERSION)
    restored.load_checkpoint(copy.deepcopy(trainer.checkpoint()))

    # 验证 style_active_gate 只给前进/转向行走加风格分且仅将其写入 replay
    algorithm = object.__new__(AmpPPO)
    algorithm.device = "cpu"
    algorithm.pair_dt, algorithm.task_weight, algorithm.style_weight = 0.02, 1.0, 6.0
    algorithm.feature_indices = indices
    algorithm.style_active_gate = True
    algorithm.terminal_pairs = 0
    algorithm.replay = AmpReplayBuffer(16, "cpu", feature_dim=65)
    algorithm.amp_trainer = SimpleNamespace(
        model=SimpleNamespace(
            normalizer=SimpleNamespace(count=torch.tensor(1)),
            style_reward=lambda a, b: torch.full((len(a),), 0.5),
        )
    )
    recorded = {}
    monkeypatch.setattr(PPO, "process_env_step", lambda self, o, r, d, e: recorded.setdefault("reward", r.clone()))
    pair = {
        "current": torch.zeros(3, 76),
        "next": torch.ones(3, 76),
        "pair_dt": 0.02,
        "terminal_captured": torch.tensor([False, False, False]),
        "amp_active_mask": torch.tensor([True, False, True]),
    }
    rewards = torch.tensor([0.1, 0.2, 0.3])
    algorithm.process_env_step(None, rewards, torch.zeros(3), {"amp_transition": pair})
    # env 0/2 活跃: + 6.0 * 0.02 * 0.5 = +0.06；env 1 站立/后退: +0.0
    torch.testing.assert_close(recorded["reward"], torch.tensor([0.16, 0.20, 0.36]))
    assert algorithm.replay.size == 2


def test_sim2real_anti_hopping_standing_and_hardware_rewards():
    # env 0: 双脚离地(蹦跳); env 1: 单脚支撑(正常迈步); env 2: 双脚着地(站立)
    normal_hist = torch.zeros(3, 4, 2, 3)
    normal_hist[1, :, 0, 2] = 300.0
    normal_hist[2, :, 0, 2] = 150.0
    normal_hist[2, :, 1, 2] = 150.0
    total_forces = torch.zeros(3, 2, 3)
    total_forces[0, 0, :] = torch.tensor([60.0, 0.0, 5.0])  # 水平力 > 5*垂直力 -> 绊脚
    total_forces[1, 0, 2] = 520.0  # > 420 N -> 重跺脚
    normal_now = torch.zeros(3, 2, 3)
    normal_now[1, 0, 2] = 520.0
    sensor = SimpleNamespace(
        data=SimpleNamespace(
            net_normal_forces_w_history=SimpleNamespace(torch=normal_hist),
            net_normal_forces_w=SimpleNamespace(torch=normal_now),
            net_forces_w=SimpleNamespace(torch=total_forces),
        )
    )
    q = torch.tensor([[-0.13, 0.13], [0.10, -0.10], [-0.13, 0.13]])
    q_default = torch.zeros_like(q)
    robot = SimpleNamespace(
        data=SimpleNamespace(
            joint_pos=SimpleNamespace(torch=q),
            default_joint_pos=SimpleNamespace(torch=q_default),
        )
    )
    cmds = torch.tensor([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    env = SimpleNamespace(
        scene=SimpleNamespace(sensors={"contact_forces": sensor}, __getitem__=lambda s, k: robot),
        command_manager=SimpleNamespace(get_command=lambda name: cmds),
    )

    # 简化的 scene 字典访问支持
    class _Scene(dict):
        def __init__(self, r, s):
            super().__init__(robot=r)
            self.sensors = {"contact_forces": s}

    env.scene = _Scene(robot, sensor)
    foot_sensor = SceneEntityCfg("contact_forces", body_ids=[0, 1])
    hip_cfg = SceneEntityCfg("robot", joint_ids=[0, 1])

    torch.testing.assert_close(both_feet_airborne(env, foot_sensor), torch.tensor([1.0, 0.0, 0.0]))
    torch.testing.assert_close(feet_both_contact_standing(env, foot_sensor), torch.tensor([0.0, 0.0, 0.0]))
    # 如果 env 2 站立时抬起一只脚，则应被惩罚
    normal_hist[2, :, 1, 2] = 0.0
    torch.testing.assert_close(feet_both_contact_standing(env, foot_sensor), torch.tensor([0.0, 0.0, 1.0]))
    torch.testing.assert_close(feet_impact_force(env, foot_sensor, threshold=420.0), torch.tensor([0.0, 100.0, 0.0]))
    torch.testing.assert_close(feet_stumble(env, foot_sensor), torch.tensor([1.0, 0.0, 0.0]))
    # env 0 行走且双侧内收 0.13 (> 0.03 margin) -> 2 * 0.1^2 = 0.02；env 1 外展 -> 0；env 2 站立 -> 0
    torch.testing.assert_close(
        hip_roll_inward_walking_l2(env, hip_cfg, margin=0.03), torch.tensor([0.02, 0.0, 0.0]), atol=1e-6, rtol=1e-5
    )
    # default_pose_standing_l2 仅在 env 2（站立）生效
    torch.testing.assert_close(
        default_pose_standing_l2(env, hip_cfg), torch.tensor([0.0, 0.0, 2 * 0.13**2]), atol=1e-6, rtol=1e-5
    )
