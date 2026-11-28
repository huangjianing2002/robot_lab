"""AMP/PPO接入中容易出错的回合边界、奖励和持久化测试。"""

from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
from rsl_rl.algorithms import PPO

import hjn_lab.tasks  # noqa: F401
from hjn_lab.amp.environment import Hunter130AmpEnv
from hjn_lab.amp.ppo import AmpPPO
from hjn_lab.amp.replay import AmpReplayBuffer
from hjn_lab.tasks.locomotion.config.hunter130.agents.rsl_rl_amp_cfg import Hunter130AmpRunnerCfg
from hjn_lab.tasks.locomotion.config.hunter130.agents.rsl_rl_ppo_cfg import Hunter130FlatPPORunnerCfg


def test_replay_wrap_and_restore_continues_at_same_position():
    buffer = AmpReplayBuffer(4, "cpu")
    first = torch.arange(3).float()[:, None].expand(3, 68)
    buffer.add(first, first + 100)
    buffer.add(first + 3, first + 103)
    assert buffer.size == 4 and buffer.position == 2
    assert set(buffer.current[:, 0].tolist()) == {2, 3, 4, 5}
    restored = AmpReplayBuffer(4, "cpu")
    restored.load_state_dict(buffer.state_dict())
    buffer.add(first[:1] + 6, first[:1] + 106)
    restored.add(first[:1] + 6, first[:1] + 106)
    torch.testing.assert_close(buffer.current, restored.current)
    sampled, following = restored.sample(100, torch.Generator().manual_seed(1))
    torch.testing.assert_close(following - sampled, torch.full((100, 68), 100.0))


def test_amp_step_captures_before_reset_and_next_step_starts_after_reset(monkeypatch):
    # 只替代底层物理步进；实际测试我们子类捕获、替代和下一步起点的逻辑。
    class FakeEnv(Hunter130AmpEnv):
        @property
        def num_envs(self):
            return 2

        @property
        def device(self):
            return "cpu"

        @property
        def step_dt(self):
            return 0.02

        def amp_features(self):
            return self.state.clone()

    env = object.__new__(FakeEnv)
    env.state = torch.zeros(2, 68)

    def reset(base, ids):
        base.state[ids] = 100

    def step(base, actions):
        base.state += 1
        base._reset_idx(torch.tensor([0]))
        return {}, torch.zeros(2), torch.tensor([True, False]), torch.zeros(2, dtype=torch.bool), {}

    monkeypatch.setattr("isaaclab.envs.ManagerBasedRLEnv._reset_idx", reset)
    monkeypatch.setattr("isaaclab.envs.ManagerBasedRLEnv.step", step)
    _, _, _, _, extras = env.step(None)
    pair = extras["amp_transition"]
    torch.testing.assert_close(pair["current"], torch.zeros(2, 68))
    torch.testing.assert_close(pair["next"], torch.ones(2, 68))
    assert env.state[0, 0] == 100
    _, _, _, _, second = env.step(None)
    assert second["amp_transition"]["current"][0, 0] == 100


def test_reward_mixing_uses_actual_terminal_pair_and_rejects_missing_capture(monkeypatch):
    algorithm = object.__new__(AmpPPO)
    algorithm.device = "cpu"
    algorithm.pair_dt, algorithm.task_weight, algorithm.style_weight = 0.02, 1.0, 5.0
    algorithm.terminal_pairs = 0
    algorithm.replay = AmpReplayBuffer(8, "cpu")
    algorithm.amp_trainer = SimpleNamespace(
        model=SimpleNamespace(
            normalizer=SimpleNamespace(count=torch.tensor(1)), style_reward=lambda a, b: torch.full((len(a),), 0.4)
        )
    )
    recorded = {}

    def parent(self, obs, rewards, dones, extras):
        recorded["reward"] = rewards.clone()

    monkeypatch.setattr(PPO, "process_env_step", parent)
    pair = {
        "current": torch.zeros(2, 68),
        "next": torch.ones(2, 68),
        "pair_dt": 0.02,
        "terminal_captured": torch.tensor([True, False]),
    }
    rewards = torch.tensor([-2.0, 0.1])
    extras = {"amp_transition": pair}
    algorithm.process_env_step(None, rewards, torch.tensor([1, 0]), extras)
    torch.testing.assert_close(recorded["reward"], torch.tensor([-1.96, 0.14]))
    torch.testing.assert_close(algorithm.replay.next[:2], torch.ones(2, 68))
    pair["terminal_captured"][0] = False
    with pytest.raises(ValueError, match="末状态"):
        algorithm.process_env_step(None, rewards, torch.tensor([1, 0]), extras)


def test_amp_registration_keeps_original_ppo_configuration():
    amp = Hunter130AmpRunnerCfg()
    baseline = Hunter130FlatPPORunnerCfg()
    assert gym.spec("HJN-AMP-Hunter130").entry_point == "hjn_lab.amp.environment:Hunter130AmpEnv"
    assert gym.spec("HJN-Velocity-Hunter130").entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    assert baseline.algorithm.class_name == "PPO"
    assert amp.algorithm.class_name == "hjn_lab.amp.ppo:AmpPPO"
    assert amp.experiment_name == "hunter130_amp"
    for key, value in baseline.algorithm.to_dict().items():
        if key != "class_name":
            assert amp.algorithm.to_dict()[key] == value
