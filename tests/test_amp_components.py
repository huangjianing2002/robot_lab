"""时间边界、质量掩码、共享统计和判别器数值行为测试。"""

import copy

import numpy as np
import pytest
import torch

from hjn_lab.amp.discriminator import (
    AmpDiscriminator,
    AmpDiscriminatorConfig,
    AmpDiscriminatorTrainer,
    SharedFeatureNormalizer,
)
from hjn_lab.amp.reference import SCHEMA_VERSION
from hjn_lab.amp.sampler import MotionTimeSampler
from hjn_lab.assets.robots.hunter130 import HUNTER130_DOF_ORDER


def save_clip(path, valid=None, edges=None, marker=0):
    values = np.zeros((10, 68), dtype=np.float32)
    values[:, 0] = np.arange(10) * 0.1
    values[:, 1] = marker
    values[:, 66] = -1
    valid = np.ones(10, dtype=bool) if valid is None else valid
    edges = np.ones(9, dtype=bool) if edges is None else edges
    np.savez(
        path,
        features=values,
        frame_dt=0.1,
        valid_frames=valid,
        valid_transitions=edges,
        joint_names=np.array(HUNTER130_DOF_ORDER),
        schema_version=np.array(SCHEMA_VERSION),
    )


def test_sampler_interpolates_at_requested_dt_without_crossing_invalid_frames(tmp_path):
    valid = np.ones(10, dtype=bool)
    valid[4] = False
    path = tmp_path / "clip.npz"
    save_clip(path, valid=valid)
    sampler = MotionTimeSampler([path], pair_dt=0.15)
    batch = sampler.sample(2000, generator=torch.Generator().manual_seed(42))
    np.testing.assert_allclose((batch.next_times - batch.times).numpy(), 0.15, atol=1e-12)
    # features[:,0]恰好等于参考时间，因此能独立检查线性插值。
    np.testing.assert_allclose(batch.current[:, 0].numpy(), batch.times.numpy(), atol=1e-7)
    np.testing.assert_allclose(batch.next[:, 0].numpy(), batch.next_times.numpy(), atol=1e-7)
    assert torch.all((batch.next_times <= 0.3 + 1e-12) | (batch.times >= 0.5 - 1e-12))
    torch.testing.assert_close(torch.linalg.vector_norm(batch.current[:, 64:67], dim=-1), torch.ones(2000))
    assert batch.pairs.shape == (2000, 136)


def test_sampler_respects_forbidden_edges_and_clip_boundaries(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    edges = np.ones(9, dtype=bool)
    edges[4] = False
    save_clip(a, edges=edges, marker=10)
    save_clip(b, edges=edges, marker=20)
    sampler = MotionTimeSampler([a, b], pair_dt=0.05)
    batch = sampler.sample(2000, generator=torch.Generator().manual_seed(123))
    expected_marker = 10 + batch.clip_ids * 10
    torch.testing.assert_close(batch.current[:, 1], expected_marker.float())
    torch.testing.assert_close(batch.next[:, 1], expected_marker.float())
    assert batch.times.min() >= 0 and batch.next_times.max() <= 0.9 + 1e-12
    assert torch.all((batch.next_times <= 0.4 + 1e-12) | (batch.times >= 0.5 - 1e-12))
    repeat = sampler.sample(2000, generator=torch.Generator().manual_seed(123))
    torch.testing.assert_close(batch.pairs, repeat.pairs)


def test_sampler_exact_duration_and_unusable_or_bad_schema(tmp_path):
    path = tmp_path / "clip.npz"
    save_clip(path)
    batch = MotionTimeSampler([path], pair_dt=0.9).sample(4)
    torch.testing.assert_close(batch.times, torch.zeros(4, dtype=torch.float64))
    torch.testing.assert_close(batch.next_times, torch.full((4,), 0.9, dtype=torch.float64))
    with pytest.raises(ValueError, match="足够长"):
        MotionTimeSampler([path], pair_dt=1.0)
    with pytest.raises(ValueError, match="正数"):
        MotionTimeSampler([path], pair_dt=float("nan"))
    with np.load(path) as data:
        bad = {k: data[k].copy() for k in data.files}
    bad["joint_names"] = bad["joint_names"][::-1]
    np.savez(path, **bad)
    with pytest.raises(ValueError, match="关节"):
        MotionTimeSampler([path])


def test_shared_normalizer_streaming_matches_batch_statistics():
    generator = torch.Generator().manual_seed(10)
    values = torch.randn(29, 68, generator=generator) * 3 + 2
    normalizer = SharedFeatureNormalizer()
    normalizer.update(values[:7])
    normalizer.update(values[7:])
    torch.testing.assert_close(normalizer.mean, values.double().mean(0))
    torch.testing.assert_close(normalizer.m2 / normalizer.count, values.double().var(0, unbiased=False))
    expected = (values - values.mean(0)) / values.std(0, unbiased=False)
    torch.testing.assert_close(normalizer(values), expected)
    count = normalizer.count.clone()
    normalizer(values)
    torch.testing.assert_close(normalizer.count, count)


def test_discriminator_update_detaches_policy_and_checkpoint_resumes():
    torch.manual_seed(7)
    config = AmpDiscriminatorConfig(hidden_dims=(32, 16))
    trainer = AmpDiscriminatorTrainer(config)
    expert = torch.randn(16, 68)
    policy = (torch.randn(16, 68) + 1).requires_grad_(True)
    metrics = trainer.update(expert, expert + 0.1, policy, policy + 0.1, pair_dt=0.02)
    assert all(np.isfinite(v) for v in metrics.values())
    assert metrics["gradient_penalty"] > 0
    assert policy.grad is None
    reward = trainer.model.style_reward(expert, expert + 0.1)
    assert not reward.requires_grad and torch.all((reward >= 0) & (reward <= 1))
    restored = AmpDiscriminatorTrainer(config)
    restored.load_checkpoint(copy.deepcopy(trainer.checkpoint()))
    torch.testing.assert_close(restored.model.style_reward(expert, expert + 0.1), reward)
    # 恢复后的Adam动量也应产生同样的下一次更新。
    trainer.update(expert, expert, policy, policy, pair_dt=0.02)
    restored.update(expert, expert, policy, policy, pair_dt=0.02)
    for a, b in zip(trainer.model.parameters(), restored.model.parameters(), strict=True):
        torch.testing.assert_close(a, b)
    with pytest.raises(ValueError, match="时间间隔"):
        restored.update(expert, expert, policy, policy, pair_dt=1 / 30)
    with pytest.raises(ValueError, match="配置"):
        AmpDiscriminatorTrainer(AmpDiscriminatorConfig(pair_dt=0.03, hidden_dims=(32, 16))).load_checkpoint(
            trainer.checkpoint()
        )


def test_reward_formula_and_reject_nonfinite_before_statistics_update():
    scores = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
    torch.testing.assert_close(AmpDiscriminator.score_to_reward(scores), torch.tensor([0, 0, 0.75, 1, 0]))
    trainer = AmpDiscriminatorTrainer(AmpDiscriminatorConfig(hidden_dims=(8,)))
    good, bad = torch.zeros(2, 68), torch.full((2, 68), float("nan"))
    with pytest.raises(ValueError, match="非有限"):
        trainer.update(good, good, good, bad, pair_dt=0.02)
    assert trainer.model.normalizer.count == 0
