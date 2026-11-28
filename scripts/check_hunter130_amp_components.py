"""第三步：独立采样器/判别器数值验证，不启动PPO或机器人训练。

正样本为已有Hunter130参考帧对；负样本是人为扰动，仅检查学习与存档链路。
这些负样本不是实际策略动作，分离成功不等于行走质量或泛化能力验证。
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from hjn_lab.amp.discriminator import AmpDiscriminatorConfig, AmpDiscriminatorTrainer
from hjn_lab.amp.sampler import MotionTimeSampler
from hjn_lab.assets import HJN_LAB_ASSETS_DIR


def artificial_negative(current, following):
    """构造容易识别的数值负样本；后续正式训练必须替换为真实策略帧对。"""
    first, second = current.clone(), following.clone()
    for values in (first, second):
        values[:, 0] += 0.8
        values[:, 3] += 0.6
        values[:, 23:46] *= -1
    return first, second


@torch.no_grad()
def evaluate(model, expert, policy):
    real_score = model(expert.current, expert.next)
    fake_score = model(*policy)
    real_reward = model.style_reward(expert.current, expert.next)
    fake_reward = model.style_reward(*policy)
    return {
        "expert_score": float(real_score.mean()),
        "artificial_negative_score": float(fake_score.mean()),
        "expert_style_reward": float(real_reward.mean()),
        "artificial_negative_style_reward": float(fake_reward.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--pair-dt", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("logs/amp_checks/components"))
    args = parser.parse_args()
    if args.steps <= 0 or args.batch_size <= 0:
        parser.error("steps与batch-size必须为正整数")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("当前环境CUDA不可用")
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    folder = HJN_LAB_ASSETS_DIR / "motions/hunter130_amp/processed"
    sampler = MotionTimeSampler([folder / "part1.npz", folder / "part2.npz"], pair_dt=args.pair_dt, device=args.device)
    trainer = AmpDiscriminatorTrainer(AmpDiscriminatorConfig(pair_dt=args.pair_dt), device=args.device)
    probe = sampler.sample(1024, generator=generator)
    negative_probe = artificial_negative(probe.current, probe.next)
    # 验证过程固定统计，避免“归一化变化”混入前后评分对比。
    trainer.model.normalizer.update(torch.cat((probe.current, probe.next, *negative_probe)))
    before = evaluate(trainer.model, probe, negative_probe)
    history = []
    for i in range(args.steps):
        batch = sampler.sample(args.batch_size, generator=generator)
        policy = artificial_negative(batch.current, batch.next)
        metrics = trainer.update(batch.current, batch.next, *policy, pair_dt=batch.pair_dt, update_normalizer=False)
        if i == 0 or (i + 1) % 50 == 0 or i == args.steps - 1:
            metrics["step"] = i + 1
            history.append(metrics)
            print(
                f"step {i + 1}: loss={metrics['loss']:.5f}, expert={metrics['expert_score']:.3f}, "
                f"artificial_negative={metrics['policy_score']:.3f}",
                flush=True,
            )
    after = evaluate(trainer.model, probe, negative_probe)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "discriminator_check.pt"
    torch.save(trainer.checkpoint(), checkpoint)
    restored = AmpDiscriminatorTrainer(trainer.config, device=args.device)
    restored.load_checkpoint(torch.load(checkpoint, weights_only=True, map_location=args.device))
    expected_reward = trainer.model.style_reward(probe.current, probe.next)
    restored_reward = restored.model.style_reward(probe.current, probe.next)
    restore_equal = bool(torch.equal(expected_reward, restored_reward))
    gap = after["expert_score"] - after["artificial_negative_score"]
    checks = {
        "time_intervals_match": bool(
            torch.allclose(
                probe.next_times - probe.times, torch.full_like(probe.times, args.pair_dt), atol=1e-12, rtol=0
            )
        ),
        "finite_rewards": bool(torch.isfinite(expected_reward).all()),
        "bounded_rewards": bool(((expected_reward >= 0) & (expected_reward <= 1)).all()),
        "scores_separate_artificial_data": gap > 0.5,
        "checkpoint_rewards_equal": restore_equal,
    }
    report = {
        "scope": "component numeric check using artificial negatives; not policy training or gait evaluation",
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "sampler": sampler.summary(),
        "before": before,
        "after": after,
        "logged_updates": history,
        "checks": checks,
        "passed": all(checks.values()),
        "checkpoint": str(checkpoint),
        "reference_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sampler.paths},
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"before": before, "after": after, "checks": checks, "passed": report["passed"]}, indent=2))
    print(f"报告与组件检查点：{args.output_dir}\n未训练机器人策略。")
    if not report["passed"]:
        raise SystemExit("组件验证未通过，请检查report.json")


if __name__ == "__main__":
    main()
