"""读取真实AMP/PPO检查点，核对续训状态并执行有限步策略回放。

仅证明模型能加载和执行，不评价少量训练后的行走质量。
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.app import launch_simulation

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, handle_deprecated_rsl_rl_cfg

import hjn_lab.tasks  # noqa: F401
from hjn_lab.tasks.locomotion.config.hunter130.agents.rsl_rl_amp_cfg import (
    Hunter130AmpRunnerCfg,
    Hunter130AmpV2RunnerCfg,
)
from hjn_lab.tasks.locomotion.config.hunter130.amp_env_cfg import Hunter130AmpEnvCfg, Hunter130AmpV2EnvCfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["HJN-AMP-Hunter130", "HJN-AMP-Hunter130-V2"], default="HJN-AMP-Hunter130")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("logs/amp_checks/checkpoint_report.json"))
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("steps必须为正整数")
    is_v2 = args.task.endswith("-V2")
    cfg = Hunter130AmpV2EnvCfg() if is_v2 else Hunter130AmpEnvCfg()
    cfg.play_mode()
    cfg.scene.num_envs = 4
    # 手动构造配置时显式选择Newton；CLI入口会自动解析该物理预设。
    cfg.sim.physics = cfg.sim.physics.default
    agent = handle_deprecated_rsl_rl_cfg(
        Hunter130AmpV2RunnerCfg() if is_v2 else Hunter130AmpRunnerCfg(), check_rsl_rl_version()
    )
    with launch_simulation(cfg, {"visualizer": "none"}):
        env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg), clip_actions=agent.clip_actions)
        try:
            # 与官方入口相同的PPO runner；算法由配置解析为我们独立实现的AmpPPO。
            runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=agent.device)
            runner.load(str(args.checkpoint), map_location=agent.device)
            algorithm = runner.alg
            loaded = {
                "amp_iterations": algorithm.amp_iterations,
                "discriminator_updates": algorithm.amp_trainer.updates,
                "replay_size": algorithm.replay.size,
                "terminal_pairs": algorithm.terminal_pairs,
            }
            policy = runner.get_inference_policy()
            obs = env.get_observations()
            with torch.inference_mode():
                for _ in range(args.steps):
                    actions = policy(obs)
                    if not torch.isfinite(actions).all():
                        raise ValueError("加载后的策略动作包含NaN/Inf")
                    obs, rewards, dones, extras = env.step(actions)
                    if not torch.isfinite(rewards).all() or not torch.isfinite(extras["amp_transition"]["next"]).all():
                        raise ValueError("加载后仿真状态或奖励包含NaN/Inf")
                    if torch.any(dones.bool() & ~extras["amp_transition"]["terminal_captured"]):
                        raise ValueError("回放遗漏回合末状态")
            report = {
                "checkpoint": str(args.checkpoint),
                "loaded": loaded,
                "play_steps": args.steps,
                "num_envs": env.num_envs,
                "passed": True,
                "scope": "functional model load and finite policy execution; no gait quality claim",
            }
        finally:
            env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
