"""Load a Hunter130 PPO checkpoint and run bounded headless inference."""

import argparse
from pathlib import Path

import torch

from isaaclab.app import launch_simulation
from isaaclab.envs import ManagerBasedRLEnv

from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)

from isaaclab_tasks.utils import resolve_task_config

import hjn_lab.tasks  # noqa: F401


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=32)
    args = parser.parse_args()
    if args.steps <= 0 or not args.checkpoint.is_file():
        parser.error("Provide an existing checkpoint and a positive number of steps.")
    cfg, agent = resolve_task_config("HJN-Velocity-Hunter130", "rsl_rl_cfg_entry_point", play_mode=True, overrides=[])
    # Match the official playback backend's RSL-RL version adaptation.
    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    cfg.scene.num_envs = 1
    cfg.seed = agent.seed
    with launch_simulation(cfg, {"visualizer": "none"}):
        env = RslRlVecEnvWrapper(ManagerBasedRLEnv(cfg=cfg), clip_actions=agent.clip_actions)
        try:
            runner = create_rsl_rl_runner(env, agent)
            runner.load(str(args.checkpoint.resolve()))
            policy = runner.get_inference_policy(device=env.unwrapped.device)
            obs = env.get_observations()
            with torch.inference_mode():
                for _ in range(args.steps):
                    actions = policy(obs)
                    assert actions.shape == (1, 23)
                    assert torch.isfinite(actions).all()
                    obs, reward, dones, _ = env.step(actions)
                    assert torch.isfinite(reward).all()
                    policy.reset(dones)
            print(f"PASS: checkpoint loaded; {args.steps} inference steps, 23 finite actions per step.")
        finally:
            env.close()


if __name__ == "__main__":
    main()
