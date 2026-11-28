"""Exercise the current Hunter130 rewards in a real environment, without PPO training."""

import torch

from isaaclab.app import launch_simulation
from isaaclab.envs import ManagerBasedRLEnv

from isaaclab_tasks.utils import resolve_presets

from hjn_lab.assets.robots.hunter130 import HUNTER130_DOF_ORDER
from hjn_lab.tasks.locomotion.config.hunter130.velocity_env_cfg import Hunter130FlatEnvCfg


def main():
    # Match the CLI: resolve backend alternatives before launching simulation.
    cfg = resolve_presets(Hunter130FlatEnvCfg())
    cfg.scene.num_envs = 4
    cfg.seed = 42
    with launch_simulation(cfg, {"visualizer": "none"}):
        env = ManagerBasedRLEnv(cfg=cfg)
        try:
            env.reset()
            actions = torch.zeros((cfg.scene.num_envs, len(HUNTER130_DOF_ORDER)), device=env.device)
            for _ in range(64):
                _, reward, _, _, _ = env.step(actions)
                assert torch.isfinite(reward).all()
                for name in env.reward_manager.active_terms:
                    term = env.reward_manager.get_term_cfg(name)
                    value = term.func(env, **term.params)
                    assert value.shape == (cfg.scene.num_envs,), (name, value.shape)
                    assert torch.isfinite(value).all(), name
            print(
                f"PASS: 4 environments x 64 steps; all {len(env.reward_manager.active_terms)} reward terms "
                "resolve and return finite per-environment values."
            )
            print("This is reward integration validation, not a walking policy or a tuned reward benchmark.")
        finally:
            env.close()


if __name__ == "__main__":
    main()
