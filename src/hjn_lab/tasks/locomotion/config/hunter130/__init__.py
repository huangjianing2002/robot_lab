"""Register the Hunter130 flat-ground training task."""

import gymnasium as gym

from . import agents

gym.register(
    id="HJN-Velocity-Hunter130",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:Hunter130FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Hunter130FlatPPORunnerCfg",
    },
)
