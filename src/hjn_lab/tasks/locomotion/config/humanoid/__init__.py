"""Register the Humanoid (mini_humanoid) flat-ground PPO and AMP training tasks."""

import gymnasium as gym

from . import agents

gym.register(
    id="HJN-Velocity-Humanoid",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:HumanoidFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HumanoidFlatPPORunnerCfg",
    },
)

gym.register(
    id="HJN-AMP-Humanoid",
    entry_point="hjn_lab.amp.environment:HumanoidAmpEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.amp_env_cfg:HumanoidAmpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_amp_cfg:HumanoidAmpRunnerCfg",
    },
)
