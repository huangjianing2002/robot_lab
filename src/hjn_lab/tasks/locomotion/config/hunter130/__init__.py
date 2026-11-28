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

# 独立任务，保留原来的普通PPO入口。
gym.register(
    id="HJN-AMP-Hunter130",
    entry_point="hjn_lab.amp.environment:Hunter130AmpEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.amp_env_cfg:Hunter130AmpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_amp_cfg:Hunter130AmpRunnerCfg",
    },
)


# V2使用独立入口，旧AMP检查点继续配合HJN-AMP-Hunter130。
gym.register(
    id="HJN-AMP-Hunter130-V2",
    entry_point="hjn_lab.amp.environment:Hunter130AmpEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.amp_env_cfg:Hunter130AmpV2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_amp_cfg:Hunter130AmpV2RunnerCfg",
    },
)


# 保留上一版慢速V2的环境与算法配置，专门回放/恢复旧慢速检查点。
gym.register(
    id="HJN-AMP-Hunter130-V2-Slow",
    entry_point="hjn_lab.amp.environment:Hunter130AmpEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.amp_v2_slow_env_cfg:Hunter130AmpV2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_amp_v2_slow_cfg:Hunter130AmpV2RunnerCfg",
    },
)
