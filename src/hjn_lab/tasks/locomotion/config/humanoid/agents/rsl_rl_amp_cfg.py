"""Humanoid (27-DOF) AMP + PPO 运行器与算法配置（大容量网络 + 防饱和判别器）。"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlPpoAlgorithmCfg

from hjn_lab.amp.reference import HUMANOID_AMP_SCHEMA_VERSION
from hjn_lab.assets import HJN_LAB_ASSETS_DIR
from hjn_lab.assets.robots.humanoid import HUMANOID_DOF_ORDER

from .rsl_rl_ppo_cfg import HumanoidFlatPPORunnerCfg


@configclass
class HumanoidAmpAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name = "hjn_lab.amp.ppo:AmpPPO"
    amp: dict = {
        "schema_version": HUMANOID_AMP_SCHEMA_VERSION,
        "joint_names": list(HUMANOID_DOF_ORDER),
        "pair_dt": 0.02,
        "task_weight": 1.0,
        "style_weight": 1.5,
        "batch_size": 1024,
        "discriminator_updates": 1,
        "discriminator_hidden_dims": [512, 256],
        "discriminator_lr": 1e-4,
        "discriminator_gradient_penalty": 10.0,
        "discriminator_weight_decay": 1e-3,
        "discriminator_head_weight_decay": 1e-1,
        "exclude_feature_groups": ["root_linear_velocity_body"],
        "style_active_gate": True,
        "replay_capacity": 100000,
        "seed": 42,
        "experiment_version": "humanoid_amp_v2_adaptive_gait_sim2real",
        "reference_files": [
            str(HJN_LAB_ASSETS_DIR / f"motions/humanoid_amp/processed/part{part}.npz") for part in (1, 2)
        ],
    }


@configclass
class HumanoidAmpRunnerCfg(HumanoidFlatPPORunnerCfg):
    experiment_name = "humanoid_amp"
    run_name = "amp_v2_adaptive_gait_4096"
    max_iterations = 10000
    clip_actions = 100.0
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.6, std_range=(0.05, 1.5)),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = HumanoidAmpAlgorithmCfg(
        **{k: v for k, v in HumanoidFlatPPORunnerCfg().algorithm.to_dict().items() if k != "class_name"}
    )

    def __post_init__(self):
        self.algorithm.entropy_coef = 0.005
        # 27 维动作空间 KL 按关节求和，desired_kl=0.02（约 0.00074/关节）防止 adaptive 调度过早把 lr 锁死在 1e-5
        self.algorithm.desired_kl = 0.02
