"""Humanoid (27-DOF) AMP + PPO 运行器与算法配置（剔除手腕作弊通道 + 对标因克斯 AMP 奖励权重）。"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlPpoAlgorithmCfg

from hjn_lab.amp.reference import HUMANOID_AMP_SCHEMA_VERSION
from hjn_lab.assets import HJN_LAB_ASSETS_DIR
from hjn_lab.assets.robots.humanoid import HUMANOID_DOF_ORDER

from .rsl_rl_ppo_cfg import HumanoidFlatPPORunnerCfg

_WRIST_JOINT_NAMES = [
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
]


@configclass
class HumanoidAmpAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name = "hjn_lab.amp.ppo:AmpPPO"
    amp: dict = {
        "schema_version": HUMANOID_AMP_SCHEMA_VERSION,
        "joint_names": list(HUMANOID_DOF_ORDER),
        "pair_dt": 0.02,
        "task_weight": 1.0,
        # 对齐因克斯单步风格/任务量级比例：6.0 * 0.02 = 0.12 单步上限（任务单步约 0.05）
        "style_weight": 6.0,
        "batch_size": 1024,
        "discriminator_updates": 1,
        "discriminator_hidden_dims": [256, 128],
        "discriminator_lr": 5e-5,
        "discriminator_gradient_penalty": 10.0,
        "discriminator_weight_decay": 1e-3,
        "discriminator_head_weight_decay": 1e-1,
        "discriminator_input_noise_std": 0.05,
        "exclude_feature_groups": ["root_linear_velocity_body"],
        "exclude_joint_names": _WRIST_JOINT_NAMES,
        "style_active_gate": True,
        "replay_capacity": 100000,
        "seed": 42,
        "experiment_version": "humanoid_amp_v3_no_wrist_strong_style",
        "reference_files": [
            str(HJN_LAB_ASSETS_DIR / f"motions/humanoid_amp/processed/part{part}.npz") for part in (1, 2)
        ],
    }


@configclass
class HumanoidAmpRunnerCfg(HumanoidFlatPPORunnerCfg):
    experiment_name = "humanoid_amp"
    run_name = "amp_v3_strong_style_4096"
    max_iterations = 5000
    clip_actions = 100.0
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5, std_range=(0.05, 0.8)),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = HumanoidAmpAlgorithmCfg(
        **{k: v for k, v in HumanoidFlatPPORunnerCfg().algorithm.to_dict().items() if k != "class_name"}
    )

    def __post_init__(self):
        # 降低熵系数防止 2000 轮后策略靠放大不敏感关节方差刷熵、污染关节角速度特征
        self.algorithm.entropy_coef = 0.0015
        self.algorithm.desired_kl = 0.02
