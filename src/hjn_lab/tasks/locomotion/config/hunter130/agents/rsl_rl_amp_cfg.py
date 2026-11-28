"""Hunter130 AMP初始配置：奖励权重是待验证起点，不是已调优方案。"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlPpoAlgorithmCfg

from hjn_lab.assets import HJN_LAB_ASSETS_DIR

from .rsl_rl_ppo_cfg import Hunter130FlatPPORunnerCfg


@configclass
class Hunter130AmpAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name = "hjn_lab.amp.ppo:AmpPPO"
    amp: dict = {
        "pair_dt": 0.02,
        "task_weight": 1.0,
        "style_weight": 5.0,
        "batch_size": 256,
        "discriminator_updates": 4,
        "replay_capacity": 32768,
        "seed": 42,
        "reference_files": [
            str(HJN_LAB_ASSETS_DIR / f"motions/hunter130_amp/processed/part{part}.npz") for part in (1, 2)
        ],
    }


@configclass
class Hunter130AmpRunnerCfg(Hunter130FlatPPORunnerCfg):
    experiment_name = "hunter130_amp"
    run_name = "amp_v1"
    algorithm = Hunter130AmpAlgorithmCfg(
        **{k: v for k, v in Hunter130FlatPPORunnerCfg().algorithm.to_dict().items() if k != "class_name"}
    )


@configclass
class Hunter130AmpV2RunnerCfg(Hunter130AmpRunnerCfg):
    """独立V2实验；必须从新策略开始，旧模型仍用V1任务回放。"""
    experiment_name = "hunter130_amp_v2"
    run_name = "normal_speed_symmetric"

    def __post_init__(self):
        # configclass已为每个实例复制嵌套配置，下面只覆盖V2。
        self.actor.distribution_cfg.init_std = 0.3
        self.actor.distribution_cfg.std_range = (0.05, 0.6)
        self.algorithm.entropy_coef = 0.002
        # 本轮先修复数据/控制范围；保持风格权重和判别器更新次数便于观察。
        self.algorithm.amp["reference_files"] = [
            str(HJN_LAB_ASSETS_DIR / f"motions/hunter130_amp/processed_v2/part{part}.npz")
            for part in (1, 2)
        ]
        # 写入检查点；防止误把V1当作V2继续训练。
        self.algorithm.amp["experiment_version"] = "v2_normal_speed_symmetric_ranges"
