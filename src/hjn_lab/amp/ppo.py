"""独立的AMP接入层，复用已安装RSL-RL的PPO，不复制厂家训练实现。

环境提供真实帧对；采集期间判别器冻结，PPO更新后再更新判别器。
"""

import hashlib

import numpy as np
import torch
from rsl_rl.algorithms import PPO

from hjn_lab.amp.discriminator import AmpDiscriminatorConfig, AmpDiscriminatorTrainer
from hjn_lab.amp.reference import SCHEMA_VERSION, make_feature_slices
from hjn_lab.amp.replay import AmpReplayBuffer
from hjn_lab.amp.sampler import MotionTimeSampler
from hjn_lab.assets.robots.hunter130 import HUNTER130_DOF_ORDER


def _resolve_feature_indices(joint_names_or_dof, exclude_groups=(), exclude_joint_names=()) -> torch.Tensor | None:
    """按特征切片名或指定关节名（同时排除其 q 与 dq）筛选参与判别的 AMP 特征列。"""
    if isinstance(joint_names_or_dof, int):
        dof = joint_names_or_dof
        joint_names = ()
    else:
        joint_names = tuple(joint_names_or_dof)
        dof = len(joint_names)
    if not exclude_groups and not exclude_joint_names:
        return None
    slices = make_feature_slices(dof)
    unknown = [name for name in exclude_groups if name not in slices]
    if unknown:
        raise ValueError(f"未知的AMP特征组: {unknown}，可选: {sorted(slices)}")
    keep = np.ones(2 * dof + 22, dtype=bool)
    for name in exclude_groups:
        start, end = slices[name]
        keep[start:end] = False
    if exclude_joint_names:
        if not joint_names:
            raise ValueError("排除指定关节特征时必须提供 joint_names 列表")
        name_to_idx = {name: idx for idx, name in enumerate(joint_names)}
        missing = [name for name in exclude_joint_names if name not in name_to_idx]
        if missing:
            raise ValueError(f"未知的AMP排除关节名: {missing}")
        for name in exclude_joint_names:
            j = name_to_idx[name]
            keep[j] = False
            keep[dof + j] = False
    indices = np.flatnonzero(keep)
    if len(indices) == 0:
        raise ValueError("AMP特征组不能全部排除")
    return torch.as_tensor(indices, dtype=torch.long)


class AmpPPO(PPO):
    def __init__(self, *args, amp, **kwargs):
        super().__init__(*args, **kwargs)
        if self.is_multi_gpu or self.rnd or self.symmetry:
            raise ValueError("当前AMP接入仅验证单GPU、无RND/对称增强")
        self.amp_cfg = dict(amp)
        self.pair_dt = float(amp["pair_dt"])
        self.task_weight = float(amp["task_weight"])
        self.style_weight = float(amp["style_weight"])
        if not all(np.isfinite(v) and v >= 0 for v in [self.task_weight, self.style_weight]):
            raise ValueError("AMP奖励权重必须为有限非负数")
        joint_names = tuple(amp.get("joint_names", HUNTER130_DOF_ORDER))
        schema_version = str(amp.get("schema_version", SCHEMA_VERSION))
        raw_feature_dim = 2 * len(joint_names) + 22
        exclude_groups = tuple(amp.get("exclude_feature_groups", ()))
        exclude_joints = tuple(amp.get("exclude_joint_names", ()))
        indices = _resolve_feature_indices(joint_names, exclude_groups, exclude_joints)
        self.feature_indices = indices.to(self.device) if indices is not None else None
        feature_dim = raw_feature_dim if self.feature_indices is None else int(len(self.feature_indices))
        self.style_active_gate = bool(amp.get("style_active_gate", False))

        discr_cfg = AmpDiscriminatorConfig(
            pair_dt=self.pair_dt,
            hidden_dims=tuple(amp.get("discriminator_hidden_dims", (256, 128))),
            learning_rate=float(amp.get("discriminator_lr", 3e-4)),
            gradient_penalty=float(amp.get("discriminator_gradient_penalty", 5.0)),
            weight_decay=float(amp.get("discriminator_weight_decay", 1e-5)),
            head_weight_decay=(
                None
                if amp.get("discriminator_head_weight_decay") is None
                else float(amp["discriminator_head_weight_decay"])
            ),
            input_noise_std=float(amp.get("discriminator_input_noise_std", 0.0)),
            max_grad_norm=float(amp.get("discriminator_max_grad_norm", 5.0)),
        )
        self.amp_trainer = AmpDiscriminatorTrainer(
            discr_cfg,
            self.device,
            feature_dim=feature_dim,
            schema_version=schema_version,
        )
        self.reference = MotionTimeSampler(
            amp["reference_files"],
            pair_dt=self.pair_dt,
            device=self.device,
            joint_names=joint_names,
            schema_version=schema_version,
        )
        self.reference_hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in self.reference.paths]
        self.replay = AmpReplayBuffer(int(amp["replay_capacity"]), self.device, feature_dim=feature_dim)
        self.amp_generator = torch.Generator(device=self.device).manual_seed(int(amp["seed"]))
        self.amp_iterations = 0
        self.terminal_pairs = 0
        self.latest_amp_metrics = {}

    def _select_amp_features(self, tensor: torch.Tensor) -> torch.Tensor:
        indices = getattr(self, "feature_indices", None)
        return tensor if indices is None else tensor.index_select(1, indices)

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        step_dt = float(env.unwrapped.step_dt)
        if not np.isclose(step_dt, cfg["algorithm"]["amp"]["pair_dt"], atol=1e-10, rtol=0):
            raise ValueError("AMP参考采样间隔与环境step_dt不一致")
        return PPO.construct_algorithm(obs, env, cfg, device)

    def process_env_step(self, obs, rewards, dones, extras):
        pair = extras.get("amp_transition")
        if pair is None or not np.isclose(pair["pair_dt"], self.pair_dt, atol=1e-10, rtol=0):
            raise ValueError("AMP环境必须提供相同时间间隔的真实策略帧对")
        if torch.any(dones.bool() & ~pair["terminal_captured"].to(self.device)):
            raise ValueError("禁止用自动重置后的状态充当AMP末状态")
        current = self._select_amp_features(pair["current"].to(self.device))
        following = self._select_amp_features(pair["next"].to(self.device))
        active_gate = getattr(self, "style_active_gate", False)
        active_mask = None
        if active_gate and "amp_active_mask" in pair:
            active_mask = pair["amp_active_mask"].to(self.device).bool()
        if active_mask is None:
            self.replay.add(current, following)
        elif torch.any(active_mask):
            self.replay.add(current[active_mask], following[active_mask])
        if self.amp_trainer.model.normalizer.count == 0:
            # 一次性初始化；之后只在训练更新阶段更新统计，保持rollout内评分规则固定。
            expert = self.reference.sample(int(self.amp_cfg["batch_size"]), self.amp_generator)
            exp_cur = self._select_amp_features(expert.current)
            exp_nxt = self._select_amp_features(expert.next)
            pol_cur = current[active_mask] if (active_mask is not None and torch.any(active_mask)) else current
            pol_nxt = following[active_mask] if (active_mask is not None and torch.any(active_mask)) else following
            self.amp_trainer.model.normalizer.update(torch.cat((exp_cur, exp_nxt, pol_cur, pol_nxt)))
        style = self.amp_trainer.model.style_reward(current, following)
        if active_mask is not None:
            style = style * active_mask.to(style.dtype)
        task = rewards.clone()
        contribution = self.style_weight * self.pair_dt * style
        combined = self.task_weight * task + contribution
        if not torch.isfinite(combined).all():
            raise FloatingPointError("AMP组合奖励包含NaN/Inf")
        # 原地更新让标准runner记录与PPO实际学习相同的奖励。RewardManager本身仍记录任务奖励。
        rewards.copy_(combined)
        super().process_env_step(obs, rewards, dones, extras)
        self.terminal_pairs += int(dones.sum())
        active_style = (
            float(style[active_mask].mean())
            if (active_mask is not None and torch.any(active_mask))
            else float(style.mean())
        )
        self.latest_amp_metrics = {
            "task_reward": float(task.mean()),
            "style_reward": active_style,
            "style_contribution": float(contribution.mean()),
            "combined_reward": float(combined.mean()),
        }
        extras["log"] = {
            **extras.get("log", {}),
            **{f"AMP/{k}": v for k, v in self.latest_amp_metrics.items()},
            "AMP/replay_size": self.replay.size,
            "AMP/terminal_pairs": self.terminal_pairs,
        }

    def update(self):
        losses = super().update()
        batch_size = int(self.amp_cfg["batch_size"])
        if self.replay.size == 0:
            self.amp_iterations += 1
            return losses
        metrics = []
        # 离开runner的inference_mode后，才为判别器构建梯度图。
        for _ in range(int(self.amp_cfg["discriminator_updates"])):
            expert = self.reference.sample(batch_size, self.amp_generator)
            exp_cur = self._select_amp_features(expert.current)
            exp_nxt = self._select_amp_features(expert.next)
            current, following = self.replay.sample(batch_size, self.amp_generator)
            metrics.append(self.amp_trainer.update(exp_cur, exp_nxt, current, following, pair_dt=self.pair_dt))
        for key in metrics[0]:
            losses[f"amp_{key}"] = float(np.mean([m[key] for m in metrics]))
        self.amp_iterations += 1
        return losses

    def save(self):
        state = super().save()
        state["amp"] = {
            "config": self.amp_cfg,
            "reference_sha256": self.reference_hashes,
            "discriminator": self.amp_trainer.checkpoint(),
            "replay": self.replay.state_dict(),
            "generator": self.amp_generator.get_state(),
            "iterations": self.amp_iterations,
            "terminal_pairs": self.terminal_pairs,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }
        return state

    def load(self, loaded_dict, load_cfg=None, strict=True):
        if "amp" not in loaded_dict:
            raise ValueError("这不是AMP检查点；普通PPO请使用原任务，不能冒充AMP续训")
        saved = loaded_dict["amp"]
        # 路径允许迁移电脑；数据内容、时间间隔和奖励/算法配置必须一致。
        config = {k: v for k, v in self.amp_cfg.items() if k != "reference_files"}
        old_config = {k: v for k, v in saved["config"].items() if k != "reference_files"}
        if config != old_config or self.reference_hashes != saved["reference_sha256"]:
            raise ValueError("AMP续训配置或参考数据内容不一致")
        restore_iteration = super().load(loaded_dict, load_cfg, strict)
        self.amp_trainer.load_checkpoint(saved["discriminator"])
        self.replay.load_state_dict(saved["replay"])
        self.amp_generator.set_state(saved["generator"].cpu())
        self.amp_iterations, self.terminal_pairs = int(saved["iterations"]), int(saved["terminal_pairs"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        if torch.cuda.is_available() and saved["cuda_rng"]:
            torch.cuda.set_rng_state_all([s.cpu() for s in saved["cuda_rng"]])
        # 标准runner保存的是最后一轮编号；用已完成更新数作为下一轮起点，避免续训重复编号。
        if restore_iteration:
            loaded_dict["iter"] = self.amp_iterations
        return restore_iteration
