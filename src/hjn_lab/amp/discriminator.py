"""独立实现AMP判别器：最小二乘分类、零中心梯度惩罚和有界风格奖励。

数学形式参考AMP论文 https://arxiv.org/abs/2104.02180 ，没有复制厂家实现。
参考帧对和策略帧对使用同一套特征统计；判别器输入为两帧拼接的 2*feature_dim 维。
"""

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from hjn_lab.amp.reference import SCHEMA_VERSION


class SharedFeatureNormalizer(nn.Module):
    """Welford合并统计，缓冲区随模型存档；推断和奖励计算不会更新统计。"""

    def __init__(self, feature_dim=68, clip=10.0):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.clip = clip
        self.register_buffer("mean", torch.zeros(self.feature_dim, dtype=torch.float64))
        self.register_buffer("m2", torch.zeros(self.feature_dim, dtype=torch.float64))
        self.register_buffer("count", torch.tensor(0.0, dtype=torch.float64))

    @torch.no_grad()
    def update(self, values):
        if values.ndim != 2 or values.shape[1] != len(self.mean) or not len(values) or not torch.isfinite(values).all():
            raise ValueError(f"归一化统计必须是非空有限数值(N,{len(self.mean)})")
        values = values.detach().to(dtype=torch.float64, device=self.mean.device)
        batch_mean = values.mean(0)
        batch_m2 = ((values - batch_mean) ** 2).sum(0)
        delta = batch_mean - self.mean
        total = self.count + len(values)
        self.m2.add_(batch_m2 + delta.square() * self.count * len(values) / total)
        self.mean.add_(delta * len(values) / total)
        self.count.copy_(total)

    def forward(self, values):
        # 未初始化时采用单位方差、零均值。所有维度使用同一套参考/策略统计。
        variance = torch.where(self.count > 0, self.m2 / self.count.clamp_min(1), torch.ones_like(self.m2))
        std = variance.clamp_min(1e-4).sqrt().to(values.dtype)
        normalized = (values - self.mean.to(values.dtype)) / std
        return normalized.clamp(-self.clip, self.clip)


@dataclass
class AmpDiscriminatorConfig:
    pair_dt: float = 0.02
    hidden_dims: tuple = (256, 128)
    learning_rate: float = 3e-4
    gradient_penalty: float = 5.0
    weight_decay: float = 1e-5
    head_weight_decay: float | None = None
    input_noise_std: float = 0.0
    max_grad_norm: float = 5.0


class AmpDiscriminator(nn.Module):
    def __init__(self, hidden_dims=(256, 128), feature_dim=68):
        super().__init__()
        if not hidden_dims or any(not isinstance(x, int) or x <= 0 for x in hidden_dims):
            raise ValueError("判别器隐藏层宽度必须为正整数")
        if not isinstance(feature_dim, int) or feature_dim <= 0:
            raise ValueError("特征维度必须为正整数")
        self.feature_dim = feature_dim
        layers = []
        size = 2 * feature_dim
        for width in hidden_dims:
            layers.extend((nn.Linear(size, width), nn.ELU()))
            size = width
        layers.append(nn.Linear(size, 1))
        self.network = nn.Sequential(*layers)
        self.normalizer = SharedFeatureNormalizer(feature_dim=feature_dim)

    def normalized_pairs(self, current, following):
        if (
            current.ndim != 2
            or current.shape[1] != self.feature_dim
            or following.shape != current.shape
            or not len(current)
        ):
            raise ValueError(f"判别器输入必须是同形状的非空(N,{self.feature_dim})帧对")
        if not torch.isfinite(current).all() or not torch.isfinite(following).all():
            raise ValueError("判别器输入包含非有限数值")
        return torch.cat((self.normalizer(current), self.normalizer(following)), dim=-1)

    def forward(self, current, following):
        # 输出是实数评分，不是“真实动作概率”。
        return self.network(self.normalized_pairs(current, following)).squeeze(-1)

    @staticmethod
    def score_to_reward(score):
        return (1 - 0.25 * (score - 1).square()).clamp(0, 1)

    @torch.no_grad()
    def style_reward(self, current, following):
        return self.score_to_reward(self(current, following))


class AmpDiscriminatorTrainer:
    """只更新判别器；策略数据detach，梯度不会反传给PPO策略。"""

    def __init__(self, config=None, device="cpu", *, feature_dim=68, schema_version=SCHEMA_VERSION):
        self.config = config or AmpDiscriminatorConfig()
        self.feature_dim = int(feature_dim)
        self.schema_version = str(schema_version)
        values = asdict(self.config)
        if any(not np.isfinite(values[k]) or values[k] <= 0 for k in ["pair_dt", "learning_rate", "max_grad_norm"]):
            raise ValueError("时间间隔、学习率和梯度上限必须为有限正数")
        if any(
            not np.isfinite(values[k]) or values[k] < 0 for k in ["gradient_penalty", "weight_decay", "input_noise_std"]
        ):
            raise ValueError("梯度惩罚、权重衰减和输入噪声标准差必须为有限非负数")
        head_wd = self.config.head_weight_decay
        if head_wd is not None and (not np.isfinite(head_wd) or head_wd < 0):
            raise ValueError("输出层权重衰减必须为有限非负数或None")
        self.model = AmpDiscriminator(self.config.hidden_dims, feature_dim=self.feature_dim).to(device)
        if head_wd is None:
            param_groups = [{"params": self.model.parameters(), "weight_decay": self.config.weight_decay}]
        else:
            param_groups = [
                {"params": self.model.network[:-1].parameters(), "weight_decay": self.config.weight_decay},
                {"params": self.model.network[-1].parameters(), "weight_decay": head_wd},
            ]
        self.optimizer = torch.optim.Adam(param_groups, lr=self.config.learning_rate)
        self.updates = 0

    def update(self, expert_current, expert_next, policy_current, policy_next, *, pair_dt, update_normalizer=True):
        if not np.isfinite(pair_dt) or not np.isclose(pair_dt, self.config.pair_dt, rtol=0, atol=1e-10):
            raise ValueError("参考/策略帧对时间间隔必须与判别器配置一致")
        # 先校验，再更新统计，防止错误批次污染归一化器。
        self.model.normalized_pairs(expert_current, expert_next)
        self.model.normalized_pairs(policy_current, policy_next)
        if update_normalizer:
            self.model.normalizer.update(torch.cat((expert_current, expert_next, policy_current, policy_next)).detach())
        expert_norm = self.model.normalized_pairs(expert_current.detach(), expert_next.detach()).detach()
        policy_norm = self.model.normalized_pairs(policy_current.detach(), policy_next.detach()).detach()
        if self.config.input_noise_std > 0.0:
            expert_norm = expert_norm + self.config.input_noise_std * torch.randn_like(expert_norm)
            policy_norm = policy_norm + self.config.input_noise_std * torch.randn_like(policy_norm)
        expert = expert_norm.requires_grad_(True)
        policy = policy_norm
        expert_score = self.model.network(expert).squeeze(-1)
        policy_score = self.model.network(policy).squeeze(-1)
        classification = 0.5 * ((expert_score - 1).square().mean() + (policy_score + 1).square().mean())
        gradient = torch.autograd.grad(expert_score.sum(), expert, create_graph=True)[0]
        penalty = gradient.square().sum(-1).mean()
        loss = classification + self.config.gradient_penalty * penalty
        if not torch.isfinite(loss):
            raise FloatingPointError("判别器损失出现NaN/Inf")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.max_grad_norm, error_if_nonfinite=True
        )
        self.optimizer.step()
        self.updates += 1
        return {
            "loss": float(loss.detach()),
            "classification_loss": float(classification.detach()),
            "gradient_penalty": float(penalty.detach()),
            "grad_norm": float(grad_norm),
            "expert_score": float(expert_score.detach().mean()),
            "policy_score": float(policy_score.detach().mean()),
        }

    def checkpoint(self):
        return {
            "schema_version": self.schema_version,
            "config": asdict(self.config),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "updates": self.updates,
        }

    def load_checkpoint(self, state):
        if state["schema_version"] != self.schema_version or state["config"] != asdict(self.config):
            raise ValueError("判别器检查点的特征版本、网络配置或时间间隔不一致")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates = int(state["updates"])
