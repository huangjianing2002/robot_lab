"""真实策略帧对的有界环形缓冲，支持完整存档；不包含人工负样本。"""

import torch


class AmpReplayBuffer:
    def __init__(self, capacity, device, feature_dim=68):
        if not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("缓冲容量必须为正整数")
        if not isinstance(feature_dim, int) or feature_dim <= 0:
            raise ValueError("特征维度必须为正整数")
        self.feature_dim = feature_dim
        self.current = torch.empty(capacity, feature_dim, device=device)
        self.next = torch.empty_like(self.current)
        self.capacity, self.size, self.position = capacity, 0, 0

    @torch.no_grad()
    def add(self, current, following):
        if current.ndim != 2 or current.shape[1] != self.feature_dim or current.shape != following.shape:
            raise ValueError(f"回放帧对必须为同形状(N,{self.feature_dim})")
        if not torch.isfinite(current).all() or not torch.isfinite(following).all():
            raise ValueError("策略帧对含NaN/Inf")
        current, following = current.detach(), following.detach()
        if len(current) >= self.capacity:
            self.current.copy_(current[-self.capacity :])
            self.next.copy_(following[-self.capacity :])
            self.size, self.position = self.capacity, 0
            return
        ids = (torch.arange(len(current), device=self.current.device) + self.position) % self.capacity
        self.current[ids], self.next[ids] = current, following
        self.position = (self.position + len(current)) % self.capacity
        self.size = min(self.capacity, self.size + len(current))

    def sample(self, batch_size, generator):
        if not self.size:
            raise ValueError("策略回放缓冲为空")
        ids = torch.randint(self.size, (batch_size,), device=self.current.device, generator=generator)
        return self.current[ids], self.next[ids]

    def state_dict(self):
        return {
            "capacity": self.capacity,
            "size": self.size,
            "position": self.position,
            "current": self.current[: self.size].clone(),
            "next": self.next[: self.size].clone(),
        }

    def load_state_dict(self, state):
        size, position = int(state["size"]), int(state["position"])
        if state["capacity"] != self.capacity or not 0 <= size <= self.capacity or not 0 <= position < self.capacity:
            raise ValueError("回放缓冲的容量/索引不匹配")
        if state["current"].shape != (size, self.feature_dim) or state["next"].shape != (size, self.feature_dim):
            raise ValueError("回放缓冲状态形状不匹配")
        if not torch.isfinite(state["current"]).all() or not torch.isfinite(state["next"]).all():
            raise ValueError("回放缓冲状态包含NaN/Inf")
        self.current[:size].copy_(state["current"])
        self.next[:size].copy_(state["next"])
        self.size, self.position = size, position
