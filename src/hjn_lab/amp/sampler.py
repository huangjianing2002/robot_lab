"""独立实现的连续时间参考采样器：不跨片段、异常帧或禁止的帧间边。

按有效起始时间长度加权采样；在特征上做分段线性插值，重力方向重新单位化。
插值是特征近似，不声称每个插值点都等同于精确FK/动力学轨迹。
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from hjn_lab.amp.reference import SCHEMA_VERSION
from hjn_lab.assets.robots.hunter130 import HUNTER130_DOF_ORDER


@dataclass
class MotionPairBatch:
    current: torch.Tensor
    next: torch.Tensor
    clip_ids: torch.Tensor
    times: torch.Tensor
    next_times: torch.Tensor
    pair_dt: float

    @property
    def pairs(self):
        return torch.cat((self.current, self.next), dim=-1)


class MotionTimeSampler:
    """一次加载到指定设备，之后采样和插值都使用Torch批量运算。"""

    def __init__(
        self,
        paths,
        pair_dt=0.02,
        device="cpu",
        *,
        joint_names=HUNTER130_DOF_ORDER,
        schema_version=SCHEMA_VERSION,
    ):
        if not np.isfinite(pair_dt) or pair_dt <= 0:
            raise ValueError("pair_dt必须为有限正数，并与环境step_dt一致")
        self.pair_dt = float(pair_dt)
        self.device = torch.device(device)
        self.joint_names = tuple(joint_names)
        self.schema_version = str(schema_version)
        self.feature_dim = 2 * len(self.joint_names) + 22
        self.gravity_slice = slice(self.feature_dim - 4, self.feature_dim - 1)
        self.paths = [Path(p) for p in paths]
        if not self.paths:
            raise ValueError("至少需要一个参考文件")
        features, frame_dts, clip_offsets, windows = [], [], [], []
        self.clip_stats = []
        offset = 0
        for clip_id, path in enumerate(self.paths):
            with np.load(path, allow_pickle=False) as data:
                if str(data["schema_version"]) != self.schema_version:
                    raise ValueError(f"参考特征版本不匹配: {path}")
                if tuple(data["joint_names"].tolist()) != self.joint_names:
                    raise ValueError(f"关节名字/顺序不匹配: {path}")
                values = np.asarray(data["features"], dtype=np.float32)
                dt = float(data["frame_dt"])
                valid = np.asarray(data["valid_frames"])
                edges = np.asarray(data["valid_transitions"])
            n = len(values)
            if values.shape != (n, self.feature_dim) or n < 2 or not np.isfinite(values).all():
                raise ValueError(f"参考特征必须为有限数值(N,{self.feature_dim}): {path}")
            if not np.isfinite(dt) or dt <= 0:
                raise ValueError("参考帧间隔必须为有限正数")
            if valid.shape != (n,) or edges.shape != (n - 1,) or valid.dtype != bool or edges.dtype != bool:
                raise ValueError("质量掩码必须为正确长度的bool数组")
            if np.any(np.linalg.norm(values[:, self.gravity_slice], axis=1) < 1e-6):
                raise ValueError("参考重力方向不能为零向量")
            # 即使输入边掩码误放行，也不能跨过无效端点。
            edges = edges & valid[:-1] & valid[1:]
            boundaries = np.flatnonzero(np.diff(np.r_[False, edges, False]))
            clip_windows = 0
            for start, end in zip(boundaries[::2], boundaries[1::2], strict=True):
                # 连续边[start,end)对应帧[start,end]，最后一帧不能再向后跨一步。
                upper = float(end) - self.pair_dt / dt
                if upper >= start - 1e-12:
                    windows.append((clip_id, int(start), int(end), max(float(start), upper)))
                    clip_windows += 1
            self.clip_stats.append(
                {
                    "file": str(path),
                    "frames": n,
                    "valid_frames": int(valid.sum()),
                    "reference_dt": dt,
                    "eligible_runs": clip_windows,
                }
            )
            features.append(values)
            frame_dts.append(dt)
            clip_offsets.append(offset)
            offset += n
        if not windows:
            raise ValueError("没有足够长的连续有效片段供指定pair_dt采样")
        self.features = torch.as_tensor(np.concatenate(features), device=self.device)
        self.frame_dts = torch.tensor(frame_dts, dtype=torch.float64, device=self.device)
        self.clip_offsets = torch.tensor(clip_offsets, dtype=torch.long, device=self.device)
        self.window_clips = torch.tensor([w[0] for w in windows], dtype=torch.long, device=self.device)
        self.window_lower = torch.tensor([w[1] for w in windows], dtype=torch.float64, device=self.device)
        self.window_end = torch.tensor([w[2] for w in windows], dtype=torch.float64, device=self.device)
        self.window_upper = torch.tensor([w[3] for w in windows], dtype=torch.float64, device=self.device)
        weights = (self.window_upper - self.window_lower) * self.frame_dts[self.window_clips]
        # 连续时间采样通常忽略零测度起点；若全部窗口恰好只够一帧对，则退化为离散采样。
        if weights.sum() <= 1e-12:
            weights = torch.ones_like(weights)
        self.weights = weights / weights.sum()

    def _interpolate(self, clip_ids, frame_coordinates, lower, end):
        coordinates = torch.minimum(torch.maximum(frame_coordinates, lower), end)
        before = coordinates.floor().long()
        after = torch.minimum(before + 1, end.long())
        indices = self.clip_offsets[clip_ids]
        alpha = (coordinates - before).to(torch.float32).unsqueeze(-1)
        result = torch.lerp(self.features[indices + before], self.features[indices + after], alpha)
        # 线性插值后的重力方向需要恢复长度，不能把较短向量当作倾斜程度。
        gravity = result[:, self.gravity_slice]
        norm = torch.linalg.vector_norm(gravity, dim=-1, keepdim=True)
        if (norm < 1e-6).any():
            raise ValueError("重力插值接近零，参考姿态变化过大，应清理或缩短片段")
        result[:, self.gravity_slice] = gravity / norm
        return result

    @torch.no_grad()
    def sample(self, batch_size, generator=None):
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size必须为正整数")
        ids = torch.multinomial(self.weights, batch_size, replacement=True, generator=generator)
        clips = self.window_clips[ids]
        lower, end = self.window_lower[ids], self.window_end[ids]
        u = torch.rand(batch_size, dtype=torch.float64, device=self.device, generator=generator)
        coordinates = lower + u * (self.window_upper[ids] - lower)
        next_coordinates = torch.minimum(coordinates + self.pair_dt / self.frame_dts[clips], end)
        current = self._interpolate(clips, coordinates, lower, end)
        following = self._interpolate(clips, next_coordinates, lower, end)
        times = coordinates * self.frame_dts[clips]
        next_times = next_coordinates * self.frame_dts[clips]
        return MotionPairBatch(current, following, clips, times, next_times, self.pair_dt)

    def summary(self):
        return {
            "schema_version": self.schema_version,
            "pair_dt": self.pair_dt,
            "device": str(self.device),
            "feature_dim": self.feature_dim,
            "pair_dim": 2 * self.feature_dim,
            "eligible_runs": len(self.weights),
            "clips": self.clip_stats,
        }
