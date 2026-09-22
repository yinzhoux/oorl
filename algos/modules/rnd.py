"""
Random Network Distillation (Burda et al.).

Adapted from the OOO JAX code:
https://github.com/MaxSobolMark/OOO/blob/main/OOO_for_iql/rnd_net.py
"""

from typing import Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from network_utils import make_mlp
from train_utils import scalar


def _orthogonal_init_(module: nn.Module):
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class RunningMeanStd:
    """Welford running mean/var (float32 on train device)."""

    def __init__(self, shape=(), epsilon: float = 1e-4, device: str = "cpu"):
        self.mean = torch.zeros(shape, dtype=torch.float32, device=device)
        self.var = torch.ones(shape, dtype=torch.float32, device=device)
        self.count = float(epsilon)

    def to(self, device):
        self.mean = self.mean.to(device)
        self.var = self.var.to(device)
        return self

    def update(self, x: torch.Tensor):
        x32 = x.detach().to(dtype=torch.float32)
        batch_mean = x32.mean(dim=0)
        batch_var = x32.var(dim=0, unbiased=False)
        batch_count = x32.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count: int):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.pow(2) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    def state_dict(self) -> dict:
        return {
            "mean": self.mean.detach().cpu().clone(),
            "var": self.var.detach().cpu().clone(),
            "count": float(self.count),
        }

    def load_state_dict(self, state: dict) -> None:
        device = self.mean.device
        self.mean = state["mean"].to(device=device, dtype=torch.float32)
        self.var = state["var"].to(device=device, dtype=torch.float32)
        self.count = float(state["count"])


class RNDNet(nn.Module):
    def __init__(
        self,
        observation_example,
        hidden_dims: Sequence[int] = (512, 512),
        activation=nn.ReLU,
    ):
        super().__init__()
        obs_dim = int(np.prod(observation_example.shape))
        self.net = make_mlp((obs_dim, *hidden_dims), activation)
        self.apply(_orthogonal_init_)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.net(observations)


class RND(nn.Module):
    """Predictor + frozen target, obs/reward RMS, and one-step `update`."""

    def __init__(
        self,
        observation_example,
        hidden_dims: Sequence[int] = (512, 512),
        lr: float = 1e-4,
        update_proportion: float = 0.25,
        activation=nn.ReLU,
        obs_clip: float = 5.0,
        device: str = "cpu",
    ):
        super().__init__()
        self.update_proportion = update_proportion
        self.obs_clip = obs_clip
        self.device = device

        self.predictor = RNDNet(observation_example, hidden_dims, activation).to(device)
        self.target = RNDNet(observation_example, hidden_dims, activation).to(device)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.target.eval()

        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=lr)

        obs_shape = tuple(observation_example.shape)
        self.obs_rms = RunningMeanStd(shape=obs_shape, device=device)
        self.reward_rms = RunningMeanStd(shape=(), device=device)

    def _normalize_obs(self, observations: torch.Tensor) -> torch.Tensor:
        # RMS is float32 on self.device; avoid per-step dtype/device recasts.
        x = (observations - self.obs_rms.mean) / torch.sqrt(self.obs_rms.var)
        return torch.clamp(x, -self.obs_clip, self.obs_clip)

    def _feature_sqerr(self, next_observations: torch.Tensor) -> torch.Tensor:
        x = self._normalize_obs(next_observations)
        pred = self.predictor(x)
        with torch.no_grad():
            tgt = self.target(x)
        return (pred - tgt).pow(2)

    @torch.no_grad()
    def intrinsic_reward(self, next_observations: torch.Tensor) -> torch.Tensor:
        """Per-sample bonus; OOO uses max over feature dims, then / sqrt(reward var)."""
        if next_observations.ndim != 2:
            raise ValueError(f"next_observations must be 2D, got {tuple(next_observations.shape)}")
        feature_diff = self._feature_sqerr(next_observations)
        return self._bonus_from_feature_diff(feature_diff)

    def _bonus_from_feature_diff(self, feature_diff: torch.Tensor) -> torch.Tensor:
        reward = feature_diff.max(dim=-1).values
        scale = torch.sqrt(self.reward_rms.var).clamp(min=1e-8)
        return reward / scale

    def update(self, batch: dict, collect_info: bool = True) -> Tuple[torch.Tensor, dict]:
        """Fit predictor on `next_observations`; return bonus and log dict.

        Bonus reuses the training forward's feature error (no second pass).
        RMS is updated after the reward is computed, same order as OOO's Learner.update_rnd.
        """
        observations = batch["observations"]
        next_observations = batch["next_observations"]

        feature_diff = self._feature_sqerr(next_observations)
        per_n = feature_diff.mean(dim=-1)
        mask = torch.rand(per_n.shape[0], device=per_n.device) < self.update_proportion
        denom = mask.sum().clamp(min=1)
        loss = (per_n * mask).sum() / denom

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()

        with torch.no_grad():
            reward = self._bonus_from_feature_diff(feature_diff.detach())
        self.reward_rms.update(reward)
        self.obs_rms.update(observations)

        info = {}
        if collect_info:
            info = {
                "train/rnd_loss": scalar(loss),
                "train/rnd_reward_mean": scalar(self.reward_rms.mean),
                "train/rnd_reward_var": scalar(self.reward_rms.var),
            }
        return reward.detach(), info

    def export_state(self) -> dict:
        return {
            "predictor": self.predictor.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "obs_rms": self.obs_rms.state_dict(),
            "reward_rms": self.reward_rms.state_dict(),
        }

    def load_exported_state(self, state: dict) -> None:
        self.predictor.load_state_dict(state["predictor"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.obs_rms.load_state_dict(state["obs_rms"])
        self.reward_rms.load_state_dict(state["reward_rms"])
