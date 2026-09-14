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
    """Welford running mean/var, same as OOO `dataset_utils.RunningMeanStd`."""

    def __init__(self, shape=(), epsilon: float = 1e-4, device: str = "cpu"):
        self.mean = torch.zeros(shape, dtype=torch.float64, device=device)
        self.var = torch.ones(shape, dtype=torch.float64, device=device)
        self.count = float(epsilon)

    def to(self, device):
        self.mean = self.mean.to(device)
        self.var = self.var.to(device)
        return self

    def update(self, x: torch.Tensor):
        x64 = x.detach().to(dtype=torch.float64)
        batch_mean = x64.mean(dim=0)
        batch_var = x64.var(dim=0, unbiased=False)
        batch_count = x64.shape[0]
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
        mean = self.obs_rms.mean.to(dtype=observations.dtype, device=observations.device)
        var = self.obs_rms.var.to(dtype=observations.dtype, device=observations.device)
        x = (observations - mean) / torch.sqrt(var)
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
        reward = feature_diff.max(dim=-1).values
        scale = torch.sqrt(
            self.reward_rms.var.to(dtype=reward.dtype, device=reward.device)
        )
        return reward / scale

    def update(self, batch: dict) -> Tuple[torch.Tensor, dict]:
        """Fit predictor on `next_observations`; return bonus and log dict.

        RMS is updated after the reward is computed, same order as OOO's Learner.update_rnd.
        """
        observations = batch["observations"]
        next_observations = batch["next_observations"]

        per_n = self._feature_sqerr(next_observations).mean(dim=-1)
        mask = torch.rand(per_n.shape[0], device=per_n.device) < self.update_proportion
        denom = mask.sum().clamp(min=1)
        loss = (per_n * mask).sum() / denom

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        with torch.no_grad():
            reward = self.intrinsic_reward(next_observations)
        self.reward_rms.update(reward)
        self.obs_rms.update(observations)

        return reward.detach(), {
            "train/rnd_loss": scalar(loss),
            "train/rnd_reward_mean": float(self.reward_rms.mean.item()),
            "train/rnd_reward_var": float(self.reward_rms.var.item()),
        }
