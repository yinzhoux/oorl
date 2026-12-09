"""
BCQ (Batch-Constrained Q-learning).
    1. Conditional VAE models the behavior policy.
    2. Perturbation net residual-adjusts VAE actions, clipped by phi.
    3. Target = r + gamma * max_{a' ~ VAE, perturbed} Q_target(s', a').
    4. Soft clipped double-Q (lambda mix of min/max).
"""

import copy
import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass, field
from typing import Literal

from networks import TwinCritic
from train_utils import TimeStats, as_log_dict, scalar
from network_utils import make_mlp, CALLABLE_REGISTERY
from .modules.vae import ConditionalVAE


@dataclass
class AlgoConfig:
    name: str = "bcq"
    gamma: float = 0.99
    tau: float = 0.005
    critic_lr: float = 3e-4

    activation: Literal["relu", "gelu"] = "gelu"

    action_clamp: bool = False
    action_low: float = 0.0
    action_high: float = 0.0

    critic_hidden_dims: list[int] = field(default_factory=lambda: [256, 256])
    # clipped double Q trick. (ref: https://spinningup.openai.com/en/latest/algorithms/td3.html#:~:text=Next%3A%20clipped%20double%2DQ%20learning.)
    critic_mode: str = "min"  # or mean (standard TD3 uses `min`).
    # BCQ soft clipped double-Q: lambda * min(Q1,Q2) + (1-lambda) * max(Q1,Q2)
    lmbda: float = 0.75

    # Conditional VAE cfg
    cvae_hidden_dims: list[int] = field(default_factory=lambda: [256, 256])
    cvae_beta: float = 1.0
    cvae_lr: float = 1e-3

    purturb_hidden_dims: list[int] = field(default_factory=lambda: [256, 256])
    purturb_lr: float = 1e-5
    purturb_max: float = 0.05

    # n VAE actions for critic target / eval argmax
    sample_nums: int = 10
    eval_sample_nums: int = 100

    fused_adam: bool = True
    zero_grad_set_to_none: bool = True
    compile_nets: bool = True


class Agent:
    def __init__(
        self, observation_example, action_example, cfg: AlgoConfig, device: str = "cpu"
    ):
        self.cfg = cfg
        self.device = device
        self.obs_dim = observation_example.shape[-1]
        self.act_dim = action_example.shape[-1]

        activation = CALLABLE_REGISTERY[self.cfg.activation]
        self.cvae = ConditionalVAE(
            self.obs_dim,
            self.act_dim,
            latent_dim=self.act_dim * 2,
            hidden_dims=cfg.cvae_hidden_dims,
            beta=cfg.cvae_beta,
        ).to(device)

        self.perturb_net = PurturbNet(
            self.obs_dim,
            self.act_dim,
            cfg.purturb_hidden_dims,
            cfg.purturb_max,
            activation=activation,
            action_low=cfg.action_low,
            action_high=cfg.action_high,
            action_clamp=cfg.action_clamp,
        ).to(device)

        self.critic = TwinCritic(
            observation_example=observation_example,
            action_example=action_example,
            activation=activation,
            hidden_dims=cfg.critic_hidden_dims,
            mode=cfg.critic_mode,
        ).to(device)

        self.purturb_target = copy.deepcopy(self.perturb_net).to(device)
        self.critic_target = copy.deepcopy(self.critic).to(device)

        self.purturb_optimizer = torch.optim.Adam(
            params=[
                {"params": self.perturb_net.parameters(), "lr": self.cfg.purturb_lr},
            ],
            fused=cfg.fused_adam,
        )
        self.critic_optimizer = torch.optim.Adam(
            params=[{"params": self.critic.parameters(), "lr": self.cfg.critic_lr}],
            fused=cfg.fused_adam,
        )
        self.cvae_optimizer = torch.optim.Adam(
            params=[{"params": self.cvae.parameters(), "lr": self.cfg.cvae_lr}],
            fused=cfg.fused_adam,
        )

        if cfg.compile_nets:
            self.cvae = torch.compile(self.cvae)
            self.perturb_net = torch.compile(self.perturb_net)
            self.critic = torch.compile(self.critic)
            self.purturb_target = torch.compile(self.purturb_target)
            self.critic_target = torch.compile(self.critic_target)

        self._critic_update = 0
        self.time_stats = TimeStats()

    def _clamp_action(self, action):
        if self.cfg.action_clamp and self.cfg.action_low < self.cfg.action_high:
            return torch.clamp(
                action, min=self.cfg.action_low, max=self.cfg.action_high
            )
        return action

    def _soft_update(self, src, tgt):
        for param, param_target in zip(src.parameters(), tgt.parameters()):
            param_target.data.copy_(
                (1.0 - self.cfg.tau) * param_target + self.cfg.tau * param
            )

    def sample_actions(self, observation, sample_nums: int = 10):
        """
        Sample `sample_nums` VAE actions per obs.
        observation: (B, obs_dim)
        returns obs_n (B*n, obs_dim), actions (B*n, act_dim)
        """
        obs_n = observation.repeat_interleave(sample_nums, dim=0)
        actions = self.cvae.sample(obs_n)
        actions = self._clamp_action(actions)
        return obs_n, actions

    def compute_target(self, batch):
        next_obs = batch["next_observations"]
        B = next_obs.shape[0]
        n = self.cfg.sample_nums

        next_obs_n, next_actions = self.sample_actions(next_obs, n)
        next_actions = self.purturb_target(next_obs_n, next_actions)
        next_actions = self._clamp_action(next_actions)

        q1 = self.critic_target.critic1(next_obs_n, next_actions)
        q2 = self.critic_target.critic2(next_obs_n, next_actions)
        # soft clipped double-Q
        mixed = self.cfg.lmbda * torch.min(q1, q2) + (1.0 - self.cfg.lmbda) * torch.max(
            q1, q2
        )
        next_values = mixed.reshape(B, n, 1).max(dim=1).values

        target = (
            batch["rewards"]
            + self.cfg.gamma * (1 - batch["terminated"]).float() * next_values
        )
        return target, next_values, next_actions

    def critic_loss(self, batch):
        with torch.no_grad():
            target, next_values, next_actions = self.compute_target(batch)
        pred_q1 = self.critic.critic1(batch["observations"], batch["actions"])
        pred_q2 = self.critic.critic2(batch["observations"], batch["actions"])
        loss = nn.functional.mse_loss(pred_q1, target) + nn.functional.mse_loss(
            pred_q2, target
        )
        info = {
            "train/critic_loss": scalar(loss),
            "train/q1": scalar(pred_q1.mean()),
            "train/q2": scalar(pred_q2.mean()),
            "train/q_target": scalar(target.mean()),
            "train/td_error": scalar((pred_q1 - target).abs().mean()),
            "train/next_q": scalar(next_values.mean()),
            "train/next_abs_action": scalar(next_actions.abs().mean()),
            "train/batch_mean_abs_action": scalar(batch["actions"].abs().mean()),
            "train/batch_mean_reward": scalar(batch["rewards"].mean()),
        }
        return loss, info

    def perturb_loss(self, batch):
        with torch.no_grad():
            sampled = self.cvae.sample(batch["observations"])
            sampled = self._clamp_action(sampled)
        perturbed = self.perturb_net(batch["observations"], sampled)
        perturbed = self._clamp_action(perturbed)
        q = self.critic.critic1(batch["observations"], perturbed)
        loss = -q.mean()
        info = {
            "train/perturb_loss": scalar(loss),
            "train/perturb_q": scalar(q.mean()),
            "train/perturb_abs_action": scalar(perturbed.abs().mean()),
            "train/perturb_abs_residual": scalar((perturbed - sampled).abs().mean()),
        }
        return loss, info

    def update(self, batch):
        infos = {}
        self._critic_update += 1

        with self.time_stats.span("cvae"):
            cvae_loss, cvae_info = self.cvae.loss(
                batch["observations"], batch["actions"]
            )
            self.cvae_optimizer.zero_grad(set_to_none=self.cfg.zero_grad_set_to_none)
            cvae_loss.backward()
            self.cvae_optimizer.step()
        infos.update(
            {
                "train/cvae_loss": cvae_info["loss"],
                "train/cvae_recon": cvae_info["reconstruction_loss"],
                "train/cvae_kl": cvae_info["kl_loss"],
            }
        )

        with self.time_stats.span("critic"):
            critic_loss, critic_info = self.critic_loss(batch)
            self.critic_optimizer.zero_grad(set_to_none=self.cfg.zero_grad_set_to_none)
            critic_loss.backward()
            self.critic_optimizer.step()
        infos.update(critic_info)

        with self.time_stats.span("perturb"):
            perturb_loss, perturb_info = self.perturb_loss(batch)
            self.purturb_optimizer.zero_grad(set_to_none=self.cfg.zero_grad_set_to_none)
            perturb_loss.backward()
            self.purturb_optimizer.step()
        infos.update(perturb_info)

        with self.time_stats.span("target"):
            self._soft_update(self.perturb_net, self.purturb_target)
            self._soft_update(self.critic, self.critic_target)

        return as_log_dict(infos)

    def get_rollout_policy(self, explore=True):
        # Offline eval: sample n VAE actions, perturb, pick the max-Q action.
        def func(observation):
            squeeze = False
            if isinstance(observation, np.ndarray):
                observation = torch.from_numpy(observation).to(
                    self.device, dtype=torch.float
                )
            if observation.dim() == 1:
                observation = observation.unsqueeze(0)
                squeeze = True
            n = self.cfg.eval_sample_nums
            with torch.no_grad():
                obs_n, sampled = self.sample_actions(observation, n)
                perturbed = self.perturb_net(obs_n, sampled)
                perturbed = self._clamp_action(perturbed)
                q = self.critic.critic1(obs_n, perturbed).reshape(
                    observation.shape[0], n
                )
                idx = q.argmax(dim=1)
                B = observation.shape[0]
                best = perturbed.reshape(B, n, self.act_dim)[
                    torch.arange(B, device=self.device), idx
                ]
            if squeeze:
                best = best.squeeze(0)
            return best

        return func


class PurturbNet(nn.Module):
    def __init__(
        self,
        obs_dim,
        act_dim,
        hid_dims,
        phi: float = 0.05,
        activation=nn.GELU,
        action_low: float = 0.0,
        action_high: float = 0.0,
        action_clamp: bool = False,
    ):
        super().__init__()
        self.phi = phi
        self.action_low = action_low
        self.action_high = action_high
        self.action_clamp = action_clamp
        self.net = make_mlp(
            [obs_dim + act_dim, *hid_dims, act_dim],
            activation,
        )

    def forward(self, obs, act):
        residual = torch.tanh(self.net(torch.cat([obs, act], dim=-1))) * self.phi
        out = act + residual
        if self.action_clamp and self.action_low < self.action_high:
            out = torch.clamp(out, min=self.action_low, max=self.action_high)
        return out
