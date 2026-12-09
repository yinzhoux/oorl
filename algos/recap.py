"""
RECAP-style policy extraction for Gaussian actors.

Advantage is labeled as a binary condition I ∈ {−1, +1} (0 = dropped/uncond),
then the actor is trained with unweighted BC: log π(a | s, I).
Inference always conditions on I = +1 (optional CFG on the mean).

This avoids AWAC/IQL's exp(A/λ) log-π weights. Critic/value follow IQL
(expectile V, Q ← r + γ V') so A = Q(s,a) − V(s) is in-sample.
"""

import copy
from typing import Literal

import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass, field

from network_utils import CALLABLE_REGISTERY
from networks import BackboneSharedStochasticActor, TwinCritic, ValueNet
from train_utils import TimeStats, as_log_dict, scalar

# I = +1 positive, −1 negative, 0 unconditional (CFG dropout).
POS_IND = 1.0
NEG_IND = -1.0
UNCOND_IND = 0.0


@dataclass
class AlgoConfig:
    name: str = "recap"
    gamma: float = 0.99
    tau: float = 0.005
    expectile_f: float = 0.7
    # I = +1 iff A is above this batch quantile.
    adv_quantile: float = 0.7
    # Randomly replace I with 0 so the actor also models π(a|s).
    unconditional_prob: float = 0.0
    # 1.0 = sample π(a|s, I=+); >1 sharpens toward positive vs uncond mean.
    cfg_scale: float = 1.0

    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    value_lr: float = 3e-4

    activation: Literal["relu", "gelu"] = "gelu"

    actor_delayed: int = 1

    actor_hidden_dims: list[int] = field(default_factory=lambda: [256, 256, 256])
    actor_post_process: Literal["clamp", "tanh", "none"] = "clamp"

    critic_hidden_dims: list[int] = field(default_factory=lambda: [256, 256, 256])
    critic_mode: str = "min"

    value_hidden_dims: list[int] = field(default_factory=lambda: [256, 256, 256])

    fused_adam: bool = True
    zero_grad_set_to_none: bool = True
    compile_nets: bool = True


def _cond_example(observation_example):
    obs = torch.as_tensor(observation_example, dtype=torch.float32).reshape(-1)
    return torch.cat([obs, obs.new_zeros(1)])


def _append_indicator(observations, indicator):
    if indicator.shape[:-1] != observations.shape[:-1]:
        indicator = indicator.expand(*observations.shape[:-1], 1)
    return torch.cat([observations, indicator], dim=-1)


class Agent:
    def __init__(
        self, observation_example, action_example, cfg: AlgoConfig, device: str = "cpu"
    ):
        self.cfg = cfg
        self.device = device
        activation = CALLABLE_REGISTERY[cfg.activation]
        actor_post_process = CALLABLE_REGISTERY[cfg.actor_post_process]
        cond_obs = _cond_example(observation_example)
        self.actor = BackboneSharedStochasticActor(
            action_example=action_example,
            observation_example=cond_obs,
            post_process_module=actor_post_process,
            activation=activation,
            hidden_dims=cfg.actor_hidden_dims,
        ).to(device)

        self.critic = TwinCritic(
            observation_example=observation_example,
            action_example=action_example,
            activation=activation,
            hidden_dims=cfg.critic_hidden_dims,
            mode=cfg.critic_mode,
        ).to(device)

        self.value = ValueNet(
            observation_example=observation_example,
            activation=activation,
            hidden_dims=cfg.value_hidden_dims,
        ).to(device)

        self.critic_target = copy.deepcopy(self.critic).to(device)

        self.actor_optimizer = torch.optim.Adam(
            params=[
                {"params": self.actor.parameters(), "lr": self.cfg.actor_lr},
            ],
            fused=cfg.fused_adam,
        )
        self.critic_optimizer = torch.optim.Adam(
            params=[{"params": self.critic.parameters(), "lr": self.cfg.critic_lr}],
            fused=cfg.fused_adam,
        )
        self.value_optimizer = torch.optim.Adam(
            params=[{"params": self.value.parameters(), "lr": self.cfg.value_lr}],
            fused=cfg.fused_adam,
        )

        if cfg.compile_nets:
            self.actor = torch.compile(self.actor)
            self.critic = torch.compile(self.critic)
            self.value = torch.compile(self.value)
            self.critic_target = torch.compile(self.critic_target)

        self._critic_update = 0
        self.time_stats = TimeStats()

    def _indicator_like(self, observations, value: float):
        return observations.new_full(observations.shape[:-1] + (1,), value)

    def _action(self, observation, a_low: float = 0.0, a_high: float = 0.0):
        pos = _append_indicator(observation, self._indicator_like(observation, POS_IND))
        action, _ = self.actor(pos)
        if a_low < a_high:
            return torch.clamp(action, min=a_low, max=a_high)
        return action

    def compute_target(self, batch):
        with torch.no_grad():
            next_values = self.value(batch["next_observations"])
            target = (
                batch["rewards"]
                + self.cfg.gamma * (1 - batch["terminated"]).float() * next_values
            )
        return target, next_values

    def compute_advantage(self, batch):
        with torch.no_grad():
            q = self.critic_target(batch["observations"], batch["actions"])
            v = self.value(batch["observations"])
            adv = q - v
        return adv

    def _binarize_advantage(self, adv):
        thresh = torch.quantile(adv.detach(), self.cfg.adv_quantile)
        positive = adv > thresh
        indicator = torch.where(
            positive,
            adv.new_full(adv.shape, POS_IND),
            adv.new_full(adv.shape, NEG_IND),
        )
        if self.cfg.unconditional_prob > 0:
            drop = torch.rand_like(indicator) < self.cfg.unconditional_prob
            indicator = torch.where(
                drop, adv.new_full(adv.shape, UNCOND_IND), indicator
            )
        return indicator, thresh, positive

    def value_loss(self, batch):
        observations = batch["observations"]
        actions = batch["actions"]
        with torch.no_grad():
            q = self.critic_target(observations, actions)
        value = self.value(observations)
        diff = q - value
        weight = torch.where(diff > 0, self.cfg.expectile_f, 1 - self.cfg.expectile_f)
        loss = (weight * diff.pow(2)).mean()
        info = {
            "train/value_mean": scalar(value.mean()),
            "train/value_std": scalar(value.std()),
            "train/pos_rate": scalar((diff > 0).float().mean()),
        }
        return loss, info

    def critic_loss(self, batch):
        with torch.no_grad():
            target, next_values = self.compute_target(batch)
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
            "train/batch_mean_abs_action": scalar(batch["actions"].abs().mean()),
            "train/batch_mean_reward": scalar(batch["rewards"].mean()),
        }
        return loss, info

    def actor_loss(self, batch):
        adv = self.compute_advantage(batch)
        indicator, thresh, positive = self._binarize_advantage(adv)
        cond_obs = _append_indicator(batch["observations"], indicator)
        log_probs = self.actor.log_probs(cond_obs, batch["actions"])
        loss = -log_probs.mean()
        info = {
            "train/actor_loss": scalar(loss),
            "train/log_prob": scalar(log_probs.mean()),
            "train/adv": scalar(adv.mean()),
            "train/adv_thresh": scalar(thresh),
            "train/adv_pos_frac": scalar(positive.float().mean()),
        }
        return loss, info

    def update(self, batch, update_actor: bool = True):
        infos = {}
        self._critic_update += 1

        with self.time_stats.span("value"):
            value_loss, value_info = self.value_loss(batch)
            self.value_optimizer.zero_grad(set_to_none=self.cfg.zero_grad_set_to_none)
            value_loss.backward()
            self.value_optimizer.step()
        infos.update(value_info)

        with self.time_stats.span("critic"):
            critic_loss, critic_info = self.critic_loss(batch)
            self.critic_optimizer.zero_grad(set_to_none=self.cfg.zero_grad_set_to_none)
            critic_loss.backward()
            self.critic_optimizer.step()
        infos.update(critic_info)

        with self.time_stats.span("target"):
            for param, param_target in zip(
                self.critic.parameters(), self.critic_target.parameters()
            ):
                param_target.data.copy_(
                    (1.0 - self.cfg.tau) * param_target + param * self.cfg.tau
                )

        if self._critic_update % self.cfg.actor_delayed == 0 and update_actor:
            with self.time_stats.span("actor"):
                actor_loss, actor_info = self.actor_loss(batch)
                self.actor_optimizer.zero_grad(
                    set_to_none=self.cfg.zero_grad_set_to_none
                )
                actor_loss.backward()
                self.actor_optimizer.step()
            infos.update(actor_info)

        return as_log_dict(infos)

    def get_rollout_policy(self, explore=True):
        def func(observation):
            if isinstance(observation, np.ndarray):
                observation = torch.from_numpy(observation).to(
                    self.device, dtype=torch.float
                )
            with torch.no_grad():
                if explore:
                    return self._action(observation)
                pos = _append_indicator(
                    observation, self._indicator_like(observation, POS_IND)
                )
                mean = self.actor(pos, deterministic=True)
                if self.cfg.cfg_scale != 1.0:
                    unc = _append_indicator(
                        observation, self._indicator_like(observation, UNCOND_IND)
                    )
                    mean_unc = self.actor(unc, deterministic=True)
                    mean = mean_unc + self.cfg.cfg_scale * (mean - mean_unc)
                return mean

        return func
