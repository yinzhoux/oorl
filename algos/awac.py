"""
AWAC.
"""

import copy
import torch
import torch.nn as nn
import numpy as np
from network_utils import CALLABLE_REGISTERY
from dataclasses import dataclass, field

from networks import BackboneSharedStochasticActor, TwinCritic
from train_utils import TimeStats, as_log_dict, scalar
from typing import Literal


@dataclass
class AlgoConfig:
    name: str = "awac"
    gamma: float = 0.99
    tau: float = 0.005
    awac_lambda: float = 1.0
    v_estimate_sample_num: int = 2
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4

    activation: Literal["relu", "gelu"] = "gelu"

    # policy update delayed trick.
    actor_delayed: int = 1

    actor_hidden_dims: list[int] = field(default_factory=lambda: [256, 256])
    actor_post_process: Literal["tanh", "clamp", "none"] = (
        "clamp"  # None | torch.tanh | network_utils.clamp
    )

    critic_hidden_dims: list[int] = field(default_factory=lambda: [256, 256])
    # clipped double Q trick.
    critic_mode: str = "min"  # or mean

    fused_adam: bool = True
    zero_grad_set_to_none: bool = True
    compile_nets: bool = True


class Agent:
    def __init__(
        self, observation_example, action_example, cfg: AlgoConfig, device: str = "cpu"
    ):
        self.cfg = cfg
        self.device = device

        activation = CALLABLE_REGISTERY[cfg.activation]
        actor_post_process = CALLABLE_REGISTERY[cfg.actor_post_process]

        self.actor = BackboneSharedStochasticActor(
            action_example=action_example,
            observation_example=observation_example,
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

        if cfg.compile_nets:
            self.actor = torch.compile(self.actor)
            self.critic = torch.compile(self.critic)
            self.critic_target = torch.compile(self.critic_target)

        self._critic_update = 0
        self.time_stats = TimeStats()

    def _action(self, observation, a_low: float = 0.0, a_high: float = 0.0):
        """
        For rollout.
        """
        action, _ = self.actor(observation)
        if a_low < a_high:
            clipped_action = torch.clamp(action, min=a_low, max=a_high)
            return clipped_action
        else:
            return action

    def compute_target(self, batch):
        with torch.no_grad():
            next_actions, log_probs = self.actor(batch["next_observations"])
            next_values = self.critic_target(batch["next_observations"], next_actions)
            target = (
                batch["rewards"]
                + self.cfg.gamma * (1 - batch["terminated"]).float() * next_values
            )
        return target, next_values, log_probs

    def compute_advantage(self, batch):
        with torch.no_grad():
            q = self.critic(batch["observations"], batch["actions"])
            observations_repeated = torch.repeat_interleave(
                batch["observations"][:, torch.newaxis, :],
                repeats=self.cfg.v_estimate_sample_num,
                dim=1,
            )
            actions_repeated, _ = self.actor(observations_repeated)
            q_batch = self.critic(observations_repeated, actions_repeated)
            v = torch.mean(q_batch, dim=1, keepdim=False)
            adv = q - v
        return adv

    def critic_loss(self, batch):
        with torch.no_grad():
            target, next_values, next_log_probs = self.compute_target(batch)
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
            "train/next_log_prob": scalar(next_log_probs.mean()),
            "train/batch_mean_abs_action": scalar(batch["actions"].abs().mean()),
            "train/batch_mean_reward": scalar(batch["rewards"].mean()),
        }
        return loss, info

    def actor_loss(self, batch):
        actions = batch["actions"]
        observations = batch["observations"]
        log_probs = self.actor.log_probs(observations, actions)
        adv = self.compute_advantage(batch)
        loss = -log_probs * (adv / self.cfg.awac_lambda).exp().clamp(max=20)
        loss = torch.mean(loss)

        info = {
            "train/actor_loss": scalar(loss),
            "train/log_prob": scalar(log_probs.mean()),
            "train/adv": scalar(adv.mean()),
        }
        return loss, info, log_probs

    def update(self, batch):
        infos = {}
        self._critic_update += 1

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

        if self._critic_update % self.cfg.actor_delayed == 0:
            with self.time_stats.span("actor"):
                actor_loss, actor_info, log_probs = self.actor_loss(batch)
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
                else:
                    action = self.actor(observation, deterministic=True)
                    return action

        return func
