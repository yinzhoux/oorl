"""
SAC:
    1. Stochastic actor.
    2. Entropy regularization.
    3. Actor update with twin Q instead of q1 only.
    4. Rsample trick.
"""

import copy
from typing import Literal

import torch
from torch import nn
import numpy as np
from dataclasses import dataclass, field
from network_utils import CALLABLE_REGISTERY

from networks import StochasticActor, TwinCritic
from train_utils import TimeStats, as_log_dict, scalar


@dataclass
class AlgoConfig:
    name: str = "sac"
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4

    log_alpha_init: float = float(np.log(0.1))
    auto_alpha: bool = True
    log_alpha_lr: float = 3e-4

    activation: Literal["relu", "gelu"] = "gelu"

    # policy update delayed trick.(usually off in SAC)
    actor_delayed: int = 1

    actor_hidden_dims: list[int] = field(default_factory=lambda: [256, 256])
    actor_post_process: Literal["tanh", "clamp", "none"] = (
        "tanh"  # None | torch.tanh | network_utils.clamp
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
        self.actor = StochasticActor(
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

        if self.cfg.auto_alpha:
            self.entropy_target = -action_example.shape[-1]
            self.log_alpha = torch.tensor(
                self.cfg.log_alpha_init,
                dtype=torch.float32,
                device=device,
                requires_grad=True,
            )
            self.log_alpha_optimizer = torch.optim.Adam(
                params=[{"params": [self.log_alpha], "lr": self.cfg.log_alpha_lr}],
                fused=cfg.fused_adam,
            )
        else:
            self.log_alpha = torch.tensor(
                self.cfg.log_alpha_init,
                dtype=torch.float32,
                device=device,
                requires_grad=False,
            )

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
            target = batch["rewards"] + self.cfg.gamma * (
                1 - batch["terminated"]
            ).float() * (next_values - self.alpha * log_probs)
        return target, next_values, log_probs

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
        action, log_probs = self.actor(batch["observations"])
        q = self.critic(batch["observations"], action)
        loss = -q.mean() + self.alpha.detach() * log_probs.mean()
        info = {
            "train/actor_loss": scalar(loss),
            "train/log_prob": scalar(log_probs.mean()),
            "train/entropy": scalar((-log_probs).mean()),
            "train/q": scalar(q.mean()),
            "train/policy_abs_action": scalar(action.abs().mean()),
            "train/alpha": scalar(self.alpha),
        }
        return loss, info, log_probs

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def log_alpha_loss(self, log_probs):
        loss = -(self.log_alpha * (log_probs.detach() + self.entropy_target)).mean()
        infos = {
            "train/log_alpha_loss": scalar(loss),
            "train/entropy_target": self.entropy_target,
        }
        return loss, infos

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

            if self.cfg.auto_alpha:
                log_alpha_loss, log_alpha_info = self.log_alpha_loss(log_probs)
                self.log_alpha_optimizer.zero_grad(
                    set_to_none=self.cfg.zero_grad_set_to_none
                )
                log_alpha_loss.backward()
                self.log_alpha_optimizer.step()
                infos.update(log_alpha_info)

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
