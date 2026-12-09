"""
TD3 + BC.
"""

import copy
from typing import Literal

import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass, field
from network_utils import CALLABLE_REGISTERY

from networks import DeterministicActor, TwinCritic
from train_utils import TimeStats, as_log_dict, scalar


@dataclass
class AlgoConfig:
    name: str = "td3_bc"
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    epsilon: float = 0.1
    # TD3 BC
    alpha: float = 2.5

    activation: Literal["relu", "gelu"] = "gelu"

    # policy update delayed trick.
    actor_delayed: int = 2

    # target action smoothing trick. (ref: https://spinningup.openai.com/en/latest/algorithms/td3.html#:~:text=First%3A%20target,actions%20are%20thus)
    target_action_smoothing: bool = True
    # target action noise = clip(epsilon, -c, c), epsilon ~ N(0, sigma)
    # target action       = clip(mu(obs) + noise, a_low, a_high), where clipping is optional
    sigma: float = 0.1
    c: float = 0.1

    actor_hidden_dims: list[int] = field(default_factory=lambda: [256, 256])
    actor_post_process: Literal["tanh", "clamp", "none"] = (
        "tanh"  # None | torch.tanh | network_utils.clamp
    )

    action_clamp: bool = False
    action_low: float = 0.0
    action_high: float = 0.0

    critic_hidden_dims: list[int] = field(default_factory=lambda: [256, 256])
    # clipped double Q trick. (ref: https://spinningup.openai.com/en/latest/algorithms/td3.html#:~:text=Next%3A%20clipped%20double%2DQ%20learning.)
    critic_mode: str = "min"  # or mean (standard TD3 uses `min`).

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
        self.actor = DeterministicActor(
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
        self.actor_target = copy.deepcopy(self.actor).to(device)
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
            self.actor_target = torch.compile(self.actor_target)
            self.critic_target = torch.compile(self.critic_target)

        self._critic_update = 0
        self.time_stats = TimeStats()

    def _action(
        self, observation, epsilon: float = 0, a_low: float = 0.0, a_high: float = 0.0
    ):
        """
        For rollout.
        """
        mean_action = self.actor(observation)
        noise = torch.randn_like(mean_action)
        unclipped_action = mean_action + epsilon * noise
        if a_low < a_high:
            clipped_action = torch.clamp(unclipped_action, min=a_low, max=a_high)
            return clipped_action
        else:
            return unclipped_action

    def compute_target(self, batch):
        next_actions = self.actor_target(batch["next_observations"])

        if self.cfg.target_action_smoothing:
            noise = torch.randn_like(next_actions) * self.cfg.sigma
            noise = torch.clamp(noise, min=-self.cfg.c, max=self.cfg.c)
            next_actions += noise

        next_values = self.critic_target(batch["next_observations"], next_actions)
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

    def actor_loss(self, batch):
        action = self.actor(batch["observations"])
        q = self.critic.critic1(batch["observations"], action)

        # bc loss
        bc_loss = (batch["actions"] - action).pow(2).mean()
        lam = self.cfg.alpha / (q.abs().mean().detach() + 1e-6)

        loss = -lam * q.mean() + bc_loss
        info = {
            "train/actor_loss": scalar(loss),
            "train/q": scalar(q.mean()),
            "train/policy_abs_action": scalar(action.abs().mean()),
            "train/bc_lam": scalar(lam),
            "train/bc_loss": scalar(bc_loss),
        }
        return loss, info

    def update(self, batch):
        infos = {}
        self._critic_update += 1

        with self.time_stats.span("critic"):
            critic_loss, critic_info = self.critic_loss(batch)
            self.critic_optimizer.zero_grad(set_to_none=self.cfg.zero_grad_set_to_none)
            critic_loss.backward()
            self.critic_optimizer.step()
        infos.update(critic_info)

        if self._critic_update % self.cfg.actor_delayed == 0:
            with self.time_stats.span("actor"):
                actor_loss, actor_info = self.actor_loss(batch)
                self.actor_optimizer.zero_grad(
                    set_to_none=self.cfg.zero_grad_set_to_none
                )
                actor_loss.backward()
                self.actor_optimizer.step()
            infos.update(actor_info)

            with self.time_stats.span("target"):
                for param, param_target in zip(
                    self.actor.parameters(), self.actor_target.parameters()
                ):
                    param_target.data.copy_(
                        (1.0 - self.cfg.tau) * param_target + self.cfg.tau * param
                    )

                for param, param_target in zip(
                    self.critic.parameters(), self.critic_target.parameters()
                ):
                    param_target.data.copy_(
                        (1.0 - self.cfg.tau) * param_target + param * self.cfg.tau
                    )

        return as_log_dict(infos)

    def get_rollout_policy(self, explore=True):
        def func(observation):
            if isinstance(observation, np.ndarray):
                observation = torch.from_numpy(observation).to(
                    self.device, dtype=torch.float
                )
            with torch.no_grad():
                if explore:
                    return self._action(observation, self.cfg.epsilon)
                else:
                    return self._action(observation)

        return func
