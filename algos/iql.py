"""
IQL.
"""


import copy
from typing import Callable, Optional

import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass

from network_utils import clamp
from networks import BackboneSharedStochasticActor, TwinCritic, ValueNet
from train_utils import TimeStats, scalar


def _raw_module(module: nn.Module) -> nn.Module:
    """Unwrap torch.compile so checkpoints stay portable."""
    return getattr(module, "_orig_mod", module)


def _sanitize_action(action: torch.Tensor) -> torch.Tensor:
    """Keep env.step / D_on finite if a head already NaN'd."""
    action = torch.nan_to_num(action, nan=0.0, posinf=1.0 - 1e-6, neginf=-1.0 + 1e-6)
    return torch.clamp(action, min=-1.0 + 1e-6, max=1.0 - 1e-6)


def _finite_loss(loss: torch.Tensor) -> bool:
    return bool(torch.isfinite(loss).all().item())

@dataclass
class AlgoConfig:
    name: str = "iql"
    gamma: float = 0.99
    tau: float = 0.005
    expectile_f: float = 0.7
    beta: float = 3.0
    normalize_adv: bool = False

    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    value_lr: float = 3e-4

    activation = nn.GELU

    # policy update delayed trick.
    actor_delayed: int = 1

    actor_hidden_dims = [256, 256, 256]
    actor_post_process: Optional[Callable] = clamp  # None | torch.tanh | network_utils.clamp

    critic_hidden_dims = [256, 256, 256]
    # clipped double Q trick.
    critic_mode: str = "min" # or mean 

    value_hidden_dims = [256, 256, 256]

    fused_adam: bool = True
    zero_grad_set_to_none: bool = True
    compile_nets: bool = True



class Agent:
    def __init__(
        self, 
        observation_example,
        action_example,
        cfg: AlgoConfig,
        device: str = "cpu"
    ):
        self.cfg = cfg
        self.device = device

        self.actor = BackboneSharedStochasticActor(
            action_example=action_example,
            observation_example=observation_example,
            post_process_module=cfg.actor_post_process,
            activation=cfg.activation,
            hidden_dims=cfg.actor_hidden_dims
        ).to(device)

        self.critic = TwinCritic(
            observation_example=observation_example,
            action_example=action_example,
            activation=cfg.activation,
            hidden_dims=cfg.critic_hidden_dims,
            mode=cfg.critic_mode
        ).to(device)

        self.value = ValueNet(
            observation_example=observation_example,
            activation=cfg.activation,
            hidden_dims=cfg.value_hidden_dims
        ).to(device)

        self.critic_target = copy.deepcopy(self.critic).to(device)

        self.actor_optimizer = torch.optim.Adam(params=[
            {"params": self.actor.parameters(), "lr": self.cfg.actor_lr},
        ], fused=cfg.fused_adam)
        self.critic_optimizer = torch.optim.Adam(params=[
            {"params": self.critic.parameters(), "lr": self.cfg.critic_lr}
        ], fused=cfg.fused_adam)
        self.value_optimizer = torch.optim.Adam(params=[
            {"params": self.value.parameters(), "lr": self.cfg.value_lr}
        ], fused=cfg.fused_adam)

        if cfg.compile_nets:
            self.actor = torch.compile(self.actor)
            self.critic = torch.compile(self.critic)
            self.value = torch.compile(self.value)
            self.critic_target = torch.compile(self.critic_target)

        self._critic_update = 0
        self.time_stats = TimeStats()


    def _action(self, observation, a_low: float = 0.0, a_high: float = 0.0):
        """
        For rollout.
        """
        action, _ = self.actor(observation)
        action = _sanitize_action(action)
        if a_low < a_high:
            clipped_action = torch.clamp(action, min=a_low, max=a_high)
            return clipped_action
        else:
            return action


    def compute_target(self, batch):
        with torch.no_grad():
            next_values = self.value(batch["next_observations"])
            target = batch["rewards"] + self.cfg.gamma * (1 - batch["terminated"]).float() * next_values
        return target, next_values


    def compute_advantage(self, batch):
        with torch.no_grad():
            q = self.critic_target(batch["observations"], batch["actions"])
            value = self.value(batch["observations"])
            adv = (self.cfg.beta * (q - value)).exp().clamp(max=100.0)
            if self.cfg.normalize_adv:
                adv = adv / (adv.mean() + 1e-8)
        return adv


    def value_loss(self, batch, collect_info: bool = True):
        observations = batch["observations"]
        actions = batch["actions"]
        with torch.no_grad():
            q = self.critic_target(observations, actions)
        value = self.value(observations)
        diff = q - value
        weight = torch.where(diff > 0, self.cfg.expectile_f, 1 - self.cfg.expectile_f)
        loss = (weight * diff.pow(2)).mean()
        if not collect_info:
            return loss, {}
        info = {
            "train/value_mean": scalar(value.mean()),
            "train/value_std": scalar(value.std()),
            "train/pos_rate": scalar((diff > 0).float().mean())
        }
        return loss, info


    def critic_loss(self, batch, collect_info: bool = True):
        with torch.no_grad():
            target, next_values = self.compute_target(batch)
        pred_q1 = self.critic.critic1(batch["observations"], batch["actions"])
        pred_q2 = self.critic.critic2(batch["observations"], batch["actions"])
        loss = nn.functional.mse_loss(pred_q1, target) + nn.functional.mse_loss(pred_q2, target)
        if not collect_info:
            return loss, {}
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


    def actor_loss(self, batch, collect_info: bool = True):
        actions = batch["actions"]
        observations = batch["observations"]
        log_probs = self.actor.log_probs(observations, actions)
        adv = self.compute_advantage(batch)
        loss = -(log_probs * adv).mean()

        if not collect_info:
            return loss, {}, log_probs
        info = {
            "train/actor_loss": scalar(loss),
            "train/log_prob": scalar(log_probs.mean()),
            "train/adv": scalar(adv.mean())
        }
        return loss, info, log_probs


    def update(self, batch, update_actor: bool = True, collect_info: bool = True):
        infos = {}
        self._critic_update += 1

        with self.time_stats.span("value"):
            value_loss, value_info = self.value_loss(batch, collect_info=collect_info)
            self.value_optimizer.zero_grad(set_to_none=self.cfg.zero_grad_set_to_none)
            if _finite_loss(value_loss):
                value_loss.backward()
                self.value_optimizer.step()
        infos.update(value_info)

        with self.time_stats.span("critic"):
            critic_loss, critic_info = self.critic_loss(batch, collect_info=collect_info)
            self.critic_optimizer.zero_grad(set_to_none=self.cfg.zero_grad_set_to_none)
            if _finite_loss(critic_loss):
                critic_loss.backward()
                self.critic_optimizer.step()
        infos.update(critic_info)

        with self.time_stats.span("target"):
            for param, param_target in zip(self.critic.parameters(), self.critic_target.parameters()):
                param_target.data.copy_((1.0 - self.cfg.tau) * param_target + param * self.cfg.tau)

        if self._critic_update % self.cfg.actor_delayed == 0 and update_actor:
            with self.time_stats.span("actor"):
                actor_loss, actor_info, _ = self.actor_loss(batch, collect_info=collect_info)
                self.actor_optimizer.zero_grad(set_to_none=self.cfg.zero_grad_set_to_none)
                if _finite_loss(actor_loss):
                    actor_loss.backward()
                    self.actor_optimizer.step()
            infos.update(actor_info)

        return infos

    def state_dict(self) -> dict:
        return {
            "actor": _raw_module(self.actor).state_dict(),
            "critic": _raw_module(self.critic).state_dict(),
            "value": _raw_module(self.value).state_dict(),
            "critic_target": _raw_module(self.critic_target).state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "value_optimizer": self.value_optimizer.state_dict(),
            "_critic_update": self._critic_update,
        }

    def load_state_dict(self, state: dict) -> None:
        _raw_module(self.actor).load_state_dict(state["actor"])
        _raw_module(self.critic).load_state_dict(state["critic"])
        _raw_module(self.value).load_state_dict(state["value"])
        _raw_module(self.critic_target).load_state_dict(state["critic_target"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.value_optimizer.load_state_dict(state["value_optimizer"])
        self._critic_update = int(state.get("_critic_update", 0))


    def get_rollout_policy(self, explore=True):
        def func(observation):
            if isinstance(observation, np.ndarray):
                observation = torch.from_numpy(observation).to(self.device, dtype=torch.float)
            with torch.no_grad():
                if explore:
                    return self._action(observation)
                action = _sanitize_action(self.actor(observation, deterministic=True))
                return action
        return func
