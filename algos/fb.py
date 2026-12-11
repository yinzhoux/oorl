"""
Vanilla FB.
"""

import copy
import math
import torch
import numpy as np
from typing import Literal
from dataclasses import dataclass, field

from network_utils import CALLABLE_REGISTERY
from train_utils import TimeStats, scalar
from networks import (
    BackboneSharedStochasticActor,
    TwinCritic,
    Backward,
)


@dataclass
class AlgoConfig:
    name: str = "fb"
    gamma: float = 0.99
    tau: float = 0.005  # polyak average parameter

    # fb
    z_dim: int = 64
    latents_task_ratio: float = 0.5  # ratio of HER in training z
    latent_norm: bool = True  # sqrt(z_dim) norm
    norm_q_loss: bool = True  # norm q loss scale to 1
    
    forward_hidden_dims: list[int] = field(default_factory=lambda: [1024, 1024, 1024])
    backward_hidden_dims: list[int] = field(default_factory=lambda: [512, 512])

    repr_agg: str = "mean"  # or "min"
    q_agg: str = "mean"  # or "min"
    orth_coeff: float = 0.5  # fb orth loss weight
    reward_temp: float = 1.0  # inference param
    weight_temperature: float = 0.05

    actor_lr: float = 3e-4
    fb_lr: float = 3e-4
    activation: Literal["relu", "gelu"] = "gelu"

    # policy update delayed trick.
    actor_delayed: int = 1

    actor_hidden_dims: list[int] = field(default_factory=lambda: [256, 256, 256])
    actor_post_process: Literal["tanh", "clamp", "none"] = (
        "clamp"  # None | torch.tanh | network_utils.clamp
    )

    # computation accel.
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

        z_example = np.zeros((cfg.z_dim,), device=observation_example.device)
        gc_observation_example = np.concat((observation_example, z_example), axis=-1)

        self.actor = BackboneSharedStochasticActor(
            action_example=action_example,
            observation_example=gc_observation_example,
            post_process_module=actor_post_process,
            activation=activation,
            hidden_dims=cfg.actor_hidden_dims,
        ).to(device)

        self.forward = TwinCritic(
            action_example=action_example,
            observation_example=gc_observation_example,
            activation=activation,
            layer_norm=True,
            hidden_dims=cfg.forward_hidden_dims,
            value_dim=cfg.z_dim,
            mode="fb",
        ).to(device)

        self.backward = Backward(
            observation_example=observation_example,
            action_example=action_example,
            activation=activation,
            layer_norm=True,
            final_norm=True,
            hidden_dims=cfg.backward_hidden_dims,
            value_dim=cfg.z_dim,
        ).to(device)

        self.forward_target = copy.deepcopy(self.forward).to(device)
        self.backward_target = copy.deepcopy(self.backward).to(device)

        self.actor_optimizer = torch.optim.Adam(
            params=[
                {"params": self.actor.parameters(), "lr": self.cfg.actor_lr},
            ],
            fused=cfg.fused_adam,
        )
        self.fb_optimizer = torch.optim.Adam(
            params=[
                {"params": self.forward.parameters(), "lr": self.cfg.fb_lr},
                {"params": self.backward.parameters(), "lr": self.cfg.fb_lr},
            ],
            fused=cfg.fused_adam,
        )

        if cfg.compile_nets:
            self.actor = torch.compile(self.actor)

        self._critic_update = 0
        self.time_stats = TimeStats()

    def sample_z(self, batch_size):
        return torch.randn((batch_size, self.cfg.z_dim)).to(self.device)

    def sample_latents(self, batch):
        observations = batch["observations"]
        actions = batch["actions"]
        batch_size = actions.shape[0]
        rand_z = self.sample_z(batch_size)

        perm = torch.randperm(batch_size)
        with torch.no_grad():
            task_z = self.backward(observations, actions)[perm]

        mask = torch.rand((batch_size, 1)) > self.cfg.latents_task_ratio
        latents = torch.where(mask.to(self.device), rand_z, task_z)

        if self.cfg.latent_norm:
            latents = (
                latents
                / (torch.linalg.norm(latents, dim=-1, keepdim=True))
                * math.sqrt(self.cfg.z_dim)
            )

        return latents

    def inference_latents(self, batch):
        observations = batch["observations"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        weights = torch.softmax(self.cfg.reward_temp * rewards, dim=0)
        backward_reprs = self.backward(observations, actions)
        weighted_reprs = (weights * rewards) * backward_reprs
        latents = torch.mean(weighted_reprs, dim=0)

        if self.cfg.latent_norm:
            latents = latents / torch.linalg.norm(latents) * math.sqrt(self.cfg.z_dim)
        return latents, {"inference/mean_reward": scalar(rewards.mean())}

    def _action(self, observation, z, a_low: float = 0.0, a_high: float = 0.0):
        """
        For rollout.
        """
        gc_observation = torch.concat((observation, z), dim=-1)
        action, _ = self.actor(gc_observation)
        if a_low < a_high:
            clipped_action = torch.clamp(action, min=a_low, max=a_high)
            return clipped_action
        else:
            return action

    def _action_log_probs(self, observation, action, z):
        gc_observation = torch.concat((observation, z), dim=-1)
        return self.actor.log_probs(gc_observation, action)

    def fb_loss(self, batch, collect_info: bool = True):
        observations = batch["observations"]
        actions = batch["actions"]
        next_observations = batch["next_observations"]
        latents = batch["latents"]
        gc_observations = torch.concat([observations, latents], dim=-1)
        gc_next_observations = torch.concat([next_observations, latents], dim=-1)
        boostrap_next_actions, log_probs = self.actor(gc_next_observations)
        batch_size = observations.shape[0]

        # compute target measure
        with torch.no_grad():
            self.forward_target(gc_next_observations, boostrap_next_actions)
            target_forward = torch.stack((self.forward_target.last_q1, self.forward_target.last_q2))
            target_backward = self.backward_target(observations, actions)
            target_succ_measures = torch.einsum(
                "eij, kj -> eik", target_forward, target_backward
            )

        # compute measure
        self.forward(gc_observations, actions)
        forward = torch.stack((self.forward.last_q1, self.forward.last_q2))
        backward = self.backward(observations, actions)
        succ_measures = torch.einsum("eij, kj -> eik", forward, backward)

        # Compute the TD LSIF loss.
        I = torch.eye(batch_size).to(self.device)
        repr_off_diag_loss = torch.vmap(lambda x: (x * (1 - I)) ** 2, 0, 0)(
            succ_measures - self.cfg.gamma * target_succ_measures[None]
        )
        repr_off_diag_loss = (
            0.5 * torch.sum(repr_off_diag_loss, dim=-1) / (batch_size - 1)
        )
        repr_off_diag_loss = torch.mean(repr_off_diag_loss)

        repr_diag_loss = -(1 - self.cfg.gamma) * torch.vmap(torch.diag, 0, 0)(
            succ_measures
        )
        repr_diag_loss = torch.mean(repr_diag_loss)

        repr_loss = repr_off_diag_loss + repr_diag_loss

        # Compute orth loss.
        covariance = backward @ backward.T
        orth_diag_loss = -torch.diag(covariance).mean()
        orth_off_diag_loss = (
            0.5 * torch.sum((covariance * (1 - I)) ** 2, dim=-1) / (batch_size - 1)
        )
        orth_off_diag_loss = orth_off_diag_loss.mean()
        orth_loss = orth_diag_loss + orth_off_diag_loss

        loss = repr_loss + self.cfg.orth_coeff * orth_loss

        if not collect_info:
            return loss, {}

        return loss, {
            "train/repr_off_diag_loss": scalar(repr_off_diag_loss),
            "train/repr_diag_loss": scalar(repr_diag_loss),
            "train/orth_off_diag_loss": scalar(orth_off_diag_loss),
            "train/orth_diag_loss": scalar(orth_diag_loss),
            "train/fb_loss": scalar(loss),
            "train/succ_measure_mean": scalar(succ_measures.mean()),
            "train/succ_measure_min": scalar(succ_measures.min()),
            "train/succ_measure_max": scalar(succ_measures.max()),
        }

    def actor_loss(self, batch, collect_info: bool = True):
        observations = batch["observations"]
        actions = batch["actions"]
        latents = batch["latents"]
        gc_observations = torch.concat([observations, latents], dim=-1)
        q_actions = self.actor(gc_observations)
        # q_actions = self._action(observations, latents)

        self.forward(gc_observations, q_actions)

        forward_repr = torch.stack((self.forward.last_q1, self.forward.last_q2))
        qs = torch.einsum("eik, ik -> ei", forward_repr, latents)
        if self.cfg.q_agg == "mean":
            q = qs.mean(dim=0)
        elif self.cfg.q_agg == "min":
            q = qs.min(dim=0)
        else:
            raise ValueError(f"invalid q_agg value {self.cfg.q_agg}.")

        q_loss = -q.mean()
        if self.cfg.norm_q_loss:
            q_loss = q_loss / scalar(q_loss).abs().clamp(min=1e-8)
        actor_loss = q_loss

        if not collect_info:
            return actor_loss, {}

        return actor_loss, {
            "actor/q_loss": scalar(q_loss),
            "actor/q_mean": scalar(q.mean()),
            "actor/q_abs_mean": scalar(q.abs().mean()),
            "actor/action_abs_scale": scalar(q_actions.abs().mean()),
        }

    def update(self, batch, update_actor: bool = True, collect_info: bool = True):
        infos = {}
        self._critic_update += 1
        batch["latents"] = self.sample_latents(batch)

        with self.time_stats.span("fb"):
            fb_loss, fb_info = self.fb_loss(batch, collect_info=collect_info)
            self.fb_optimizer.zero_grad(set_to_none=self.cfg.zero_grad_set_to_none)
            fb_loss.backward()
            self.fb_optimizer.step()
        infos.update(fb_info)

        if self._critic_update % self.cfg.actor_delayed == 0 and update_actor:
            with self.time_stats.span("actor"):
                actor_loss, actor_info = self.actor_loss(
                    batch, collect_info=collect_info
                )
                self.actor_optimizer.zero_grad(
                    set_to_none=self.cfg.zero_grad_set_to_none
                )
                actor_loss.backward()
                self.actor_optimizer.step()
            infos.update(actor_info)

        with self.time_stats.span("target"):
            for param, param_target in zip(
                self.forward.parameters(), self.forward_target.parameters()
            ):
                param_target.data.copy_(
                    (1.0 - self.cfg.tau) * param_target + param * self.cfg.tau
                )
            for param, param_target in zip(
                self.backward.parameters(), self.backward_target.parameters()
            ):
                param_target.data.copy_(
                    (1.0 - self.cfg.tau) * param_target + param * self.cfg.tau
                )

        return infos

    def get_rollout_policy(self, latent, explore=True):
        def func(observation, z=latent):
            if isinstance(observation, np.ndarray):
                observation = torch.from_numpy(observation).to(
                    self.device, dtype=torch.float
                )
            if isinstance(z, np.ndarray):
                z = torch.from_numpy(z).to(self.device, dtype=torch.float)

            with torch.no_grad():
                if explore:
                    return self._action(observation, z)
                else:
                    action = self.actor(
                        torch.concat((observation, z), dim=-1), deterministic=True
                    )
                    return action

        return func

    def save(self, path, step):
        checkpoint = {
            "step": step,
            "actor": self.actor.state_dict(),
            "forward": self.forward.state_dict(),
            "backward": self.backward.state_dict(),
            "forward_target": self.forward_target.state_dict(),
            "backward_target": self.backward_target.state_dict(),
            "actor_opt": self.actor_optimizer.state_dict(),
            "fb_opt": self.fb_optimizer.state_dict(),
            "cfg": self.cfg,
        }

        torch.save(checkpoint, path)

    def load(self, path, device="cuda"):
        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=False,
        )

        self.actor.load_state_dict(checkpoint["actor"])
        self.forward.load_state_dict(checkpoint["forward"])
        self.backward.load_state_dict(checkpoint["backward"])
        self.forward_target.load_state_dict(checkpoint["forward_target"])
        self.backward_target.load_state_dict(checkpoint["backward_target"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_opt"])
        self.fb_optimizer.load_state_dict(checkpoint["fb_opt"])
        return checkpoint["step"]
