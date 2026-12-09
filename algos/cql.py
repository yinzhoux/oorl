"""
CQL (Conservative Q-Learning), built on SAC.

Conservative regularizer pushes down OOD Q(s, a) and up Q on dataset actions.
Three estimators of the OOD term (cfg.conservative_type):
    entropy: CQL(H) — logsumexp(Q - log μ) with μ = π and μ = Unif
    kl1:     softmax-weighted E[Q] over π samples
    kl2:     log-mean-exp of Q over π samples
"""

import copy
import math
from typing import Callable, Optional

from gymnasium.spaces.space import Space
import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass, field
from typing import Literal
import math

from networks import StochasticActor, TwinCritic, BackboneSharedStochasticActor
from train_utils import TimeStats, as_log_dict, scalar
from network_utils import CALLABLE_REGISTERY


@dataclass
class AlgoConfig:
    name: str = "cql"
    conservative_type: str = "entropy"
    # This option decides how to estimate the penalty:(Only used in `entropy` conservation version)
    #      joint estimate: logsumexp(Q(s,a)) = logsumexp(concat(pi_samples, unif_samples))
    # none-joint estimate: logsumexp(Q(s,a)) = 0.5 * (logsumexp(pi_samples) + logsumexp(unif_samples))
    penalty_joint_estimate: bool = True
    sample_n: int = 10
    conservative_factor: float = 10.0
    auto_conservative: bool = False
    log_conservative_factor_lr: float = math.log(10.0)
    # Lagrange target τ for E_μ[Q] - E_β[Q] (sum of Q1+Q2 in this impl).
    conservative_target: float = 10.0  # follow the original paper.
    deterministic_backup: bool = True  # use entropy in target computation or not.

    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-5
    critic_lr: float = 3e-4

    log_alpha_init: float = float(np.log(0.1))
    auto_alpha: bool = True
    log_alpha_lr: float = 1e-4

    activation: Literal["gelu", "relu"] = "relu"

    # policy update delayed trick.(usually off in SAC)
    actor_delayed: int = 1

    use_backbone_shared_actor: bool = True
    actor_hidden_dims: list[int] = field(default_factory=lambda: [256, 256, 256])
    actor_post_process: Literal["clamp", "tanh", "none"] = "tanh"

    critic_hidden_dims: list[int] = field(default_factory=lambda: [256, 256, 256])
    # clipped double Q trick.
    critic_mode: str = "min"  # or mean

    fused_adam: bool = True
    zero_grad_set_to_none: bool = True
    compile_nets: bool = True


class Agent:
    def __init__(
        self,
        observation_example,
        action_example,
        cfg: AlgoConfig,
        action_space: Space,
        *,
        device: str = "cpu",
    ):
        self.cfg = cfg
        self.device = device
        self.action_space = action_space
        self.action_dim = int(action_example.shape[-1])

        activation = CALLABLE_REGISTERY[cfg.activation]
        actor_post_process = CALLABLE_REGISTERY[cfg.actor_post_process]

        self.action_low = torch.as_tensor(
            np.asarray(action_space.low), dtype=torch.float32, device=device
        )
        self.action_high = torch.as_tensor(
            np.asarray(action_space.high), dtype=torch.float32, device=device
        )
        # log Unif(low, high) density on R^{act_dim}, used by CQL(H) IS.
        self._unif_log_prob = -torch.log(self.action_high - self.action_low).sum()

        if self.cfg.use_backbone_shared_actor:
            actor_cls = BackboneSharedStochasticActor
        else:
            actor_cls = StochasticActor

        self.actor = actor_cls(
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

        log_cf_init = float(np.log(self.cfg.conservative_factor))
        if self.cfg.auto_conservative:
            self.log_conservative_factor = torch.tensor(
                log_cf_init,
                dtype=torch.float32,
                device=device,
                requires_grad=True,
            )
            self.log_conservative_factor_optimizer = torch.optim.Adam(
                params=[
                    {
                        "params": [self.log_conservative_factor],
                        "lr": self.cfg.log_conservative_factor_lr,
                    }
                ],
                fused=cfg.fused_adam,
            )
        else:
            self.log_conservative_factor = torch.tensor(
                log_cf_init,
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

    def _repeat_obs(self, observations):
        # [B, obs_dim] -> [B, N, obs_dim]
        return observations[:, None, :].repeat_interleave(self.cfg.sample_n, dim=1)

    def _dataset_q_loss(self, observations, actions):
        """-E_{a ~ β}[Q1 + Q2], i.e. push Q up on dataset actions."""
        q1 = self.critic.critic1(observations, actions)
        q2 = self.critic.critic2(observations, actions)
        return -q1.mean() - q2.mean(), q1, q2

    def _policy_action_q(self, repeated_observations, query_observations=None):
        """N policy samples per state. Actor is detached: this is a critic regularizer."""
        if query_observations == None:
            query_observations = repeated_observations
        with torch.no_grad():
            pi_actions, pi_log_probs = self.actor(repeated_observations)
        pi_q1 = self.critic.critic1(query_observations, pi_actions)
        pi_q2 = self.critic.critic2(query_observations, pi_actions)
        return pi_actions, pi_log_probs, pi_q1, pi_q2

    def compute_target(self, batch):
        with torch.no_grad():
            next_actions, log_probs = self.actor(batch["next_observations"])
            next_values = self.critic_target(batch["next_observations"], next_actions)
            if self.cfg.deterministic_backup:
                target = batch["rewards"] + self.cfg.gamma * (
                    1 - batch["terminated"]
                ).float() * (next_values)
            else:
                target = batch["rewards"] + self.cfg.gamma * (
                    1 - batch["terminated"]
                ).float() * (next_values - self.alpha * log_probs)
        return target, next_values, log_probs

    def compute_entropy_conservative_loss(self, batch):
        """CQL(H): log Σ exp(Q - log μ) for μ = π and μ = Unif, minus dataset Q."""
        observations = batch["observations"]
        next_observations = batch["next_observations"]
        beta_actions = batch["actions"]
        beta_loss, _, _ = self._dataset_q_loss(observations, beta_actions)

        # repeat observations N times [batch_size, N, obs_dim]
        repeated_observations = self._repeat_obs(observations)
        repeated_next_observations = self._repeat_obs(next_observations)
        # sample actions from current policy, where log_probs shape [batch_size, N, 1]
        _, pi_log_probs, pi_q1, pi_q2 = self._policy_action_q(repeated_observations)
        _, next_pi_log_probs, next_pi_q1, next_pi_q2 = self._policy_action_q(
            repeated_next_observations, repeated_observations
        )

        # sample actions from uniform policy over the env action box
        unif = torch.rand(
            observations.shape[0],
            self.cfg.sample_n,
            self.action_dim,
            device=observations.device,
            dtype=observations.dtype,
        )
        unif_actions = self.action_low + unif * (self.action_high - self.action_low)
        unif_log_probs = self._unif_log_prob
        unif_q1 = self.critic.critic1(repeated_observations, unif_actions)
        unif_q2 = self.critic.critic2(repeated_observations, unif_actions)

        if self.cfg.penalty_joint_estimate:
            penalty_q1 = torch.logsumexp(
                torch.cat(
                    [
                        pi_q1 - pi_log_probs,
                        next_pi_q1 - next_pi_log_probs,
                        unif_q1 - unif_log_probs,
                    ],
                    dim=1,
                ),
                dim=1,
            ).mean()
            penalty_q2 = torch.logsumexp(
                torch.cat(
                    [
                        pi_q2 - pi_log_probs,
                        next_pi_q2 - next_pi_log_probs,
                        unif_q2 - unif_log_probs,
                    ],
                    dim=1,
                ),
                dim=1,
            ).mean()
        else:
            penalty_q1 = 0.333 * (
                torch.logsumexp(pi_q1 - pi_log_probs, dim=1).mean()
                + torch.logsumexp(next_pi_q1 - next_pi_log_probs, dim=1).mean()
                + torch.logsumexp(unif_q1 - unif_log_probs, dim=1).mean()
            )
            penalty_q2 = 0.333 * (
                torch.logsumexp(pi_q2 - pi_log_probs, dim=1).mean()
                + torch.logsumexp(next_pi_q2 - next_pi_log_probs, dim=1).mean()
                + torch.logsumexp(unif_q2 - unif_log_probs, dim=1).mean()
            )

        conservative_loss = penalty_q1 + penalty_q2 + beta_loss

        return conservative_loss, {
            "train/cql_penalty_q1": scalar(penalty_q1),
            "train/cql_penalty_q2": scalar(penalty_q2),
            "train/cql_beta_loss": scalar(beta_loss),
            "train/cql_conservative_loss": scalar(conservative_loss),
        }

    def compute_KL1_conservative_loss(self, batch):
        """Softmax-weighted Q over π samples: E_{a ~ softmax(Q)}[Q]."""
        observations = batch["observations"]
        beta_actions = batch["actions"]
        beta_loss, _, _ = self._dataset_q_loss(observations, beta_actions)

        repeated_observations = self._repeat_obs(observations)
        _, _, pi_q1, pi_q2 = self._policy_action_q(repeated_observations)

        penalty_loss_q1 = (torch.softmax(pi_q1, dim=1) * pi_q1).sum(dim=1).mean()
        penalty_loss_q2 = (torch.softmax(pi_q2, dim=1) * pi_q2).sum(dim=1).mean()
        penalty_loss = penalty_loss_q1 + penalty_loss_q2

        conservative_loss = penalty_loss + beta_loss
        return conservative_loss, {
            "train/cql_penalty_q1": scalar(penalty_loss_q1),
            "train/cql_penalty_q2": scalar(penalty_loss_q2),
            "train/cql_penalty": scalar(penalty_loss),
            "train/cql_beta_loss": scalar(beta_loss),
            "train/cql_conservative_loss": scalar(conservative_loss),
        }

    def compute_KL2_conservative_loss(self, batch):
        """log(1/N Σ exp(Q)) over π samples."""
        observations = batch["observations"]
        beta_actions = batch["actions"]
        beta_loss, _, _ = self._dataset_q_loss(observations, beta_actions)

        repeated_observations = self._repeat_obs(observations)
        _, _, pi_q1, pi_q2 = self._policy_action_q(repeated_observations)

        log_n = math.log(self.cfg.sample_n)
        penalty_loss_q1 = (torch.logsumexp(pi_q1, dim=1) - log_n).mean()
        penalty_loss_q2 = (torch.logsumexp(pi_q2, dim=1) - log_n).mean()
        penalty_loss = penalty_loss_q1 + penalty_loss_q2

        conservative_loss = penalty_loss + beta_loss
        return conservative_loss, {
            "train/cql_penalty_q1": scalar(penalty_loss_q1),
            "train/cql_penalty_q2": scalar(penalty_loss_q2),
            "train/cql_penalty": scalar(penalty_loss),
            "train/cql_beta_loss": scalar(beta_loss),
            "train/cql_conservative_loss": scalar(conservative_loss),
        }

    def critic_loss(self, batch):
        with self.time_stats.span("td"):
            with torch.no_grad():
                target, next_values, next_log_probs = self.compute_target(batch)
            pred_q1 = self.critic.critic1(batch["observations"], batch["actions"])
            pred_q2 = self.critic.critic2(batch["observations"], batch["actions"])
            loss = nn.functional.mse_loss(pred_q1, target) + nn.functional.mse_loss(
                pred_q2, target
            )

        ctype = self.cfg.conservative_type.lower()
        with self.time_stats.span("cql"):
            if ctype == "entropy":
                conservative_loss, conserv_infos = (
                    self.compute_entropy_conservative_loss(batch)
                )
            elif ctype == "kl1":
                conservative_loss, conserv_infos = self.compute_KL1_conservative_loss(
                    batch
                )
            elif ctype == "kl2":
                conservative_loss, conserv_infos = self.compute_KL2_conservative_loss(
                    batch
                )
            else:
                raise ValueError(
                    f"Unknown conservative_type {self.cfg.conservative_type!r}. "
                    "Use 'entropy', 'kl1', or 'kl2'."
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
        info.update(conserv_infos)
        info["train/conservative_factor"] = scalar(self.conservative_factor)

        return (
            loss + conservative_loss * self.conservative_factor.detach(),
            info,
            conservative_loss,
        )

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

    @property
    def conservative_factor(self):
        return self.log_conservative_factor.exp()

    def log_conservative_factor_loss(self, conservative_loss):
        # Dual of max_α α (gap - τ): min -α (gap - τ). Increase α when gap > τ.
        loss = -(
            self.conservative_factor
            * (conservative_loss.detach() - self.cfg.conservative_target)
        )
        infos = {
            "train/log_conservative_factor_loss": scalar(loss),
            "train/conservative_target": self.cfg.conservative_target,
            "train/conservative_gap": scalar(conservative_loss),
        }
        return loss, infos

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

        critic_loss, critic_info, conservative_loss = self.critic_loss(batch)
        with self.time_stats.span("critic_backward"):
            self.critic_optimizer.zero_grad(set_to_none=self.cfg.zero_grad_set_to_none)
            critic_loss.backward()
            self.critic_optimizer.step()
        infos.update(critic_info)

        if self.cfg.auto_conservative:
            with self.time_stats.span("conservative_factor"):
                log_cf_loss, log_cf_info = self.log_conservative_factor_loss(
                    conservative_loss
                )
                self.log_conservative_factor_optimizer.zero_grad(
                    set_to_none=self.cfg.zero_grad_set_to_none
                )
                log_cf_loss.backward()
                self.log_conservative_factor_optimizer.step()
            infos.update(log_cf_info)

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
                with self.time_stats.span("alpha"):
                    log_alpha_loss, log_alpha_info = self.log_alpha_loss(log_probs)
                    self.log_alpha_optimizer.zero_grad(
                        set_to_none=self.cfg.zero_grad_set_to_none
                    )
                    log_alpha_loss.backward()
                    self.log_alpha_optimizer.step()
                infos.update(log_alpha_info)

            with self.time_stats.span("target"):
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
                    return self._action(observation)
                else:
                    action = self.actor(observation, deterministic=True)
                    return action

        return func
