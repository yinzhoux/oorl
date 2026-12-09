"""
IQL for OOO-style decoupled exploration / exploitation.

Explore agent trains on r + alpha * RND; only it interacts with the env.
Exploit (follow) agent trains in parallel on task reward only and is the
eval / output policy. Final offline retrain of a fresh exploit is handled
in main_offline2online2offline.py.
"""

from dataclasses import dataclass, field
from typing import Literal
import numpy as np
import torch
from . import iql
from .modules.rnd import RND
from train_utils import TimeStats, add_prefix, scalar


@dataclass
class AlgoConfig:
    name: str = "ooo_iql"
    gamma: float = 0.99
    tau: float = 0.005
    expectile_f: float = 0.7
    beta: float = 3.0
    normalize_adv: bool = False

    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    value_lr: float = 3e-4

    activation: Literal["relu", "gelu"] = "gelu"

    actor_delayed: int = 1

    actor_hidden_dims: list[int] = field(default_factory=lambda: [256, 256, 256])
    actor_post_process: Literal["tanh", "clamp", "none"] = "clamp"

    critic_hidden_dims: list[int] = field(default_factory=lambda: [256, 256, 256])
    critic_mode: str = "min"

    value_hidden_dims: list[int] = field(default_factory=lambda: [256, 256, 256])

    fused_adam: bool = True
    zero_grad_set_to_none: bool = True
    compile_nets: bool = True

    # RND (explore side only)
    rnd_hidden_dims: list[int] = field(default_factory=lambda: [512, 512])
    rnd_lr: float = 1e-4
    rnd_update_proportion: float = 0.25
    intrinsic_scale: float = 0.5


def make_iql_cfg(cfg: AlgoConfig) -> iql.AlgoConfig:
    """Build a plain IQL config with the same RL hyperparams (for retrain)."""
    out = iql.AlgoConfig(
        name="iql",
        gamma=cfg.gamma,
        tau=cfg.tau,
        expectile_f=cfg.expectile_f,
        beta=cfg.beta,
        normalize_adv=cfg.normalize_adv,
        actor_lr=cfg.actor_lr,
        critic_lr=cfg.critic_lr,
        value_lr=cfg.value_lr,
        actor_delayed=cfg.actor_delayed,
        actor_post_process=cfg.actor_post_process,
        critic_mode=cfg.critic_mode,
        fused_adam=cfg.fused_adam,
        zero_grad_set_to_none=cfg.zero_grad_set_to_none,
        compile_nets=cfg.compile_nets,
    )
    out.activation = cfg.activation
    out.actor_hidden_dims = cfg.actor_hidden_dims
    out.critic_hidden_dims = cfg.critic_hidden_dims
    out.value_hidden_dims = cfg.value_hidden_dims
    return out


class Agent:
    def __init__(
        self,
        observation_example,
        action_example,
        cfg: AlgoConfig,
        device: str = "cpu",
    ):
        self.cfg = cfg
        self.device = device
        self.observation_example = observation_example
        self.action_example = action_example

        iql_cfg = make_iql_cfg(cfg)
        self.explore = iql.Agent(
            observation_example, action_example, iql_cfg, device=device
        )
        self.exploit = iql.Agent(
            observation_example, action_example, iql_cfg, device=device
        )

        self.rnd = RND(
            observation_example,
            hidden_dims=cfg.rnd_hidden_dims,
            lr=cfg.rnd_lr,
            update_proportion=cfg.rnd_update_proportion,
            device=device,
        )

        self.exploit_updates = 0
        self.time_stats = TimeStats()

    def _with_intrinsic(self, batch: dict, r_i: torch.Tensor) -> dict:
        """Shallow-copy batch with task reward + scaled RND bonus for explore Q."""
        out = dict(batch)
        ri = r_i.unsqueeze(-1) if r_i.ndim == 1 else r_i
        out["rewards"] = batch["rewards"] + self.cfg.intrinsic_scale * ri
        return out

    def update(self, batch, update_actor: bool = True, collect_info: bool = True):
        infos = {}

        with self.time_stats.span("rnd"):
            r_i, rnd_info = self.rnd.update(batch, collect_info=collect_info)
        if collect_info:
            infos.update(add_prefix(rnd_info, "explore/"))
            infos["explore/train/intrinsic_reward"] = scalar(r_i.mean())
            infos["explore/train/augmented_reward"] = scalar(
                (batch["rewards"].squeeze(-1) + self.cfg.intrinsic_scale * r_i).mean()
            )

        with self.time_stats.span("explore"):
            explore_batch = self._with_intrinsic(batch, r_i)
            explore_info = self.explore.update(
                explore_batch, update_actor=update_actor, collect_info=collect_info
            )
        if collect_info:
            infos.update(add_prefix(explore_info, "explore/"))

        with self.time_stats.span("exploit"):
            exploit_info = self.exploit.update(
                batch, update_actor=update_actor, collect_info=collect_info
            )
        self.exploit_updates += 1
        if collect_info:
            infos.update(add_prefix(exploit_info, "exploit/"))

        return infos

    def get_rollout_policy(self, explore=True):
        if explore:
            return self.explore.get_rollout_policy(explore=True)

        def func(observation):
            if isinstance(observation, np.ndarray):
                observation = torch.from_numpy(observation).to(
                    self.device, dtype=torch.float
                )
            with torch.no_grad():
                return self.exploit.actor(observation, deterministic=True)

        return func
