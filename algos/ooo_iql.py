"""
IQL for OOO-style decoupled exploration / exploitation.

Explore agent trains on r + alpha * bonus; only it interacts with the env.
Exploit (follow) agent trains in parallel on task reward only and is the
eval / output policy. Final offline retrain of a fresh exploit is handled
in main_offline2online2offline.py.

`explore_bonus`:
    rnd      — OOO paper RND novelty (baseline)
    ioe      — first-order influence of the transition on exploit J
    ioe_rnd  — IOE × RND^power (influence with OED-style diminishing coverage)
    ioe_hold — IOE + kitchen kettle-hold (additive; A_ext unchanged).
               Scores the gate by min(τ, 8)/8. Online collect writes τ;
               kitchen D_off / old 59-d npz reconstruct it from actions.
               Non-kitchen or streak=0 fall back to the bare gate.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import torch
import torch.nn as nn

from . import iql
from .modules.influence import InfluenceEstimator
from .modules.rnd import RND
from kitchen import kitchen_ihold_gate, kitchen_ihold_weight
from network_utils import clamp
from train_utils import TimeStats, add_prefix, scalar


_VALID_BONUS = ("rnd", "ioe", "ioe_rnd", "ioe_hold")


def _squeeze_streak(streak, gate):
    """Align a replay hold_streak column to the gate batch shape."""
    st = streak if torch.is_tensor(streak) else torch.as_tensor(streak, device=gate.device)
    st = st.to(device=gate.device, dtype=gate.dtype)
    while st.ndim > gate.ndim and st.shape[-1] == 1:
        st = st.squeeze(-1)
    if st.shape != gate.shape:
        st = torch.broadcast_to(st, gate.shape)
    return st


def _ioe_hold_term(batch) -> torch.Tensor:
    """Additive hold score. Missing/zero streak → bare gate (D_off / old npz).

    The hold ball is in raw kitchen qpos. After obs-norm the agent batch
    carries ``observations_raw`` from World.data_out; fall back to
    ``observations`` only when that copy is missing (unit tests / no norm).
    """
    obs = batch.get("observations_raw", batch["observations"])
    act = batch["actions"]
    gate = kitchen_ihold_gate(obs, act)
    streak = batch.get("hold_streak")
    if streak is None:
        return gate
    st = _squeeze_streak(streak, gate)
    weighted = kitchen_ihold_weight(obs, act, streak=st)
    return torch.where(st > 0, weighted, gate)


@dataclass
class AlgoConfig:
    name: str = "iql-ooo"
    gamma: float = 0.99
    tau: float = 0.005
    expectile_f: float = 0.7
    beta: float = 3.0
    normalize_adv: bool = False

    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    value_lr: float = 3e-4

    activation = nn.GELU

    actor_delayed: int = 1

    actor_hidden_dims = [256, 256, 256]
    actor_post_process: Optional[Callable] = clamp

    critic_hidden_dims = [256, 256, 256]
    critic_mode: str = "min"

    value_hidden_dims = [256, 256, 256]

    fused_adam: bool = True
    zero_grad_set_to_none: bool = True
    compile_nets: bool = True

    # Exploration bonus (explore side only). Exploit / retrain stay task-r.
    explore_bonus: str = "rnd"  # rnd | ioe | ioe_rnd | ioe_hold
    rnd_hidden_dims: Sequence[int] = (512, 512)
    rnd_lr: float = 1e-4
    rnd_update_proportion: float = 0.25
    intrinsic_scale: float = 0.5
    ioe_q_coef: float = 0.0
    ioe_action_bandwidth: float = 0.5
    ioe_coverage_power: float = 1.0
    # Additive kettle-hold gate on ioe_hold. I_π is ~0 in that window.
    ioe_hold_coef: float = 0.25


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

        bonus = (cfg.explore_bonus or "rnd").lower()
        if bonus not in _VALID_BONUS:
            raise ValueError(f"explore_bonus must be one of {_VALID_BONUS}, got {cfg.explore_bonus!r}")
        self.explore_bonus = bonus

        iql_cfg = make_iql_cfg(cfg)
        self.explore = iql.Agent(observation_example, action_example, iql_cfg, device=device)
        self.exploit = iql.Agent(observation_example, action_example, iql_cfg, device=device)

        self.rnd = None
        if bonus in ("rnd", "ioe_rnd"):
            self.rnd = RND(
                observation_example,
                hidden_dims=cfg.rnd_hidden_dims,
                lr=cfg.rnd_lr,
                update_proportion=cfg.rnd_update_proportion,
                device=device,
            )
        self.ioe = None
        if bonus in ("ioe", "ioe_rnd", "ioe_hold"):
            self.ioe = InfluenceEstimator(
                q_coef=cfg.ioe_q_coef,
                action_bandwidth=cfg.ioe_action_bandwidth,
                device=device,
            )

        self.exploit_updates = 0
        self.time_stats = TimeStats()

    def _with_intrinsic(self, batch: dict, r_i: torch.Tensor) -> dict:
        """Shallow-copy batch with task reward + scaled explore bonus."""
        out = dict(batch)
        ri = r_i.unsqueeze(-1) if r_i.ndim == 1 else r_i
        ri = torch.nan_to_num(ri, nan=0.0, posinf=0.0, neginf=0.0)
        out["rewards"] = batch["rewards"] + self.cfg.intrinsic_scale * ri
        return out

    def _exploration_bonus(self, batch, collect_info: bool) -> tuple[torch.Tensor, dict]:
        if self.explore_bonus == "rnd":
            r_i, info = self.rnd.update(batch, collect_info=collect_info)
            return r_i, add_prefix(info, "explore/")

        if self.explore_bonus == "ioe":
            r_i, info = self.ioe.update(self.exploit, batch, collect_info=collect_info)
            return r_i, add_prefix(info, "explore/")

        if self.explore_bonus == "ioe_hold":
            r_i, info = self.ioe.update(self.exploit, batch, collect_info=collect_info)
            hold = _ioe_hold_term(batch)
            if hold.ndim < r_i.ndim:
                hold = hold.unsqueeze(-1)
            hold = hold.to(device=r_i.device, dtype=r_i.dtype)
            r_i = r_i + float(self.cfg.ioe_hold_coef) * hold
            if collect_info:
                info["train/ihold_mean"] = scalar(hold.mean())
                info["train/ihold_pos_rate"] = scalar((hold > 0).float().mean())
                streak = batch.get("hold_streak")
                if streak is not None:
                    st = streak if torch.is_tensor(streak) else torch.as_tensor(streak)
                    info["train/ihold_streak_mean"] = scalar(st.float().mean())
            return r_i, add_prefix(info, "explore/")

        r_ioe, ioe_info = self.ioe.update(self.exploit, batch, collect_info=collect_info)
        r_rnd, rnd_info = self.rnd.update(batch, collect_info=collect_info)
        power = float(self.cfg.ioe_coverage_power)
        r_i = r_ioe * r_rnd.clamp(min=1e-6).pow(power)
        info = {}
        info.update(add_prefix(ioe_info, "explore/"))
        info.update(add_prefix(rnd_info, "explore/"))
        if collect_info:
            info["explore/train/ioe_rnd_bonus_mean"] = scalar(r_i.mean())
        return r_i, info

    def update(self, batch, update_actor: bool = True, collect_info: bool = True):
        infos = {}

        with self.time_stats.span("bonus"):
            r_i, bonus_info = self._exploration_bonus(batch, collect_info=collect_info)
        if collect_info:
            infos.update(bonus_info)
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

    def update_exploit_only(self, batch, update_actor: bool = True, collect_info: bool = True):
        """Task-reward IQL on the exploit head only (shared offline init)."""
        infos = {}
        with self.time_stats.span("exploit"):
            exploit_info = self.exploit.update(
                batch, update_actor=update_actor, collect_info=collect_info
            )
        self.exploit_updates += 1
        if collect_info:
            infos.update(add_prefix(exploit_info, "exploit/"))
        return infos

    def clone_exploit_to_explore(self) -> None:
        self.explore.load_state_dict(self.exploit.state_dict())

    def save_offline_ckpt(self, path, meta: Optional[dict] = None) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "oorl-ooo-offline-v1",
            "explore": self.explore.state_dict(),
            "exploit": self.exploit.state_dict(),
            "exploit_updates": int(self.exploit_updates),
            "explore_bonus": self.explore_bonus,
        }
        if self.rnd is not None:
            payload["rnd"] = self.rnd.export_state()
        if self.ioe is not None:
            payload["ioe"] = self.ioe.export_state()
        if meta:
            payload.update(meta)
        torch.save(payload, dest)
        return dest

    def load_offline_ckpt(self, path, *, heads_only: bool = True) -> dict:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        fmt = payload.get("format")
        if fmt not in (None, "oorl-ooo-offline-v1"):
            raise ValueError(f"unknown offline ckpt format {fmt!r}")
        self.exploit.load_state_dict(payload["exploit"])
        self.explore.load_state_dict(payload["explore"])
        self.exploit_updates = int(payload.get("exploit_updates", 0))
        if not heads_only:
            if self.rnd is not None and payload.get("rnd") is not None:
                self.rnd.load_exported_state(payload["rnd"])
            if self.ioe is not None and payload.get("ioe") is not None:
                self.ioe.load_exported_state(payload["ioe"])
        return payload

    def get_rollout_policy(self, explore=True):
        if explore:
            return self.explore.get_rollout_policy(explore=True)
        return self.exploit.get_rollout_policy(explore=False)
