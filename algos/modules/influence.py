"""First-order influence of a transition on IQL exploit return.

The OOO objective is bilevel: collect D_on so that A_ext(D_off ∪ D_on)
has high J. If A_ext is locally an ERM step on IQL losses, the influence
of adding z is (Hampel 1974; Koh & Liang 2017; Pruthi et al. 2020)

    I(z) = - ⟨∇_θ f(θ), ∇_θ ℓ(θ; z)⟩

with f a differentiable surrogate of J. For IQL's Gaussian actor and AWR
extraction, the actor-space linearization is closed form:

    I_π(s,a) = w(s,a) (a - μ(s)) · ∇_a Q(s, μ(s))
    w(s,a)   = exp(β (Q(s,a) - V(s)))

This is the first-order change in Q(s, μ(s)) after one AWR step on z.
An optional TD term scores on-policy value-of-information (OED).

Scores are detached rewards for the explore agent only. A_ext is unchanged.
"""

from __future__ import annotations

import torch

from .rnd import RunningMeanStd
from train_utils import scalar


def _col(x: torch.Tensor) -> torch.Tensor:
    return x.unsqueeze(-1) if x.ndim == 1 else x


@torch.no_grad()
def _awr_weight(exploit, observations, actions) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_sa = exploit.critic_target(observations, actions)
    value = exploit.value(observations)
    adv = q_sa - value
    weight = (exploit.cfg.beta * adv).exp().clamp(max=100.0)
    if exploit.cfg.normalize_adv:
        weight = weight / (weight.mean() + 1e-8)
    return _col(weight), _col(adv), _col(q_sa)


def _action_q_grad(exploit, observations) -> tuple[torch.Tensor, torch.Tensor]:
    """∇_a Q_target(s, μ(s)) and the current exploit mean μ(s)."""
    with torch.no_grad():
        mu = exploit.actor(observations, deterministic=True)
    mu_leaf = mu.detach().requires_grad_(True)
    q_mu = exploit.critic_target(observations, mu_leaf)
    q_grad = torch.autograd.grad(q_mu.sum(), mu_leaf, create_graph=False)[0]
    return mu.detach(), q_grad.detach()


def raw_influence(
    exploit,
    batch: dict,
    *,
    q_coef: float = 0.0,
    action_bandwidth: float = 0.5,
) -> tuple[torch.Tensor, dict]:
    """Per-transition influence. Returns (score [B,1], diagnostics)."""
    observations = batch["observations"]
    actions = batch["actions"]
    rewards = _col(batch["rewards"])
    terminated = _col(batch["terminated"])
    next_observations = batch["next_observations"]

    weight, adv, q_sa = _awr_weight(exploit, observations, actions)
    mu, q_grad = _action_q_grad(exploit, observations)
    mu = torch.nan_to_num(mu, nan=0.0, posinf=0.0, neginf=0.0)
    q_grad = torch.nan_to_num(q_grad, nan=0.0, posinf=0.0, neginf=0.0)
    weight = torch.nan_to_num(weight, nan=0.0, posinf=100.0, neginf=0.0)
    adv = torch.nan_to_num(adv, nan=0.0, posinf=0.0, neginf=0.0)
    q_sa = torch.nan_to_num(q_sa, nan=0.0, posinf=0.0, neginf=0.0)

    pull = ((actions - mu) * q_grad).sum(dim=-1, keepdim=True)
    pull = torch.nan_to_num(pull, nan=0.0, posinf=0.0, neginf=0.0)
    i_pi = torch.nan_to_num(weight * pull, nan=0.0, posinf=0.0, neginf=0.0)

    with torch.no_grad():
        target = rewards + exploit.cfg.gamma * (1.0 - terminated) * exploit.value(next_observations)
        td = q_sa - target
        action_mse = (actions - mu).pow(2).mean(dim=-1, keepdim=True)
        bw = max(float(action_bandwidth), 1e-6)
        kernel = torch.exp(-action_mse / (2.0 * bw * bw))
        i_q = torch.nan_to_num(td.abs() * kernel, nan=0.0, posinf=0.0, neginf=0.0)

    score = torch.nan_to_num(i_pi + float(q_coef) * i_q, nan=0.0, posinf=0.0, neginf=0.0)
    info = {
        "train/ioe_raw_mean": scalar(score.mean()),
        "train/ioe_pi_mean": scalar(i_pi.mean()),
        "train/ioe_q_mean": scalar(i_q.mean()),
        "train/ioe_weight_mean": scalar(weight.mean()),
        "train/ioe_adv_mean": scalar(adv.mean()),
        "train/ioe_td_abs_mean": scalar(td.abs().mean()),
        "train/ioe_pos_rate": scalar((score > 0).float().mean()),
    }
    return score, info


def spearman_rank(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Spearman ρ without scipy. x, y are flattened."""

    def ranks(t: torch.Tensor) -> torch.Tensor:
        return t.reshape(-1).argsort().argsort().float()

    rx = ranks(x)
    ry = ranks(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = (rx.norm() * ry.norm()).clamp(min=1e-8)
    return (rx * ry).sum() / denom


class InfluenceEstimator:
    """Running-scale IOE bonus, same RMS convention as RND (divide by √var)."""

    def __init__(
        self,
        *,
        q_coef: float = 0.0,
        action_bandwidth: float = 0.5,
        device: str = "cpu",
    ):
        self.q_coef = q_coef
        self.action_bandwidth = action_bandwidth
        self.device = device
        self.score_rms = RunningMeanStd(shape=(), device=device)

    def update(self, exploit, batch: dict, collect_info: bool = True) -> tuple[torch.Tensor, dict]:
        raw, raw_info = raw_influence(
            exploit,
            batch,
            q_coef=self.q_coef,
            action_bandwidth=self.action_bandwidth,
        )
        raw = raw.detach()
        finite = torch.isfinite(raw)
        nonfinite_rate = 1.0 - finite.float().mean()
        if bool((~finite).any()):
            raw = torch.where(finite, raw, torch.zeros_like(raw))
        scale = torch.sqrt(self.score_rms.var).clamp(min=1e-8)
        bonus = raw / scale
        self.score_rms.update(raw.squeeze(-1))

        info = {}
        if collect_info:
            info = raw_info
            info["train/ioe_bonus_mean"] = scalar(bonus.mean())
            info["train/ioe_score_var"] = scalar(self.score_rms.var)
            info["train/ioe_nonfinite_rate"] = scalar(nonfinite_rate)
        return bonus, info

    def export_state(self) -> dict:
        return {
            "q_coef": float(self.q_coef),
            "action_bandwidth": float(self.action_bandwidth),
            "score_rms": self.score_rms.state_dict(),
        }

    def load_exported_state(self, state: dict) -> None:
        self.q_coef = float(state.get("q_coef", self.q_coef))
        self.action_bandwidth = float(state.get("action_bandwidth", self.action_bandwidth))
        if "score_rms" in state:
            self.score_rms.load_state_dict(state["score_rms"])
