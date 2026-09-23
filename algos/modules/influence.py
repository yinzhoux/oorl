"""First-order influence of a transition on IQL exploit return.

The OOO objective is bilevel: collect D_on so that A_ext(D_off ∪ D_on)
has high J. If A_ext is locally an ERM step on IQL losses, the influence
of adding z is (Hampel 1974; Koh & Liang 2017; Pruthi et al. 2020)

    I(z) = - ⟨∇_θ f(θ), ∇_θ ℓ(θ; z)⟩

with f a differentiable surrogate of J. For IQL's Gaussian actor and AWR
extraction, the actor-space linearization is closed form:

    I_π(s,a) = w(s,a) (a − μ(s)) · ∇_a Q(s, μ(s))
    w(s,a)   = exp(β (Q(s,a) - V(s)))

This is the first-order change in Q(s, μ(s)) after one AWR step on z.
An optional TD term scores on-policy value-of-information (OED).

Scores are detached rewards for the explore agent only. A_ext is unchanged.
"""

from __future__ import annotations

import math

import torch

from .rnd import RunningMeanStd
from train_utils import scalar

_LOG_WEIGHT_MAX = math.log(100.0)
_Q_GRAD_ABS_MAX = 10.0


def _col(x: torch.Tensor) -> torch.Tensor:
    return x.unsqueeze(-1) if x.ndim == 1 else x


def _unwrap(module):
    return getattr(module, "_orig_mod", module)


def _finite(t: torch.Tensor, *, nan=0.0, posinf=0.0, neginf=0.0) -> torch.Tensor:
    return torch.nan_to_num(t, nan=nan, posinf=posinf, neginf=neginf)


def _finite_mean(t: torch.Tensor) -> torch.Tensor:
    """Mean of finite entries; 0 if none. Keeps wandb diagnostics defined."""
    x = t.detach().reshape(-1)
    x = x[torch.isfinite(x)]
    if x.numel() == 0:
        return t.detach().reshape(-1).new_zeros(())
    return x.mean()


@torch.no_grad()
def _awr_weight(exploit, observations, actions) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    critic = _unwrap(exploit.critic_target)
    value_net = _unwrap(exploit.value)
    q_sa = _finite(critic(observations, actions))
    value = _finite(value_net(observations))
    adv = q_sa - value
    logit = (exploit.cfg.beta * adv).clamp(min=-20.0, max=_LOG_WEIGHT_MAX)
    weight = logit.exp()
    if exploit.cfg.normalize_adv:
        weight = weight / (weight.mean() + 1e-8)
    return _col(weight), _col(adv), _col(q_sa)


def _action_q_grad(exploit, observations) -> tuple[torch.Tensor, torch.Tensor]:
    """∇_a Q_target(s, μ(s)) and the current exploit mean μ(s)."""
    actor = _unwrap(exploit.actor)
    critic = _unwrap(exploit.critic_target)
    with torch.no_grad():
        mu = actor(observations, deterministic=True)
    mu = _finite(mu)
    mu = torch.clamp(mu, -1.0 + 1e-6, 1.0 - 1e-6)
    mu_leaf = mu.detach().requires_grad_(True)
    q_mu = critic(observations, mu_leaf)
    q_grad = torch.autograd.grad(q_mu.sum(), mu_leaf, create_graph=False)[0]
    q_grad = _finite(q_grad, posinf=_Q_GRAD_ABS_MAX, neginf=-_Q_GRAD_ABS_MAX)
    q_grad = q_grad.clamp(-_Q_GRAD_ABS_MAX, _Q_GRAD_ABS_MAX)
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
    actions = _finite(batch["actions"])
    rewards = _finite(_col(batch["rewards"]))
    terminated = _col(batch["terminated"])
    next_observations = batch["next_observations"]

    weight, adv, q_sa = _awr_weight(exploit, observations, actions)
    mu, q_grad = _action_q_grad(exploit, observations)

    pull = ((actions - mu) * q_grad).sum(dim=-1, keepdim=True)
    pull = _finite(pull)
    i_pi = _finite(weight * pull)

    with torch.no_grad():
        value_net = _unwrap(exploit.value)
        target = rewards + exploit.cfg.gamma * (1.0 - terminated) * _finite(value_net(next_observations))
        td = q_sa - target
        action_mse = (actions - mu).pow(2).mean(dim=-1, keepdim=True)
        bw = max(float(action_bandwidth), 1e-6)
        kernel = torch.exp(-action_mse / (2.0 * bw * bw))
        i_q = _finite(td.abs() * kernel)

    score = _finite(i_pi + float(q_coef) * i_q)
    info = {
        "train/ioe_raw_mean": scalar(_finite_mean(score)),
        "train/ioe_pi_mean": scalar(_finite_mean(i_pi)),
        "train/ioe_q_mean": scalar(_finite_mean(i_q)),
        "train/ioe_weight_mean": scalar(_finite_mean(weight)),
        "train/ioe_adv_mean": scalar(_finite_mean(adv)),
        "train/ioe_td_abs_mean": scalar(_finite_mean(td.abs())),
        "train/ioe_pos_rate": scalar((score > 0).float().mean()),
        "train/ioe_qgrad_abs_mean": scalar(_finite_mean(q_grad.abs())),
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
        bonus = _finite(bonus)
        self.score_rms.update(raw.squeeze(-1))

        info = {}
        if collect_info:
            info = raw_info
            info["train/ioe_bonus_mean"] = scalar(_finite_mean(bonus))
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
