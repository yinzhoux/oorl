import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math


class Norm(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        
    def forward(self, x) -> torch.Tensor:
        return math.sqrt(x.shape[-1]) * F.normalize(x, dim=-1)


def make_mlp(
        hidden_dims: Tuple[int], 
        activation: nn.GELU,
        layer_norm: bool = False,
        final_norm: bool = False
    ):
    net = nn.Sequential()
    for i in range(len(hidden_dims) - 1):
        net.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
        if i == len(hidden_dims) - 2:
            if final_norm:
                net.append(Norm())
            elif layer_norm:
                net.append(nn.LayerNorm(hidden_dims[i+1]))
        else:
            if layer_norm:
                net.append(nn.LayerNorm(hidden_dims[i+1]))
            net.append(activation())
    
    return net


def clamp(x, low: float = -1.0 + 1e-6, high: float = 1.0 - 1e-6):
    """Bound actions to [low, high] without tanh squashing (IQL-style)."""
    return torch.clamp(x, min=low, max=high)


def _unwrap_callable(fn):
    return getattr(fn, "__func__", fn)


def is_tanh_post_process(module) -> bool:
    return _unwrap_callable(module) is torch.tanh


def is_clamp_post_process(module) -> bool:
    return _unwrap_callable(module) is clamp


def apply_action_post_process(
    action: torch.Tensor,
    log_probs: torch.Tensor,
    post_process_module,
    *,
    pre_action: Optional[torch.Tensor] = None,
):
    """
    Apply actor post-processing and adjust log_probs when needed.

    tanh: bijective squash with Jacobian correction.
    clamp: clip only; log_probs stay on the pre-clamp Gaussian sample.
    """
    if post_process_module is None:
        return action, log_probs

    raw = pre_action if pre_action is not None else action
    action = post_process_module(raw)

    if is_tanh_post_process(post_process_module):
        log_probs = log_probs - torch.log(1 - action.pow(2) + 1e-6)

    return action, log_probs


def log_prob_for_action(
    dist: torch.distributions.Normal,
    action: torch.Tensor,
    post_process_module,
) -> torch.Tensor:
    if post_process_module is None or is_clamp_post_process(post_process_module):
        return dist.log_prob(action)

    action = torch.clamp(action, -1 + 1e-6, 1 - 1e-6)
    transformed_action = torch.atanh(action)
    log_probs = dist.log_prob(transformed_action)
    log_probs = log_probs - torch.log(1 - action.pow(2) + 1e-6)
    return log_probs


CALLABLE_REGISTERY = {
    "tanh": torch.tanh,
    "clamp": clamp,
    "none": None,
    "relu": torch.nn.ReLU,
    "gelu": torch.nn.GELU
}
