import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
import math
from network_utils import apply_action_post_process, log_prob_for_action, make_mlp


class DeterministicActor(nn.Module):
    def __init__(
        self,
        action_example,
        observation_example,
        post_process_module=None,
        activation=nn.GELU,
        hidden_dims: Tuple[int] = [256, 256],
    ):
        super().__init__()

        net_dims = [observation_example.shape[0], *hidden_dims, action_example.shape[0]]
        self.net = make_mlp(net_dims, activation)
        self.post_process_module = post_process_module

    def forward(self, observation):
        action = self.net(observation)
        if self.post_process_module != None:
            return self.post_process_module(action)
        return action


class StochasticActor(nn.Module):
    def __init__(
        self,
        action_example,
        observation_example,
        post_process_module=None,
        activation=nn.GELU,
        hidden_dims: Tuple[int] = [256, 256],
        log_std_min: float = -20,
        log_std_max: float = 2,
    ):
        super().__init__()

        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        net_dims = [observation_example.shape[0], *hidden_dims, action_example.shape[0]]
        self.mean_net = make_mlp(net_dims, activation)
        self.log_std_net = make_mlp(net_dims, activation)

        self.post_process_module = post_process_module

    def forward(self, observation, deterministic=False):
        if deterministic:
            mean = self.mean_net(observation)
            if self.post_process_module is not None:
                mean = self.post_process_module(mean)
            return mean

        mean = self.mean_net(observation)
        log_std = self.log_std_net(observation)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)

        dist = torch.distributions.Normal(mean, log_std.exp())
        raw_action = dist.rsample()
        log_probs = dist.log_prob(raw_action)
        action, log_probs = apply_action_post_process(
            raw_action,
            log_probs,
            self.post_process_module,
            pre_action=raw_action,
        )

        return action, log_probs.sum(dim=-1, keepdim=True)

    def log_probs(self, observation, action):
        mean = self.mean_net(observation)
        log_std = self.log_std_net(observation)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        dist = torch.distributions.Normal(mean, log_std.exp())
        log_probs = log_prob_for_action(dist, action, self.post_process_module)
        return log_probs.sum(dim=-1, keepdim=True)


class BackboneSharedStochasticActor(nn.Module):
    def __init__(
        self,
        action_example,
        observation_example,
        post_process_module=None,
        activation=nn.GELU,
        hidden_dims: Tuple[int] = [256, 256],
        log_std_min: float = -20,
        log_std_max: float = 2,
    ):
        super().__init__()

        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        backbone_dims = [observation_example.shape[0], *hidden_dims]
        self.feat_net = make_mlp(backbone_dims, activation)
        self.mean_net = nn.Sequential(
            activation(), nn.Linear(hidden_dims[-1], action_example.shape[-1])
        )
        self.log_std_net = nn.Sequential(
            activation(), nn.Linear(hidden_dims[-1], action_example.shape[-1])
        )

        self.post_process_module = post_process_module

    def forward(self, observation, deterministic=False):
        feature = self.feat_net(observation)

        if deterministic:
            mean = self.mean_net(feature)
            if self.post_process_module is not None:
                mean = self.post_process_module(mean)
            return mean

        mean = self.mean_net(feature)
        log_std = self.log_std_net(feature)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)

        dist = torch.distributions.Normal(mean, log_std.exp())
        raw_action = dist.rsample()
        log_probs = dist.log_prob(raw_action)
        action, log_probs = apply_action_post_process(
            raw_action,
            log_probs,
            self.post_process_module,
            pre_action=raw_action,
        )

        return action, log_probs.sum(dim=-1, keepdim=True)

    def log_probs(self, observation, action):
        feature = self.feat_net(observation)
        mean = self.mean_net(feature)
        log_std = self.log_std_net(feature)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        dist = torch.distributions.Normal(mean, log_std.exp())
        log_probs = log_prob_for_action(dist, action, self.post_process_module)
        return log_probs.sum(dim=-1, keepdim=True)


class Critic(nn.Module):
    def __init__(
        self,
        observation_example,
        action_example,
        activation=nn.GELU,
        layer_norm: bool = False,
        hidden_dims: Tuple[int] = [256, 256],
        value_dim: int = 1,
    ):
        super().__init__()

        net_dims = [
            observation_example.shape[0] + action_example.shape[0],
            *hidden_dims,
            value_dim,
        ]
        self.net = make_mlp(net_dims, activation, layer_norm)

    def forward(self, observation, action):
        return self.net(torch.cat([observation, action], dim=-1))


class Backward(nn.Module):
    def __init__(
        self,
        observation_example,
        action_example,
        activation=nn.GELU,
        layer_norm: bool = True,
        final_norm: bool = True,
        hidden_dims: Tuple[int] = [256, 256],
        value_dim: int = 1,
    ):
        super().__init__()

        net_dims = [
            observation_example.shape[0] + action_example.shape[0],
            *hidden_dims,
            value_dim,
        ]
        self.net = make_mlp(net_dims, activation, layer_norm, final_norm)

    def forward(self, observation, action):
        return self.net(torch.cat([observation, action], dim=-1))


class TwinCritic(nn.Module):
    def __init__(
        self,
        observation_example,
        action_example,
        activation=nn.GELU,
        layer_norm: bool = False,
        hidden_dims: Tuple[int] = [256, 256],
        value_dim: int = 1,
        mode: str = "min",  # or `mean`, `fb`
    ):
        super().__init__()

        self.critic1 = Critic(
            observation_example,
            action_example,
            activation,
            layer_norm,
            hidden_dims,
            value_dim,
        )
        self.critic2 = Critic(
            observation_example,
            action_example,
            activation,
            layer_norm,
            hidden_dims,
            value_dim,
        )
        self.mode = mode

        self.last_q1 = None
        self.last_q2 = None

    def forward(self, observation, action):
        self.last_q1 = self.critic1(observation, action)
        self.last_q2 = self.critic2(observation, action)

        twinkle = torch.cat([self.last_q1, self.last_q2], dim=-1)

        if self.mode == "min":
            return torch.min(twinkle, dim=-1, keepdim=True).values
        elif self.mode == "mean":
            return torch.mean(twinkle, dim=-1, keepdim=True)
        else:  # use last_q1, last_q2 directly.
            return None


class ValueNet(nn.Module):
    def __init__(
        self,
        observation_example,
        activation=nn.GELU,
        hidden_dims: Tuple[int] = [256, 256],
        layer_norm: bool = False,
        value_dim: int = 1,
    ):
        super().__init__()

        net_dims = [observation_example.shape[0], *hidden_dims, value_dim]
        self.net = make_mlp(net_dims, activation, layer_norm=layer_norm)

    def forward(self, observation):
        return self.net(observation)
