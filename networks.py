import torch
import torch.nn as nn
from typing import Tuple

from network_utils import make_mlp


class DeterministicActor(nn.Module):
    def __init__(
        self,
        action_example,
        observation_example,
        post_process_module = None,
        activation = nn.GELU,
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
        post_process_module = None,
        activation = nn.GELU,
        hidden_dims: Tuple[int] = [256, 256],
        log_std_min: float = -20,
        log_std_max: float = 2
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
        action = dist.rsample()
        log_probs = dist.log_prob(action)

        if self.post_process_module != None:
            action = self.post_process_module(action)
            log_probs -= torch.log(
                1 - action.pow(2) + 1e-6
            )

        return action, log_probs.sum(dim=-1, keepdim=True)


    def log_probs(self, observation, action):
        mean = self.mean_net(observation)
        log_std = self.log_std_net(observation)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        dist = torch.distributions.Normal(mean, log_std.exp())
        if self.post_process_module != None:
            action = torch.clamp(action, -1+1e-6, 1-1e-6)
            transformed_action = torch.atanh(action)
            log_probs = dist.log_prob(transformed_action)
            log_probs -= torch.log(1 - action.pow(2) + 1e-6)
        else:
            log_probs = dist.log_prob(action)
        return log_probs.sum(dim=-1, keepdim=True)


class BackboneSharedStochasticActor(nn.Module):
    def __init__(
        self,
        action_example,
        observation_example,
        post_process_module = None,
        activation = nn.GELU,
        hidden_dims: Tuple[int] = [256, 256],
        log_std_min: float = -20,
        log_std_max: float = 2
    ):
        super().__init__()

        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        backbone_dims = [observation_example.shape[0], *hidden_dims]
        self.feat_net = make_mlp(backbone_dims, activation)
        self.mean_net = nn.Sequential(
            activation(),
            nn.Linear(hidden_dims[-1], action_example.shape[-1])
        )
        self.log_std_net = nn.Sequential(
            activation(),
            nn.Linear(hidden_dims[-1], action_example.shape[-1])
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
        action = dist.rsample()
        log_probs = dist.log_prob(action)

        if self.post_process_module != None:
            action = self.post_process_module(action)
            log_probs -= torch.log(
                1 - action.pow(2) + 1e-6
            )

        return action, log_probs.sum(dim=-1, keepdim=True)

    def log_probs(self, observation, action):
        feature = self.feat_net(observation)
        mean = self.mean_net(feature)
        log_std = self.log_std_net(feature)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        dist = torch.distributions.Normal(mean, log_std.exp())
        if self.post_process_module != None:
            action = torch.clamp(action, -1+1e-6, 1-1e-6)
            transformed_action = torch.atanh(action)
            log_probs = dist.log_prob(transformed_action)
            log_probs -= torch.log(1 - action.pow(2) + 1e-6)
        else:
            log_probs = dist.log_prob(action)
        return log_probs.sum(dim=-1, keepdim=True)


class Critic(nn.Module):
    def __init__(
        self,
        observation_example, 
        action_example,
        activation = nn.GELU,
        hidden_dims: Tuple[int] = [256, 256]
    ):
        super().__init__()

        net_dims = [observation_example.shape[0] + action_example.shape[0], *hidden_dims, 1]
        self.net = make_mlp(net_dims, activation)

    def forward(self, observation, action):
        return self.net(torch.cat([observation, action], dim=-1))


class TwinCritic(nn.Module):
    def __init__(
        self,
        observation_example,
        action_example,
        activation = nn.GELU,
        hidden_dims: Tuple[int] = [256, 256],
        mode: str = 'min' # or `mean`
    ):
        super().__init__()

        self.critic1 = Critic(observation_example, action_example, activation, hidden_dims)
        self.critic2 = Critic(observation_example, action_example, activation, hidden_dims)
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


class ValueNet(nn.Module):
    def __init__(
        self,
        observation_example, 
        activation = nn.GELU,
        hidden_dims: Tuple[int] = [256, 256]
    ):
        super().__init__()

        net_dims = [observation_example.shape[0], *hidden_dims, 1]
        self.net = make_mlp(net_dims, activation)

    def forward(self, observation):
        return self.net(observation)
