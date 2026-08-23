import torch
import torch.nn as nn
from typing import Tuple

from network_utils import make_mlp


class DeterministedActor(nn.Module):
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
        return self.net(torch.cat([observation, action], dim=1))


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

        twinkle = torch.cat([self.last_q1, self.last_q2], dim=1)

        if self.mode == "min":
            return torch.min(twinkle, dim=1, keepdim=True).values
        elif self.mode == "mean":
            return torch.mean(twinkle, dim=1, keepdim=True)
