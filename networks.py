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