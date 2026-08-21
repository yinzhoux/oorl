import torch.nn as nn
from typing import Tuple

def make_mlp(hidden_dims: Tuple[int], activation: nn.GELU):
    net = nn.Sequential()
    for i in range(len(hidden_dims)-1):
        net.append(nn.Linear(hidden_dims[i], hidden_dims[i+1]))
        if i < len(hidden_dims) - 2:
            net.append(activation())
    return net
