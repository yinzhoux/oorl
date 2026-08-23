from . import ddpg
from . import td3

__all__ = [
    "ddpg",
    "td3"
]

def choose_algo(name: str):
    if name == 'ddpg':
        return ddpg
    elif name == 'td3':
        return td3
    else:
        raise ValueError(f'Algorithm {name} is not supported now.')