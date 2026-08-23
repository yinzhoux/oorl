from . import ddpg
from . import td3
from . import sac

__all__ = [
    "ddpg",
    "td3",
    "sac"
]

def choose_algo(name: str):
    if name == 'ddpg':
        return ddpg
    elif name == 'td3':
        return td3
    elif name == 'sac':
        return sac
    else:
        raise ValueError(f'Algorithm {name} is not supported now.')