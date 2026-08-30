from . import ddpg
from . import td3
from . import sac
from . import bcq

__all__ = [
    "ddpg",
    "td3",
    "sac",
    "bcq",
]

def choose_algo(name: str):
    if name == 'ddpg':
        return ddpg
    elif name == 'td3':
        return td3
    elif name == 'sac':
        return sac
    elif name == 'bcq':
        return bcq
    else:
        raise ValueError(f'Algorithm {name} is not supported now.')