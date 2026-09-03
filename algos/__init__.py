from . import ddpg
from . import td3
from . import sac
from . import bcq
from . import cql
from . import awac
from . import iql

__all__ = [
    "ddpg",
    "td3",
    "sac",
    "bcq",
    "cql",
    "awac",
    "iql"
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
    elif name == 'cql':
        return cql
    elif name == 'awac':
        return awac
    elif name == 'iql':
        return iql
    else:
        raise ValueError(f'Algorithm {name} is not supported now.')