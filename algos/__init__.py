import inspect

from . import ddpg
from . import td3
from . import sac
from . import bcq
from . import cql
from . import awac
from . import iql
from . import ooo_iql
from . import recap
from . import td3_bc
from . import onestep_fb
from . import ifb

__all__ = [
    "ddpg",
    "td3",
    "sac",
    "bcq",
    "cql",
    "awac",
    "iql",
    "ooo_iql",
    "recap",
    "td3_bc",
    "onestep_fb",
    "ifb",
    "choose_algo",
    "make_agent",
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
    elif name == 'iql-ooo':
        return ooo_iql
    elif name == 'recap':
        return recap
    elif name == 'td3_bc':
        return td3_bc
    elif name == 'onestep_fb':
        return onestep_fb
    elif name == "ifb":
        return ifb
    else:
        raise ValueError(f'Algorithm {name} is not supported now.')


def make_agent(Agent, observation_example, action_example, cfg, *, device, action_space):
    """Pass optional ctor kwargs (e.g. CQL's action_space) only if Agent accepts them."""
    kwargs = {"device": device}
    if "action_space" in inspect.signature(Agent.__init__).parameters:
        kwargs["action_space"] = action_space
    return Agent(observation_example, action_example, cfg, **kwargs)
