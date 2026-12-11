import inspect

from . import (
    ddpg,
    td3,
    sac,
    bcq,
    cql,
    awac,
    iql,
    ooo_iql,
    recap,
    td3_bc,
    onestep_fb,
    ifb,
    fb,
)

ALGO_REGISTERY = {
    "ddpg": ddpg,
    "td3": td3,
    "sac": sac,
    "bcq": bcq,
    "cql": cql,
    "awac": awac,
    "iql": iql,
    "ooo_iql": ooo_iql,
    "recap": recap,
    "td3_bc": td3_bc,
    "onestep_fb": onestep_fb,
    "ifb": ifb,
    "fb": fb,
}


def choose_algo(name: str):
    if name in ALGO_REGISTERY:
        return ALGO_REGISTERY[name]
    else:
        raise ValueError(
            f"Unsupported algorithm {name}"
            f"Available algorithms {','.join(ALGO_REGISTERY)}"
        )


def make_agent(
    Agent, observation_example, action_example, cfg, *, device, action_space
):
    """Pass optional ctor kwargs (e.g. CQL's action_space) only if Agent accepts them."""
    kwargs = {"device": device}
    if "action_space" in inspect.signature(Agent.__init__).parameters:
        kwargs["action_space"] = action_space
    return Agent(observation_example, action_example, cfg, **kwargs)
