import numpy as np


def env_reset(env):
    out = env.reset()
    if isinstance(out, tuple) and len(out) == 2:
        return out
    return out, {}


def env_step(env, action):
    out = env.step(action)
    if len(out) == 5:
        return out
    observation, reward, done, info = out
    return observation, reward, done, False, info


def as_float(x):
    return np.asarray(x, dtype=np.float32)


def as_col(x):
    t = as_float(x).reshape(-1)
    return t[:, None]


def flatten_obs_seq(obs):
    if isinstance(obs, dict):
        if "observation" in obs:
            return flatten_obs_seq(obs["observation"])
        cols = [flatten_obs_seq(obs[k]) for k in sorted(obs.keys())]
        return np.concatenate(cols, axis=-1)
    return np.asarray(obs, dtype=np.float32)


def maybe_flatten_obs_env(env):
    import gymnasium
    from gymnasium.spaces import Box, Dict

    if not isinstance(env.observation_space, Dict):
        return env

    class FlattenDictObs(gymnasium.ObservationWrapper):
        def __init__(self, env):
            super().__init__(env)
            dummy = self.observation(env.observation_space.sample())
            self.observation_space = Box(
                low=-np.inf, high=np.inf, shape=dummy.shape, dtype=np.float32
            )

        def observation(self, obs):
            return flatten_obs_seq(obs).ravel()

    return FlattenDictObs(env)


def canonicalize(raw):
    """Normalize shapes and dtypes without changing reward semantics."""

    observations = flatten_obs_seq(raw["observations"])
    next_observations = flatten_obs_seq(raw["next_observations"])
    actions = as_float(raw["actions"])
    rewards = as_col(raw["rewards"])
    terminated = as_col(raw["terminated"])
    truncated = as_col(raw["truncated"])
    storage = {
        "observations": observations,
        "actions": actions,
        "next_observations": next_observations,
        "rewards": rewards,
        "terminated": terminated,
        "truncated": truncated,
    }

    if ("physics" in raw) != ("next_physics" in raw):
        raise ValueError("physics and next_physics must be supplied together")
    if "physics" in raw:
        storage["physics"] = raw["physics"]
        storage["next_physics"] = raw["next_physics"]

    return storage
