"""Load OGBench / Minari into a single transition schema, then store in Buffer."""

from dataclasses import dataclass

import numpy as np

from buffer import Buffer, TRANSITION_KEYS


def train_reward(suite: str, task_name: str, rewards):
    """Relabel rewards used for training (eval env is never wrapped).

    Minari AntMaze: dataset/env reward is 0/1 sparse; subtract 1 so Q sees a
    remaining cost-to-goal instead of collapsing on all-zero batches.
    """
    x = np.asarray(rewards, dtype=np.float32)
    if suite == "minari" and "antmaze" in task_name.lower():
        x = x - 1.0
    if x.ndim == 0:
        return float(x)
    return x


def _eval_metric(suite: str) -> str:
    return "success_rate" if suite == "ogbench" else "return"


def _as_float(x):
    return np.asarray(x, dtype=np.float32)


def _as_col(x):
    t = _as_float(x).reshape(-1)
    return t[:, None]


def canonicalize(raw: dict) -> dict:
    """Normalize suite-specific dumps to Buffer keys.

    agents bootstrap with (1 - terminated). truncated is timeout-only.
    """
    if "rewards" not in raw or "next_observations" not in raw:
        raise ValueError(
            "Offline entry expects rewards / next_observations. "
            f"keys={list(raw.keys())}"
        )

    observations = _flatten_obs_seq(raw["observations"])
    next_observations = _flatten_obs_seq(raw["next_observations"])
    actions = _as_float(raw["actions"])
    rewards = _as_col(raw["rewards"])

    if "terminated" in raw and "truncated" in raw:
        terminated = _as_col(raw["terminated"])
        truncated = _as_col(raw["truncated"])
    elif "masks" in raw:
        # OGBench-style: masks=1 bootstrap, terminals=episode end (done).
        terminated = 1.0 - _as_col(raw["masks"])
        done = _as_col(raw["terminals"]) if "terminals" in raw else terminated
        truncated = np.clip(done - terminated, 0.0, 1.0)
    elif "terminals" in raw:
        terminated = _as_col(raw["terminals"])
        truncated = np.zeros_like(terminated)
    else:
        raise ValueError(
            "Dataset needs terminated/truncated, masks, or terminals. "
            f"keys={list(raw.keys())}"
        )

    return {
        "observations": observations,
        "actions": actions,
        "next_observations": next_observations,
        "rewards": rewards,
        "terminated": terminated,
        "truncated": truncated,
    }


@dataclass
class OfflineEnv:
    env: object
    eval_env: object
    dataset: dict
    suite: str
    task_name: str

    @property
    def eval_metric(self) -> str:
        return _eval_metric(self.suite)

    def train_reward(self, reward):
        return train_reward(self.suite, self.task_name, reward)

    def make_buffer(self, train_device: str, buffer_device: str = "cpu") -> Buffer:
        return Buffer.from_dataset(
            self.dataset,
            train_device=train_device,
            buffer_device=buffer_device,
        )


def _load_ogbench(task_name: str, dataset_dir: str):
    import ogbench

    # Horizon comes from the registered env (do not override).
    env, train_dataset, _val_dataset = ogbench.make_env_and_datasets(
        task_name,
        dataset_dir=dataset_dir,
        compact_dataset=False,
    )
    eval_env = ogbench.make_env_and_datasets(
        task_name,
        env_only=True,
    )
    return env, eval_env, train_dataset


def _flatten_obs_seq(obs):
    if isinstance(obs, dict):
        if "observation" in obs:
            return _flatten_obs_seq(obs["observation"])
        cols = [_flatten_obs_seq(obs[k]) for k in sorted(obs.keys())]
        return np.concatenate(cols, axis=-1)
    return np.asarray(obs, dtype=np.float32)


def _maybe_flatten_obs_env(env):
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
            return _flatten_obs_seq(obs).ravel()

    return FlattenDictObs(env)


def _minari_to_transitions(dataset) -> dict:
    obs_list, act_list, next_list, rew_list, term_list, trunc_list = [], [], [], [], [], []

    for episode in dataset.iterate_episodes():
        obs = _flatten_obs_seq(episode.observations)
        actions = np.asarray(episode.actions, dtype=np.float32)
        rewards = np.asarray(episode.rewards, dtype=np.float32).reshape(-1)
        terms = np.asarray(episode.terminations, dtype=np.float32).reshape(-1)
        truncs = np.asarray(episode.truncations, dtype=np.float32).reshape(-1)

        t = actions.shape[0]
        if obs.shape[0] == t + 1:
            next_obs = obs[1:]
            obs = obs[:-1]
        elif obs.shape[0] == t:
            next_obs = np.concatenate([obs[1:], obs[-1:]], axis=0)
        else:
            raise ValueError(
                f"Minari episode obs/action length mismatch: obs={obs.shape}, actions={actions.shape}"
            )

        obs_list.append(obs)
        act_list.append(actions)
        next_list.append(next_obs)
        rew_list.append(rewards)
        term_list.append(terms)
        trunc_list.append(truncs)

    return {
        "observations": np.concatenate(obs_list, axis=0),
        "actions": np.concatenate(act_list, axis=0),
        "next_observations": np.concatenate(next_list, axis=0),
        "rewards": np.concatenate(rew_list, axis=0),
        "terminated": np.concatenate(term_list, axis=0),
        "truncated": np.concatenate(trunc_list, axis=0),
    }


def _load_minari(task_name: str):
    try:
        import minari
    except ImportError as e:
        raise ImportError(
            "Minari is not installed. "
            "Install with: uv pip install minari gymnasium-robotics"
        ) from e

    try:
        dataset = minari.load_dataset(task_name, download=True)
    except TypeError:
        minari.download_dataset(task_name)
        dataset = minari.load_dataset(task_name)

    env = dataset.recover_environment()
    try:
        eval_env = dataset.recover_environment(eval_env=True)
    except Exception:
        eval_env = dataset.recover_environment()

    env = _maybe_flatten_obs_env(env)
    eval_env = _maybe_flatten_obs_env(eval_env)
    train_dataset = _minari_to_transitions(dataset)
    return env, eval_env, train_dataset


def make_offline_env(suite: str, task_name: str, dataset_dir: str = "./.ogbench") -> OfflineEnv:
    if suite == "ogbench":
        env, eval_env, raw = _load_ogbench(task_name, dataset_dir)
        env = _maybe_flatten_obs_env(env)
        eval_env = _maybe_flatten_obs_env(eval_env)
    elif suite == "minari":
        env, eval_env, raw = _load_minari(task_name)
    else:
        raise ValueError(f"Unknown suite {suite}. Use 'ogbench' or 'minari'.")

    dataset = canonicalize(raw)
    dataset["rewards"] = _as_col(train_reward(suite, task_name, dataset["rewards"]))
    missing = [k for k in TRANSITION_KEYS if k not in dataset]
    if missing:
        raise ValueError(f"Canonical dataset missing {missing}. keys={list(dataset.keys())}")
    return OfflineEnv(
        env=env,
        eval_env=eval_env,
        dataset=dataset,
        suite=suite,
        task_name=task_name,
    )
