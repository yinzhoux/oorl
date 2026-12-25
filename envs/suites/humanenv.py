"""Single-environment HumEnv adapter with optional HDF5 transitions."""

from pathlib import Path

import numpy as np

from .base import BaseSuite


class HumanenvSuite(BaseSuite):
    def _make_env(self, task):
        from gymnasium.wrappers import DtypeObservation, FlattenObservation
        from humenv import make_humenv

        env, _ = make_humenv(
            num_envs=1,
            task=None if task == "reward_free" else task,
            state_init="Default",
            max_episode_steps=self.cfg.human_max_episode_steps,
            wrappers=[FlattenObservation],
        )
        return DtypeObservation(env, dtype=np.float32)

    def make_eval_env(self, task):
        return self._make_env(task)

    def load(self):
        env = self._make_env(self.cfg.human_task)
        try:
            dataset = None
            if self.cfg.hdf5_dataset_name:
                path = (
                    Path(self.cfg.hdf5_dataset_dir).expanduser()
                    / self.cfg.hdf5_dataset_name
                )
                dataset = _load_transitions(path, env)
            return env, self.make_eval_env(self.cfg.human_task), dataset
        except Exception:
            env.close()
            raise


def _load_transitions(path, env):
    from ..datasets.humenv import load_humenv_dataset

    raw = load_humenv_dataset(path)
    model = env.unwrapped.model
    expected = {
        "observation": env.observation_space.shape[0],
        "action": env.action_space.shape[0],
        "qpos": model.nq,
        "qvel": model.nv,
    }
    for key, width in expected.items():
        if raw[key].shape[1] != width:
            raise ValueError(
                f"{path}: expected {key} width {width}, got {raw[key].shape[1]}"
            )

    # World requires these columns even for unlabeled inference buffers.
    n = len(raw["action"])
    for key in ("reward", "terminated", "truncated"):
        if key not in raw:
            raw[key] = np.zeros((n, 1), dtype=np.float32)

    return {
        "observations": raw["observation"],
        "actions": raw["action"],
        "next_observations": raw["next_observation"],
        "rewards": raw["reward"],
        "terminated": raw["terminated"],
        "truncated": raw["truncated"],
        "physics": np.concatenate((raw["qpos"], raw["qvel"]), axis=1),
        "next_physics": np.concatenate((raw["next_qpos"], raw["next_qvel"]), axis=1),
    }
