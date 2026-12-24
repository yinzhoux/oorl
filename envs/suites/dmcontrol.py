from pathlib import Path

import numpy as np

from ..utils import maybe_flatten_obs_env
from .base import BaseSuite


class DMControlSuite(BaseSuite):
    def make_eval_env(self, task):
        return self._make_env(task)

    def _make_env(self, task):
        import shimmy
        from dm_control.suite import load

        env = load(
            domain_name=self.cfg.exorl_domain_name,
            task_name=task,
            environment_kwargs={"flat_observation": True},
        )
        return maybe_flatten_obs_env(shimmy.DmControlCompatibilityV0(env))

    def load(self):
        task = self.cfg.exorl_task_name
        return self._make_env(task), self._make_env(task), self._load_exorl()

    def _load_exorl(self):
        cfg = self.cfg
        domain_name = cfg.exorl_domain_name
        exorl_agent = cfg.exorl_agent
        exorl_dataset_dir = cfg.exorl_dataset_dir
        num_episodes = cfg.exorl_num_episodes

        dataset = {
            "observations": [],
            "actions": [],
            "physics": [],
            "next_observations": [],
            "rewards": [],  # always zero
            "terminated": [],
            "truncated": [],  # always false
            "next_physics": [],
        }

        path = Path(exorl_dataset_dir) / f"{domain_name}/{exorl_agent}/buffer"

        if not path.is_dir():
            raise FileNotFoundError(path)
        files = list(path.glob("*.npz"))
        num_episodes = min(num_episodes, len(files))

        if num_episodes < 1:
            raise ValueError(f"No ExORL episodes selected from {path}")
        print(f"Loading {num_episodes} episodes from all {len(files)} episodes.")
        from tqdm import tqdm

        for i in tqdm(range(num_episodes), desc="loading exorl dataset"):
            f = files[i]
            with np.load(f) as data:
                dataset["observations"].append(
                    data["observation"][:-1].astype(np.float32)
                )
                dataset["actions"].append(data["action"][1:].astype(np.float32))
                dataset["physics"].append(data["physics"][:-1])
                dataset["next_observations"].append(
                    data["observation"][1:].astype(np.float32)
                )
                terminated = np.array(1 - data["discount"][1:], dtype=bool)
                dataset["rewards"].append(np.zeros_like(terminated, dtype=np.float32))
                dataset["terminated"].append(terminated)
                dataset["truncated"].append(np.zeros_like(terminated, dtype=bool))
                dataset["next_physics"].append(data["physics"][1:])

        for k in dataset:
            dataset[k] = np.concat(dataset[k])
        return dataset
