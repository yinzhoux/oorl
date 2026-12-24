import numpy as np

from ..utils import as_col, maybe_flatten_obs_env
from .base import BaseSuite


class OGBenchSuite(BaseSuite):
    eval_metric = "success_rate"

    def load(self):
        task_name = self.cfg.task_name
        dataset_dir = self.cfg.dataset_dir
        import ogbench

        env, train_dataset, _val_dataset = ogbench.make_env_and_datasets(
            task_name,
            dataset_dir=dataset_dir,
            compact_dataset=False,
        )
        eval_env = ogbench.make_env_and_datasets(
            task_name,
            env_only=True,
        )
        env = maybe_flatten_obs_env(env)
        eval_env = maybe_flatten_obs_env(eval_env)

        return env, eval_env, _transitions(train_dataset)


def _transitions(raw):
    if "terminated" in raw and "truncated" in raw:
        terminated = as_col(raw["terminated"])
        truncated = as_col(raw["truncated"])
    elif "masks" in raw:
        terminated = 1.0 - as_col(raw["masks"])
        done = as_col(raw["terminals"]) if "terminals" in raw else terminated
        truncated = np.clip(done - terminated, 0.0, 1.0)
    elif "terminals" in raw:
        terminated = as_col(raw["terminals"])
        truncated = np.zeros_like(terminated)
    else:
        raise ValueError(
            "Dataset needs terminated/truncated, masks, or terminals. "
            f"keys={list(raw.keys())}"
        )

    return dict(raw, terminated=terminated, truncated=truncated)
