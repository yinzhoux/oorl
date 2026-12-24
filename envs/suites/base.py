from abc import ABC, abstractmethod

import numpy as np


class BaseSuite(ABC):
    eval_metric = "return"

    def __init__(self, cfg):
        self.cfg = cfg

    @abstractmethod
    def load(self):
        """Return independent train and eval environments and raw transitions or None."""

    def train_reward(self, reward):
        x = np.asarray(reward, dtype=np.float32)
        return float(x) if x.ndim == 0 else x

    def make_eval_env(self, task):
        raise RuntimeError(f"Suite {self.cfg.suite} does not support task change.")
