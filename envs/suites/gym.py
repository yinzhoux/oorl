from ..utils import maybe_flatten_obs_env
from .base import BaseSuite


class GymSuite(BaseSuite):
    def load(self):
        import gymnasium as gym

        def make():
            env = gym.make(
                self.cfg.task_name, max_episode_steps=self.cfg.max_episode_steps
            )
            return maybe_flatten_obs_env(env)

        return make(), make(), None
