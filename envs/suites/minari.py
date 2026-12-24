import numpy as np

from ..utils import flatten_obs_seq, maybe_flatten_obs_env
from .base import BaseSuite


class MinariSuite(BaseSuite):
    def train_reward(self, reward):
        reward = super().train_reward(reward)
        return reward - 1.0 if "antmaze" in self.cfg.task_name.lower() else reward

    def load(self):
        import minari

        dataset = minari.load_dataset(self.cfg.task_name, download=True)
        env = dataset.recover_environment()
        eval_env = dataset.recover_environment(eval_env=True)

        env = maybe_flatten_obs_env(env)
        eval_env = maybe_flatten_obs_env(eval_env)
        return env, eval_env, _minari_to_transitions(dataset)


def _minari_to_transitions(dataset) -> dict:
    obs_list, act_list, next_list, rew_list, term_list, trunc_list = (
        [],
        [],
        [],
        [],
        [],
        [],
    )

    for episode in dataset.iterate_episodes():
        obs = flatten_obs_seq(episode.observations)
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
