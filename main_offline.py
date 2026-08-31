import datetime
import tqdm
from dataclasses import dataclass
import numpy as np
import torch

from algos import choose_algo
from train_utils import eval, init_wandb


@dataclass
class TrainConfig:
    # wandb
    project: str = 'oorl'
    algo_name: str = 'td3'
    # suite: str = 'ogbench'  # ogbench | minari
    # task_name: str = 'scene-play-singletask-v0'
    suite: str = 'minari'
    task_name: str = 'mujoco/halfcheetah/medium-v0'
    dataset_dir: str = './.ogbench'  # ogbench only; minari uses ~/.minari

    run_name: str = 'test' # overrides to {algo_name}_{task_name} when training.

    total_updates: int = 1000000
    batch_size: int = 256

    log_freq: int = 50 # policy update times
    eval_freq: int = 10000 # policy update times
    eval_episodes: int = 10

    train_device: str = 'cuda'


def sample_batch(dataset, batch_size: int, device: str):
    n = dataset["observations"].shape[0]
    idx = np.random.randint(0, n, size=batch_size)

    def to_t(x, unsqueeze=False):
        t = torch.as_tensor(x[idx], dtype=torch.float32, device=device)
        if unsqueeze and t.ndim == 1:
            t = t.unsqueeze(-1)
        return t

    # masks: 0 = no bootstrap (task complete / true terminal), 1 = bootstrap.
    # Agents use (1 - terminated) for bootstrap, so terminated = 1 - masks.
    if "masks" in dataset:
        terminated = 1.0 - to_t(dataset["masks"], unsqueeze=True)
    else:
        terminated = to_t(dataset["terminals"], unsqueeze=True)

    return {
        "observations": to_t(dataset["observations"]),
        "actions": to_t(dataset["actions"]),
        "next_observations": to_t(dataset["next_observations"]),
        "rewards": to_t(dataset["rewards"], unsqueeze=True),
        "terminated": terminated,
        "truncated": to_t(dataset["terminals"], unsqueeze=True),
        "done": to_t(dataset["terminals"], unsqueeze=True),
    }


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


def _minari_to_transitions(dataset, task_name: str) -> dict:
    obs_list, act_list, next_list, rew_list, mask_list, done_list = [], [], [], [], [], []
    antmaze = "antmaze" in task_name.lower()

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

        if antmaze:
            rewards = rewards - 1.0

        obs_list.append(obs)
        act_list.append(actions)
        next_list.append(next_obs)
        rew_list.append(rewards)
        mask_list.append(1.0 - terms)
        done_list.append(np.maximum(terms, truncs))

    return {
        "observations": np.concatenate(obs_list, axis=0),
        "actions": np.concatenate(act_list, axis=0),
        "next_observations": np.concatenate(next_list, axis=0),
        "rewards": np.concatenate(rew_list, axis=0),
        "masks": np.concatenate(mask_list, axis=0),
        "terminals": np.concatenate(done_list, axis=0),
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
    train_dataset = _minari_to_transitions(dataset, task_name)
    return env, eval_env, train_dataset


def make_offline_env(train_cfg: TrainConfig):
    if train_cfg.suite == "ogbench":
        env, eval_env, train_dataset = _load_ogbench(
            train_cfg.task_name,
            train_cfg.dataset_dir,
        )
    elif train_cfg.suite == "minari":
        env, eval_env, train_dataset = _load_minari(train_cfg.task_name)
    else:
        raise ValueError(f"Unknown suite {train_cfg.suite}. Use 'ogbench' or 'minari'.")

    if "rewards" not in train_dataset or "next_observations" not in train_dataset:
        raise ValueError(
            "Offline entry expects a dataset with rewards / next_observations. "
            f"keys={list(train_dataset.keys())}"
        )
    return env, eval_env, train_dataset


def main():
    train_cfg = TrainConfig()
    algo = choose_algo(train_cfg.algo_name)
    algo_cfg = algo.AlgoConfig()

    env, eval_env, train_dataset = make_offline_env(train_cfg)

    train_cfg.run_name = f'{train_cfg.algo_name}_{train_cfg.task_name}_{datetime.datetime.now()}'

    obs_example = train_dataset["observations"][0]
    act_example = train_dataset["actions"][0]
    agent = algo.Agent(
        obs_example,
        act_example,
        algo_cfg,
        device=train_cfg.train_device,
    )

    run = init_wandb(
        project=train_cfg.project,
        name=train_cfg.run_name,
        train_cfg=train_cfg,
        algo_cfg=algo_cfg,
    )

    pbar = tqdm.tqdm(range(train_cfg.total_updates), desc="offline train")
    for i in pbar:
        infos = {}
        update_cnt = i + 1

        info = agent.update(sample_batch(train_dataset, train_cfg.batch_size, train_cfg.train_device))
        if update_cnt % train_cfg.log_freq == 0:
            infos.update(info)

        if update_cnt % train_cfg.eval_freq == 0:
            info = eval(
                eval_env,
                agent.get_rollout_policy(explore=False),
                episode_cnt=train_cfg.eval_episodes,
                metric="success_rate" if train_cfg.suite == "ogbench" else "return",
            )
            infos.update(info)

        if len(infos) != 0:
            run.log(data=infos, step=update_cnt)

    run.finish()


if __name__ == "__main__":
    main()
