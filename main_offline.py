import datetime
import tqdm
from dataclasses import dataclass
import numpy as np
import torch
import ogbench
import wandb

from algos import choose_algo
from train_utils import eval


@dataclass
class TrainConfig:
    # wandb
    project: str = 'oorl'
    algo_name: str = 'bcq'
    # ogbench singletask (standard offline RL with rewards / masks)
    task_name: str = 'antmaze-large-navigate-singletask-v0'
    max_episode_length: int = 1000
    dataset_dir: str = '~/.ogbench/data'

    run_name: str = 'test' # overrides to {algo_name}_{task_name} when training.

    total_updates: int = 1000000
    batch_size: int = 256

    log_freq: int = 1000 # policy update times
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

    # ogbench masks: 0 = task complete (no bootstrap), 1 = bootstrap from next obs.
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


def main():
    train_cfg = TrainConfig()
    algo = choose_algo(train_cfg.algo_name)
    algo_cfg = algo.AlgoConfig()

    env, train_dataset, _val_dataset = ogbench.make_env_and_datasets(
        train_cfg.task_name,
        dataset_dir=train_cfg.dataset_dir,
        compact_dataset=False,
        max_episode_steps=train_cfg.max_episode_length,
    )
    eval_env = ogbench.make_env_and_datasets(
        train_cfg.task_name,
        env_only=True,
        max_episode_steps=train_cfg.max_episode_length,
    )

    if "rewards" not in train_dataset or "next_observations" not in train_dataset:
        raise ValueError(
            "Offline entry expects an ogbench singletask dataset "
            f"(with rewards / next_observations). keys={list(train_dataset.keys())}"
        )

    train_cfg.run_name = f'{train_cfg.algo_name}_{train_cfg.task_name}_{datetime.datetime.now()}'

    agent = algo.Agent(
        env.observation_space.sample(),
        env.action_space.sample(),
        algo_cfg,
        device=train_cfg.train_device,
    )

    run = wandb.init(
        project=train_cfg.project,
        name=train_cfg.run_name,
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
            )
            infos.update(info)

        if len(infos) != 0:
            run.log(data=infos, step=update_cnt)

    run.finish()


if __name__ == "__main__":
    main()
