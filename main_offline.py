import datetime
import tqdm
from dataclasses import dataclass
import wandb

from algos import choose_algo
from offline_data import make_offline_env, sample_batch
from train_utils import eval, make_agent
import numpy as np
import torch

from algos import choose_algo
from train_utils import eval, init_wandb


@dataclass
class TrainConfig:
    # wandb
    project: str = 'oorl'
    algo_name: str = 'cql'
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

    train_device: str = 'mps'


def main():
    train_cfg = TrainConfig()
    algo = choose_algo(train_cfg.algo_name)
    algo_cfg = algo.AlgoConfig()

    env, eval_env, train_dataset = make_offline_env(
        train_cfg.suite,
        train_cfg.task_name,
        train_cfg.dataset_dir,
    )
    train_cfg.run_name = f'{train_cfg.algo_name}_{train_cfg.task_name}_{datetime.datetime.now()}'

    agent = make_agent(
        algo.Agent,
        train_dataset["observations"][0],
        train_dataset["actions"][0],
        algo_cfg,
        device=train_cfg.train_device,
        action_space=env.action_space,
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
