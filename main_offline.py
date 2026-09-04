import datetime
from dataclasses import dataclass

import tqdm

from algos import choose_algo
from offline_data import make_offline_env
from train_utils import TimeStats, as_log_dict, eval, init_wandb, make_agent


@dataclass
class TrainConfig:
    # wandb
    project: str = 'oorl'
    algo_name: str = 'iql'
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
    buffer_device: str = 'cuda'
    # CUDA sync makes time/* accurate but slows training; leave off unless profiling.
    time_sync_cuda: bool = False

    wandb_mode: str = 'online'
    wandb_group: str = 'offline'


def main():
    train_cfg = TrainConfig()
    algo = choose_algo(train_cfg.algo_name)
    algo_cfg = algo.AlgoConfig()

    off = make_offline_env(
        train_cfg.suite,
        train_cfg.task_name,
        train_cfg.dataset_dir,
    )
    replay = off.make_buffer(train_device=train_cfg.train_device, buffer_device=train_cfg.buffer_device)
    train_cfg.run_name = f'{train_cfg.algo_name}_{train_cfg.task_name}_{datetime.datetime.now()}'

    agent = make_agent(
        algo.Agent,
        replay.observation_example,
        replay.action_example,
        algo_cfg,
        device=train_cfg.train_device,
        action_space=off.env.action_space,
    )

    run = init_wandb(
        project=train_cfg.project,
        name=train_cfg.run_name,
        train_cfg=train_cfg,
        algo_cfg=algo_cfg,
        group=train_cfg.wandb_group
    )

    loop_stats = TimeStats(sync_cuda=train_cfg.time_sync_cuda)
    if hasattr(agent, "time_stats"):
        agent.time_stats.sync_cuda = train_cfg.time_sync_cuda

    pbar = tqdm.tqdm(range(train_cfg.total_updates), desc="offline train")
    for i in pbar:
        infos = {}
        update_cnt = i + 1

        with loop_stats.span("sample"):
            batch = replay.sample(train_cfg.batch_size)
        with loop_stats.span("update"):
            info = agent.update(batch)
        if update_cnt % train_cfg.log_freq == 0:
            infos.update(info)
            if hasattr(agent, "time_stats"):
                infos.update(agent.time_stats.flush())
            infos.update(loop_stats.flush())

        if update_cnt % train_cfg.eval_freq == 0:
            with loop_stats.span("eval"):
                info = eval(
                    off.eval_env,
                    agent.get_rollout_policy(explore=False),
                    episode_cnt=train_cfg.eval_episodes,
                    metric=off.eval_metric,
                )
            infos.update(info)
            infos.update(loop_stats.flush())

        if len(infos) != 0:
            run.log(data=as_log_dict(infos), step=update_cnt)

    run.finish()


if __name__ == "__main__":
    main()
