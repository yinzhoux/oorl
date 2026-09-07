import datetime
from dataclasses import dataclass

import tqdm

from algos import choose_algo, make_agent
from buffer import Buffer, sample_mixed
from train_utils import TimeStats, as_log_dict, init_wandb
from world import World, WorldCfg


@dataclass
class TrainConfig:
    # wandb
    project: str = 'oorl'
    algo_name: str = 'sac'
    # suite: str = 'ogbench'  # ogbench | minari
    # task_name: str = 'scene-play-singletask-v0'
    suite: str = 'minari'
    task_name: str = 'mujoco/halfcheetah/medium-v0'
    dataset_dir: str = './.ogbench'  # ogbench only; minari uses ~/.minari

    run_name: str = 'test'  # overrides to {algo_name}_{task_name}_o2o_{time} when training.

    offline_updates: int = 1000000
    online_frames: int = 1000000
    rev_utd_ratio: int = 1  # env frames per policy update (online phase)
    batch_size: int = 256
    buffer_size: int = 1000000
    # Fraction of each online-phase batch drawn from the offline dataset (rest from the online buffer).
    offline_ratio: float = 0.5

    log_freq: int = 50  # policy update times
    eval_freq: int = 10000  # policy update times
    eval_episodes: int = 10

    buffer_device: str = 'cuda'
    train_device: str = 'cuda'
    # CUDA sync makes time/* accurate but slows training; leave off unless profiling.
    time_sync_cuda: bool = False

    wandb_mode: str = 'online'
    wandb_group: str = 'offline2online'


def main():
    train_cfg = TrainConfig()
    algo = choose_algo(train_cfg.algo_name)
    algo_cfg = algo.AlgoConfig()

    world = World(WorldCfg(
        suite=train_cfg.suite,
        task_name=train_cfg.task_name,
        dataset_dir=train_cfg.dataset_dir,
        train_device=train_cfg.train_device,
        buffer_device=train_cfg.buffer_device,
    ))
    online_buf = Buffer(
        world.buffer.observation_example,
        world.buffer.action_example,
        size=train_cfg.buffer_size,
        buffer_device=train_cfg.buffer_device,
        train_device=train_cfg.train_device,
    )
    train_cfg.run_name = f'{train_cfg.algo_name}_{train_cfg.task_name}_o2o_{datetime.datetime.now()}'

    agent = make_agent(
        algo.Agent,
        world.observation_example,
        world.action_example,
        algo_cfg,
        device=train_cfg.train_device,
        action_space=world.action_space,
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

    def flush_times(infos):
        if hasattr(agent, "time_stats"):
            infos.update(agent.time_stats.flush())
        infos.update(loop_stats.flush())

    def run_eval():
        with loop_stats.span("eval"):
            return world.eval(
                agent.get_rollout_policy(explore=False),
                episode_cnt=train_cfg.eval_episodes,
            )

    update_cnt = 0

    # ----- offline pretrain -----
    pbar = tqdm.tqdm(range(train_cfg.offline_updates), desc="offline pretrain")
    for i in pbar:
        infos = {}
        update_cnt = i + 1

        with loop_stats.span("sample"):
            batch = world.sample_offline(train_cfg.batch_size)
        with loop_stats.span("update"):
            info = agent.update(batch)
        if update_cnt % train_cfg.log_freq == 0:
            infos.update(info)
            flush_times(infos)

        if update_cnt % train_cfg.eval_freq == 0:
            infos.update(run_eval())
            flush_times(infos)

        if len(infos) != 0:
            infos["phase"] = 0
            run.log(data=as_log_dict(infos), step=update_cnt)

    if train_cfg.offline_updates == 0 or train_cfg.offline_updates % train_cfg.eval_freq != 0:
        infos = run_eval()
        flush_times(infos)
        infos["phase"] = 0
        run.log(data=as_log_dict(infos), step=max(update_cnt, 0))

    # ----- online finetune -----
    observation, info = world.training_env.reset()
    episode_len = 0
    episode_return = 0.0
    pbar = tqdm.tqdm(range(train_cfg.online_frames), desc="online finetune")
    for i in pbar:
        infos = {}

        with loop_stats.span("rollout"):
            action = agent.get_rollout_policy()(observation).detach().cpu().numpy()
            next_observation, reward, terminated, truncated, info = world.training_env.step(action)
            done = terminated or truncated
            online_buf.append(
                observation,
                action,
                next_observation,
                world.train_reward(reward),
                terminated,
                truncated,
            )
            if done:
                infos.update({
                    "rollout/episode_len": episode_len + 1,
                    "rollout/episode_return": episode_return + reward,
                })
                episode_len = 0
                episode_return = 0.0
                observation, info = world.training_env.reset()
            else:
                episode_len += 1
                episode_return += reward
                observation = next_observation

        if i % train_cfg.rev_utd_ratio == 0:
            with loop_stats.span("sample"):
                batch = sample_mixed(
                    world.buffer,
                    online_buf,
                    train_cfg.batch_size,
                    train_cfg.offline_ratio,
                )
                if batch is not None:
                    batch = world.data_out(batch)
            if batch is not None:
                update_cnt += 1
                with loop_stats.span("update"):
                    info = agent.update(batch)
                if update_cnt % train_cfg.log_freq == 0:
                    infos.update(info)
                    flush_times(infos)

                if update_cnt % train_cfg.eval_freq == 0:
                    infos.update(run_eval())
                    flush_times(infos)

        if len(infos) != 0:
            infos["phase"] = 1
            run.log(data=as_log_dict(infos), step=update_cnt)

    run.finish()


if __name__ == "__main__":
    main()
