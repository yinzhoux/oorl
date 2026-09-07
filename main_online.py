import datetime
from dataclasses import dataclass

import tqdm

from algos import choose_algo, make_agent
from train_utils import as_log_dict, init_wandb
from world import World, WorldCfg


@dataclass
class TrainConfig:
    # wandb
    project: str = 'oorl'
    algo_name: str = 'ddpg'
    task_name: str = 'Ant-v5'
    max_episode_length: int = 1000

    run_name: str = 'test' # overrides to {algo_name}_{task_name} when training.

    total_frames: int = 10000000
    rev_utd_ratio: int = 1 # env frames per policy update
    warmup_steps: int = 10000
    batch_size: int = 256
    buffer_size: int = 1000000

    log_freq: int = 1000 # policy update times
    eval_freq: int = 10000 # policy update times
    eval_episodes: int = 10

    buffer_device: str = 'cpu'
    train_device: str = 'cuda'

    wandb_mode: str = 'online'
    wandb_group: str = 'online'


def main():
    train_cfg = TrainConfig()
    algo = choose_algo(train_cfg.algo_name)
    algo_cfg = algo.AlgoConfig()

    world = World(WorldCfg(
        suite='gym',
        task_name=train_cfg.task_name,
        max_episode_steps=train_cfg.max_episode_length,
        buffer_size=train_cfg.buffer_size,
        train_device=train_cfg.train_device,
        buffer_device=train_cfg.buffer_device,
    ))
    train_cfg.run_name = f'{train_cfg.algo_name}_{train_cfg.task_name}_{datetime.datetime.now()}'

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

    observation, info = world.reset()
    for _ in tqdm.tqdm(range(train_cfg.warmup_steps), desc="buffer warmup"):
        action = world.action_space.sample()
        next_observation, reward, terminated, truncated, info = world.step(action)
        done = terminated or truncated
        if done:
            observation, info = world.reset()
        else:
            observation = next_observation

    pbar = tqdm.tqdm(range(train_cfg.total_frames), desc="online train")
    update_cnt = 0
    episode_len = 0
    episode_return = 0
    for i in pbar:
        infos = {}
        action = agent.get_rollout_policy()(observation).cpu().numpy()
        next_observation, reward, terminated, truncated, info = world.step(action)
        done = terminated or truncated
        if done:
            infos.update({
                "rollout/episode_len": episode_len + 1,
                "rollout/episode_return": episode_return + reward
            })
            episode_len = 0
            episode_return = 0
            observation, info = world.reset()
        else:
            episode_len += 1
            episode_return += reward
            observation = next_observation

        if world.buffer.size > train_cfg.batch_size and i % train_cfg.rev_utd_ratio == 0:
            update_cnt += 1
            info = agent.update(world.sample(train_cfg.batch_size))
            if update_cnt % train_cfg.log_freq == 0:
                infos.update(info)

        if update_cnt > 0 and update_cnt % train_cfg.eval_freq == 0:
            infos.update(world.eval(
                agent.get_rollout_policy(explore=False),
                episode_cnt=train_cfg.eval_episodes,
            ))

        if len(infos) != 0:
            run.log(data=as_log_dict(infos), step=i)

    run.finish()


if __name__ == "__main__":
    main()
