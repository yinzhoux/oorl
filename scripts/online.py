import datetime

import tqdm

from algos import choose_algo, make_agent
from config import OnlineConfig, parse
from train_utils import as_log_dict, init_wandb
from envs.world import World


def main():
    cfg = parse(OnlineConfig)
    algo = choose_algo(cfg.algo.name)

    world = World(cfg.world)
    run_name = f"{cfg.algo.name}_{cfg.world.task_name}_{datetime.datetime.now()}"

    agent = make_agent(
        algo.Agent,
        world.observation_example,
        world.action_example,
        cfg.algo,
        device=cfg.world.train_device,
        action_space=world.action_space,
    )

    run = init_wandb(name=run_name, config=cfg)

    observation, info = world.reset()
    for _ in tqdm.tqdm(range(cfg.train.warmup_steps), desc="buffer warmup"):
        action = world.action_space.sample()
        next_observation, reward, terminated, truncated, info = world.step(action)
        done = terminated or truncated
        if done:
            observation, info = world.reset()
        else:
            observation = next_observation

    pbar = tqdm.tqdm(range(cfg.train.total_frames), desc="online train")
    update_cnt = 0
    episode_len = 0
    episode_return = 0
    for i in pbar:
        infos = {}
        action = agent.get_rollout_policy()(observation).cpu().numpy()
        next_observation, reward, terminated, truncated, info = world.step(action)
        done = terminated or truncated
        if done:
            infos.update(
                {
                    "rollout/episode_len": episode_len + 1,
                    "rollout/episode_return": episode_return + reward,
                }
            )
            episode_len = 0
            episode_return = 0
            observation, info = world.reset()
        else:
            episode_len += 1
            episode_return += reward
            observation = next_observation

        if (
            world.buffer.size > cfg.train.batch_size
            and i % cfg.train.rev_utd_ratio == 0
        ):
            update_cnt += 1
            info = agent.update(world.sample(cfg.train.batch_size))
            if update_cnt % cfg.train.log_freq == 0:
                infos.update(info)

        if update_cnt > 0 and update_cnt % cfg.train.eval_freq == 0:
            infos.update(
                world.eval(
                    agent.get_rollout_policy(explore=False),
                    episode_cnt=cfg.train.eval_episodes,
                )
            )

        if len(infos) != 0:
            run.log(data=as_log_dict(infos), step=i)

    run.finish()


if __name__ == "__main__":
    main()
