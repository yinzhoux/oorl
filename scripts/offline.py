import datetime

import tqdm

from algos import choose_algo, make_agent
from config import OfflineConfig, parse
from train_utils import TimeStats, as_log_dict, init_wandb
from envs.world import World


def main():
    cfg = parse(OfflineConfig)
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

    loop_stats = TimeStats(sync_cuda=cfg.train.time_sync_cuda)
    if hasattr(agent, "time_stats"):
        agent.time_stats.sync_cuda = cfg.train.time_sync_cuda

    pbar = tqdm.tqdm(range(cfg.train.total_updates), desc="offline train")
    for i in pbar:
        infos = {}
        update_cnt = i + 1

        with loop_stats.span("sample"):
            batch = world.sample_offline(cfg.train.batch_size)
        with loop_stats.span("update"):
            info = agent.update(batch)
        if update_cnt % cfg.train.log_freq == 0:
            infos.update(info)
            if hasattr(agent, "time_stats"):
                infos.update(agent.time_stats.flush())
            infos.update(loop_stats.flush())

        if update_cnt % cfg.train.eval_freq == 0:
            with loop_stats.span("eval"):
                info = world.eval(
                    agent.get_rollout_policy(explore=False),
                    episode_cnt=cfg.train.eval_episodes,
                )
            infos.update(info)
            infos.update(loop_stats.flush())

        if len(infos) != 0:
            run.log(data=as_log_dict(infos), step=update_cnt)

    run.finish()


if __name__ == "__main__":
    main()
