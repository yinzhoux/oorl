import datetime

import tqdm

from algos import choose_algo, make_agent
from config import FBConfig, parse
from train_utils import TimeStats, as_log_dict, init_wandb
from world import World


def main():
    cfg = parse(FBConfig)
    algo = choose_algo(cfg.algo.name)

    world = World(cfg.world)
    run_name = f"{cfg.algo.name}_{cfg.world.task_name}_{datetime.datetime.now()}"

    inference_data = world.sample_top_transitions(cfg.train.inference_dataset_size)

    agent = make_agent(
        algo.Agent,
        world.observation_example,
        world.action_example,
        cfg.algo,
        device=cfg.world.train_device,
        action_space=world.action_space,
    )

    # print("debug")
    # import torch
    # obs = world.observation_example
    # obs = torch.from_numpy(obs).unsqueeze(dim=0).to(agent.device)
    # z = agent.sample_z(1).to(agent.device)
    # act = agent._action(obs, z)
    # print(f'actor output: {act}, shape: {act.shape}')
    # agent.forward(obs, act)
    # print(f'forward output: {agent.forward.last_q1}/n{agent.forward.last_q2}')
    # b = agent.backward(obs, act)
    # print(f'backward output: {b}')
    # exit()

    run = init_wandb(name=run_name, config=cfg)

    loop_stats = TimeStats(sync_cuda=cfg.train.time_sync_cuda)
    if hasattr(agent, "time_stats"):
        agent.time_stats.sync_cuda = cfg.train.time_sync_cuda

    pbar = tqdm.tqdm(range(cfg.train.total_updates), desc="fb train")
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

        if cfg.train.eval_freq > 0 and update_cnt % cfg.train.eval_freq == 0:
            with loop_stats.span("inference_latent"):
                latent, info = agent.inference_latents(inference_data)
            infos.update(info)
            
            with loop_stats.span("eval"):
                info = world.eval(
                    agent.get_rollout_policy(latent=latent, explore=False),
                    episode_cnt=cfg.train.eval_episodes,
                )
            infos.update(info)
            infos.update(loop_stats.flush())

        if len(infos) != 0:
            run.log(data=as_log_dict(infos), step=update_cnt)

    run.finish()


if __name__ == "__main__":
    main()
