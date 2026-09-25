import datetime

import numpy as np
import tqdm

from algos import choose_algo, make_agent
from buffer import Buffer, sample_mixed, schedule_offline_ratio
from config import O2OConfig, parse
from kitchen import kitchen_next_hold_streak
from train_utils import TimeStats, as_log_dict, init_wandb
from world import World


def main():
    cfg = parse(O2OConfig)
    algo = choose_algo(cfg.algo.name)

    world = World(cfg.world)
    online_buf = Buffer(
        world.buffer.observation_example,
        world.buffer.action_example,
        size=cfg.world.buffer_size,
        buffer_device=cfg.world.buffer_device,
        train_device=cfg.world.train_device,
    )
    run_name = f"{cfg.algo.name}_{cfg.world.task_name}_o2o_{datetime.datetime.now()}"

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

    def flush_times(infos):
        if hasattr(agent, "time_stats"):
            infos.update(agent.time_stats.flush())
        infos.update(loop_stats.flush())

    def run_eval():
        with loop_stats.span("eval"):
            return world.eval(
                agent.get_rollout_policy(explore=False),
                episode_cnt=cfg.train.eval_episodes,
            )

    update_cnt = 0

    # ----- offline pretrain -----
    pbar = tqdm.tqdm(range(cfg.train.offline_updates), desc="offline pretrain")
    for i in pbar:
        infos = {}
        update_cnt = i + 1

        with loop_stats.span("sample"):
            batch = world.sample_offline(cfg.train.batch_size)
        with loop_stats.span("update"):
            info = agent.update(batch)
        if update_cnt % cfg.train.log_freq == 0:
            infos.update(info)
            flush_times(infos)

        if update_cnt % cfg.train.eval_freq == 0:
            infos.update(run_eval())
            flush_times(infos)

        if len(infos) != 0:
            infos["phase"] = 0
            run.log(data=as_log_dict(infos), step=update_cnt)

    if cfg.train.offline_updates == 0 or cfg.train.offline_updates % cfg.train.eval_freq != 0:
        infos = run_eval()
        flush_times(infos)
        infos["phase"] = 0
        run.log(data=as_log_dict(infos), step=max(update_cnt, 0))

    # ----- online finetune -----
    # Buffer keeps raw obs; policy/eval see world.data_out (obs norm).
    observation, info = world.training_env.reset()
    observation = np.asarray(observation, dtype=np.float32)
    episode_len = 0
    episode_return = 0.0
    hold_streak = 0.0
    pbar = tqdm.tqdm(range(cfg.train.online_frames), desc="online finetune")
    for i in pbar:
        infos = {}

        with loop_stats.span("rollout"):
            action = (
                agent.get_rollout_policy()(world.data_out(observation))
                .detach()
                .cpu()
                .numpy()
            )
            next_observation, reward, terminated, truncated, info = world.training_env.step(action)
            next_observation = np.asarray(next_observation, dtype=np.float32)
            done = terminated or truncated
            hold_streak = kitchen_next_hold_streak(action, hold_streak)
            online_buf.append(
                observation,
                action,
                next_observation,
                world.train_reward(reward),
                terminated,
                truncated,
                hold_streak=hold_streak,
            )
            if done:
                infos.update({
                    "rollout/episode_len": episode_len + 1,
                    "rollout/episode_return": episode_return + reward,
                })
                episode_len = 0
                episode_return = 0.0
                hold_streak = 0.0
                observation, info = world.training_env.reset()
                observation = np.asarray(observation, dtype=np.float32)
            else:
                episode_len += 1
                episode_return += reward
                observation = next_observation

        if i % cfg.train.rev_utd_ratio == 0:
            with loop_stats.span("sample"):
                offline_ratio = schedule_offline_ratio(
                    cfg.train,
                    world.buffer,
                    online_buf,
                    t=i,
                    T=cfg.train.online_frames,
                )
                batch = sample_mixed(
                    world.buffer,
                    online_buf,
                    cfg.train.batch_size,
                    offline_ratio,
                )
                if batch is not None:
                    batch = world.data_out(batch)
            if batch is not None:
                update_cnt += 1
                with loop_stats.span("update"):
                    info = agent.update(batch)
                if update_cnt % cfg.train.log_freq == 0:
                    infos.update(info)
                    infos["train/offline_ratio"] = offline_ratio
                    flush_times(infos)

                if update_cnt % cfg.train.eval_freq == 0:
                    infos.update(run_eval())
                    flush_times(infos)

        if len(infos) != 0:
            infos["phase"] = 1
            run.log(data=as_log_dict(infos), step=update_cnt)

    run.finish()


if __name__ == "__main__":
    main()
