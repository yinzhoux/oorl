"""Offline → online (optimistic explore) → offline retrain (task-only exploit)."""

import numpy as np
import tqdm

from algos import choose_algo, iql, make_agent, ooo_iql
from buffer import Buffer, sample_mixed, schedule_offline_ratio
from config import OOOConfig, parse
from kitchen import kitchen_next_hold_streak
from ooo_retrain import run_final_retrain
from train_utils import TimeStats, as_log_dict, init_wandb, remap_eval_prefix, resolve_retrain_updates, set_seed
from world import World


def main():
    cfg = parse(OOOConfig)
    algo = choose_algo(cfg.algo.name)
    if cfg.algo.name != "iql-ooo":
        raise ValueError(
            f"main_offline2online2offline expects algo iql-ooo, got {cfg.algo.name!r}"
        )

    set_seed(cfg.train.seed)
    world = World(cfg.world)
    online_buf = Buffer(
        world.buffer.observation_example,
        world.buffer.action_example,
        size=cfg.world.buffer_size,
        buffer_device=cfg.world.buffer_device,
        train_device=cfg.world.train_device,
    )
    bonus = getattr(cfg.algo, "explore_bonus", "rnd")
    run_name = f"{cfg.algo.name}_{cfg.world.task_name}_{bonus}_s{cfg.train.seed}"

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

    def run_dual_eval():
        """Follow exploit under eval/; explore under eval_explore/."""
        with loop_stats.span("eval"):
            follow = world.eval(
                agent.get_rollout_policy(explore=False),
                episode_cnt=cfg.train.eval_episodes,
            )
            explore = world.eval(
                agent.get_rollout_policy(explore=True),
                episode_cnt=cfg.train.eval_episodes,
            )
        out = dict(follow)
        out.update(remap_eval_prefix(explore, "eval_explore"))
        return out

    update_cnt = 0
    ckpt_in = (cfg.train.load_offline_ckpt or "").strip()
    ckpt_out = (cfg.train.save_offline_ckpt or "").strip()
    loaded_offline = False

    def write_offline_ckpt(reason: str):
        if not ckpt_out:
            return
        written = agent.save_offline_ckpt(
            ckpt_out,
            meta={
                "task": cfg.world.task_name,
                "seed": int(cfg.train.seed),
                "offline_bonus": bool(cfg.train.offline_bonus),
                "reason": reason,
            },
        )
        run.log(
            data={"offline_ckpt/path": str(written), "offline_ckpt/exploit_updates": agent.exploit_updates},
            step=max(update_cnt, 0),
        )

    # ----- phase 0: offline pretrain (both heads on D_off), or load a shared init -----
    if ckpt_in:
        meta = agent.load_offline_ckpt(ckpt_in, heads_only=True)
        loaded_offline = True
        update_cnt = int(agent.exploit_updates)
        infos = run_dual_eval()
        flush_times(infos)
        infos["phase"] = 0
        infos["exploit_updates"] = agent.exploit_updates
        infos["offline_ckpt/loaded"] = 1
        infos["offline_ckpt/src_updates"] = int(meta.get("exploit_updates", update_cnt))
        run.log(data=as_log_dict(infos), step=max(update_cnt, 0))
    else:
        pbar = tqdm.tqdm(range(cfg.train.offline_updates), desc="ooo offline pretrain")
        for i in pbar:
            infos = {}
            update_cnt = i + 1

            with loop_stats.span("sample"):
                batch = world.sample_offline(cfg.train.batch_size)
            collect_info = update_cnt % cfg.train.log_freq == 0
            with loop_stats.span("update"):
                if cfg.train.offline_bonus:
                    info = agent.update(batch, collect_info=collect_info)
                else:
                    info = agent.update_exploit_only(batch, collect_info=collect_info)
            if collect_info:
                infos.update(info)
                flush_times(infos)

            if update_cnt % cfg.train.eval_freq == 0:
                infos.update(run_dual_eval())
                flush_times(infos)
                if cfg.train.offline_ckpt_every and update_cnt % cfg.train.offline_ckpt_every == 0:
                    write_offline_ckpt("periodic")

            if len(infos) != 0:
                infos["phase"] = 0
                infos["exploit_updates"] = agent.exploit_updates
                run.log(data=as_log_dict(infos), step=update_cnt)

        if not cfg.train.offline_bonus:
            agent.clone_exploit_to_explore()

        if cfg.train.offline_updates == 0 or cfg.train.offline_updates % cfg.train.eval_freq != 0:
            infos = run_dual_eval()
            flush_times(infos)
            infos["phase"] = 0
            infos["exploit_updates"] = agent.exploit_updates
            run.log(data=as_log_dict(infos), step=max(update_cnt, 0))

        write_offline_ckpt("offline_end")

    if cfg.train.stop_after_offline:
        if ckpt_out and loaded_offline:
            write_offline_ckpt("reload_copy")
        run.finish()
        return

    # ----- phase 1: online (explore π only interacts) -----
    # Buffer keeps raw obs; policy/eval see world.data_out (obs norm).
    observation, info = world.training_env.reset()
    observation = np.asarray(observation, dtype=np.float32)
    episode_len = 0
    episode_return = 0.0
    hold_streak = 0.0
    pbar = tqdm.tqdm(range(cfg.train.online_frames), desc="ooo online")
    for i in pbar:
        infos = {}

        with loop_stats.span("rollout"):
            action = (
                agent.get_rollout_policy(explore=True)(world.data_out(observation))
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
                collect_info = update_cnt % cfg.train.log_freq == 0
                with loop_stats.span("update"):
                    info = agent.update(batch, collect_info=collect_info)
                if collect_info:
                    infos.update(info)
                    infos["train/offline_ratio"] = offline_ratio
                    flush_times(infos)

                if update_cnt % cfg.train.eval_freq == 0:
                    infos.update(run_dual_eval())
                    flush_times(infos)

        if len(infos) != 0:
            infos["phase"] = 1
            infos["exploit_updates"] = agent.exploit_updates
            run.log(data=as_log_dict(infos), step=update_cnt)

    save_path = (cfg.train.save_online_buffer or "").strip()
    if save_path:
        written = online_buf.save_npz(save_path)
        run.log(
            data={"online_buffer/size": online_buf.size, "online_buffer/path": str(written)},
            step=update_cnt,
        )

    # ----- phase 2: final retrain (fresh IQL, task r only) -----
    T = resolve_retrain_updates(cfg.train, agent.exploit_updates)
    retrain_cfg = ooo_iql.make_iql_cfg(cfg.algo)
    retrain_agent = iql.Agent(
        world.observation_example,
        world.action_example,
        retrain_cfg,
        device=cfg.world.train_device,
    )
    if hasattr(retrain_agent, "time_stats"):
        retrain_agent.time_stats.sync_cuda = cfg.train.time_sync_cuda

    def extra_final_eval():
        follow_final = world.eval(
            agent.get_rollout_policy(explore=False),
            episode_cnt=cfg.train.eval_episodes,
        )
        explore_final = world.eval(
            agent.get_rollout_policy(explore=True),
            episode_cnt=cfg.train.eval_episodes,
        )
        out = dict(follow_final)
        out.update(remap_eval_prefix(explore_final, "eval_explore"))
        return out

    run_final_retrain(
        world=world,
        online_buf=online_buf,
        retrain_agent=retrain_agent,
        train_cfg=cfg.train,
        run=run,
        loop_stats=loop_stats,
        T=T,
        start_step=update_cnt,
        extra_final_eval=extra_final_eval,
    )

    run.finish()


if __name__ == "__main__":
    main()
