"""Retrain a fresh IQL exploit on D_off ∪ a saved D_on (H3 / buffer swap)."""

import datetime

from algos import iql, ooo_iql
from buffer import Buffer
from config import OOOConfig, parse
from ooo_retrain import run_final_retrain
from train_utils import TimeStats, init_wandb, resolve_retrain_updates
from world import World


def main():
    cfg = parse(OOOConfig)
    path = (cfg.train.online_buffer_path or "").strip()
    if not path:
        raise ValueError("main_ooo_retrain requires --train.online-buffer-path PATH.npz")

    world = World(cfg.world)
    online_buf = Buffer.load_npz(
        path,
        train_device=cfg.world.train_device,
        buffer_device=cfg.world.buffer_device,
    )
    if online_buf.observation_example.shape != world.buffer.observation_example.shape:
        raise ValueError(
            "saved D_on observation shape "
            f"{online_buf.observation_example.shape} != D_off "
            f"{world.buffer.observation_example.shape}"
        )
    if online_buf.action_example.shape != world.buffer.action_example.shape:
        raise ValueError(
            "saved D_on action shape "
            f"{online_buf.action_example.shape} != D_off "
            f"{world.buffer.action_example.shape}"
        )

    run_name = f"iql_retrain_{cfg.world.task_name}_{datetime.datetime.now()}"
    run = init_wandb(name=run_name, config=cfg)
    loop_stats = TimeStats(sync_cuda=cfg.train.time_sync_cuda)

    retrain_cfg = ooo_iql.make_iql_cfg(cfg.algo)
    retrain_agent = iql.Agent(
        world.observation_example,
        world.action_example,
        retrain_cfg,
        device=cfg.world.train_device,
    )
    if hasattr(retrain_agent, "time_stats"):
        retrain_agent.time_stats.sync_cuda = cfg.train.time_sync_cuda

    T = resolve_retrain_updates(cfg.train)
    run_final_retrain(
        world=world,
        online_buf=online_buf,
        retrain_agent=retrain_agent,
        train_cfg=cfg.train,
        run=run,
        loop_stats=loop_stats,
        T=T,
        start_step=0,
    )
    run.finish()


if __name__ == "__main__":
    main()
