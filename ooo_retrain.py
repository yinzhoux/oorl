"""Shared final-exploit retrain on D_off ∪ D_on (task reward only)."""

import tqdm

from buffer import sample_mixed, schedule_offline_ratio
from train_utils import as_log_dict, remap_eval_prefix


def run_final_retrain(
    *,
    world,
    online_buf,
    retrain_agent,
    train_cfg,
    run,
    loop_stats,
    T: int,
    start_step: int = 0,
    extra_final_eval=None,
):
    """Train a fresh IQL exploit for T steps. Returns the last eval dict."""
    last = {}
    retrain_offline_ratio = schedule_offline_ratio(
        train_cfg,
        world.buffer,
        online_buf,
        t=max(int(getattr(train_cfg, "online_frames", 1)) - 1, 0),
        T=max(int(getattr(train_cfg, "online_frames", 1)), 1),
        for_retrain=True,
    )
    pbar = tqdm.tqdm(range(T), desc="ooo final retrain")
    for j in pbar:
        infos = {}
        with loop_stats.span("sample"):
            batch = sample_mixed(
                world.buffer,
                online_buf,
                train_cfg.batch_size,
                retrain_offline_ratio,
            )
            if batch is None:
                batch = world.sample_offline(train_cfg.batch_size)
            else:
                batch = world.data_out(batch)
        collect_info = (j + 1) % train_cfg.log_freq == 0
        with loop_stats.span("retrain"):
            info = retrain_agent.update(batch, collect_info=collect_info)
        step = start_step + j + 1
        if collect_info:
            infos.update(info)
            infos["train/offline_ratio"] = retrain_offline_ratio
            infos.update(loop_stats.flush())
        if T > 0 and ((j + 1) % train_cfg.eval_freq == 0 or (j + 1) == T):
            with loop_stats.span("eval"):
                retrain_eval = world.eval(
                    retrain_agent.get_rollout_policy(explore=False),
                    episode_cnt=train_cfg.eval_episodes,
                )
                if (j + 1) == T and extra_final_eval is not None:
                    infos.update(extra_final_eval())
            infos.update(remap_eval_prefix(retrain_eval, "eval_retrain"))
            infos.update(loop_stats.flush())
        if infos:
            infos["phase"] = 2
            infos["retrain_step"] = j + 1
            infos["exploit_updates"] = T
            last = infos
            run.log(data=as_log_dict(infos), step=step)
    return last
