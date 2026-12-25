import datetime
import tqdm

from algos import choose_algo, make_agent
from config import HumanoidConfig, parse
from train_utils import TimeStats, as_log_dict, init_wandb
from envs.world import World
from buffer import Buffer

def main():
    cfg = parse(HumanoidConfig)
    algo = choose_algo(cfg.algo.name)

    world = World(cfg.world)
    run_name = f"{cfg.algo.name}_{cfg.world.task_name}_{datetime.datetime.now()}"

    run = init_wandb(name=run_name, config=cfg)

    loop_stats = TimeStats(sync_cuda=cfg.train.time_sync_cuda)

    pbar = tqdm.tqdm(range(cfg.train.updates), desc="humanoid train")

    for i in pbar:
        infos = {}
        update_cnt = i + 1

        with loop_stats.span("sample"):
            batch = world.sample_offline(cfg.train.batch_size)
            for key, value in batch.items():
                print(f"{key}: {value.shape}")
        with loop_stats.span("update"):
            pass

        if update_cnt % cfg.train.log_freq == 0:
            pass
            infos.update(loop_stats.flush())

        if cfg.train.eval_freq > 0 and update_cnt % cfg.train.eval_freq == 0:
            with loop_stats.span("eval"):
                pass

            if cfg.train.save_ckpt:
                # save checkpoint
                pass

            infos.update(loop_stats.flush())

        if len(infos) != 0:
            run.log(data=as_log_dict(infos), step=update_cnt)

    # save checkpoint
    pass
    
    run.finish()


if __name__ == "__main__":
    main()
