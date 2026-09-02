import datetime
from dataclasses import dataclass

import torch
import tqdm

from algos import choose_algo
from buffer import Buffer
from offline_data import make_offline_env, sample_batch
from train_utils import TimeStats, eval, init_wandb, make_agent


@dataclass
class TrainConfig:
    # wandb
    project: str = 'oorl'
    algo_name: str = 'awac'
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

    buffer_device: str = 'cpu'
    train_device: str = 'mps'
    # CUDA sync makes time/* accurate but slows training; leave off unless profiling.
    time_sync_cuda: bool = False


def _eval_metric(suite: str) -> str:
    return "success_rate" if suite == "ogbench" else "return"


def _store_reward(suite: str, task_name: str, reward) -> float:
    # Match Minari AntMaze dataset relabel in offline_data._minari_to_transitions.
    r = float(reward)
    if suite == "minari" and "antmaze" in task_name.lower():
        return r - 1.0
    return r


def _cat_batches(batches):
    out = {k: torch.cat([b[k] for b in batches], dim=0) for k in batches[0]}
    n = next(iter(out.values())).shape[0]
    perm = torch.randperm(n, device=next(iter(out.values())).device)
    return {k: v[perm] for k, v in out.items()}


def sample_o2o_batch(dataset, buffer, batch_size, offline_ratio, device):
    ratio = min(max(float(offline_ratio), 0.0), 1.0)
    n_off = int(round(batch_size * ratio))
    n_on = batch_size - n_off

    if n_on > 0 and buffer._curr_size < n_on:
        if n_off == 0:
            return None
        return sample_batch(dataset, batch_size, device)

    batches = []
    if n_off > 0:
        batches.append(sample_batch(dataset, n_off, device))
    if n_on > 0:
        batches.append(buffer.sample(n_on))
    if not batches:
        return None
    if len(batches) == 1:
        return batches[0]
    return _cat_batches(batches)


def main():
    train_cfg = TrainConfig()
    algo = choose_algo(train_cfg.algo_name)
    algo_cfg = algo.AlgoConfig()

    env, eval_env, train_dataset = make_offline_env(
        train_cfg.suite,
        train_cfg.task_name,
        train_cfg.dataset_dir,
    )
    train_cfg.run_name = f'{train_cfg.algo_name}_{train_cfg.task_name}_o2o_{datetime.datetime.now()}'
    metric = _eval_metric(train_cfg.suite)

    obs_ex = train_dataset["observations"][0]
    act_ex = train_dataset["actions"][0]
    agent = make_agent(
        algo.Agent,
        obs_ex,
        act_ex,
        algo_cfg,
        device=train_cfg.train_device,
        action_space=env.action_space,
    )
    buffer = Buffer(
        obs_ex,
        act_ex,
        size=train_cfg.buffer_size,
        buffer_device=train_cfg.buffer_device,
        train_device=train_cfg.train_device,
    )

    run = init_wandb(
        project=train_cfg.project,
        name=train_cfg.run_name,
        train_cfg=train_cfg,
        algo_cfg=algo_cfg,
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
            return eval(
                eval_env,
                agent.get_rollout_policy(explore=False),
                episode_cnt=train_cfg.eval_episodes,
                metric=metric,
            )

    update_cnt = 0

    # ----- offline pretrain -----
    pbar = tqdm.tqdm(range(train_cfg.offline_updates), desc="offline pretrain")
    for i in pbar:
        infos = {}
        update_cnt = i + 1

        with loop_stats.span("sample"):
            batch = sample_batch(train_dataset, train_cfg.batch_size, train_cfg.train_device)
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
            run.log(data=infos, step=update_cnt)

    if train_cfg.offline_updates == 0 or train_cfg.offline_updates % train_cfg.eval_freq != 0:
        infos = run_eval()
        flush_times(infos)
        infos["phase"] = 0
        run.log(data=infos, step=max(update_cnt, 0))

    # ----- online finetune -----
    observation, info = env.reset()
    episode_len = 0
    episode_return = 0.0
    pbar = tqdm.tqdm(range(train_cfg.online_frames), desc="online finetune")
    for i in pbar:
        infos = {}

        with loop_stats.span("rollout"):
            action = agent.get_rollout_policy()(observation).detach().cpu().numpy()
            next_observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            buffer.append(
                observation,
                action,
                next_observation,
                _store_reward(train_cfg.suite, train_cfg.task_name, reward),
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
                observation, info = env.reset()
            else:
                episode_len += 1
                episode_return += reward
                observation = next_observation

        if i % train_cfg.rev_utd_ratio == 0:
            with loop_stats.span("sample"):
                batch = sample_o2o_batch(
                    train_dataset,
                    buffer,
                    train_cfg.batch_size,
                    train_cfg.offline_ratio,
                    train_cfg.train_device,
                )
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
            run.log(data=infos, step=update_cnt)

    run.finish()


if __name__ == "__main__":
    main()
