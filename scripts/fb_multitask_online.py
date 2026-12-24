import datetime

import tqdm

from algos import choose_algo, make_agent
from config import FBConfig, parse
from train_utils import TimeStats, as_log_dict, init_wandb
from envs.world import World
from buffer import Buffer

def reward_relabel(cfg, task_name, world):
    from dm_control import suite
    import mujoco
    import numpy as np
    import torch

    env = suite.load(
        domain_name=cfg.world.exorl_domain_name,
        task_name=task_name,
        environment_kwargs={"flat_observation": True},
    )
    num_samples = cfg.train.inference_dataset_size
    batch = world.sample_offline(batch_size=num_samples)
    rewards = []
    for i in range(num_samples):
        with env._physics.reset_context():
            env._physics.set_state(batch["next_physics"][i].cpu().numpy())
            env._physics.set_control(batch["actions"][i].cpu().detach().numpy())
        mujoco.mj_forward(
            env._physics.model.ptr, env._physics.data.ptr
        )  # pylint: disable=no-member
        mujoco.mj_fwdPosition(
            env._physics.model.ptr, env._physics.data.ptr
        )  # pylint: disable=no-member
        mujoco.mj_sensorVel(
            env._physics.model.ptr, env._physics.data.ptr
        )  # pylint: disable=no-member
        mujoco.mj_subtreeVel(
            env._physics.model.ptr, env._physics.data.ptr
        )  # pylint: disable=no-member
        rewards.append(env._task.get_reward(env._physics))
    rewards = np.array(rewards).reshape(-1, 1)
    rewards = torch.from_numpy(rewards).float().to(batch["actions"].device)
    batch["rewards"] = rewards
    return batch, {
        "mean_reward": rewards.mean(),
        "max_reward": rewards.max(),
        "min_reward": rewards.min(),
    }


TASKS = {"walker": ["run", "stand", "walk"]}


def main():
    cfg: FBConfig = parse(FBConfig)
    assert cfg.train.training_mode == "online", f"This script only support online training."
    assert cfg.world.suite == "dmcontrol"
    algo = choose_algo(cfg.algo.name)

    world = World(cfg.world)
    run_name = f"{cfg.algo.name}_{cfg.world.task_name}_{datetime.datetime.now()}"

    inference_batchs = {}
    for task in TASKS[cfg.world.exorl_domain_name]:
        inference_batchs[task], info = reward_relabel(cfg, task, world)
        print(
            f"Inference reward relabel for task {task}, mean reward: {info["mean_reward"]}; max_reward: {info["max_reward"]}; min_reward: {info["min_reward"]}."
        )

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

    # collect warmup transitions.
    # =====================================================================
    online_buffer = Buffer(
        world.buffer.observation_example,
        world.buffer.action_example,
        size=cfg.world.buffer_size,
        buffer_device=cfg.world.buffer_device,
        train_device=cfg.world.train_device,
    )

    observation, info = world.reset()
    for _ in tqdm.tqdm(range(cfg.train.warmup_steps), desc="warmup"):
        action = world.action_space.sample()
        next_observation, reward, terminated, \
            truncated, info = world.step(action, store=False)
        done = terminated or truncated

        online_buffer.append(
            observation, 
            action, 
            next_observation, 
            reward, 
            terminated, 
            truncated
        )

        if done:
            observation, info = world.reset()
        else:
            observation = next_observation
    # =====================================================================
    
    pbar = tqdm.tqdm(
        range(cfg.train.total_frames), 
        desc="fb online train"
    )

    episode_len = 0
    for i in pbar:
        infos = {}
        update_cnt = i + 1

        # rollout.
        latent = agent.sample_z(1)[0]
        action = agent.get_rollout_policy(latent=latent)(observation).cpu().numpy()
        
        next_observation, reward, terminated, \
            truncated, info = world.step(action, store=False)
        episode_len += 1
        
        online_buffer.append(
            observation,
            action,
            next_observation,
            reward,
            terminated, 
            truncated
        )
        done = terminated or truncated
        if done: 
            observation, info =world.reset()
            infos.update({"rollout/episode_len": episode_len})
            episode_len = 0
        else: 
            observation = next_observation

        # sample and update.
        with loop_stats.span("sample"):
            batch = online_buffer.sample(batch_size=cfg.train.batch_size)        
        
        with loop_stats.span("update"):
            info = agent.update(batch)

        # log metrics.
        if update_cnt % cfg.train.log_freq == 0:
            infos.update(info)
            if hasattr(agent, "time_stats"):
                infos.update(agent.time_stats.flush())
            infos.update(loop_stats.flush())

        if cfg.train.eval_freq > 0 and update_cnt % cfg.train.eval_freq == 0:
            with loop_stats.span("eval"):
                for task in TASKS[cfg.world.exorl_domain_name]:
                    latent, info = agent.inference_latents(inference_batchs[task])
                    for k, v in info.items():
                        infos[f"{task}_{k}"] = v

                    world.change_task(task)

                    info = world.eval(
                        agent.get_rollout_policy(latent=latent, explore=False),
                        episode_cnt=cfg.train.eval_episodes,
                    )
                    for k, v in info.items():
                        infos[f"{task}_{k}"] = v

            if cfg.train.save_ckpt:
                # save checkpoint
                from pathlib import Path

                path = Path(run.dir) / f"ckpt_{update_cnt}.pt"
                agent.save(path, i)

            infos.update(loop_stats.flush())

        if len(infos) != 0:
            run.log(data=as_log_dict(infos), step=update_cnt)

    # save checkpoint
    from pathlib import Path

    path = Path(run.dir) / "ckpt_final.pt"
    agent.save(path, cfg.train.total_frames)

    if cfg.train.save_final_buffer:
        path = Path(run.dir) / "buffer_final.pt"
        online_buffer.save(path=path)

    run.finish()


if __name__ == "__main__":
    main()
