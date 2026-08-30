import torch


def scalar(x):
    return x.detach() if torch.is_tensor(x) else x


def as_log_dict(info: dict) -> dict:
    return {k: (v.item() if torch.is_tensor(v) else v) for k, v in info.items()}


def eval(env, eval_policy, episode_cnt: int = 10):
    observation, info = env.reset()
    cnt = 0
    frame_cnt = 0
    all_reward = 0.0
    success_sum = 0.0
    has_success = False
    while True:
        frame_cnt += 1
        action = eval_policy(observation).detach().cpu().numpy()
        next_observation, reward, terminated, truncated, info = env.step(action)
        all_reward += reward
        done = terminated or truncated

        if done:
            if "success" in info:
                has_success = True
                success_sum += float(info["success"])
            cnt += 1
            if cnt == episode_cnt:
                break
            observation, info = env.reset()
        else:
            observation = next_observation

    out = {
        "eval/mean_episode_len": frame_cnt / episode_cnt,
        "eval/mean_episode_return": all_reward / episode_cnt
    }
    if has_success:
        out["eval/success_rate"] = success_sum / episode_cnt
    return out