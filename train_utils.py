import torch


def scalar(x):
    return x.detach() if torch.is_tensor(x) else x


def as_log_dict(info: dict) -> dict:
    return {k: (v.item() if torch.is_tensor(v) else v) for k, v in info.items()}


def _reset(env):
    out = env.reset()
    if isinstance(out, tuple) and len(out) == 2:
        return out
    return out, {}


def _step(env, action):
    out = env.step(action)
    if len(out) == 5:
        return out
    observation, reward, done, info = out
    return observation, reward, done, False, info


def _normalized_score_fn(env):
    inner = env
    for _ in range(8):
        if inner is None:
            return None
        if hasattr(inner, "get_normalized_score"):
            return inner.get_normalized_score
        nxt = getattr(inner, "unwrapped", None)
        if nxt is not None and nxt is not inner:
            inner = nxt
            continue
        nxt = getattr(inner, "gym_env", None) or getattr(inner, "env", None)
        if nxt is not None and nxt is not inner:
            inner = nxt
            continue
        break
    return None


def eval(env, eval_policy, episode_cnt: int = 10):
    observation, info = _reset(env)
    cnt = 0
    frame_cnt = 0
    all_reward = 0.0
    success_sum = 0.0
    has_success = False
    ep_return = 0.0
    norm_sum = 0.0
    norm_fn = _normalized_score_fn(env)
    while True:
        frame_cnt += 1
        action = eval_policy(observation).detach().cpu().numpy()
        next_observation, reward, terminated, truncated, info = _step(env, action)
        all_reward += reward
        ep_return += reward
        done = terminated or truncated

        if done:
            if "success" in info:
                has_success = True
                success_sum += float(info["success"])
            if norm_fn is not None:
                norm_sum += float(norm_fn(ep_return)) * 100.0
            cnt += 1
            ep_return = 0.0
            if cnt == episode_cnt:
                break
            observation, info = _reset(env)
        else:
            observation = next_observation

    out = {
        "eval/mean_episode_len": frame_cnt / episode_cnt,
        "eval/mean_episode_return": all_reward / episode_cnt
    }
    if has_success:
        out["eval/success_rate"] = success_sum / episode_cnt
    if norm_fn is not None:
        out["eval/normalized_return"] = norm_sum / episode_cnt
    return out