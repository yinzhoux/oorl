import inspect
import torch


def make_agent(Agent, observation_example, action_example, cfg, *, device, action_space):
    """Pass optional ctor kwargs (e.g. CQL's action_space) only if Agent accepts them."""
    kwargs = {"device": device}
    if "action_space" in inspect.signature(Agent.__init__).parameters:
        kwargs["action_space"] = action_space
    return Agent(observation_example, action_example, cfg, **kwargs)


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


def eval(env, eval_policy, episode_cnt: int = 10, metric: str = "return"):
    """metric: 'success_rate' (OGBench) or 'return' (Minari / online)."""
    if metric not in ("success_rate", "return"):
        raise ValueError(f"Unknown eval metric {metric}. Use 'success_rate' or 'return'.")

    observation, info = _reset(env)
    cnt = 0
    frame_cnt = 0
    all_reward = 0.0
    success_sum = 0.0
    has_success = False
    while True:
        frame_cnt += 1
        action = eval_policy(observation).detach().cpu().numpy()
        next_observation, reward, terminated, truncated, info = _step(env, action)
        all_reward += reward
        done = terminated or truncated

        if done:
            if "success" in info:
                has_success = True
                success_sum += float(info["success"])
            cnt += 1
            if cnt == episode_cnt:
                break
            observation, info = _reset(env)
        else:
            observation = next_observation

    mean_return = all_reward / episode_cnt
    out = {
        "eval/mean_episode_len": frame_cnt / episode_cnt,
        "eval/mean_episode_return": mean_return,
    }
    if has_success:
        out["eval/success_rate"] = success_sum / episode_cnt

    if metric == "success_rate":
        if not has_success:
            raise ValueError("OGBench eval expects info['success'] at episode end.")
        out["eval/score"] = out["eval/success_rate"]
    else:
        out["eval/score"] = mean_return
    return out