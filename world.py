from dataclasses import dataclass
import inspect

import numpy as np
import torch

from buffer import TRANSITION_KEYS, Buffer


@dataclass
class WorldCfg:
    # fields will be overriden by main script.
    suite: str = "minari"  # ogbench | minari | gym
    task_name: str = "mujoco/halfcheetah/medium-v0"
    dataset_dir: str = "./.ogbench"
    max_episode_steps: int = 1000  # gym only
    buffer_size: int = 1000000  # gym / online circular buffer

    train_device: str = "cuda"
    buffer_device: str = "cpu"

    state_normalization: bool = False
    obs_norm_eps: float = 1e-6
    # Clip z-scored observations. Kitchen mixed has near-constant object
    # qpos/qvel (std ~1e-6–1e-5); a live contact then becomes |z|~3e4 and
    # the actor/Q heads NaN within a few thousand online steps.
    obs_clip: float = 10.0


class World:
    """Owns env + buffer. Agents only see `data_out` views (e.g. obs norm)."""

    def __init__(self, cfg: WorldCfg) -> None:
        self.cfg = cfg
        self._obs_raw = None
        self._obs_mean_np = None
        self._obs_std_np = None
        self._obs_mean = None
        self._obs_std = None

        if cfg.suite in ("ogbench", "minari"):
            self._init_offline()
        elif cfg.suite == "gym":
            self._init_gym()
        else:
            raise ValueError(f"Unknown suite {cfg.suite}. Use 'ogbench', 'minari', or 'gym'.")


    def _init_offline(self):
        env, eval_env, raw = _load(self.cfg.suite, self.cfg.task_name, self.cfg.dataset_dir)
        dataset = _canonicalize(raw)
        dataset["rewards"] = _as_col(_train_reward(self.cfg.suite, self.cfg.task_name, dataset["rewards"]))
        missing = [k for k in TRANSITION_KEYS if k not in dataset]
        if missing:
            raise ValueError(f"Canonical dataset missing {missing}. keys={list(dataset.keys())}")

        self.training_env = env
        self.eval_env = eval_env
        self.action_space = env.action_space
        self.eval_metric = "success_rate" if self.cfg.suite == "ogbench" else "return"
        self._obs_ex = np.asarray(dataset["observations"][0], dtype=np.float32)
        self._act_ex = np.asarray(dataset["actions"][0], dtype=np.float32)
        self.buffer = Buffer.from_dataset(
            dataset,
            train_device=self.cfg.train_device,
            buffer_device=self.cfg.buffer_device,
        )
        if self.cfg.state_normalization:
            self._fit_obs_norm(dataset)


    def _init_gym(self):
        import gymnasium as gym

        env = gym.make(id=self.cfg.task_name, max_episode_steps=self.cfg.max_episode_steps)
        eval_env = gym.make(id=self.cfg.task_name, max_episode_steps=self.cfg.max_episode_steps)
        env = _maybe_flatten_obs_env(env)
        eval_env = _maybe_flatten_obs_env(eval_env)

        self.training_env = env
        self.eval_env = eval_env

        self.action_space = env.action_space
        self.eval_metric = "return"
        self._obs_ex = np.asarray(env.observation_space.sample(), dtype=np.float32)
        self._act_ex = np.asarray(env.action_space.sample(), dtype=np.float32)
        # Used for online collecting.
        self.buffer = Buffer(
            self._obs_ex,
            self._act_ex,
            size=self.cfg.buffer_size,
            buffer_device=self.cfg.buffer_device,
            train_device=self.cfg.train_device,
        )

    @property
    def observation_example(self):
        return self.data_out(self._obs_ex)

    @property
    def action_example(self):
        return self._act_ex

    def train_reward(self, reward):
        return _train_reward(self.cfg.suite, self.cfg.task_name, reward)

    def _fit_obs_norm(self, dataset: dict):
        obs = np.asarray(dataset["observations"], dtype=np.float32)
        mean = obs.mean(axis=0)
        std = obs.std(axis=0)
        std = np.where(std < self.cfg.obs_norm_eps, 1.0, std).astype(np.float32)
        self._obs_mean_np = mean.astype(np.float32)
        self._obs_std_np = std
        self._obs_mean = torch.as_tensor(self._obs_mean_np, device=self.cfg.train_device)
        self._obs_std = torch.as_tensor(self._obs_std_np, device=self.cfg.train_device)

    def _norm_obs(self, obs):
        if self._obs_mean_np is None:
            return obs
        clip = float(getattr(self.cfg, "obs_clip", 0.0) or 0.0)
        if torch.is_tensor(obs):
            mean = self._obs_mean.to(device=obs.device, dtype=obs.dtype)
            std = self._obs_std.to(device=obs.device, dtype=obs.dtype)
            x = (obs - mean) / std
            if clip > 0:
                x = torch.clamp(x, -clip, clip)
            return x
        obs = np.asarray(obs, dtype=np.float32)
        x = (obs - self._obs_mean_np) / self._obs_std_np
        if clip > 0:
            x = np.clip(x, -clip, clip)
        return x

    def data_out(self, data):
        """Transform data leaving World toward the agent (batch or single obs)."""
        if not self.cfg.state_normalization:
            return data
        if isinstance(data, dict) and "observations" in data:
            out = dict(data)
            # I_hold / kitchen templates are in raw qpos. Keep a copy so
            # explore bonuses can score the hold ball after obs-norm.
            out["observations_raw"] = data["observations"]
            out["observations"] = self._norm_obs(data["observations"])
            if "next_observations" in data:
                out["next_observations_raw"] = data["next_observations"]
                out["next_observations"] = self._norm_obs(data["next_observations"])
            return out
        return self._norm_obs(data)

    def sample_offline(self, batch_size: int):
        return self.sample(batch_size)

    def sample(self, batch_size: int):
        return self.data_out(self.buffer.sample(batch_size))

    def reset(self):
        observation, info = _env_reset(self.training_env)
        self._obs_raw = np.asarray(observation, dtype=np.float32)
        return self.data_out(self._obs_raw), info

    def step(self, action, *, store: bool = True):
        next_observation, reward, terminated, truncated, info = _env_step(
            self.training_env, action
        )
        next_observation = np.asarray(next_observation, dtype=np.float32)
        if store:
            self.buffer.append(
                self._obs_raw,
                action,
                next_observation,
                self.train_reward(reward),
                terminated,
                truncated,
            )
        done = terminated or truncated
        self._obs_raw = None if done else next_observation
        return self.data_out(next_observation), reward, terminated, truncated, info

    def eval(self, eval_policy, episode_cnt: int = 10, metric: str | None = None):
        metric = self.eval_metric if metric is None else metric
        if metric not in ("success_rate", "return"):
            raise ValueError(f"Unknown eval metric {metric}. Use 'success_rate' or 'return'.")

        observation, info = _env_reset(self.eval_env)
        cnt = 0
        frame_cnt = 0
        all_reward = 0.0
        success_sum = 0.0
        has_success = False
        while True:
            frame_cnt += 1
            action = eval_policy(self.data_out(observation)).detach().cpu().numpy()
            next_observation, reward, terminated, truncated, info = _env_step(
                self.eval_env, action
            )
            all_reward += reward
            done = terminated or truncated

            if done:
                if "success" in info:
                    has_success = True
                    success_sum += float(info["success"])
                cnt += 1
                if cnt == episode_cnt:
                    break
                observation, info = _env_reset(self.eval_env)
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


def _env_reset(env):
    out = env.reset()
    if isinstance(out, tuple) and len(out) == 2:
        return out
    return out, {}


def _env_step(env, action):
    out = env.step(action)
    if len(out) == 5:
        return out
    observation, reward, done, info = out
    return observation, reward, done, False, info


def _as_float(x):
    return np.asarray(x, dtype=np.float32)


def _as_col(x):
    t = _as_float(x).reshape(-1)
    return t[:, None]


def _train_reward(suite: str, task_name: str, rewards):
    x = np.asarray(rewards, dtype=np.float32)
    if suite == "minari" and "antmaze" in task_name.lower():
        x = x - 1.0
    if x.ndim == 0:
        return float(x)
    return x


def _flatten_obs_seq(obs):
    if isinstance(obs, dict):
        if "observation" in obs:
            return _flatten_obs_seq(obs["observation"])
        cols = [_flatten_obs_seq(obs[k]) for k in sorted(obs.keys())]
        return np.concatenate(cols, axis=-1)
    return np.asarray(obs, dtype=np.float32)


def _maybe_flatten_obs_env(env):
    import gymnasium
    from gymnasium.spaces import Box, Dict

    if not isinstance(env.observation_space, Dict):
        return env

    class FlattenDictObs(gymnasium.ObservationWrapper):
        def __init__(self, env):
            super().__init__(env)
            dummy = self.observation(env.observation_space.sample())
            self.observation_space = Box(
                low=-np.inf, high=np.inf, shape=dummy.shape, dtype=np.float32
            )

        def observation(self, obs):
            return _flatten_obs_seq(obs).ravel()

    return FlattenDictObs(env)


def _canonicalize(raw: dict) -> dict:
    if "rewards" not in raw or "next_observations" not in raw:
        raise ValueError(
            "Offline entry expects rewards / next_observations. "
            f"keys={list(raw.keys())}"
        )

    observations = _flatten_obs_seq(raw["observations"])
    next_observations = _flatten_obs_seq(raw["next_observations"])
    actions = _as_float(raw["actions"])
    rewards = _as_col(raw["rewards"])

    if "terminated" in raw and "truncated" in raw:
        terminated = _as_col(raw["terminated"])
        truncated = _as_col(raw["truncated"])
    elif "masks" in raw:
        terminated = 1.0 - _as_col(raw["masks"])
        done = _as_col(raw["terminals"]) if "terminals" in raw else terminated
        truncated = np.clip(done - terminated, 0.0, 1.0)
    elif "terminals" in raw:
        terminated = _as_col(raw["terminals"])
        truncated = np.zeros_like(terminated)
    else:
        raise ValueError(
            "Dataset needs terminated/truncated, masks, or terminals. "
            f"keys={list(raw.keys())}"
        )

    return {
        "observations": observations,
        "actions": actions,
        "next_observations": next_observations,
        "rewards": rewards,
        "terminated": terminated,
        "truncated": truncated,
    }


def _minari_to_transitions(dataset) -> dict:
    obs_list, act_list, next_list, rew_list, term_list, trunc_list = [], [], [], [], [], []

    for episode in dataset.iterate_episodes():
        obs = _flatten_obs_seq(episode.observations)
        actions = np.asarray(episode.actions, dtype=np.float32)
        rewards = np.asarray(episode.rewards, dtype=np.float32).reshape(-1)
        terms = np.asarray(episode.terminations, dtype=np.float32).reshape(-1)
        truncs = np.asarray(episode.truncations, dtype=np.float32).reshape(-1)

        t = actions.shape[0]
        if obs.shape[0] == t + 1:
            next_obs = obs[1:]
            obs = obs[:-1]
        elif obs.shape[0] == t:
            next_obs = np.concatenate([obs[1:], obs[-1:]], axis=0)
        else:
            raise ValueError(
                f"Minari episode obs/action length mismatch: obs={obs.shape}, actions={actions.shape}"
            )

        obs_list.append(obs)
        act_list.append(actions)
        next_list.append(next_obs)
        rew_list.append(rewards)
        term_list.append(terms)
        trunc_list.append(truncs)

    return {
        "observations": np.concatenate(obs_list, axis=0),
        "actions": np.concatenate(act_list, axis=0),
        "next_observations": np.concatenate(next_list, axis=0),
        "rewards": np.concatenate(rew_list, axis=0),
        "terminated": np.concatenate(term_list, axis=0),
        "truncated": np.concatenate(trunc_list, axis=0),
    }


def _load(suite: str, task_name: str, dataset_dir: str):
    if suite == "ogbench":
        import ogbench
        env, train_dataset, _val_dataset = ogbench.make_env_and_datasets(
            task_name,
            dataset_dir=dataset_dir,
            compact_dataset=False,
        )
        eval_env = ogbench.make_env_and_datasets(
            task_name,
            env_only=True,
        )
        env = _maybe_flatten_obs_env(env)
        eval_env = _maybe_flatten_obs_env(eval_env)
        return env, eval_env, train_dataset

    if suite == "minari":
        import minari
        from kitchen import kitchen_recover_kwargs, maybe_wrap_kitchen_env

        dataset = minari.load_dataset(task_name, download=True)
        extra = kitchen_recover_kwargs(task_name)
        recover = dataset.recover_environment
        params = inspect.signature(recover).parameters
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        if extra and has_var_kw:
            env = recover(**extra)
            eval_env = recover(eval_env=True, **extra)
        else:
            env = recover()
            eval_env = recover(eval_env=True)
        env = maybe_wrap_kitchen_env(env, task_name)
        eval_env = maybe_wrap_kitchen_env(eval_env, task_name)
        env = _maybe_flatten_obs_env(env)
        eval_env = _maybe_flatten_obs_env(eval_env)
        return env, eval_env, _minari_to_transitions(dataset)

    raise ValueError(f"Unknown suite {suite}. Use 'ogbench' or 'minari'.")
