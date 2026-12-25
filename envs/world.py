from dataclasses import dataclass

import numpy as np
import torch

from buffer import TRANSITION_KEYS, Buffer

from .suites import make_suite
from .utils import canonicalize, env_reset, env_step


@dataclass
class WorldCfg:
    # fields will be overriden by main script.
    suite: str = "minari"  # ogbench | minari | gym | dmcontrol | humanenv
    task_name: str = "mujoco/halfcheetah/medium-v0"
    dataset_dir: str = "./.ogbench"

    # exorl used when `suite == dmcontrol`
    exorl_dataset_dir: str = "./.exorl"
    exorl_domain_name: str = "walker"
    exorl_task_name: str = "walk"
    exorl_agent: str = "rnd"  # rnd, proto
    exorl_num_episodes: int = 2

    # used when `suite == humanenv`
    hdf5_dataset_dir: str = "./.humanenv_dataset/data"
    hdf5_dataset_name: str = "buffer_inference_500000.hdf5"  # empty for online
    human_task: str = "reward_free"
    human_max_episode_steps: int = 300

    max_episode_steps: int = 1000  # gym and humanenv
    buffer_size: int = 1000000  # gym / online circular buffer

    train_device: str = "cuda"
    buffer_device: str = "cpu"

    state_normalization: bool = False
    obs_norm_eps: float = 1e-6


class World:
    """Owns env + buffer. Agents only see `data_out` views (e.g. obs norm)."""

    def __init__(self, cfg: WorldCfg) -> None:
        self.cfg = cfg
        self._obs_raw = None
        self._obs_mean_np = None
        self._obs_std_np = None
        self._obs_mean = None
        self._obs_std = None

        self.suite = make_suite(cfg)
        self.training_env, self.eval_env, dataset = self.suite.load()
        self.action_space = self.training_env.action_space
        self.eval_metric = self.suite.eval_metric
        if dataset is None:
            self._init_online()
        else:
            self._init_offline(dataset)

    def change_task(self, task):
        self.eval_env = self.suite.make_eval_env(task)

    def _init_offline(self, dataset):
        missing = [k for k in TRANSITION_KEYS if k not in dataset]
        if missing:
            raise ValueError(
                f"Canonical dataset missing {missing}. keys={list(dataset.keys())}"
            )

        dataset = canonicalize(dataset)
        dataset["rewards"] = self.train_reward(dataset["rewards"])
        self._obs_ex = np.asarray(dataset["observations"][0], dtype=np.float32)
        self._act_ex = np.asarray(dataset["actions"][0], dtype=np.float32)
        self.buffer = Buffer.from_dataset(
            dataset,
            train_device=self.cfg.train_device,
            buffer_device=self.cfg.buffer_device,
        )
        if "physics" in dataset:
            self.buffer.attach_physics_info(dataset)

        if self.cfg.state_normalization:
            self._fit_obs_norm(dataset)

    def _init_online(self):
        env = self.training_env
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
        return self.suite.train_reward(reward)

    def _fit_obs_norm(self, dataset: dict):
        obs = np.asarray(dataset["observations"], dtype=np.float32)
        mean = obs.mean(axis=0)
        std = obs.std(axis=0)
        std = np.where(std < self.cfg.obs_norm_eps, 1.0, std).astype(np.float32)
        self._obs_mean_np = mean.astype(np.float32)
        self._obs_std_np = std
        self._obs_mean = torch.as_tensor(
            self._obs_mean_np, device=self.cfg.train_device
        )
        self._obs_std = torch.as_tensor(self._obs_std_np, device=self.cfg.train_device)

    def _norm_obs(self, obs):
        if self._obs_mean_np is None:
            return obs
        if torch.is_tensor(obs):
            mean = self._obs_mean.to(device=obs.device, dtype=obs.dtype)
            std = self._obs_std.to(device=obs.device, dtype=obs.dtype)
            return (obs - mean) / std
        obs = np.asarray(obs, dtype=np.float32)
        return (obs - self._obs_mean_np) / self._obs_std_np

    def data_out(self, data):
        """Transform data leaving World toward the agent (batch or single obs)."""
        if not self.cfg.state_normalization:
            return data
        if isinstance(data, dict) and "observations" in data:
            out = dict(data)
            out["observations"] = self._norm_obs(data["observations"])
            if "next_observations" in data:
                out["next_observations"] = self._norm_obs(data["next_observations"])
            return out
        return self._norm_obs(data)

    def sample_offline(self, batch_size: int):
        return self.sample(batch_size)

    def sample_top_transitions(self, batch_size: int):
        return self.data_out(self.buffer.excellent_sample(batch_size))

    def sample(self, batch_size: int):
        return self.data_out(self.buffer.sample(batch_size))

    def reset(self):
        observation, info = env_reset(self.training_env)
        self._obs_raw = np.asarray(observation, dtype=np.float32)
        return self.data_out(self._obs_raw), info

    def step(self, action, *, store: bool = True):
        next_observation, reward, terminated, truncated, info = env_step(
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
            raise ValueError(
                f"Unknown eval metric {metric}. Use 'success_rate' or 'return'."
            )

        observation, info = env_reset(self.eval_env)
        cnt = 0
        frame_cnt = 0
        all_reward = 0.0
        success_sum = 0.0
        has_success = False
        while True:
            frame_cnt += 1
            action = eval_policy(self.data_out(observation)).detach().cpu().numpy()
            next_observation, reward, terminated, truncated, info = env_step(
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
                observation, info = env_reset(self.eval_env)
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
                raise ValueError("success_rate expects info['success'] at episode end.")
            out["eval/score"] = out["eval/success_rate"]
        else:
            out["eval/score"] = mean_return
        return out
