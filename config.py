"""Nested dataclass configs: yaml archive + tyro CLI overlay."""

from __future__ import annotations

import tyro
import yaml
from typing import Any, Literal
from pathlib import Path
from dataclasses import dataclass, field, fields
from dataclasses import make_dataclass, is_dataclass, asdict

from algos import (
    choose_algo,
    ddpg,
    iql,
    ooo_iql,
    sac,
    onestep_fb,
)

from envs.world import WorldCfg


# wandb/swanlab config
# ============================
@dataclass
class WandbCfg:
    use_swanlab: bool = True
    project: str = "oorl"
    group: str = "offline"
    mode: str = "online"


# ============================


# training schedule config
# ============================
@dataclass
class OfflineTrainCfg:
    total_updates: int = 1_000_000
    batch_size: int = 256
    log_freq: int = 50
    eval_freq: int = 10_000
    eval_episodes: int = 10
    time_sync_cuda: bool = False


@dataclass
class FBTrainCfg:
    total_updates: int = 1_000_000
    batch_size: int = 256
    log_freq: int = 50
    eval_freq: int = 10_000
    eval_episodes: int = 10
    save_ckpt: bool = True
    save_final_buffer: bool = False
    time_sync_cuda: bool = False
    inference_dataset_size: int = 10000

    training_mode: Literal["offline", "online"] = "online"
    # online mode
    warmup_steps: int = 10000
    total_frames: int = 10_000_000


@dataclass
class OnlineTrainCfg:
    total_frames: int = 10_000_000
    rev_utd_ratio: int = 1
    warmup_steps: int = 10_000
    batch_size: int = 256
    log_freq: int = 1000
    eval_freq: int = 10_000
    eval_episodes: int = 10


@dataclass
class O2OTrainCfg:
    offline_updates: int = 1_000_000
    online_frames: int = 1_000_000
    rev_utd_ratio: int = 1
    batch_size: int = 256
    # Data mix: fixed | natural | online_only | linear_decay
    data_schedule: str = "fixed"
    offline_ratio: float = 0.5  # fixed
    offline_ratio_start: float = 1.0  # linear_decay
    offline_ratio_end: float = 0.5  # linear_decay; also used at final retrain
    log_freq: int = 50
    eval_freq: int = 10_000
    eval_episodes: int = 10
    time_sync_cuda: bool = False

@dataclass
class HumanoidTrainCfg:
    updates: int = 1_000_000
    batch_size: int = 256
    log_freq: int = 50
    eval_freq: int = 10_000
    eval_episodes: int = 10
    time_sync_cuda: bool = False
# ============================


# world/env config
# ============================
def _humanoid_world() -> WorldCfg:
    return WorldCfg(
        suite="humanenv",
        human_task="reward_free",
        human_max_episode_steps=300,
        train_device="cuda",
        buffer_device="cuda",
        state_normalization=True
    )

def _offline_world() -> WorldCfg:
    return WorldCfg(
        suite="minari",
        task_name="mujoco/halfcheetah/medium-v0",
        train_device="mps",
        buffer_device="mps",
        state_normalization=True,
    )


def _fb_world() -> WorldCfg:
    return WorldCfg(
        suite="minari",
        task_name="mujoco/walker2d/expert-v0",
        train_device="cuda",
        buffer_device="cuda",
        state_normalization=True,
    )


def _online_world() -> WorldCfg:
    return WorldCfg(
        suite="gym",
        task_name="Ant-v5",
        max_episode_steps=1000,
        buffer_size=1_000_000,
        train_device="cuda",
        buffer_device="cpu",
    )


def _o2o_world() -> WorldCfg:
    return WorldCfg(
        suite="minari",
        task_name="mujoco/halfcheetah/medium-v0",
        train_device="cuda",
        buffer_device="cuda",
        buffer_size=1_000_000,
    )


# ============================


# config intergration
# ============================
@dataclass
class OfflineConfig:
    """Offline training. Extra flags: --algo NAME --task NAME, --config PATH.yaml, --dump-config PATH.yaml."""

    world: WorldCfg = field(default_factory=_offline_world)
    train: OfflineTrainCfg = field(default_factory=OfflineTrainCfg)
    wandb: WandbCfg = field(default_factory=lambda: WandbCfg(group="offline"))
    algo: Any = field(default_factory=iql.AlgoConfig)


@dataclass
class FBConfig:

    world: WorldCfg = field(default_factory=_fb_world)
    train: FBTrainCfg = field(default_factory=FBTrainCfg)
    wandb: WandbCfg = field(default_factory=lambda: WandbCfg(group="fb"))
    algo: Any = field(default_factory=onestep_fb.AlgoConfig)


@dataclass
class OnlineConfig:
    """Online training. Extra flags: --algo NAME --task NAME, --config PATH.yaml, --dump-config PATH.yaml."""

    world: WorldCfg = field(default_factory=_online_world)
    train: OnlineTrainCfg = field(default_factory=OnlineTrainCfg)
    wandb: WandbCfg = field(default_factory=lambda: WandbCfg(group="online"))
    algo: Any = field(default_factory=ddpg.AlgoConfig)


@dataclass
class O2OConfig:
    """Offline-to-online training. Extra flags: --algo NAME --task NAME, --config PATH.yaml, --dump-config PATH.yaml."""

    world: WorldCfg = field(default_factory=_o2o_world)
    train: O2OTrainCfg = field(default_factory=O2OTrainCfg)
    wandb: WandbCfg = field(default_factory=lambda: WandbCfg(group="offline2online"))
    algo: Any = field(default_factory=sac.AlgoConfig)


@dataclass
class OOOConfig:
    """Offline-to-online-to-offline (decoupled explore/exploit). Same train knobs as O2O."""

    world: WorldCfg = field(default_factory=_o2o_world)
    train: O2OTrainCfg = field(default_factory=O2OTrainCfg)
    wandb: WandbCfg = field(default_factory=lambda: WandbCfg(group="ooo"))
    algo: Any = field(default_factory=ooo_iql.AlgoConfig)

@dataclass
class HumanoidConfig:
    world: WorldCfg = field(default_factory=_humanoid_world)
    train: HumanoidTrainCfg = field(default_factory=HumanoidTrainCfg)
    wandb: WandbCfg = field(default_factory=lambda: WandbCfg(group="ooo"))
    algo: Any = field(default_factory=onestep_fb.AlgoConfig)


# ============================


def make_config_cls(config_cls, algo_name):
    algo_cls = choose_algo(algo_name).AlgoConfig
    return make_dataclass(
        config_cls.__name__,
        [("algo", algo_cls, field(default_factory=algo_cls))],
        bases=(config_cls,),
    )


def parse(config_cls, argv: list[str] | None = None):
    from algos import ALGO_REGISTERY

    import argparse

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--algo", choices=ALGO_REGISTERY.keys())
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dump-config", type=Path)

    args, remaining = parser.parse_known_args(argv)
    if args.algo and args.config:
        raise RuntimeError(
            "--algo and --config in the same time no Supported. Use either."
        )

    config_from_yaml = {}
    algo_name = config_cls().algo.name  # default value
    if args.algo:
        algo_name = args.algo
    elif args.config:
        config_from_yaml = yaml.safe_load(args.config.read_text())
        config_from_yaml = config_from_yaml if config_from_yaml else {}
        algo_name = config_from_yaml.get("algo", {}).get("name", algo_name)

    config_cls = make_config_cls(config_cls, algo_name)
    default = overlay(config_cls(), config_from_yaml)
    config = tyro.cli(config_cls, default=default, args=remaining)

    if args.dump_config is not None:
        path: Path = args.dump_config
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(asdict(config), sort_keys=False))
        print(f"Dump config to {path} and exit.")
        raise SystemExit(0)

    return config


def overlay(instance, data):
    valid_keys = {f.name for f in fields(instance)}

    for key, value in data.items():
        if key not in valid_keys:
            raise ValueError(f"Unknown config field: {key}.")

        current = getattr(instance, key)

        if is_dataclass(current):
            if isinstance(value, dict):
                overlay(current, value)
            else:
                raise ValueError(f"Expecting a mapping for {key} but get {value}.")
        else:
            setattr(instance, key, value)

    return instance
