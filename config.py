"""Nested dataclass configs: yaml archive + tyro CLI overlay."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Annotated, Any, get_type_hints

import tyro
import yaml
from tyro.conf import subcommand

from algos import (
    awac,
    bcq,
    choose_algo,
    cql,
    ddpg,
    iql,
    ooo_iql,
    recap,
    sac,
    td3,
    td3_bc,
    onestep_fb,
    ifb
)
from world import WorldCfg

AlgoCfg = (
    Annotated[iql.AlgoConfig, subcommand("iql")]
    | Annotated[ooo_iql.AlgoConfig, subcommand("iql-ooo")]
    | Annotated[cql.AlgoConfig, subcommand("cql")]
    | Annotated[awac.AlgoConfig, subcommand("awac")]
    | Annotated[bcq.AlgoConfig, subcommand("bcq")]
    | Annotated[ddpg.AlgoConfig, subcommand("ddpg")]
    | Annotated[sac.AlgoConfig, subcommand("sac")]
    | Annotated[td3.AlgoConfig, subcommand("td3")]
    | Annotated[td3_bc.AlgoConfig, subcommand("td3_bc")]
    | Annotated[recap.AlgoConfig, subcommand("recap")]
    | Annotated[onestep_fb.AlgoConfig, subcommand("onestep_fb")]
    | Annotated[ifb.AlgoConfig, subcommand("ifb")]
)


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
    time_sync_cuda: bool = False
    inference_dataset_size: int = 10000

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
# ============================


# world/env config
# ============================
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
    algo: AlgoCfg = field(default_factory=iql.AlgoConfig)


@dataclass
class FBConfig:

    world: WorldCfg = field(default_factory=_fb_world)
    train: FBTrainCfg = field(default_factory=FBTrainCfg)
    wandb: WandbCfg = field(default_factory=lambda: WandbCfg(group="fb"))
    algo: AlgoCfg = field(default_factory=onestep_fb.AlgoConfig)


@dataclass
class OnlineConfig:
    """Online training. Extra flags: --algo NAME --task NAME, --config PATH.yaml, --dump-config PATH.yaml."""

    world: WorldCfg = field(default_factory=_online_world)
    train: OnlineTrainCfg = field(default_factory=OnlineTrainCfg)
    wandb: WandbCfg = field(default_factory=lambda: WandbCfg(group="online"))
    algo: AlgoCfg = field(default_factory=ddpg.AlgoConfig)


@dataclass
class O2OConfig:
    """Offline-to-online training. Extra flags: --algo NAME --task NAME, --config PATH.yaml, --dump-config PATH.yaml."""

    world: WorldCfg = field(default_factory=_o2o_world)
    train: O2OTrainCfg = field(default_factory=O2OTrainCfg)
    wandb: WandbCfg = field(default_factory=lambda: WandbCfg(group="offline2online"))
    algo: AlgoCfg = field(default_factory=sac.AlgoConfig)


@dataclass
class OOOConfig:
    """Offline-to-online-to-offline (decoupled explore/exploit). Same train knobs as O2O."""

    world: WorldCfg = field(default_factory=_o2o_world)
    train: O2OTrainCfg = field(default_factory=O2OTrainCfg)
    wandb: WandbCfg = field(default_factory=lambda: WandbCfg(group="ooo"))
    algo: AlgoCfg = field(default_factory=ooo_iql.AlgoConfig)
# ============================


def _is_yaml_value(v: Any) -> bool:
    if v is None or isinstance(v, (bool, int, float, str)):
        return True
    if isinstance(v, (list, tuple)):
        return all(_is_yaml_value(x) for x in v)
    if isinstance(v, dict):
        return all(isinstance(k, str) and _is_yaml_value(x) for k, x in v.items())
    return False


def _to_plain(obj: Any) -> Any:
    if is_dataclass(obj):
        out = {}
        for f in fields(obj):
            v = getattr(obj, f.name)
            if not _is_yaml_value(v) and not is_dataclass(v):
                continue
            out[f.name] = _to_plain(v)
        return out
    if isinstance(obj, tuple):
        return [_to_plain(x) for x in obj]
    if isinstance(obj, list):
        return [_to_plain(x) for x in obj]
    return obj


def to_yaml(cfg) -> str:
    """Hand-rolled yaml: tyro.extras cannot dump the algo union (all classes named AlgoConfig)."""
    payload = {
        "world": _to_plain(cfg.world),
        "train": _to_plain(cfg.train),
        "wandb": _to_plain(cfg.wandb),
        "algo_name": cfg.algo.name,
        "algo": _to_plain(cfg.algo),
    }
    return yaml.safe_dump(payload, sort_keys=False, default_flow_style=False)


def _overlay(cls, data: dict | None):
    inst = cls()
    if not data:
        return inst
    valid = {f.name for f in fields(cls)}
    for k, v in data.items():
        if k not in valid:
            continue
        cur = getattr(inst, k)
        if is_dataclass(cur) and isinstance(v, dict):
            setattr(inst, k, _overlay(type(cur), v))
        elif callable(cur) and not isinstance(cur, type):
            continue
        elif _is_yaml_value(v):
            setattr(inst, k, v)
    return inst


def from_yaml(config_cls, text: str):
    raw = yaml.safe_load(text) or {}
    algo_name = raw.get("algo_name")
    if algo_name is None and isinstance(raw.get("algo"), dict):
        algo_name = raw["algo"].get("name")
    if not algo_name:
        raise ValueError("yaml needs algo_name (or algo.name)")
    algo_cls = choose_algo(algo_name).AlgoConfig
    train_cls = get_type_hints(config_cls)["train"]
    return config_cls(
        world=_overlay(WorldCfg, raw.get("world")),
        train=_overlay(train_cls, raw.get("train")),
        wandb=_overlay(WandbCfg, raw.get("wandb")),
        algo=_overlay(algo_cls, raw.get("algo")),
    )


_CONFIGS_ROOT = Path(__file__).resolve().parent / "configs"
_MODE_DIR = {
    "OfflineConfig": "offline",
    "OnlineConfig": "online",
    "O2OConfig": "o2o",
    "OOOConfig": "ooo",
    "FBConfig": "fb"
}


def yaml_path(config_cls, algo_name: str, task_name: str) -> Path:
    """configs/{offline|online|o2o|fb}/{algo}/{task with / → _}.yaml"""
    mode = _MODE_DIR[config_cls.__name__]
    stem = task_name.replace("/", "_")
    if stem.endswith(".yaml"):
        stem = stem[: -len(".yaml")]
    return _CONFIGS_ROOT / mode / algo_name / f"{stem}.yaml"


def _peel_flag(argv: list[str], name: str) -> tuple[str | None, list[str]]:
    rest = []
    value = None
    i = 0
    flag = f"--{name}"
    eq = f"--{name}="
    while i < len(argv):
        a = argv[i]
        if a == flag and i + 1 < len(argv):
            value = argv[i + 1]
            i += 2
            continue
        if a.startswith(eq):
            value = a.split("=", 1)[1]
            i += 1
            continue
        rest.append(a)
        i += 1
    return value, rest


def _resolve_yaml(config_cls, config_path: str | None, algo_name: str | None, task_name: str | None) -> Path | None:
    if config_path and (algo_name or task_name):
        raise ValueError("use --config PATH or --algo/--task, not both")
    if config_path:
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"--config not found: {path}")
        return path
    if algo_name is None and task_name is None:
        return None
    default = config_cls()
    algo_name = algo_name or default.algo.name
    task_name = task_name or default.world.task_name
    path = yaml_path(config_cls, algo_name, task_name)
    if not path.is_file():
        raise FileNotFoundError(
            f"no yaml for algo={algo_name!r} task={task_name!r} (looked at {path})"
        )
    return path


def parse(config_cls, argv: list[str] | None = None):
    """Load yaml then tyro CLI overlay.

    Extra flags (not shown by tyro --help):
      --algo NAME --task NAME   → configs/<mode>/<algo>/<task>.yaml
      --config PATH.yaml        → explicit file
      --dump-config PATH.yaml   → write yaml and exit
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    config_path, argv = _peel_flag(argv, "config")
    algo_name, argv = _peel_flag(argv, "algo")
    task_name, argv = _peel_flag(argv, "task")
    dump_path, argv = _peel_flag(argv, "dump-config")

    default = config_cls()
    yaml_file = _resolve_yaml(config_cls, config_path, algo_name, task_name)
    if yaml_file is not None:
        default = from_yaml(config_cls, yaml_file.read_text())

    cfg = tyro.cli(config_cls, default=default, args=argv)
    if dump_path:
        out = Path(dump_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(to_yaml(cfg))
        raise SystemExit(0)
    return cfg
