#!/usr/bin/env python3
"""Diagnose why kitchen mixed online return can stick at 0.

CPU-only. Do not import torch. Safe to run without CUDA_VISIBLE_DEVICES.

Checks, in order:
1. Stored Minari episode rewards (should already be in the hundreds if the
   dataset is the documented persistent-reward mix).
2. Recovered FrankaKitchen kwargs vs the documented Minari spec.
3. Replay of the first few dataset episodes in the live env, comparing
   stored vs live vs the persistent +n recomputed from observations.

A live replay whose stored return is >> 0 but whose env return is 0 is the
historical kitchen-mixed bug (dropped EnvSpec kwargs and/or sparse default
reward, sometimes compounded by a mujoco version mismatch).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kitchen import (  # noqa: E402
    kitchen_persistent_n,
    kitchen_recover_kwargs,
    kitchen_tasks,
)


def _summarize(xs) -> dict:
    import numpy as np

    a = np.asarray(xs, dtype=np.float64).reshape(-1)
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "min": float(a.min()),
        "max": float(a.max()),
        "mean": float(a.mean()),
        "p50": float(np.median(a)),
        "nonzero": float((a != 0).mean()),
    }


def dataset_reward_report(task_name: str, max_episodes: int) -> dict:
    import numpy as np
    import minari

    dataset = minari.load_dataset(task_name, download=True)
    step_rewards = []
    episode_returns = []
    for i, episode in enumerate(dataset.iterate_episodes()):
        r = np.asarray(episode.rewards, dtype=np.float64).reshape(-1)
        step_rewards.append(r)
        episode_returns.append(float(r.sum()))
        if i + 1 >= max_episodes:
            break
    env_spec = getattr(dataset, "env_spec", None)
    spec_kwargs = {}
    spec_id = None
    spec_horizon = None
    if env_spec is not None:
        spec_id = getattr(env_spec, "id", None)
        spec_kwargs = dict(getattr(env_spec, "kwargs", None) or {})
        spec_horizon = getattr(env_spec, "max_episode_steps", None)
    requirements = []
    try:
        requirements = list(dataset.storage.metadata.get("requirements", []))
    except Exception as exc:  # noqa: BLE001
        requirements = [f"<unavailable: {exc}>"]
    return {
        "task": task_name,
        "n_episodes_scanned": len(episode_returns),
        "stored_step_reward": _summarize(np.concatenate(step_rewards) if step_rewards else []),
        "stored_episode_return": _summarize(episode_returns),
        "env_spec_id": spec_id,
        "env_spec_kwargs": spec_kwargs,
        "env_spec_max_episode_steps": spec_horizon,
        "requirements": requirements,
        "forced_recover_kwargs": kitchen_recover_kwargs(task_name),
    }


def _mujoco_version() -> str | None:
    try:
        import mujoco

        return getattr(mujoco, "__version__", "unknown")
    except Exception:
        return None


def replay_report(task_name: str, max_episodes: int) -> dict:
    import numpy as np
    import minari

    from world import _maybe_flatten_obs_env
    from kitchen import maybe_wrap_kitchen_env

    dataset = minari.load_dataset(task_name, download=True)
    extra = kitchen_recover_kwargs(task_name)
    try:
        env = dataset.recover_environment(**extra)
    except TypeError:
        env = dataset.recover_environment()
    env = maybe_wrap_kitchen_env(env, task_name)
    env = _maybe_flatten_obs_env(env)

    tasks = kitchen_tasks(task_name)
    rows = []
    for i, episode in enumerate(dataset.iterate_episodes()):
        actions = np.asarray(episode.actions, dtype=np.float32)
        stored = np.asarray(episode.rewards, dtype=np.float64).reshape(-1)
        env.reset()
        live = []
        sparse = []
        recomputed = []
        for t in range(actions.shape[0]):
            obs, reward, terminated, truncated, info = env.step(actions[t])
            live.append(float(reward))
            sparse.append(float((info or {}).get("kitchen/sparse_env_reward", float("nan"))))
            recomputed.append(kitchen_persistent_n(obs, tasks))
            if terminated or truncated:
                break
        rows.append(
            {
                "episode": i,
                "stored_return": float(stored.sum()),
                "live_return": float(np.sum(live)),
                "sparse_env_return": float(np.nansum(sparse)),
                "recomputed_from_obs": float(np.sum(recomputed)),
                "n_stored": int(stored.size),
                "n_replayed": len(live),
            }
        )
        if i + 1 >= max_episodes:
            break
    env.close()
    return {
        "mujoco": _mujoco_version(),
        "recover_kwargs": extra,
        "episodes": rows,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", default="D4RL/kitchen/mixed-v2")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--skip-replay", action="store_true")
    p.add_argument("--json", type=Path, default=None)
    args = p.parse_args(argv)

    out = {"dataset": dataset_reward_report(args.task, args.episodes)}
    print("stored kitchen rewards")
    print(json.dumps(out["dataset"], indent=2, default=str))

    mj = _mujoco_version()
    if mj is not None:
        print(f"mujoco {mj}")
        major_minor = tuple(int(x) for x in mj.split(".")[:2] if x.isdigit())
        if major_minor and major_minor >= (3, 3):
            print(
                "warning: kitchen completions were generated around mujoco 3.2.x; "
                f"{mj} can push object qpos outside the 0.3-norm ball so live return stays 0"
            )

    if not args.skip_replay:
        try:
            out["replay"] = replay_report(args.task, args.episodes)
            print("live replay")
            print(json.dumps(out["replay"], indent=2, default=str))
        except Exception as exc:  # noqa: BLE001
            out["replay_error"] = f"{type(exc).__name__}: {exc}"
            print(f"replay skipped: {out['replay_error']}")

    if args.json:
        args.json.write_text(json.dumps(out, indent=2, default=str))
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
