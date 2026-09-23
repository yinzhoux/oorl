#!/usr/bin/env python3
"""CPU-only comparison of saved D_on npz files. No torch, no CUDA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

KEYS = (
    "observations",
    "actions",
    "next_observations",
    "rewards",
    "terminated",
    "truncated",
)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        missing = [k for k in KEYS if k not in data.files]
        if missing:
            raise ValueError(f"{path} missing {missing}")
        return {k: np.asarray(data[k]) for k in KEYS}


def episode_returns(rewards: np.ndarray, terminated: np.ndarray, truncated: np.ndarray) -> np.ndarray:
    r = rewards.reshape(-1)
    done = (terminated.reshape(-1) + truncated.reshape(-1)) > 0
    out = []
    acc = 0.0
    for i, ri in enumerate(r):
        acc += float(ri)
        if done[i] or i == len(r) - 1:
            out.append(acc)
            acc = 0.0
    return np.asarray(out, dtype=np.float64)


def _row_nan_stats(arr: np.ndarray) -> tuple[int, int]:
    """Return (n_rows_with_any_nonfinite, first_such_row_or_-1)."""
    flat = arr.reshape(arr.shape[0], -1)
    bad = ~np.isfinite(flat).all(axis=1)
    n_bad = int(bad.sum())
    first = int(np.argmax(bad)) if n_bad else -1
    return n_bad, first


def summarize(name: str, d: dict[str, np.ndarray]) -> dict:
    obs = d["observations"].astype(np.float64)
    act = d["actions"].astype(np.float64)
    rew = d["rewards"].astype(np.float64).reshape(-1)
    rets = episode_returns(d["rewards"], d["terminated"], d["truncated"])
    act_nan_rows, act_first_nan = _row_nan_stats(act)
    obs_nan_rows, obs_first_nan = _row_nan_stats(obs)
    act_finite = np.nan_to_num(act, nan=0.0, posinf=0.0, neginf=0.0)
    return {
        "name": name,
        "n": int(obs.shape[0]),
        "obs_dim": int(obs.shape[1]),
        "act_dim": int(act.shape[1]),
        "reward_mean": float(np.nanmean(rew)),
        "reward_std": float(np.nanstd(rew)),
        "action_l2_mean": float(np.linalg.norm(act_finite, axis=1).mean()),
        "action_std_mean": float(np.nanstd(act, axis=0).mean()),
        "obs_std_mean": float(np.nanstd(obs, axis=0).mean()),
        "action_nan_rows": act_nan_rows,
        "action_first_nan_row": act_first_nan,
        "obs_nan_rows": obs_nan_rows,
        "obs_first_nan_row": obs_first_nan,
        "n_episodes": int(rets.size),
        "return_mean": float(rets.mean()) if rets.size else float("nan"),
        "return_std": float(rets.std()) if rets.size else float("nan"),
        "return_p10": float(np.quantile(rets, 0.1)) if rets.size else float("nan"),
        "return_p90": float(np.quantile(rets, 0.9)) if rets.size else float("nan"),
    }


def mmd_rbf(x: np.ndarray, y: np.ndarray, *, n: int = 4000, seed: int = 0) -> float:
    """Unbiased RBF MMD^2 on a subsample. Bandwidth = median pairwise distance."""
    rng = np.random.default_rng(seed)
    x = x.reshape(x.shape[0], -1)
    y = y.reshape(y.shape[0], -1)
    xs = x[rng.choice(x.shape[0], size=min(n, x.shape[0]), replace=False)]
    ys = y[rng.choice(y.shape[0], size=min(n, y.shape[0]), replace=False)]

    def sq(a, b):
        return np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=-1)

    dxx = sq(xs, xs)
    dyy = sq(ys, ys)
    dxy = sq(xs, ys)
    tri = np.triu_indices(xs.shape[0], k=1)
    med = np.median(np.concatenate([dxx[tri], dyy[np.triu_indices(ys.shape[0], k=1)], dxy.reshape(-1)]))
    gamma = 1.0 / max(float(med), 1e-8)
    kxx = np.exp(-gamma * dxx)
    kyy = np.exp(-gamma * dyy)
    kxy = np.exp(-gamma * dxy)
    n_x, n_y = xs.shape[0], ys.shape[0]
    mmd = (kxx.sum() - np.trace(kxx)) / (n_x * (n_x - 1) + 1e-8)
    mmd += (kyy.sum() - np.trace(kyy)) / (n_y * (n_y - 1) + 1e-8)
    mmd -= 2.0 * kxy.mean()
    return float(mmd)


def mean_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a.mean(axis=0) - b.mean(axis=0)))


def pair_report(a_name: str, a: dict, b_name: str, b: dict) -> dict:
    return {
        "a": a_name,
        "b": b_name,
        "obs_mean_l2": mean_l2(a["observations"], b["observations"]),
        "act_mean_l2": mean_l2(a["actions"], b["actions"]),
        "obs_mmd2": mmd_rbf(a["observations"], b["observations"]),
        "act_mmd2": mmd_rbf(a["actions"], b["actions"]),
        "reward_mean_delta": float(a["rewards"].mean() - b["rewards"].mean()),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz", nargs="+", type=Path)
    p.add_argument("--json", type=Path, default=None)
    args = p.parse_args(argv)
    loaded = []
    rows = []
    for path in args.npz:
        d = load_npz(path)
        s = summarize(path.name, d)
        loaded.append((path.name, d, s))
        rows.append(s)
        print(
            f"{s['name']}: n={s['n']} ret={s['return_mean']:.1f}±{s['return_std']:.1f} "
            f"p10={s['return_p10']:.1f} p90={s['return_p90']:.1f} "
            f"r={s['reward_mean']:.4f} |a|={s['action_l2_mean']:.3f} "
            f"act_nan_rows={s['action_nan_rows']} first={s['action_first_nan_row']}"
        )
    pairs = []
    for i in range(len(loaded)):
        for j in range(i + 1, len(loaded)):
            pr = pair_report(loaded[i][0], loaded[i][1], loaded[j][0], loaded[j][1])
            pairs.append(pr)
            print(
                f"  {pr['a']} vs {pr['b']}: "
                f"obs_mmd2={pr['obs_mmd2']:.4f} act_mmd2={pr['act_mmd2']:.4f} "
                f"obs_mean_l2={pr['obs_mean_l2']:.3f} act_mean_l2={pr['act_mean_l2']:.3f}"
            )
    if args.json:
        args.json.write_text(json.dumps({"summaries": rows, "pairs": pairs}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
