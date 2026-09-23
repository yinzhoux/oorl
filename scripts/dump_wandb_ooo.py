#!/usr/bin/env python3
"""Dump OOO run curves. Bind CUDA_VISIBLE_DEVICES before importing wandb/torch."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

KEYS = [
    "eval/score",
    "eval_explore/score",
    "eval_retrain/score",
    "retrain_step",
    "explore/train/ioe_pi_mean",
    "explore/train/ioe_pos_rate",
    "explore/train/ioe_adv_mean",
    "explore/train/ioe_weight_mean",
    "explore/train/ioe_bonus_mean",
    "explore/train/intrinsic_reward",
]


def _stats(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    a = list(xs)
    return {
        "n": len(a),
        "first": a[0],
        "last": a[-1],
        "min": min(a),
        "max": max(a),
        "mean": sum(a) / len(a),
    }


def dump_run(api, entity_project: str, run_id: str) -> dict:
    run = api.run(f"{entity_project}/{run_id}")
    hist = run.history(keys=KEYS, pandas=False)
    series = {k: [] for k in KEYS}
    for row in hist:
        for k in KEYS:
            v = row.get(k)
            if v is not None:
                try:
                    series[k].append(float(v))
                except (TypeError, ValueError):
                    pass
    summary = dict(run.summary)
    keep = {k: summary[k] for k in KEYS if k in summary}
    keep.update({k: summary[k] for k in ("eval/score", "eval_explore/score", "eval_retrain/score") if k in summary})
    return {
        "id": run_id,
        "state": run.state,
        "name": run.name,
        "summary": keep,
        "series": {k: _stats(v) for k, v in series.items() if v},
    }


def main() -> int:
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise SystemExit("refusing: set CUDA_VISIBLE_DEVICES to a single index first")
    p = argparse.ArgumentParser()
    p.add_argument("run_ids", nargs="+")
    p.add_argument("--project", default="zhou-jx23-tsinghua-university/oorl")
    p.add_argument("--json", type=Path, default=None)
    args = p.parse_args()
    import wandb

    api = wandb.Api()
    rows = [dump_run(api, args.project, rid) for rid in args.run_ids]
    text = json.dumps(rows, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
