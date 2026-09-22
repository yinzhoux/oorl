#!/usr/bin/env python3
"""Parse OOO job logs without dumping tqdm escape noise."""

from __future__ import annotations

import re
import sys
from pathlib import Path

PROGRESS_RE = re.compile(
    r"(ooo (?:offline pretrain|online|final retrain)):\s+"
    r"(\d+)%\|[^\n]*?\|\s*(\d+)/(\d+)\s+"
    r"\[([^\]<]+)<([^,]+),\s*([0-9.]+it/s)\]"
)
WANDB_RE = re.compile(r"https://wandb\.ai/\S+")
SCORE_RE = re.compile(r"(eval(?:_retrain|_explore)?/score)\s*[:=]\s*([-+0-9.eE]+)")


def _chunks(text: str) -> list[str]:
    return [c for c in text.replace("\r\n", "\n").split("\r") if c.strip()]


def summarize(path: Path) -> dict:
    raw = path.read_text(errors="replace")
    chunks = _chunks(raw)
    last = {}
    for chunk in chunks:
        m = PROGRESS_RE.search(chunk)
        if m:
            last = {
                "phase": m.group(1),
                "pct": int(m.group(2)),
                "step": int(m.group(3)),
                "total": int(m.group(4)),
                "elapsed": m.group(5),
                "eta": m.group(6),
                "it_s": m.group(7),
            }
    urls = WANDB_RE.findall(raw)
    scores = SCORE_RE.findall(raw)
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "progress": last,
        "wandb": urls[-1] if urls else "",
        "scores": scores[-8:],
        "traceback": "Traceback (most recent call last)" in raw,
    }


def main() -> int:
    roots = [Path(p) for p in (sys.argv[1:] or ["runs/logs"])]
    files: list[Path] = []
    for root in roots:
        if root.is_file():
            files.append(root)
        elif root.is_dir():
            files.extend(sorted(root.glob("*.log")))
    if not files:
        print("no logs")
        return 0
    for path in files:
        info = summarize(path)
        prog = info["progress"]
        print(f"== {path.name} ({info['bytes']} B)")
        if prog:
            print(
                f"   {prog['phase']}: {prog['pct']}% {prog['step']}/{prog['total']} "
                f"{prog['it_s']} elapsed={prog['elapsed']} eta={prog['eta']}"
            )
        else:
            print("   (no tqdm progress yet)")
        if info["wandb"]:
            print(f"   wandb {info['wandb']}")
        for key, val in info["scores"]:
            print(f"   {key}={val}")
        if info["traceback"]:
            print("   TRACEBACK present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
