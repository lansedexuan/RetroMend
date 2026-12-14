#!/usr/bin/env python3
"""Merge sharded ``eval_full.py`` summaries (same scenario, disjoint seeds)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="summary.json paths")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    episodes: list[dict] = []
    scenario = None
    for path in args.inputs:
        data = json.loads(Path(path).read_text())
        scenario = scenario or data.get("scenario")
        episodes.extend(data.get("episodes", []))
    if not episodes:
        raise SystemExit("no episodes found")

    # Ignore non-numeric fields (seed), report mean/std over numeric metrics.
    keys = sorted({k for ep in episodes for k, v in ep.items() if isinstance(v, (int, float))})
    summary = {}
    for key in keys:
        vals = [float(ep[key]) for ep in episodes if isinstance(ep.get(key), (int, float))]
        if vals:
            summary[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}
    out = {
        "tag": Path(args.out).stem,
        "scenario": scenario,
        "episodes": episodes,
        "summary": summary,
        "episodes_count": len(episodes),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: summary[k] for k in summary if k in {"waiting_time_mean", "duration_mean", "time_loss_mean", "num_vehicles"}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
