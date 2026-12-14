#!/usr/bin/env python
"""Write/update a progress status JSON for scripts/ops/progress.py.

Useful for eval loops that do not construct RetroMend.utils.progress.ProgressReporter
(e.g. TDL intermediate sweeps, external DQN trainers).

Usage:
  python scripts/ops/progress_note.py --key tdl_sweep --name "TDL sweep" \
      --kind tscdl_eval --done 12 --total 60 [--status running|finished] \
      [--metric wait=17.4]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "projects" / "cotv" / "src"):
    sys.path.insert(0, str(_p))
from RetroMend.utils.progress import _iso, _safe, progress_dir  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--kind", default="eval")
    ap.add_argument("--done", type=int, default=0)
    ap.add_argument("--total", type=int, default=0)
    ap.add_argument("--unit", default="episode")
    ap.add_argument("--status", default="running")
    ap.add_argument("--metric", action="append", default=[],
                    help="key=value; repeatable")
    args = ap.parse_args()

    path = progress_dir() / f"{_safe(args.kind)}_{_safe(args.key)}.json"
    now = time.time()
    started = now
    metrics = {}
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
            started = float(old.get("started_ts") or now)
            # A restarted run reuses the same key; if ``done`` went backwards,
            # treat it as a new run so the ETA is not inflated by the old one.
            if args.status == "running" and args.done < int(old.get("done") or 0):
                started = now
            metrics.update(old.get("metrics") or {})
        except Exception:
            pass
    for item in args.metric:
        if "=" in item:
            k, v = item.split("=", 1)
            try:
                metrics[k] = float(v)
            except ValueError:
                metrics[k] = v
    if args.status == "finished" and args.total > 0:
        args.done = args.total
    payload = {
        "name": args.name,
        "kind": args.kind,
        "done": max(0, args.done),
        "total": max(0, args.total),
        "unit": args.unit,
        "status": args.status,
        "started_at": _iso(started),
        "updated_at": _iso(now),
        "started_ts": started,
        "updated_ts": now,
        "elapsed_s": max(0.0, now - started),
        "pid": os.getpid(),
        "metrics": metrics,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
