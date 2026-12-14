#!/usr/bin/env python
"""Read-only disk-space guard. Never scans, moves, or deletes files.

Usage:
  python scripts/disk_guard.py
  python scripts/disk_guard.py --threshold-pct 85 --min-free-gb 20

Exit codes: 0 = healthy, 1 = warning, 2 = usage error.
If warning, the operator must manually review a cleanup manifest; cleanup is
never triggered automatically.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path", default=str(ROOT))
    p.add_argument("--threshold-pct", type=float, default=85.0,
                   help="warn when used percent >= this value")
    p.add_argument("--min-free-gb", type=float, default=20.0,
                   help="warn when free space < this many GiB")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    path = Path(args.path).resolve()
    try:
        usage = shutil.disk_usage(path)
    except OSError as exc:
        print(f"disk_guard: cannot stat {path}: {exc}", file=sys.stderr)
        return 2

    gib = 1024.0 ** 3
    used_pct = 100.0 * usage.used / max(usage.total, 1)
    free_gib = usage.free / gib
    warn = used_pct >= args.threshold_pct or free_gib < args.min_free_gb
    rec = {
        "path": str(path),
        "total_gib": round(usage.total / gib, 1),
        "used_gib": round(usage.used / gib, 1),
        "free_gib": round(free_gib, 1),
        "used_pct": round(used_pct, 1),
        "threshold_pct": args.threshold_pct,
        "min_free_gib": args.min_free_gb,
        "warning": bool(warn),
    }
    if args.json:
        print(json.dumps(rec, ensure_ascii=False))
    else:
        print(
            f"disk {path}: {rec['used_gib']:.1f}/{rec['total_gib']:.1f} GiB "
            f"used ({used_pct:.1f}%), free {free_gib:.1f} GiB"
        )
        if warn:
            print(
                "WARNING: disk space is low. Cleanup is NOT automatic. "
                "Review with:\n"
                "  python scripts/ops/storage_cleanup.py scan\n"
                "then run apply/purge manually in a terminal after review."
            )
        else:
            print("disk space healthy; no action.")
    return 1 if warn else 0


if __name__ == "__main__":
    raise SystemExit(main())
