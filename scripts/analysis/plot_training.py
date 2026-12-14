#!/usr/bin/env python
"""Live training progress visualization for CoTV experiments.

The trainer's PrettyPrintCallback writes one line per iteration to
``artifacts/runs/<run_id>/train.log``:

    32 | 2.66 | -273.605 | -304.675 | -238.986 | 720.00 | 15 | 1

This script parses those lines, plots episode reward mean with a min/max band,
and writes ``progress.png`` + ``progress.html`` (auto-refresh). It is cheap:
run it in a separate terminal/PyCharm window while training.

Usage:
  python scripts/analysis/plot_training.py --run-id E00__CoTV_grid__none__hna__s44__20261207-1644
  python scripts/analysis/plot_training.py --run-id ... --watch --interval 15
  python scripts/analysis/plot_training.py --log artifacts/runs/<run_id>/train.log --watch
  python scripts/analysis/plot_training.py --list
"""
from __future__ import annotations

import argparse
import re
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "artifacts" / "runs"

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
ROW_RE = re.compile(
    r"^\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*(-?[\d.]+)\s*\|\s*(-?[\d.]+)\s*"
    r"\|\s*(-?[\d.]+)\s*\|\s*([\d.]+)"
)


def list_runs() -> None:
    if not RUNS.exists():
        print(f"no runs dir: {RUNS}")
        return
    dirs = [d for d in RUNS.iterdir() if d.is_dir()]
    dirs.sort(key=lambda d: (d / "train.log").stat().st_mtime
              if (d / "train.log").exists() else 0, reverse=True)
    for d in dirs[:20]:
        log = d / "train.log"
        print(f"{d.name}  log={'yes' if log.exists() else 'no'}")


def find_run(run_id: str | None) -> Path:
    if not RUNS.exists():
        raise FileNotFoundError(f"runs dir not found: {RUNS}")
    if run_id:
        exact = RUNS / run_id
        if exact.exists():
            return exact
        matches = sorted(RUNS.glob(f"*{run_id}*"))
        if not matches:
            raise FileNotFoundError(f"no run matching {run_id!r} under {RUNS}")
        return matches[-1]
    dirs = [d for d in RUNS.iterdir() if (d / "train.log").exists()]
    if not dirs:
        raise FileNotFoundError(f"no train.log under {RUNS}")
    return max(dirs, key=lambda d: (d / "train.log").stat().st_mtime)


def parse_log(path: Path) -> list[dict]:
    rows: dict[int, dict] = {}
    if not path.exists():
        return []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = ANSI_RE.sub("", raw)
        m = ROW_RE.match(line)
        if not m:
            continue
        it = int(m.group(1))
        rows[it] = {
            "iteration": it,
            "elapsed_min": float(m.group(2)),
            "reward_mean": float(m.group(3)),
            "reward_min": float(m.group(4)),
            "reward_max": float(m.group(5)),
            "ep_len_mean": float(m.group(6)),
        }
    return [rows[k] for k in sorted(rows)]


def render(rows: list[dict], run_dir: Path, out_png: Path, out_html: Path) -> None:
    title = run_dir.name
    if not rows:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, "waiting for first iteration...",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    else:
        xs = [r["iteration"] for r in rows]
        mean = [r["reward_mean"] for r in rows]
        lo = [r["reward_min"] for r in rows]
        hi = [r["reward_max"] for r in rows]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(xs, mean, color="#1f77b4", linewidth=2, label="episode_reward_mean")
        ax.fill_between(xs, lo, hi, color="#1f77b4", alpha=0.18,
                        label="min–max across workers")
        ax.set_xlabel("training iteration")
        ax.set_ylabel("episode reward")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")
        last = rows[-1]
        ax.text(
            0.01, 0.99,
            f"iter {last['iteration']}  mean {last['reward_mean']:.1f}  "
            f"min {last['reward_min']:.1f}  max {last['reward_max']:.1f}\n"
            f"elapsed {last['elapsed_min']:.1f} min",
            transform=ax.transAxes, va="top", ha="left", fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out_html.write_text(
        f"""<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="15">
<title>{title}</title></head>
<body style="font-family: sans-serif; margin: 16px;">
<h2>{title}</h2>
<p>updated {ts} · auto-refresh 15s · {len(rows)} iterations</p>
<img src="{out_png.name}?t={int(time.time())}" style="max-width: 100%;">
</body></html>""",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot CoTV training progress.")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--log", default=None)
    parser.add_argument("--out", default=None, help="PNG path")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=15.0)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        list_runs()
        return 0

    if args.log:
        log = Path(args.log)
        run_dir = log.parent
    else:
        run_dir = find_run(args.run_id)
        log = run_dir / "train.log"

    out_png = Path(args.out) if args.out else (run_dir / "progress.png")
    out_html = out_png.with_suffix(".html")

    while True:
        rows = parse_log(log)
        render(rows, run_dir, out_png, out_html)
        if rows:
            last = rows[-1]
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] {run_dir.name} "
                f"iter={last['iteration']} mean={last['reward_mean']:.2f} "
                f"min={last['reward_min']:.2f} max={last['reward_max']:.2f} "
                f"elapsed={last['elapsed_min']:.2f}min -> {out_png}"
            )
        else:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] waiting for {log} ...")
        if not args.watch:
            break
        time.sleep(max(1.0, args.interval))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
