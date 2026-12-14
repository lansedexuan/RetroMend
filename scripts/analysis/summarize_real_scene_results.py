#!/usr/bin/env python3
"""Aggregate real-scene (cologne1/ingolstadt1) delay-fill eval summaries.

The pipeline writes one directory per seed/config under
`artifacts/tscdl/eval_full/s<seed>_<policy_tag>_<config>/summary.json`.
This script pools seeds 1001-1003 and prints a compact table + JSON.

Usage:
  python scripts/summarize_real_scene_results.py --policy-tag tdl_cologne1_d0_1m
  python scripts/summarize_real_scene_results.py --policy-tag tdl_cologne1_d0_1m --json out.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ["d0", "d20_nofill", "d20_fill", "d100_nofill", "d100_fill"]


def load(policy_tag: str, config: str, seeds: list[int]) -> list[dict]:
    rows = []
    for seed in seeds:
        d = ROOT / "artifacts" / "tscdl" / "eval_full" / f"s{seed}_{policy_tag}_{config}"
        p = d / "summary.json"
        if not p.exists():
            print(f"[warn] missing {p}")
            continue
        data = json.loads(p.read_text())
        eps = data.get("episodes", [])
        rows.extend(eps)
    return rows


def agg(rows: list[dict]) -> dict:
    if not rows:
        return {}
    wait = [float(r["waiting_time_mean"]) for r in rows]
    arrived = [int(r.get("arrived", -1)) for r in rows]
    inserted = [int(r.get("inserted", -1)) for r in rows]
    unfinished = [int(r.get("unfinished", -1)) for r in rows]
    expected = [int(r.get("expected_vehicles", 1)) for r in rows]
    inserted_ratio = [i / e for i, e in zip(inserted, expected)]
    arrived_ratio = [a / e for a, e in zip(arrived, expected)]
    # A handful of vehicles can miss the 3600 s window even under a good
    # controller (fixed cycle: 1974/2015).  Only collapse-like losses are
    # "severe"; keep the raw ratio in the table.
    severe = sum(1 for i, a in zip(inserted_ratio, arrived_ratio) if i < 0.95 or a < 0.90)
    incomplete = sum(bool(r.get("incomplete")) for r in rows)
    return {
        "n": len(rows),
        "waiting_mean": mean(wait),
        "waiting_std": pstdev(wait),
        "arrived_mean": mean(arrived),
        "inserted_mean": mean(inserted),
        "unfinished_mean": mean(unfinished),
        "inserted_ratio": mean(inserted_ratio),
        "arrived_ratio": mean(arrived_ratio),
        "incomplete": incomplete,
        "severe_incomplete": severe,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-tag", required=True)
    ap.add_argument("--seeds", default="1001,1002,1003")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    out = {"policy_tag": args.policy_tag, "seeds": seeds, "configs": {}}
    print(f"policy_tag={args.policy_tag} seeds={seeds}")
    print(f"{'config':12s} {'n':>2s} {'waiting':>12s} {'arrived':>8s} {'inserted':>8s} {'ins%':>6s} {'arr%':>6s} {'unfinished':>10s} {'incompl':>7s} {'severe':>6s}")
    for cfg in CONFIGS:
        rows = load(args.policy_tag, cfg, seeds)
        a = agg(rows)
        out["configs"][cfg] = a
        if not a:
            print(f"{cfg:12s} (no data)")
            continue
        print(
            f"{cfg:12s} {a['n']:2d} {a['waiting_mean']:7.2f}±{a['waiting_std']:4.2f} "
            f"{a['arrived_mean']:8.1f} {a['inserted_mean']:8.1f} "
            f"{100*a['inserted_ratio']:6.1f} {100*a['arrived_ratio']:6.1f} "
            f"{a['unfinished_mean']:10.1f} {a['incomplete']:7d} {a['severe_incomplete']:6d}"
        )
    # Fill vs no-fill, only meaningful when both are complete.
    for d in ("d20", "d100"):
        f = out["configs"].get(f"{d}_fill", {})
        nf = out["configs"].get(f"{d}_nofill", {})
        if f and nf:
            out[f"{d}_fill_vs_nofill_pct"] = (nf["waiting_mean"] - f["waiting_mean"]) / nf["waiting_mean"] * 100.0
            print(f"{d}: fill vs no-fill = {out[f'{d}_fill_vs_nofill_pct']:+.1f}%")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
