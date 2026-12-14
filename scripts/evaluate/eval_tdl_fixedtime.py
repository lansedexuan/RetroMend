#!/usr/bin/env python3
"""Fixed-time signal baseline for the single-intersection TSC env.

Holds each green phase for --phase-seconds, cycling through phase indices in
order.  The env's choose_next_phase action semantics are respected (the action
is the target phase; min-green/yellow are handled by the env).  This is the
same fixed-cycle reference used for the real cologne1/ingolstadt1 tables, now
evaluated across SUMO seeds instead of a single episode.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "projects" / "cotv" / "src"):
    sys.path.insert(0, str(_p))

from RetroMend.tsc_delaylight.eval_full import (  # noqa: E402
    count_route_vehicles,
    parse_statistic,
    parse_tripinfo,
    pick_tripinfo,
)
from RetroMend.tsc_delaylight.full_env import (  # noqa: E402
    SCENARIOS,
    SUMO_NETS,
    TSCDelayLightEnv,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True, choices=sorted(SCENARIOS))
    ap.add_argument("--route", required=True)
    ap.add_argument("--seeds", default="1001,1002,1003")
    ap.add_argument("--phase-seconds", type=float, default=40.0,
                    help="green duration per phase (default 40 s, matching the old reference)")
    ap.add_argument("--num-seconds", type=int, default=None)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    cfg = SCENARIOS[args.scenario]
    seeds = [int(s) for s in args.seeds.split(",")]
    out_dir = ROOT / "artifacts/tscdl/eval_full" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    route_path = SUMO_NETS / cfg["folder"] / "routes" / args.route
    expected = count_route_vehicles(route_path)
    step_seconds = 5
    hold_steps = max(1, int(round(args.phase_seconds / step_seconds)))
    results = []

    for seed in seeds:
        trip_path = out_dir / f"seed_{seed}.xml"
        stat_path = out_dir / f"seed_{seed}.stat.xml"
        for p in out_dir.glob(f"seed_{seed}*.xml"):
            p.unlink()
        env = TSCDelayLightEnv(
            scenario=args.scenario,
            route=args.route,
            num_seconds=args.num_seconds,
            seed=seed,
            trip_info=str(trip_path),
            statistic_output=str(stat_path),
        )
        obs, _ = env.reset()
        target = 0
        done = False
        steps = 0
        while not done:
            # Hold each phase; action is the target phase index.
            if steps > 0 and steps % hold_steps == 0:
                target = (target + 1) % cfg["num_phases"]
            obs, reward, terminated, truncated, info = env.step(target)
            done = bool(terminated or truncated)
            steps += 1
        env.close()

        actual = pick_tripinfo(out_dir, seed, trip_path)
        if actual is None:
            print(f"seed {seed}: no tripinfo")
            continue
        metrics = parse_tripinfo(actual)
        metrics["seed"] = seed
        metrics.update(parse_statistic(stat_path))
        if expected is not None:
            metrics["expected_vehicles"] = expected
            metrics["incomplete"] = metrics.get("num_vehicles", 0) < expected
        results.append(metrics)
        print(seed, metrics)

    keys = ["waiting_time_mean", "duration_mean", "time_loss_mean", "num_vehicles"]
    summary = {}
    for k in keys:
        vals = [r[k] for r in results if k in r]
        if vals:
            import statistics
            summary[k] = {"mean": statistics.mean(vals), "std": statistics.pstdev(vals), "n": len(vals)}
    summary["completion"] = {
        "n": len(results),
        "incomplete": sum(bool(r.get("incomplete")) for r in results),
        "expected_vehicles": expected,
    }
    (out_dir / "summary.json").write_text(
        json.dumps({"tag": args.tag, "scenario": args.scenario,
                    "phase_seconds": args.phase_seconds,
                    "summary": summary, "episodes": results}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
