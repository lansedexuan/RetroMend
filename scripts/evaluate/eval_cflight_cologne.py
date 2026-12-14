#!/usr/bin/env python3
"""Evaluate the official CFLight 3DQN checkpoint on cologne1.

This is a *separate* 2026 strong-baseline check, not part of the
TSC-DelayLight Q2 protocol: CFLight uses 10 phase-pair actions with
10 s green + 3 s yellow and a 60x60 occupancy state.

Usage:
  python scripts/evaluate/eval_cflight_cologne.py \
    --code-dir artifacts/cflight/code \
    --model artifacts/cflight/code/dqn_r/model-800.pth \
    --seeds 1001,1002,1003 \
    --out results/T36__cflight_cologne1__20261213/summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def parse_tripinfo(path: Path) -> dict:
    root = ET.parse(path).getroot()
    trips = root.findall("tripinfo")
    if not trips:
        return {"num_vehicles": 0, "arrived": 0, "unfinished": 0}
    wait = [float(t.get("waitingTime", 0.0)) for t in trips]
    unfinished = sum(1 for t in trips if float(t.get("arrival", "-1")) <= 0)
    return {
        "num_vehicles": len(trips),
        "arrived": len(trips) - unfinished,
        "unfinished": unfinished,
        "waiting_time_mean": float(sum(wait) / len(wait)),
    }


def run_episode(code_dir: Path, model_path: Path, seed: int, trip_path: Path) -> dict:
    sys.path.insert(0, str(code_dir))
    import torch
    import traci
    from sumolib import checkBinary
    from model import Qnetwork
    import utils

    # utils.get_state() reads a module-global net_type; CFLight's own script
    # relies on the caller's global, set it explicitly here.
    utils.net_type = 0

    ckpt = torch.load(model_path, map_location="cpu")
    net = Qnetwork(64, 10)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()

    sumocfg = code_dir / "cologne1" / "cologne1.sumocfg"
    cmd = [
        checkBinary("sumo"), "-c", str(sumocfg), "--no-warnings", "true",
        "--seed", str(seed), "--tripinfo-output", str(trip_path),
        "--tripinfo-output.write-unfinished",
    ]
    traci.start(cmd)
    tls = traci.trafficlight.getIDList()
    traci.trafficlight.setProgram(tls[0], "0")
    wait_time_map: dict = {}
    wait_time = 0.0
    collisions = 0
    state = utils.get_state()
    for j in range(500):
        with torch.no_grad():
            action = int(net(state.cpu()).max(1)[1].item())
        state, _r, done, wait_time, _cp, collisions, _reff, _cf = utils.take_action(
            j, j, None, None, collisions, tls, action, wait_time, wait_time_map, 5, 0
        )
        if done:
            break
    traci.close()
    metrics = parse_tripinfo(trip_path)
    metrics["seed"] = seed
    metrics["expected_vehicles"] = 2015
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-dir", default=str(ROOT / "artifacts/cflight/code"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", default="1001,1002,1003")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    code_dir = Path(args.code_dir).resolve()
    model_path = Path(args.model).resolve()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / "tripinfo"
    tmp.mkdir(parents=True, exist_ok=True)

    if not os.environ.get("SUMO_HOME"):
        raise SystemExit("SUMO_HOME is not set; export it to your SUMO installation")
    rows = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        trip = tmp / f"cflight_seed{seed}.xml"
        row = run_episode(code_dir, model_path, seed, trip)
        rows.append(row)
        print(row, flush=True)

    wait = [r["waiting_time_mean"] for r in rows if r["num_vehicles"] > 0]
    summary = {
        "method": "CFLight 3DQN (official repo, reduced/full budget as stated)",
        "model": str(model_path),
        "seeds": [int(s) for s in args.seeds.split(",")],
        "waiting_mean": float(sum(wait) / len(wait)) if wait else None,
        "waiting_std": float((sum((x - sum(wait) / len(wait)) ** 2 for x in wait) / len(wait)) ** 0.5) if wait else None,
        "episodes": rows,
    }
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
