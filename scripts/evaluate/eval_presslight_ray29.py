#!/usr/bin/env python
"""Evaluate a Ray 2.9 PressLight DQN checkpoint under stale observations.

PressLight is signal-only (shared TL policy, Discrete(2)); the checkpoint is
restored with ``Policy.from_checkpoint`` so no RLlib rollout workers are
created.  Delay is applied as a per-agent stale-observation buffer; actions
still take effect at the current step.

Usage:
  python scripts/evaluate/eval_presslight_ray29.py \
      --checkpoint artifacts/methods/presslight/presslight_2x2_150/checkpoint_150 \
      --config configs/methods/cotv_RetroMend/PressLight_2x2.py \
      --delays 0 20 100 --episodes 3 --out results/T52_presslight_2x2_eval
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque
from importlib.machinery import SourceFileLoader
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "flow", ROOT / "flow" / "examples", ROOT / "src", ROOT / "projects" / "cotv" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.evaluate.evaluate import parse_tripinfo, _pick_largest  # noqa: E402


def _strip_action(out):
    return out[0] if isinstance(out, tuple) else out


def _kill_sumo(marker: str) -> None:
    import signal

    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            cmd = open(f"/proc/{name}/cmdline", "rb").read().replace(b"\0", b" ").decode("utf-8", "ignore")
        except Exception:
            continue
        if "/sumo " in cmd and marker in cmd:
            try:
                os.kill(int(name), signal.SIGKILL)
            except Exception:
                pass


def run_episode(policy, mod, seed: int, delay_steps: int, out_dir: Path, horizon: int) -> dict:
    ep_dir = out_dir / f"seed_{seed}_D{delay_steps}"
    ep_dir.mkdir(parents=True, exist_ok=True)

    sim = mod.flow_params["sim"]
    sim.emission_path = str(ep_dir)
    sim.restart_instance = False
    sim.seed = int(seed)
    os.environ["SUMO_SEED"] = str(int(seed))
    env = mod.create_env()

    rec = {"seed": int(seed), "delay_steps": int(delay_steps), "steps": 0}
    try:
        ret = env.reset(seed=seed)
        obs = ret[0] if isinstance(ret, tuple) else ret
        hist = {aid: deque(maxlen=delay_steps + 1) for aid in obs if aid != "__all__"}

        done_all = False
        for step in range(1, horizon + 1):
            policy_obs = {}
            for aid, ob in obs.items():
                if aid == "__all__":
                    continue
                h = hist.setdefault(aid, deque(maxlen=delay_steps + 1))
                h.append(np.array(ob, dtype=np.float32, copy=True))
                policy_obs[aid] = h[0] if len(h) > delay_steps else ob

            actions = {}
            for aid, ob in policy_obs.items():
                act = _strip_action(
                    policy.compute_single_action(
                        np.asarray(ob, dtype=np.float32), explore=False
                    )
                )
                actions[aid] = int(np.asarray(act).reshape(-1)[0])

            ret = env.step(actions)
            if len(ret) == 4:
                obs, _, dones, _ = ret
                done_all = bool(dones.get("__all__", False)) or (
                    bool(dones) and all(bool(v) for v in dones.values())
                )
            else:
                obs, _, terminated, truncated, _ = ret
                done_all = bool(
                    terminated.get("__all__", False)
                    or truncated.get("__all__", False)
                )
            rec["steps"] = step
            if done_all:
                break
    finally:
        try:
            env.close()
        except Exception:
            pass
        try:
            base = getattr(env, "env", env)
            base.k.simulation.sumo_proc.kill()
        except Exception:
            pass
        _kill_sumo(str(ep_dir))

    deadline = time.time() + 5.0
    trip_path = None
    while time.time() < deadline:
        files = [p for p in ep_dir.iterdir() if p.is_file()]
        trip_path = _pick_largest(files, "-tripinfo.xml")
        if trip_path is not None:
            break
        time.sleep(0.2)

    if trip_path is not None:
        stable = out_dir / f"seed_{seed}_D{delay_steps}_tripinfo.xml"
        stable.write_bytes(trip_path.read_bytes())
        rec.update(parse_tripinfo(stable, speed_limit=15.0))
        rec["tripinfo"] = str(stable)
    else:
        rec["error"] = "no tripinfo"
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--delays", nargs="+", type=int, default=[0, 20, 100])
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=1001)
    ap.add_argument("--out", required=True)
    ap.add_argument("--total-veh", type=float, default=140.0)
    args = ap.parse_args()

    from ray.rllib.policy.policy import Policy

    mod = SourceFileLoader(Path(args.config).stem, args.config).load_module()
    horizon = int(getattr(mod, "HORIZON", 720))
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    policies = Policy.from_checkpoint(str(Path(args.checkpoint).expanduser().resolve()))
    if isinstance(policies, dict):
        policy = policies.get("tl", next(iter(policies.values())))
    else:
        policy = policies

    all_records = []
    for delay in args.delays:
        recs = []
        for ep in range(args.episodes):
            seed = args.seed_start + ep
            print(f"[presslight-eval] D={delay} seed={seed} ...", flush=True)
            rec = run_episode(policy, mod, seed, delay, out_dir, horizon)
            recs.append(rec)
            all_records.append(rec)
            print(
                f"[presslight-eval] D={delay} seed={seed} "
                f"awt={rec.get('awt')} att={rec.get('att')} n={rec.get('n')} "
                f"steps={rec.get('steps')}",
                flush=True,
            )

    def agg(key):
        vals = [r[key] for r in all_records if r.get(key) is not None]
        if not vals:
            return None
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0)), "n": len(vals)}

    summary = {
        "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
        "config": str(Path(args.config).resolve()),
        "delays": args.delays,
        "episodes_per_delay": args.episodes,
        "seed_start": args.seed_start,
        "total_veh": args.total_veh,
        "metrics": {
            key: agg(key)
            for key in ("awt", "att", "delay", "delay_paper", "n", "steps")
        },
        "by_delay": {},
        "episodes": all_records,
    }
    for delay in args.delays:
        vals = [r for r in all_records if r["delay_steps"] == delay]
        summary["by_delay"][str(delay)] = {
            key: {
                "mean": float(np.mean([r[key] for r in vals if r.get(key) is not None])),
                "std": float(np.std([r[key] for r in vals if r.get(key) is not None], ddof=0)),
                "n": len([r for r in vals if r.get(key) is not None]),
            }
            for key in ("awt", "att", "delay", "delay_paper", "n", "steps")
            if any(r.get(key) is not None for r in vals)
        }
        comp = [r["n"] / args.total_veh for r in vals if r.get("n") is not None]
        if comp:
            summary["by_delay"][str(delay)]["completion_rate"] = {
                "mean": float(np.mean(comp)),
                "std": float(np.std(comp, ddof=0)),
                "n": len(comp),
            }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[presslight-eval] summary -> {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
