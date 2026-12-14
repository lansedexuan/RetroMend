"""20-episode SUMO tripinfo evaluation for SB3 policies on tshub.

Why: the SB3 reward is ``-average accumulated waiting time per decision`` and
episode lengths differ across policies, so mean reward alone is confounded.
This script runs fixed seeds, writes one ``tripinfo.xml`` per episode, and
reports mean/std of vehicle-level waitingTime / duration / timeLoss.

Usage::

    SUMO_HOME=/path/to/sumo PYTHONPATH=$SUMO_HOME/tools \
    python src/RetroMend/evaluation/eval_tripinfo.py \
      --model <best_model.zip> --vecnorm <vec_normalize.pkl> \
      --junction Beijing_Beihuan --env_name easy_low_density \
      --episodes 20 --seed_start 1001 --tag tdl_scnn
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

ROOT = Path(__file__).resolve().parents[3]
SINGLE_ROOT = ROOT / "projects" / "SingleTSCBaselines"
for p in (ROOT / "src", SINGLE_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from junction_configs import load_junction_config  # noqa: E402
from tsc_algos.rl.unitsa.unitsa_env.make_env import make_env  # noqa: E402


def parse_tripinfo(path: Path) -> dict:
    root = ET.parse(path).getroot()
    trips = root.findall("tripinfo")
    if not trips:
        return {"num_vehicles": 0}
    wait = [float(t.get("waitingTime", 0.0)) for t in trips]
    dur = [float(t.get("duration", 0.0)) for t in trips]
    loss = [float(t.get("timeLoss", 0.0)) for t in trips]
    return {
        "num_vehicles": len(trips),
        "waiting_time_mean": float(np.mean(wait)),
        "duration_mean": float(np.mean(dur)),
        "time_loss_mean": float(np.mean(loss)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--vecnorm", required=True)
    ap.add_argument("--junction", default="Beijing_Beihuan")
    ap.add_argument("--env_name", default="easy_low_density")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed_start", type=int, default=1001)
    ap.add_argument("--history_len", type=int, default=5)
    ap.add_argument("--max_green", type=int, default=45)
    ap.add_argument("--reward_scale", type=float, default=0.1)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    cfg = load_junction_config(args.junction, args.env_name)
    out_dir = ROOT / "artifacts" / "tscdl" / "tripinfo" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for i in range(args.episodes):
        seed = args.seed_start + i
        trip_path = out_dir / f"seed_{seed}.xml"
        if trip_path.exists():
            trip_path.unlink()
        params = {
            "tls_id": cfg["tls_id"],
            "num_seconds": cfg["num_seconds"],
            "num_phases": cfg["num_phases"],
            "sumo_cfg": cfg["sumo_cfg"],
            "net_file": cfg["net_file"],
            "use_gui": False,
            "reward_scale": args.reward_scale,
            "history_len": args.history_len,
            "max_green": args.max_green,
            "trip_info": str(trip_path),
        }
        env = DummyVecEnv([make_env(env_index=f"eval{seed}", **params)])
        env = VecNormalize.load(args.vecnorm, env)
        env.training = False
        env.norm_reward = False
        model = PPO.load(args.model, env=env, device="cpu")
        env.seed(seed)
        obs = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            done = bool(np.asarray(done).reshape(-1)[0])
        env.close()
        # tshub copies the SUMO tripinfo on reset as <name>_<reset_num>.xml;
        # the original path may be the last/empty file.  Pick the largest.
        candidates = sorted(out_dir.glob(f"seed_{seed}_*.xml"),
                            key=lambda p: p.stat().st_size, reverse=True)
        actual = candidates[0] if candidates else trip_path
        if not actual.exists():
            print(f"seed {seed}: missing tripinfo {actual}")
            continue
        metrics = parse_tripinfo(actual)
        metrics["seed"] = seed
        results.append(metrics)
        print(f"seed {seed}: {metrics}")

    keys = ["waiting_time_mean", "duration_mean", "time_loss_mean", "num_vehicles"]
    summary = {}
    for k in keys:
        vals = [r[k] for r in results if k in r]
        if vals:
            summary[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "n": len(vals),
            }
    print(json.dumps(summary, indent=2))
    (out_dir / "summary.json").write_text(
        json.dumps({"tag": args.tag, "summary": summary, "episodes": results},
                   indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
