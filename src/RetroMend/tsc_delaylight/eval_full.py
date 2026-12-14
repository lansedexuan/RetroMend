"""Deterministic tripinfo evaluation for the full TSC-DelayLight baseline.

Usage::

    SUMO_HOME=/path/to/sumo PYTHONPATH=$SUMO_HOME/tools:src \
    python src/RetroMend/tsc_delaylight/eval_full.py \
      --model artifacts/tscdl/tdl_full_.../model/best_model.zip \
      --vecnorm artifacts/tscdl/tdl_full_.../model/vec_normalize.pkl \
      --scenario train_four_345 --model_name inference_scnn \
      --episodes 20 --seed_start 1001 --tag tdl_full_eval
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from RetroMend.tsc_delaylight.full_env import (
    SUMO_NETS,
    FrameStackDelay,
    SCENARIOS,
    TSCDelayLightEnv,
)
from RetroMend.tsc_delaylight.full_models import phase_masks, safe_judge
from RetroMend.methods.RetroMend import RetroMend
from RetroMend.methods.prediction_augment import PredictionAugment
from RetroMend.comparisons.hybrid_cnn_lstm_ppo.augment import PredictionAugmentCNN


def parse_tripinfo(path: Path) -> dict:
    root = ET.parse(path).getroot()
    trips = root.findall("tripinfo")
    if not trips:
        return {"num_vehicles": 0, "arrived": 0, "unfinished": 0}
    wait = [float(t.get("waitingTime", 0.0)) for t in trips]
    dur = [float(t.get("duration", 0.0)) for t in trips]
    loss = [float(t.get("timeLoss", 0.0)) for t in trips]
    # SUMO writes arrival="-1.00" for vehicles still running at simulation end
    # (--tripinfo-output.write-unfinished).  Count them so a run with missing
    # arrivals is not silently treated as complete.
    unfinished = sum(1 for t in trips if float(t.get("arrival", "-1")) <= 0)
    return {
        "num_vehicles": len(trips),
        "arrived": len(trips) - unfinished,
        "unfinished": unfinished,
        "waiting_time_mean": float(np.mean(wait)),
        "duration_mean": float(np.mean(dur)),
        "time_loss_mean": float(np.mean(loss)),
    }


def parse_statistic(path: Path) -> dict:
    """Read SUMO statistic-output (paper metric + vehicle lifecycle counts)."""
    root = ET.parse(path).getroot()
    out = {}
    for v in root.iter("vehicles"):
        out.update(
            {
                "loaded": int(v.get("loaded", -1)),
                "inserted": int(v.get("inserted", -1)),
                "running": int(v.get("running", -1)),
                "waiting": int(v.get("waiting", -1)),
            }
        )
    for vts in root.iter("vehicleTripStatistics"):
        out.update(
            {
                "stat_waiting_time": float(vts.get("waitingTime", "nan")),
                "stat_time_loss": float(vts.get("timeLoss", "nan")),
                "stat_duration": float(vts.get("duration", "nan")),
            }
        )
    return out


def count_route_vehicles(path: Path) -> int | None:
    """Count vehicles declared by a route file (vehicles + explicit flow numbers)."""
    try:
        root = ET.parse(path).getroot()
    except Exception:
        return None
    n = len(root.findall("vehicle")) + len(root.findall("trip"))
    for flow in root.findall("flow"):
        num = flow.get("number")
        if num is not None:
            n += int(float(num))
    return n


def pick_tripinfo(out_dir: Path, seed: int, fallback: Path) -> Path | None:
    """Pick the tripinfo with the most <tripinfo> entries (never a config/empty file)."""
    best, best_n = None, 0
    for p in out_dir.glob(f"seed_{seed}_*.xml"):
        try:
            n = len(ET.parse(p).getroot().findall("tripinfo"))
        except Exception:
            continue
        if n > best_n:
            best, best_n = p, n
    if best is not None:
        return best
    try:
        if fallback.exists() and len(ET.parse(fallback).getroot().findall("tripinfo")) > 0:
            return fallback
    except Exception:
        pass
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--vecnorm", required=True)
    ap.add_argument("--scenario", default="train_four_345", choices=sorted(SCENARIOS))
    ap.add_argument("--model_name", default="etrans", choices=["scnn", "etrans"])
    ap.add_argument("--refine", type=int, default=1, help="apply Paper Algorithm 1 action refinement")
    ap.add_argument("--predictor", type=str, default=None,
                    help="predictor checkpoint; must match the policy's augmented observation")
    ap.add_argument("--predictor_type", type=str, default="ga_acp",
                    choices=["ga_acp", "cnn_lstm"],
                    help="predictor wrapper: GA-ACP or CNN-LSTM (Hybrid T37)")
    ap.add_argument("--out_dir", type=str, default=None,
                    help="output directory; default artifacts/tscdl/eval_full/<tag>")
    ap.add_argument("--retromend_predictor", "--delay_fill_predictor",
                    dest="retromend_predictor", type=str, default=None,
                    help="action-conditioned GA-ACP; reconstruct the D delayed frames")
    ap.add_argument("--retromend_mode", "--delay_fill_mode",
                    dest="retromend_mode", default="gaacp", choices=["gaacp", "repeat"],
                    help="gaacp: reconstruct the D missing frames; repeat: hold the last "
                         "actual delayed frame (naive ablation; no predictor needed)")
    ap.add_argument("--retromend_clip", "--delay_fill_clip",
                    dest="retromend_clip", action="store_true", default=True,
                    help="clip reconstructed frames to the physical obs box (default on)")
    ap.add_argument("--no-retromend-clip", "--no-delay-fill-clip",
                    dest="retromend_clip",
                    action="store_false",
                    help="disable projection; reproduces legacy raw means")
    ap.add_argument("--retromend_clip_mode", "--delay_fill_clip_mode",
                    dest="retromend_clip_mode",
                    choices=["clip", "clipbin", "clipgreen", "clipgreenmin"],
                    default="clipgreen",
                    help="projection variant for reconstructed frames")
    ap.add_argument("--statistic", type=int, default=0,
                    help="also write SUMO statistic-output (paper metric) and print it")
    ap.add_argument("--theta_t", type=float, default=115.0)
    ap.add_argument("--theta_o", type=float, default=0.1,
                    help="occupancy threshold; D=0 uses ~0.1 (paper Fig. 11(b): larger is worse at D=0)")
    ap.add_argument("--net", default=None)
    ap.add_argument("--route", default=None)
    ap.add_argument("--num_seconds", type=int, default=None, help="default: scenario config (real scenarios use absolute SUMO end)")
    ap.add_argument("--delta_time", type=int, default=5)
    ap.add_argument("--stack", type=int, default=8)
    ap.add_argument("--delay", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed_start", type=int, default=1001)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    # tshub logs every simulation step at INFO; silence for batch evaluation.
    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level="WARNING")

    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "artifacts" / "tscdl" / "eval_full" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    net = args.net or SCENARIOS[args.scenario]["default_net"]

    route_path = None
    if args.route:
        p = Path(args.route)
        route_path = p if p.is_absolute() else SUMO_NETS / SCENARIOS[args.scenario]["folder"] / "routes" / p
    expected_vehicles = count_route_vehicles(route_path) if route_path else None
    if expected_vehicles is not None:
        print(f"expected vehicles per episode: {expected_vehicles}")

    results = []
    for i in range(args.episodes):
        seed = args.seed_start + i
        trip_path = out_dir / f"seed_{seed}.xml"
        stat_path = out_dir / f"seed_{seed}.stat.xml"
        # Delete every output of this seed, not only the nominal path: tshub
        # writes tripinfo to seed_<seed>_<reset>.xml on its second simulation
        # start, and a stale _1 file from an earlier run could otherwise be
        # selected if the current run fails before writing its own.
        for p in out_dir.glob(f"seed_{seed}*.xml"):
            p.unlink()

        def _make():
            env = TSCDelayLightEnv(
                scenario=args.scenario,
                net=net,
                route=args.route,
                num_seconds=args.num_seconds,
                delta_time=args.delta_time,
                seed=seed,
                trip_info=str(trip_path),
                statistic_output=str(stat_path) if args.statistic else None,
            )
            env = FrameStackDelay(env, num_stack=args.stack, num_delayed=args.delay)
            if args.predictor:
                if args.predictor_type == "cnn_lstm":
                    env = PredictionAugmentCNN(env, ckpt=args.predictor)
                else:
                    env = PredictionAugment(env, ckpt=args.predictor)
            if args.retromend_predictor or args.retromend_mode == "repeat":
                env = RetroMend(env, ckpt=args.retromend_predictor, delay=args.delay,
                                mode=args.retromend_mode, clip_pred=args.retromend_clip,
                                clip_mode=args.retromend_clip_mode)
            return env

        vec = DummyVecEnv([_make])
        vec = VecNormalize.load(args.vecnorm, vec)
        vec.training = False
        vec.norm_reward = False
        model = PPO.load(args.model, env=vec, device="cpu")
        vec.seed(seed)
        obs = vec.reset()
        masks = phase_masks(SCENARIOS[args.scenario]["num_phases"])
        phase_time = np.zeros(len(masks), dtype=np.float32)
        done = np.array([False])
        while not bool(done[0]):
            action, _ = model.predict(obs, deterministic=True)
            if args.refine:
                # Prediction-augmented/filled observations end with forecast
                # frames; the refinement must use the actual last observed frame.
                if args.retromend_predictor or args.retromend_mode == "repeat":
                    # Use the last actual delayed frame when it is still inside
                    # the K-frame window; for delay > K every frame is filled.
                    idx = args.delay + 1 if args.delay + 1 <= obs.shape[1] else 1
                    last_obs = obs[0, -idx]
                elif args.predictor:
                    last_obs = obs[0, -2]
                else:
                    last_obs = obs[0, -1]
                refined, phase_time = safe_judge(
                    int(action[0]),
                    np.asarray(last_obs, dtype=np.float32),
                    phase_time,
                    masks,
                    theta_t=args.theta_t,
                    theta_o=args.theta_o,
                    delta_t=args.delta_time,
                )
                action = np.array([refined], dtype=action.dtype)
            obs, _reward, done, _info = vec.step(action)
        vec.close()

        actual = pick_tripinfo(out_dir, seed, trip_path)
        if actual is None:
            print(f"seed {seed}: missing/empty tripinfo (checked {out_dir})")
            continue
        metrics = parse_tripinfo(actual)
        metrics["seed"] = seed
        if args.statistic:
            stat_candidates = sorted(
                out_dir.glob(f"seed_{seed}*.stat*.xml"),
                key=lambda p: p.stat().st_size,
                reverse=True,
            )
            stat_file = stat_candidates[0] if stat_candidates else stat_path
            if stat_file.exists():
                metrics.update(parse_statistic(stat_file))
        if expected_vehicles is not None:
            metrics["expected_vehicles"] = expected_vehicles
            metrics["incomplete"] = metrics.get("num_vehicles", 0) < expected_vehicles
            if metrics["incomplete"]:
                print(
                    f"seed {seed}: INCOMPLETE num_vehicles={metrics.get('num_vehicles')}/"
                    f"{expected_vehicles} unfinished={metrics.get('unfinished')} "
                    f"loaded={metrics.get('loaded')} inserted={metrics.get('inserted')} "
                    f"waiting={metrics.get('waiting')}"
                )
        results.append(metrics)
        print(f"seed {seed}: {metrics}")

    keys = ["waiting_time_mean", "duration_mean", "time_loss_mean", "num_vehicles"]
    summary = {}
    for k in keys:
        vals = [r[k] for r in results if k in r]
        if vals:
            summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}
    incomplete = [r for r in results if r.get("incomplete")]
    summary["completion"] = {
        "n": len(results),
        "incomplete": len(incomplete),
        "expected_vehicles": expected_vehicles,
    }
    print(json.dumps(summary, indent=2))
    (out_dir / "summary.json").write_text(
        json.dumps({"tag": args.tag, "scenario": args.scenario, "summary": summary, "episodes": results}, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
