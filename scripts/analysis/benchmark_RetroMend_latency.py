#!/usr/bin/env python3
"""Measure online inference cost of RetroMend and the frozen policy.

The deployment claim is that RetroMend only adds an observation preprocessor in
front of a frozen policy.  This benchmark measures, on the same CPU-only path
used by ``eval_full.py``:

* GA-ACP / RetroMend reconstruction (+ physical projection) per control step;
* VecNormalize + frozen ETrans-PPO policy forward;
* end-to-end per-step overhead relative to the 5 s control interval.

Outputs ``results/methods/runtime/delayfill_latency.{json,md}``.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "projects" / "cotv" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import gymnasium as gym  # noqa: E402
from gymnasium import spaces  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

from RetroMend.methods.RetroMend import RetroMend  # noqa: E402

POLICY = ROOT / "artifacts/tscdl/tdl_e1_codehp_1m_v1/model/final_model.zip"
VECNORM = ROOT / "artifacts/tscdl/tdl_e1_codehp_1m_v1/model/vec_normalize.pkl"
PREDICTOR = ROOT / "checkpoints/tdl_ga_acp_codehp_v1.pt"
OUT_DIR = ROOT / "results/methods/runtime"
OBS_SHAPE = (8, 8, 7)
N_ACTIONS = 4
CONTROL_INTERVAL_S = 5.0


class _DummyEnv(gym.Env):
    """Minimal env so RetroMend and VecNormalize can be constructed."""

    observation_space = spaces.Box(0.0, 3.0, OBS_SHAPE, dtype=np.float32)
    action_space = spaces.Discrete(N_ACTIONS)

    def reset(self, *, seed=None, options=None):
        return np.zeros(OBS_SHAPE, dtype=np.float32), {}

    def step(self, action):
        return (
            np.zeros(OBS_SHAPE, dtype=np.float32),
            0.0,
            False,
            False,
            {},
        )


def bench(fn, warmup: int = 50, iters: int = 500) -> dict:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    times_np = np.asarray(times)
    return {
        "mean_ms": float(times_np.mean()),
        "median_ms": float(np.median(times_np)),
        "p95_ms": float(np.percentile(times_np, 95)),
        "p99_ms": float(np.percentile(times_np, 99)),
        "min_ms": float(times_np.min()),
        "iters": iters,
    }


def main() -> int:
    torch.set_num_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    device = "cpu"

    venv = DummyVecEnv([lambda: _DummyEnv()])
    vec = VecNormalize.load(str(VECNORM), venv)
    vec.training = False
    model = PPO.load(str(POLICY), env=vec, device=device)
    obs = np.random.default_rng(0).uniform(0.0, 3.0, (1, *OBS_SHAPE)).astype(np.float32)

    policy_only = bench(lambda: model.predict(obs, deterministic=True), iters=1000)
    norm_only = bench(lambda: vec.normalize_obs(obs), iters=1000)

    payload = torch.load(PREDICTOR, map_location="cpu", weights_only=False)
    n_params = int(sum(v.numel() for v in payload["state_dict"].values()))
    ckpt_mb = PREDICTOR.stat().st_size / 1e6

    rows = []
    for delay_frames in (4, 8, 12, 16, 20):
        fill = RetroMend(
            _DummyEnv(),
            ckpt=str(PREDICTOR),
            delay=delay_frames,
            device=device,
            mode="gaacp",
            clip_pred=True,
            clip_mode="clipgreen",
        )
        fill.reset()  # initialise the action deque
        fill_only = bench(lambda f=fill: f.observation(obs[0]), iters=400)

        def end_to_end(f=fill):
            filled = f.observation(obs[0])
            normalized = vec.normalize_obs(np.asarray([filled], dtype=np.float32))
            return model.predict(normalized, deterministic=True)

        both = bench(end_to_end, iters=400)
        rows.append({
            "delay_frames": delay_frames,
            "delay_s": delay_frames * 5,
            "fill_ms": fill_only,
            "end_to_end_ms": both,
            "fill_overhead_pct_5s": fill_only["median_ms"] / (CONTROL_INTERVAL_S * 1e3) * 100,
            "e2e_overhead_pct_5s": both["median_ms"] / (CONTROL_INTERVAL_S * 1e3) * 100,
        })

    out = {
        "policy": str(POLICY.relative_to(ROOT)),
        "vecnorm": str(VECNORM.relative_to(ROOT)),
        "predictor": str(PREDICTOR.relative_to(ROOT)),
        "device": device,
        "torch_threads": 1,
        "control_interval_s": CONTROL_INTERVAL_S,
        "obs_shape": list(OBS_SHAPE),
        "predictor_params": n_params,
        "predictor_ckpt_mb": ckpt_mb,
        "horizon": int(payload["config"]["horizon"]) if "config" in payload else None,
        "policy_only_ms": policy_only,
        "vecnorm_only_ms": norm_only,
        "delay_rows": rows,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "RetroMend_latency.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    lines = [
        "# RetroMend online inference latency (CPU)",
        "",
        f"> Policy: `{out['policy']}`  ",
        f"> Predictor: `{out['predictor']}` ({n_params/1e6:.3f}M params, {ckpt_mb:.1f} MB)  ",
        f"> CPU, torch threads=1 (same as eval), 5 s control interval (ΔT).",
        "",
        "| Component | mean (ms) | median (ms) | p95 (ms) | p99 (ms) | median % of 5 s |",
        "|---|---:|---:|---:|---:|---:|",
        f"| VecNormalize only | {norm_only['mean_ms']:.3f} | {norm_only['median_ms']:.3f} | "
        f"{norm_only['p95_ms']:.3f} | {norm_only['p99_ms']:.3f} | "
        f"{norm_only['median_ms']/5000*100:.4f}% |",
        f"| Frozen ETrans-PPO predict | {policy_only['mean_ms']:.3f} | "
        f"{policy_only['median_ms']:.3f} | {policy_only['p95_ms']:.3f} | "
        f"{policy_only['p99_ms']:.3f} | {policy_only['median_ms']/5000*100:.4f}% |",
        "",
        "| Delay (s) | frames | RetroMend median (ms) | +policy median (ms) | "
        "RetroMend % of 5 s | end-to-end % of 5 s |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['delay_s']} | {r['delay_frames']} | "
            f"{r['fill_ms']['median_ms']:.3f} | {r['end_to_end_ms']['median_ms']:.3f} | "
            f"{r['fill_overhead_pct_5s']:.3f}% | {r['e2e_overhead_pct_5s']:.3f}% |"
        )
    lines += [
        "",
        "## Notes",
        "",
        "- RetroMend includes GA-ACP forward (autoregressive blocks of `horizon`",
        "  frames), denormalisation and `clipgreen` physical projection.",
        "- The policy row is the same frozen ETrans-PPO used in `docs/39`; it is",
        "  evaluated on CPU exactly like `eval_full.py` (`device='cpu'`).",
        "- The predictor checkpoint is the ENV-2 (`tdl_ga_acp_codehp_v1.pt`) model.",
        "",
    ]
    (OUT_DIR / "RetroMend_latency.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
