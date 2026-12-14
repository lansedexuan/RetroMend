#!/usr/bin/env python
"""Offline evaluation of the exact RetroMend reconstruction problem.

For a delay of D frames, the policy only sees the K-frame stack ending at
t-D.  The filler predicts frames t-D+1..t from that stack plus the agent's
executed actions (which are known).  This script replays that prediction
problem on logged TDL episodes and compares the predicted missing frames
with the actual frames, using repeat-persistence as the baseline.

It mirrors ``RetroMend._predict``: K=8, horizon=5, chained prediction for
D > horizon, with the checkpoint's observation/action normalization.

Usage:
  python scripts/evaluate/eval_tdl_fill_prediction.py \
    --src artifacts/tscdl/incrementA/transitions_codehp \
    --ckpt checkpoints/tdl_ga_acp_codehp_v1.pt \
    --delays 1,2,3,4,8,12,16,20 \
    --out results/T24_fill_prediction_quality.json
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

from RetroMend.predictors.ga_acp import GAACP, config_from_payload


def load_episodes(src: str):
    eps = []
    for f in sorted(glob.glob(str(Path(src) / "*.npz"))):
        z = np.load(f)
        past = z["past"].astype(np.float32)  # [T,K,8,7], ends at t
        fut_a = z["future_actions"].astype(np.int64)  # [T,H]
        t_len = len(past)
        frames = past[:, -1]  # [T,8,7]
        acts = np.zeros(t_len, dtype=np.int64)
        for s in range(1, t_len):
            acts[s] = fut_a[s - 1, 0]
        eps.append({"past": past, "frames": frames, "acts": acts})
    return eps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--delays", default="1,2,3,4,8,12,16,20")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = config_from_payload(payload)
    model = GAACP(cfg)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    k = int(cfg.past_len)
    h = int(cfg.horizon)
    n_act = int(cfg.n_actions)
    x_mean = torch.as_tensor(payload["norm"]["mean"], dtype=torch.float32)
    x_std = torch.as_tensor(payload["norm"]["std"], dtype=torch.float32)
    a_mean = torch.as_tensor(payload["action_norm"]["mean"], dtype=torch.float32)
    a_std = torch.as_tensor(payload["action_norm"]["std"], dtype=torch.float32)

    eps = load_episodes(args.src)
    print(f"episodes={len(eps)} frames={sum(len(e['acts']) for e in eps)}")

    results = {}
    for D in [int(x) for x in args.delays.split(",") if x]:
        xs, acts, actual, persist = [], [], [], []
        for e in eps:
            T = len(e["acts"])
            for t in range(D, T):
                xs.append(e["past"][t - D].reshape(k, -1))
                acts.append(e["acts"][t - D + 1 : t + 1])
                actual.append(e["frames"][t - D + 1 : t + 1].reshape(D, -1))
                persist.append(np.repeat(e["frames"][t - D][None], D, axis=0).reshape(D, -1))
        x = torch.as_tensor(np.stack(xs))  # [B,K,C]
        a = np.stack(acts)  # [B,D]
        y = np.stack(actual)  # [B,D,C]
        p = np.stack(persist)
        xn = (x - x_mean) / x_std

        preds = []
        # Keep the sliding window in raw observation space (like RetroMend):
        # normalize only at the model boundary, denormalize the prediction,
        # then append the raw predicted frames to the window.
        window = x
        for s in range(0, D, h):
            hh = min(h, D - s)
            ab = np.zeros((len(a), h), dtype=np.int64)
            for i in range(h):
                ab[:, i] = a[:, min(s + i, D - 1)]
            onehot = np.eye(n_act, dtype=np.float32)[ab]  # [B,h,A]
            at = (torch.as_tensor(onehot) - a_mean) / a_std
            with torch.no_grad():
                out = model((window - x_mean) / x_std, at)
                pred = out.mean[:, :hh] * x_std + x_mean
            pred_np = pred.numpy()
            preds.append(pred_np)
            window = torch.cat([window[:, hh:], pred], dim=1)
        pred_all = np.concatenate(preds, axis=1)  # [B,D,C]

        err = np.abs(pred_all - y).mean(axis=(0, 2))  # per missing-frame index
        per = np.abs(p - y).mean(axis=(0, 2))
        # Feature layout per movement: flow, mean_occ, max_occ, is_straight,
        # n_lanes, is_min_green, is_green (8 movements x 7 features, flattened).
        n_feat = y.shape[-1] // 8
        err_feat = np.abs(pred_all - y).reshape(len(y), D, 8, n_feat).mean(axis=(0, 1, 2))
        per_feat = np.abs(p - y).reshape(len(y), D, 8, n_feat).mean(axis=(0, 1, 2))
        results[str(D)] = {
            "frames": D,
            "seconds": D * 5,
            "n_samples": int(len(a)),
            "mae_by_missing_frame": [float(v) for v in err],
            "persistence_mae_by_missing_frame": [float(v) for v in per],
            "mae_by_feature": [float(v) for v in err_feat],
            "persistence_mae_by_feature": [float(v) for v in per_feat],
            "overall_mae": float(np.abs(pred_all - y).mean()),
            "overall_persistence_mae": float(np.abs(p - y).mean()),
            "overall_skill": float(1 - np.abs(pred_all - y).mean() / np.abs(p - y).mean()),
        }
        print(
            f"D={D:2d} ({D*5:3d}s): MAE {results[str(D)]['overall_mae']:.4f} "
            f"persistence {results[str(D)]['overall_persistence_mae']:.4f} "
            f"skill {results[str(D)]['overall_skill']:+.3f}"
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
