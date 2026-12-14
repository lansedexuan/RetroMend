#!/usr/bin/env python3
"""Train a per-agent CoTV RetroMend predictor.

Expected npz from scripts/data/collect_cotv_RetroMend.sh:
  stale [N,D_obs], actions [N,D], current [N,D_obs], episode_ids [N]
Usage:
  python scripts/train/train_cotv_RetroMend_predictor.py --data ... --out ... --delay 20
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "projects" / "cotv" / "src"):
    sys.path.insert(0, str(_p))
from RetroMend.comparisons.cotv_RetroMend.predictor import AgentStatePredictor  # noqa: E402

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--delay", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    d = np.load(args.data)
    if "stale" in d:
        stale = np.asarray(d["stale"], np.float32)
        current = np.asarray(d["current"], np.float32)
    else:
        # One-step dynamics dump uses prev_obs/next_obs.
        stale = np.asarray(d["prev_obs"], np.float32)
        current = np.asarray(d["next_obs"], np.float32)
    actions = np.asarray(d["actions"], np.float32)
    ep = np.asarray(d["episode_ids"], np.int64) if "episode_ids" in d else np.zeros(len(stale), np.int64)
    eps = np.unique(ep)
    if len(eps) >= 3:
        n_val = max(1, int(round(len(eps) * 0.2)))
        val_eps = set(eps[-n_val:].tolist()); va = np.array([e in val_eps for e in ep]); tr = ~va
    else:
        # Smoke/single-episode fallback: random window split (report it).
        rng = np.random.default_rng(args.seed)
        va = rng.random(len(ep)) < 0.2
        tr = ~va
        val_eps = sorted(set(ep[va].tolist()))
        print("[cotv-RetroMend][WARN] <3 episodes; using random window split", flush=True)
    xm = stale[tr].mean(0, keepdims=True); xs = stale[tr].std(0, keepdims=True) + 1e-6
    cm = current[tr].mean(0, keepdims=True); cs = current[tr].std(0, keepdims=True) + 1e-6
    sn = (stale - xm) / xs; cn = (current - cm) / cs
    st = torch.from_numpy(sn[tr]); at = torch.from_numpy(actions[tr]); ct = torch.from_numpy(cn[tr])
    sv = torch.from_numpy(sn[va]); av = torch.from_numpy(actions[va]); cv = torch.from_numpy(cn[va])
    model = AgentStatePredictor(stale.shape[1], args.delay, args.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr); lossf = nn.MSELoss()
    best = (1e9, None)
    for ep_i in range(1, args.epochs + 1):
        model.train(); perm = torch.randperm(len(st))
        for i in range(0, len(st), args.batch):
            idx = perm[i:i+args.batch]; opt.zero_grad()
            loss = lossf(model(st[idx], at[idx]), ct[idx]); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(sv, av)
        mae = float((pv - cv).abs().mean())
        if mae < best[0]:
            best = (mae, {k: v.detach().clone() for k, v in model.state_dict().items()})
        if ep_i == 1 or ep_i % 20 == 0 or ep_i == args.epochs:
            print(f"[cotv-RetroMend] epoch {ep_i:03d} val_mae={mae:.6f}", flush=True)
    if best[1] is not None: model.load_state_dict(best[1])
    model.eval()
    with torch.no_grad(): pv = model(sv, av) * torch.from_numpy(cs) + torch.from_numpy(cm)
    truth = current[va]; persist = stale[va]
    mae = np.abs(pv.numpy() - truth).mean(0); pmae = np.abs(persist - truth).mean(0)
    print("[cotv-RetroMend] MAE", np.round(mae, 5).tolist())
    print("[cotv-RetroMend] persistence MAE", np.round(pmae, 5).tolist())
    print("[cotv-RetroMend] skill", np.round(1 - mae / np.maximum(pmae, 1e-8), 4).tolist())
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": {"obs_dim": int(stale.shape[1]), "delay": args.delay, "hidden": args.hidden},
                "x_mean": xm.astype(np.float32), "x_std": xs.astype(np.float32), "y_mean": cm.astype(np.float32), "y_std": cs.astype(np.float32),
                "metrics": {"mae": mae.tolist(), "persistence_mae": pmae.tolist(), "skill": (1 - mae / np.maximum(pmae, 1e-8)).tolist()}}, out)
    print(f"[cotv-RetroMend] saved -> {out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
