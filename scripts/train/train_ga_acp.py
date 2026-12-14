#!/usr/bin/env python
"""Train / evaluate GA-ACP on an npz forecasting dataset.

Examples
--------
python scripts/train/train_ga_acp.py train \
  --data data/processed/CoTV_1x1grid_ds_v2.npz \
  --ckpt checkpoints/ga_acp_1x1_v1.pt --epochs 20

python scripts/train/train_ga_acp.py eval \
  --data data/processed/CoTV_1x1grid_ds_v2.npz \
  --ckpt checkpoints/ga_acp_1x1_v1.pt --out-json results/ga_acp_1x1_eval.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "projects" / "cotv" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from RetroMend.predictors.train import (  # noqa: E402
    DEFAULT_N_ACTIONS,
    evaluate_ga_acp,
    save_metrics,
    train_ga_acp,
)


def _print_metrics(m: dict) -> None:
    print("\n=== GA-ACP per-horizon ===")
    print(f"{'h':>3s} {'MAE':>10s} {'RMSE':>10s} {'sMAPE':>8s} "
          f"{'persist':>10s} {'skill':>8s} {'cover':>7s} {'pin':>8s} {'IS80':>9s}")
    for r in m.get("per_horizon", []):
        cov = f"{r['coverage']:.3f}" if "coverage" in r else "  -  "
        pin = f"{r['pinball_mean']:.4f}" if "pinball_mean" in r else "   -   "
        iss = f"{r['interval_score']:.3f}" if "interval_score" in r else "    -   "
        print(f"{r['horizon']:3d} {r['mae']:10.4f} {r['rmse']:10.4f} "
              f"{r['smape']:7.2f}% {r['persistence_mae']:10.4f} "
              f"{r['skill']:+8.3f} {cov:>7s} {pin:>8s} {iss:>9s}")
    print("\n=== per-variable ===")
    for r in m.get("per_variable", []):
        print(f"{r['variable']:8s} MAE={r['mae']:.4f} RMSE={r['rmse']:.4f} "
              f"skill={r.get('skill', float('nan')):+.3f}")
    print(f"overall MAE={m.get('overall_mae'):.4f} "
          f"skill={m.get('overall_skill', float('nan')):+.3f}")
    if "coverage" in m:
        print(f"PICP80={m['coverage']:.4f}, MPIW80={m['interval_width']:.4f}, "
              f"IS80={m['interval_score']:.4f}, "
              f"pinball={m['pinball_mean']:.4f}")


def main() -> int:
    p = argparse.ArgumentParser(description="GA-ACP trainer/evaluator")
    sub = p.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--data", required=True)
    tr.add_argument("--ckpt", required=True)
    tr.add_argument("--epochs", type=int, default=20)
    tr.add_argument("--bs", type=int, default=64)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--val-frac", type=float, default=0.2)
    tr.add_argument("--n-actions", type=int, default=DEFAULT_N_ACTIONS)
    tr.add_argument("--d-model", type=int, default=64)
    tr.add_argument("--heads", type=int, default=4)
    tr.add_argument("--layers", type=int, default=2)
    tr.add_argument("--dropout", type=float, default=0.1)
    tr.add_argument("--no-graph", action="store_true",
                    help="ablation: disable graph mixing")
    tr.add_argument("--no-action", action="store_true",
                    help="ablation: ignore action conditioning")
    tr.add_argument("--no-residual", action="store_true",
                    help="predict absolute values instead of persistence deltas")
    tr.add_argument("--no-calibrate", action="store_true",
                    help="skip per-variable residual shrinkage calibration")
    tr.add_argument("--pressure-weight", type=float, default=0.0,
                    help="aux pressure-head MSE weight (0 = no pressure head)")
    tr.add_argument("--pressure-rank-weight", type=float, default=0.0,
                    help="pairwise pressure ranking loss weight")
    tr.add_argument("--init-ckpt", default=None,
                    help="optional GA-ACP checkpoint to warm-start from")
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--device", default=None)

    ev = sub.add_parser("eval")
    ev.add_argument("--data", required=True)
    ev.add_argument("--ckpt", required=True)
    ev.add_argument("--bs", type=int, default=256)
    ev.add_argument("--device", default=None)
    ev.add_argument("--split", choices=["val", "train", "all"], default="val",
                    help="held-out episode split for an in-domain npz; "
                         "use 'all' for a separately collected test npz")
    ev.add_argument("--val-frac", type=float, default=None)
    ev.add_argument("--out-json", default=None)

    args = p.parse_args()
    if args.cmd == "train":
        ckpt = train_ga_acp(
            args.data, args.ckpt, epochs=args.epochs, batch_size=args.bs,
            lr=args.lr, val_frac=args.val_frac, n_actions=args.n_actions,
            d_model=args.d_model, n_heads=args.heads, num_layers=args.layers,
            dropout=args.dropout, use_graph=not args.no_graph,
            use_action=not args.no_action, residual=not args.no_residual,
            calibrate=not args.no_calibrate,
            pressure_weight=args.pressure_weight,
            pressure_rank_weight=args.pressure_rank_weight,
            init_ckpt=args.init_ckpt,
            seed=args.seed, device=args.device,
        )
        _print_metrics(ckpt["val_metrics"])
    else:
        m = evaluate_ga_acp(args.data, args.ckpt, batch_size=args.bs,
                            device=args.device, split=args.split,
                            val_frac=args.val_frac)
        _print_metrics(m)
        if args.out_json:
            save_metrics(m, args.out_json)
            print(f"saved metrics -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
