#!/usr/bin/env python3
"""Evaluate GA-ACP predictor ablations in the closed-loop RetroMend setting.

Variants (same ENV-2 dataset / 20 epochs / seed 42):
  * no-graph   : disable graph mixing
  * no-residual: predict absolute frames instead of persistence deltas
  * no-action  : disable action conditioning (retrained, not the legacy checkpoint)

Each variant is evaluated at D20 and D100 on the same 15 episodes
(5 routes x 3 SUMO seeds) with the frozen ETrans-PPO policy and the
``clipgreen`` projection.  Main RetroMend results come from
``clipped_rerun_clipgreen_summary.json`` (same episodes), so variants are also
compared pairwise to the main predictor.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "artifacts/tscdl/eval_full"
LOG_DIR = ROOT / "artifacts/methods/predictor_ablation/logs"
RES_DIR = ROOT / "results/methods/ablation"
PY = sys.executable

SCENE = "train_four_345"
POLICY_TAG = "tdl_e1_codehp_1m_v1"
VARIANTS = {
    "main": "checkpoints/tdl_ga_acp_codehp_v1.pt",
    "nograph": "checkpoints/tdl_ga_acp_codehp_v1_nograph.pt",
    "noresid": "checkpoints/tdl_ga_acp_codehp_v1_noresid.pt",
    "noaction": "checkpoints/tdl_ga_acp_codehp_v1_noaction_retrain.pt",
}
DELAY_FRAMES = {"20": 4, "100": 20}
ROUTES = [0, 1, 2, 3, 4]
SEEDS = [1001, 1002, 1003]


def run_one(variant: str, delay_s: int, seed: int, route: int) -> dict:
    frames = DELAY_FRAMES[str(delay_s)]
    tag = f"ablation_{variant}_d{frames}_s{seed}_r{route}"
    out = OUT_DIR / tag
    log = LOG_DIR / f"{tag}.log"
    cmd = [
        PY,
        str(ROOT / "src/RetroMend/tsc_delaylight/eval_full.py"),
        "--scenario", SCENE,
        "--model", str(ROOT / f"artifacts/tscdl/{POLICY_TAG}/model/final_model.zip"),
        "--vecnorm", str(ROOT / f"artifacts/tscdl/{POLICY_TAG}/model/vec_normalize.pkl"),
        "--model_name", "etrans",
        "--refine", "0",
        "--statistic", "1",
        "--episodes", "1",
        "--seed_start", str(seed),
        "--delay", str(frames),
        "--route", f"{route}.rou.xml",
        "--num_seconds", "4000",
        "--retromend_predictor", str(ROOT / VARIANTS[variant]),
        "--retromend_clip",
        "--retromend_clip_mode", "clipgreen",
        "--tag", tag,
        "--out_dir", str(out),
    ]
    env = os.environ.copy()
    env.update({
        "SUMO_HOME": os.environ.get("SUMO_HOME", ""),
        "PYTHONPATH": f"{ROOT/'src'}:{ROOT/'projects'/'cotv'/'src'}:{os.environ.get('SUMO_HOME', '')}/tools:" + env.get("PYTHONPATH", ""),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
    })
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh,
                              stderr=subprocess.STDOUT)
    return {"variant": variant, "delay_s": delay_s, "seed": seed,
            "route": route, "tag": tag, "returncode": proc.returncode}


def parse_run(row: dict) -> dict:
    p = OUT_DIR / row["tag"] / "summary.json"
    out = dict(row)
    if not p.exists():
        out["error"] = "missing summary.json"
        return out
    payload = json.loads(p.read_text(encoding="utf-8"))
    eps = payload.get("episodes", [])
    if not eps:
        out["error"] = "empty episodes"
        return out
    e = eps[0]
    exp, ins, arr = e.get("expected_vehicles"), e.get("inserted"), e.get("arrived")
    severe = None
    if exp and ins is not None and arr is not None:
        severe = (ins / exp < 0.95) or (arr / max(ins, 1) < 0.90)
    out.update({
        "waiting": e.get("waiting_time_mean"),
        "inserted": ins,
        "arrived": arr,
        "expected": exp,
        "incomplete": bool(e.get("incomplete", False)),
        "severe": bool(severe) if severe is not None else False,
    })
    return out


def ckpt_info(path: str) -> dict:
    import torch

    d = torch.load(ROOT / path, map_location="cpu", weights_only=False)
    cfg = d.get("config", {})
    vm = d.get("val_metrics", {})
    return {
        "checkpoint": path,
        "use_graph": cfg.get("use_graph"),
        "use_action": cfg.get("use_action"),
        "residual": cfg.get("residual"),
        "val_overall_skill": vm.get("overall_skill"),
        "val_overall_mae": vm.get("overall_mae"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=["main", "nograph", "noresid", "noaction"])
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    jobs = [(v, d, s, r) for v in args.variants for d in (20, 100)
            for s in SEEDS for r in ROUTES]
    print(f"launching {len(jobs)} ablation episode evaluations")
    rows = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, *j): j for j in jobs}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            j = futs[fut]
            try:
                rec = fut.result()
            except Exception as exc:  # noqa: BLE001
                rec = {"variant": j[0], "delay_s": j[1], "seed": j[2],
                       "route": j[3], "tag": "", "returncode": -1,
                       "error": repr(exc)}
            parsed = parse_run(rec)
            rows.append(parsed)
            print(f"[{i}/{len(futs)}] {parsed['variant']:8s} D={parsed['delay_s']:3d} "
                  f"s{parsed['seed']} r{parsed['route']} wait={parsed.get('waiting')}")

    rows.sort(key=lambda r: (r["variant"], r["delay_s"], r["seed"], r["route"]))
    # Pair against main on the same (delay, seed, route).
    main_map = {(r["delay_s"], r["seed"], r["route"]): r
                for r in rows if r["variant"] == "main" and "error" not in r}
    summary = {"variants": {}, "episodes": rows}
    for v in args.variants:
        info = ckpt_info(VARIANTS[v]) if (ROOT / VARIANTS[v]).exists() else {}
        vsum = {"checkpoint_info": info, "results": {}}
        for d in (20, 100):
            sel = [r for r in rows if r["variant"] == v and r["delay_s"] == d
                   and "error" not in r]
            vals = [float(r["waiting"]) for r in sel if r.get("waiting") is not None]
            cell = {
                "n": len(vals),
                "mean": float(np.mean(vals)) if vals else None,
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                "median": float(np.median(vals)) if vals else None,
                "incomplete": int(sum(1 for r in sel if r.get("incomplete"))),
                "severe": int(sum(1 for r in sel if r.get("severe"))),
            }
            pairs = []
            for r in sel:
                m = main_map.get((d, r["seed"], r["route"]))
                if m and m.get("waiting") is not None and r.get("waiting") is not None:
                    pairs.append((float(r["waiting"]), float(m["waiting"])))
            if pairs and v != "main":
                diff = np.asarray([a - b for a, b in pairs])
                cell["vs_main"] = {
                    "n_pairs": len(pairs),
                    "mean_diff": float(diff.mean()),
                    "median_diff": float(np.median(diff)),
                    "pct_change": float(diff.mean() / np.mean([b for _, b in pairs]) * 100),
                    "p_two_sided": None,
                }
                if len(pairs) > 1 and not np.allclose(diff, 0):
                    cell["vs_main"]["p_two_sided"] = float(
                        wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue
                    )
            vsum["results"][str(d)] = cell
        summary["variants"][v] = vsum

    RES_DIR.mkdir(parents=True, exist_ok=True)
    (RES_DIR / "predictor_ablation.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    lines = [
        "# GA-ACP predictor ablation in closed-loop RetroMend (ENV-2)",
        "",
        "> Same frozen ETrans-PPO policy, same 15 episodes (5 routes × 3 SUMO seeds),",
        "> D20/D100, `clipgreen` projection. Lower waiting is better.",
        "",
        "| Variant | graph | action | residual | offline skill | D20 waiting | D20 incomplete | D100 waiting | D100 incomplete |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for v in args.variants:
        info = summary["variants"][v]["checkpoint_info"]
        r20 = summary["variants"][v]["results"]["20"]
        r100 = summary["variants"][v]["results"]["100"]
        skill = info.get("val_overall_skill")
        lines.append(
            f"| {v} | {info.get('use_graph')} | {info.get('use_action')} | "
            f"{info.get('residual')} | {skill:.3f} | "
            f"{r20['mean']:.2f}±{r20['std']:.2f} | {r20['incomplete']}/15 | "
            f"{r100['mean']:.2f}±{r100['std']:.2f} | {r100['incomplete']}/15 |"
        )
    lines += [
        "",
        "## Paired change vs main RetroMend",
        "",
        "| Variant | D (s) | mean diff (variant − main) | % change | p (2-sided) |",
        "|---|---:|---:|---:|---:|",
    ]
    for v in args.variants:
        if v == "main":
            continue
        for d in (20, 100):
            cell = summary["variants"][v]["results"][str(d)]
            vs = cell.get("vs_main")
            if not vs:
                continue
            p = "n/a" if vs.get("p_two_sided") is None else f"{vs['p_two_sided']:.3g}"
            lines.append(
                f"| {v} | {d} | {vs['mean_diff']:+.2f} | {vs['pct_change']:+.1f}% | {p} |"
            )
    lines += [
        "",
        "## Notes",
        "",
        "- `noaction` is freshly retrained with the same data/epochs/seed, not the",
        "  older legacy no-action checkpoint, so the ablation is protocol-matched.",
        "- Offline skill is the checkpoint's validation overall skill on the same",
        "  ENV-2 dataset; closed-loop waiting is the operative metric.",
        "",
    ]
    (RES_DIR / "predictor_ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {RES_DIR/'predictor_ablation.json'}")
    print(f"wrote {RES_DIR/'predictor_ablation.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
