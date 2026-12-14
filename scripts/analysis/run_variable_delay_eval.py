#!/usr/bin/env python3
"""Variable/random-delay robustness evaluation for RetroMend (single intersection).

Each episode is assigned a delay drawn (without replacement, then with
replacement for the remainder) from D ∈ {10,20,40,60,80,100} s.  The same
schedule is used for the RetroMend fill run and the no-fill run, so the comparison
is paired and the two methods face identical delays.

The fixed-delay results in ``docs/39`` remain the primary evidence; this is a
robustness check for the realistic setting where the delay is not known in
advance and changes between episodes.

Outputs ``results/methods/variable_delay/summary.{json,md}`` and per-run
artifacts under ``artifacts/tscdl/eval_full/vardelay_*``.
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
LOG_DIR = ROOT / "artifacts/methods/variable_delay/logs"
RES_DIR = ROOT / "results/methods/variable_delay"
PY = sys.executable
DELAYS_S = [10, 20, 40, 60, 80, 100]
SCHEDULE_SEED = 20261214

SCENES = {
    "ENV-1": {
        "scenario": "train_three_3",
        "tag": "tdl_env1_three_1m",
        "predictor": "checkpoints/tdl_ga_acp_tdl_env1_three_1m.pt",
        "routes": [0, 1, 2, 3, 4],
        "seeds": [1001, 1002, 1003],
        "num_seconds": 4000,
        "route_glob": "{route}.rou.xml",
    },
    "ENV-2": {
        "scenario": "train_four_345",
        "tag": "tdl_e1_codehp_1m_v1",
        "predictor": "checkpoints/tdl_ga_acp_codehp_v1.pt",
        "routes": [0, 1, 2, 3, 4],
        "seeds": [1001, 1002, 1003],
        "num_seconds": 4000,
        "route_glob": "{route}.rou.xml",
    },
    "ENV-3": {
        "scenario": "train_six_345",
        "tag": "tdl_env3_six_1m",
        "predictor": "checkpoints/tdl_ga_acp_tdl_env3_six_1m.pt",
        "routes": [0, 1, 2, 3, 4],
        "seeds": [1001, 1002, 1003],
        "num_seconds": 4000,
        "route_glob": "{route}.rou.xml",
    },
    "cologne1": {
        "scenario": "cologne1",
        "tag": "tdl_cologne1_d0_1m",
        "predictor": "checkpoints/tdl_ga_acp_tdl_cologne1_d0_1m.pt",
        "routes": [0],
        "seeds": list(range(1001, 1010)),
        "num_seconds": None,
        "route_glob": "cologne1.rou.xml",
    },
    "ingolstadt1": {
        "scenario": "ingolstadt1",
        "tag": "tdl_ingolstadt1_d0_1m",
        "predictor": "checkpoints/tdl_ga_acp_tdl_ingolstadt1_d0_1m.pt",
        "routes": [0],
        "seeds": list(range(1001, 1010)),
        "num_seconds": None,
        "route_glob": "ingolstadt1.rou.xml",
    },
}


def schedule(n: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    if n <= len(DELAYS_S):
        vals = rng.choice(DELAYS_S, size=n, replace=False).tolist()
    else:
        base = list(DELAYS_S) * (n // len(DELAYS_S))
        extra = rng.choice(DELAYS_S, size=n - len(base), replace=True).tolist()
        vals = base + extra
        rng.shuffle(vals)
    return [int(v) for v in vals]


def run_one(scene: str, mode: str, delay_s: int, seed: int, route: int) -> dict:
    cfg = SCENES[scene]
    tag = f"vardelay_{scene}_{mode}_d{delay_s}_s{seed}_r{route}"
    out = OUT_DIR / tag
    log = LOG_DIR / f"{tag}.log"
    policy = ROOT / f"artifacts/tscdl/{cfg['tag']}/model/final_model.zip"
    vec = ROOT / f"artifacts/tscdl/{cfg['tag']}/model/vec_normalize.pkl"
    cmd = [
        PY,
        str(ROOT / "src/RetroMend/tsc_delaylight/eval_full.py"),
        "--scenario", cfg["scenario"],
        "--model", str(policy),
        "--vecnorm", str(vec),
        "--model_name", "etrans",
        "--refine", "0",
        "--statistic", "1",
        "--episodes", "1",
        "--seed_start", str(seed),
        "--delay", str(delay_s // 5),
        "--route", cfg["route_glob"].format(route=route),
        "--tag", tag,
        "--out_dir", str(out),
    ]
    if cfg["num_seconds"]:
        cmd += ["--num_seconds", str(cfg["num_seconds"])]
    if mode == "fill":
        cmd += [
            "--retromend_predictor", str(ROOT / cfg["predictor"]),
            "--retromend_clip",
            "--retromend_clip_mode", "clipgreen",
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
    return {"scene": scene, "mode": mode, "delay_s": delay_s, "seed": seed,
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
    exp = e.get("expected_vehicles")
    ins = e.get("inserted")
    arr = e.get("arrived")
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


def summarize(rows: list[dict]) -> dict:
    result = {"episodes": rows, "scenes": {}}
    for scene in SCENES:
        sel = [r for r in rows if r["scene"] == scene and "error" not in r]
        if not sel:
            continue
        sc = {}
        for mode in ("fill", "nofill"):
            mrows = [r for r in sel if r["mode"] == mode]
            vals = [float(r["waiting"]) for r in mrows if r.get("waiting") is not None]
            sc[mode] = {
                "n": len(vals),
                "mean": float(np.mean(vals)) if vals else None,
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                "median": float(np.median(vals)) if vals else None,
                "incomplete": int(sum(1 for r in mrows if r.get("incomplete"))),
                "severe": int(sum(1 for r in mrows if r.get("severe"))),
                "inserted_sum": int(sum(r.get("inserted") or 0 for r in mrows)),
                "arrived_sum": int(sum(r.get("arrived") or 0 for r in mrows)),
            }
            by_delay = {}
            for d in DELAYS_S:
                dv = [float(r["waiting"]) for r in mrows
                      if r["delay_s"] == d and r.get("waiting") is not None]
                if dv:
                    by_delay[d] = {"n": len(dv), "mean": float(np.mean(dv))}
            sc[mode]["by_delay"] = by_delay
        # Paired fill - nofill at identical (seed, route, delay).
        fmap = {(r["seed"], r["route"], r["delay_s"]): r for r in sel if r["mode"] == "fill"}
        nmap = {(r["seed"], r["route"], r["delay_s"]): r for r in sel if r["mode"] == "nofill"}
        keys = sorted(set(fmap) & set(nmap))
        a = np.asarray([fmap[k]["waiting"] for k in keys], dtype=float)
        b = np.asarray([nmap[k]["waiting"] for k in keys], dtype=float)
        diff = a - b
        test = {"n_pairs": int(len(keys)), "mean_diff": float(diff.mean()),
                "median_diff": float(np.median(diff)),
                "pct_reduction": float((b.mean() - a.mean()) / b.mean() * 100)}
        if len(keys) >= 2 and not np.allclose(diff, 0):
            w = wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
            test["p_two_sided"] = float(w.pvalue)
        else:
            test["p_two_sided"] = None
        sc["paired"] = test
        result["scenes"][scene] = sc
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="*", default=list(SCENES))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--resume", action="store_true",
                    help="skip runs whose summary.json already exists")
    args = ap.parse_args()

    jobs = []
    for sidx, scene in enumerate(args.scenes):
        cfg = SCENES[scene]
        cells = [(r, s) for r in cfg["routes"] for s in cfg["seeds"]]
        vals = schedule(len(cells), SCHEDULE_SEED + sidx)
        for (route, seed), d in zip(cells, vals):
            for mode in ("fill", "nofill"):
                tag = f"vardelay_{scene}_{mode}_d{d}_s{seed}_r{route}"
                if args.resume and (OUT_DIR / tag / "summary.json").exists():
                    jobs.append({"scene": scene, "mode": mode, "delay_s": d,
                                 "seed": seed, "route": route, "tag": tag,
                                 "returncode": 0, "resumed": True})
                else:
                    jobs.append({"scene": scene, "mode": mode, "delay_s": d,
                                 "seed": seed, "route": route})

    print(f"launching {len(jobs)} episode evaluations with {args.workers} workers")
    rows = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {}
        for j in jobs:
            if j.get("resumed"):
                rows.append(parse_run(j))
                continue
            fut = ex.submit(run_one, j["scene"], j["mode"], j["delay_s"],
                            j["seed"], j["route"])
            futs[fut] = j
        for i, fut in enumerate(cf.as_completed(futs), 1):
            j = futs[fut]
            try:
                rec = fut.result()
            except Exception as exc:  # noqa: BLE001
                rec = dict(j)
                rec["returncode"] = -1
                rec["error"] = repr(exc)
            parsed = parse_run(rec)
            rows.append(parsed)
            print(f"[{i}/{len(futs)}] {parsed['scene']:10s} {parsed['mode']:6s} "
                  f"D={parsed['delay_s']:3d}s s{parsed['seed']} r{parsed['route']} "
                  f"wait={parsed.get('waiting')} rc={parsed.get('returncode')}")

    rows.sort(key=lambda r: (r["scene"], r["mode"], r["seed"], r["route"], r["delay_s"]))
    summary = summarize(rows)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    (RES_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Variable-delay robustness (RetroMend vs no-fill)",
        "",
        "> Delay sampled per episode from D ∈ {10,20,40,60,80,100} s; the same",
        "> schedule is used for RetroMend and no-fill, so the comparison is paired.",
        "> ENV-1/2/3: 5 routes × 3 SUMO seeds = 15 episodes; real scenes: 9 seeds",
        "> (one official route). `clipgreen` projection for all RetroMend runs.",
        "",
        "| Scene | Method | n | mean waiting | median | incomplete | severe |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for scene, sc in summary["scenes"].items():
        for mode in ("fill", "nofill"):
            m = sc[mode]
            lines.append(
                f"| {scene} | {mode} | {m['n']} | {m['mean']:.2f} | "
                f"{m['median']:.2f} | {m['incomplete']} | {m['severe']} |"
            )
    lines += [
        "",
        "## Paired difference (RetroMend fill − no-fill)",
        "",
        "| Scene | pairs | mean diff | median diff | reduction | p (2-sided) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for scene, sc in summary["scenes"].items():
        p = sc["paired"]
        p_txt = "n/a" if p["p_two_sided"] is None else f"{p['p_two_sided']:.3g}"
        lines.append(
            f"| {scene} | {p['n_pairs']} | {p['mean_diff']:+.2f} | "
            f"{p['median_diff']:+.2f} | {p['pct_reduction']:+.1f}% | {p_txt} |"
        )
    lines += [
        "",
        "## By-delay descriptive means (fill / no-fill)",
        "",
        "| Scene | 10 | 20 | 40 | 60 | 80 | 100 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for scene, sc in summary["scenes"].items():
        cells = []
        for d in DELAYS_S:
            f = sc["fill"]["by_delay"].get(d, {}).get("mean")
            n = sc["nofill"]["by_delay"].get(d, {}).get("mean")
            cells.append("—" if f is None else f"{f:.1f}/{n:.1f}" if n is not None else f"{f:.1f}")
        lines.append(f"| {scene} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "> Fixed-delay curves in `docs/39` remain the primary evidence; this table",
        "> only checks robustness when the delay is unknown and changes per episode.",
        "",
    ]
    (RES_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {RES_DIR/'summary.json'}")
    print(f"wrote {RES_DIR/'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
