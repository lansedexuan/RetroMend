#!/usr/bin/env python
"""Paired statistical comparison of two deterministic evaluation summaries.

Both eval_summary.json files contain per_episode entries with a ``seed``.
We align by seed (same SUMO demand), then report:
  mean difference (B-A), relative %, paired t-test, Wilcoxon, bootstrap 95% CI,
  and sign counts (B better / worse / tie).

Usage:
  python scripts/stats.py \
    --a results/E00.../eval/eval_summary.json \
    --b results/pfcc_e4.../eval/eval_summary.json \
    --metrics att delay_paper ttc_lt3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats as sps


def _load(paths) -> dict:
    if isinstance(paths, str):
        paths = [paths]
    out = {}
    for pi, path in enumerate(paths):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        rows = data.get("per_episode") or []
        if not rows:
            raise ValueError(f"no per_episode in {path}")
        for r in rows:
            if r.get("seed") is not None:
                # Keep files distinct even when they reuse seed numbers.
                out[(pi, int(r["seed"]))] = r
    return out


HIGHER_IS_BETTER = {
    "throughput_veh_h", "completed", "n", "success_rate",
}


def _aggregate_seed_unit(d: dict) -> dict:
    """Collapse per-episode rows to one mean per training-seed file."""
    groups = {}
    for (pi, _), row in d.items():
        if row.get("__metric__") is not None:
            groups.setdefault(pi, []).append(float(row["__metric__"]))
    return {pi: float(np.mean(v)) for pi, v in groups.items() if v}


def paired_stats(a: dict, b: dict, metric: str, n_boot: int = 10000,
                 seed: int = 42, unit: str = "episode") -> dict:
    if unit == "seed":
        aa = {k: {"__metric__": r.get(metric)} for k, r in a.items()}
        bb = {k: {"__metric__": r.get(metric)} for k, r in b.items()}
        ga, gb = _aggregate_seed_unit(aa), _aggregate_seed_unit(bb)
        keys = sorted(set(ga) & set(gb))
        xa = [ga[k] for k in keys]
        xb = [gb[k] for k in keys]
    else:
        keys = sorted(set(a) & set(b))
        xa, xb = [], []
        for s in keys:
            va, vb = a[s].get(metric), b[s].get(metric)
            if va is None or vb is None:
                continue
            xa.append(float(va))
            xb.append(float(vb))
    xa = np.asarray(xa)
    xb = np.asarray(xb)
    if len(xa) < 2:
        raise ValueError(
            f"not enough paired {unit}s for {metric}: {len(xa)}"
        )
    diff = xb - xa
    mean_a, mean_b = float(xa.mean()), float(xb.mean())
    rel = (mean_b / mean_a - 1.0) * 100.0 if mean_a != 0 else float("nan")
    t = sps.ttest_rel(xb, xa)
    try:
        w = sps.wilcoxon(xb, xa)
        wilcoxon_p = float(w.pvalue)
    except Exception:
        wilcoxon_p = float("nan")
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    n = len(diff)
    for i in range(n_boot):
        boot[i] = diff[rng.integers(0, n, n)].mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    higher = metric in HIGHER_IS_BETTER
    if higher:
        better = int(np.sum(diff > 0))
        worse = int(np.sum(diff < 0))
    else:
        better = int(np.sum(diff < 0))
        worse = int(np.sum(diff > 0))
    return dict(
        metric=metric, unit=unit, n=len(diff), mean_a=mean_a, mean_b=mean_b,
        mean_diff=float(diff.mean()), relative_pct=float(rel),
        ci95_low=float(lo), ci95_high=float(hi),
        paired_t_p=float(t.pvalue), wilcoxon_p=wilcoxon_p,
        better=better, worse=worse, tie=int(n - better - worse),
        higher_is_better=higher,
    )


def main() -> int:
    p = argparse.ArgumentParser(description="Paired stats for eval summaries")
    p.add_argument("--a", required=True, nargs="+")
    p.add_argument("--b", required=True, nargs="+")
    p.add_argument("--metrics", nargs="+",
                   default=["att", "delay_paper", "ttc_lt3_per_veh_km",
                            "aql_m_exp_zero_incl", "awt",
                            "throughput_veh_h"])
    p.add_argument("--unit", choices=["episode", "seed"], default="episode",
                   help="episode = paired eval episodes (n=60); seed = training-seed means (n=3)")
    p.add_argument("--out", default=None)
    p.add_argument("--n-boot", type=int, default=10000)
    args = p.parse_args()

    a = _load(args.a)
    b = _load(args.b)
    rows = []
    for m in args.metrics:
        if not any(m in r for r in a.values()) or not any(m in r for r in b.values()):
            print(f"[stats][WARN] {m} missing from one arm; skipped")
            continue
        try:
            rows.append(paired_stats(a, b, m, n_boot=args.n_boot,
                                     unit=args.unit))
        except Exception as exc:
            print(f"[stats] skip {m}: {exc}")
    if not rows:
        print("[stats] no comparable metrics")
        return 1

    print(f"{'metric':16s} {'unit':7s} {'n':>3s} {'A':>10s} {'B':>10s} "
          f"{'B-A':>10s} {'rel%':>8s} {'95%CI':>20s} {'t_p':>9s} "
          f"{'w_p':>9s} {'better/worse':>13s}")
    for r in rows:
        print(f"{r['metric']:16s} {r['unit']:7s} {r['n']:3d} "
              f"{r['mean_a']:10.4f} {r['mean_b']:10.4f} "
              f"{r['mean_diff']:+10.4f} {r['relative_pct']:+8.2f} "
              f"[{r['ci95_low']:+.3f},{r['ci95_high']:+.3f}] "
              f"{r['paired_t_p']:9.4g} {r['wilcoxon_p']:9.4g} "
              f"{r['better']:6d}/{r['worse']:<6d}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"[stats] saved -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
