#!/usr/bin/env python
"""Paired analysis for CoTV multi-intersection delay experiments.

Reads:
  artifacts/methods/cotv/delay_baseline/<scen>_d<D>_ps<seed>/eval_summary.json
  artifacts/methods/cotv/RetroMend_fill/<scen>_d<D>_ps<seed>/eval_summary.json

Reports D0 / stale(no-fill) / RetroMend-fill per scenario and delay, pooling the
3 policy seeds x 3 evaluation episodes (9 episodes per cell), plus per-policy-
seed deltas so a single lucky seed cannot carry the claim.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STALE_DIR = ROOT / "artifacts/methods/cotv/delay_baseline"
FILL_DIR = ROOT / "artifacts/methods/cotv/RetroMend_fill"
SLACK = 0.0


def _load_dir(d: Path):
    p = d / "eval_summary.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def _episode_metric(ep, key):
    return float(ep.get(key, np.nan))


def collect(root: Path):
    rows = {}
    for d in sorted(root.glob("*_d*_ps*")):
        s = _load_dir(d)
        if s is None:
            continue
        scen = s.get("scenario") or d.name
        scen = {"Dub_CoTV": "CoTV_Dublin"}.get(scen, scen)
        delay = int(s.get("delay_steps") or 0)
        ps = d.name.split("_ps")[-1]
        eps = s.get("per_episode", [])
        if not eps:
            continue
        rows[(scen, delay, ps)] = {
            "att": np.array([_episode_metric(e, "att") for e in eps]),
            "delay": np.array([_episode_metric(e, "delay_paper") for e in eps]),
            "thr": np.array([_episode_metric(e, "throughput_veh_h") for e in eps]),
            "comp": np.array([_episode_metric(e, "completion_rate") for e in eps]),
            "n": np.array([_episode_metric(e, "n") for e in eps]),
            "seeds": np.array([int(e.get("seed", 1001 + i)) for i, e in enumerate(eps)]),
            "dir": str(d),
        }
    return rows


def cell_stats(rows, scen, delay, ps=None):
    keys = [
        k for k in rows
        if k[0] == scen and k[1] == delay and (ps is None or k[2] == ps)
    ]
    if not keys:
        return None
    out = {}
    pooled = {
        m: np.concatenate([rows[k][m] for k in keys])
        for m in ("att", "delay", "thr", "comp", "n")
    }
    # Control metrics are ranked only on complete episodes; crashed/early-
    # terminated episodes stay visible in the completion column instead of
    # biasing ATT/delay via survivorship.
    complete = pooled["comp"] >= 0.99 - SLACK
    for m in ("att", "delay", "thr", "n"):
        vals = pooled[m][complete & np.isfinite(pooled[m])]
        if vals.size == 0:
            out[m] = (float("nan"), float("nan"), 0)
        else:
            sd = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
            out[m] = (float(np.mean(vals)), sd, int(vals.size))
    comp = pooled["comp"][np.isfinite(pooled["comp"])]
    sd = float(np.std(comp, ddof=1)) if comp.size > 1 else 0.0
    out["comp"] = (
        float(np.mean(comp)) if comp.size else float("nan"), sd, int(comp.size)
    )
    out["n_runs"] = len(keys)
    out["n_eps"] = int(comp.size)
    out["incomplete_eps"] = int(comp.size - int(np.sum(complete)))
    return out


def paired_tests(stale, fill, scen, delay):
    """True paired episodes (same policy seed, same eval seed, both complete)."""
    pairs = []
    for ps in ("42", "43", "44"):
        s = stale.get((scen, delay, ps))
        f = fill.get((scen, delay, ps))
        if s is None or f is None:
            continue
        smap = {int(seed): i for i, seed in enumerate(s["seeds"])}
        fmap = {int(seed): i for i, seed in enumerate(f["seeds"])}
        for seed in sorted(set(smap) & set(fmap)):
            i, j = smap[seed], fmap[seed]
            if s["comp"][i] < 0.99 - SLACK or f["comp"][j] < 0.99 - SLACK:
                continue
            pairs.append({
                "policy_seed": ps, "eval_seed": seed,
                "d_att": float(f["att"][j] - s["att"][i]),
                "d_delay": float(f["delay"][j] - s["delay"][i]),
            })
    return pairs


def _wilcoxon_p(diffs):
    try:
        from scipy.stats import wilcoxon
    except Exception:
        return None
    if len(diffs) < 6:
        return None
    try:
        return float(wilcoxon(diffs).pvalue)
    except Exception:
        return None


def fmt(s, m):
    if s is None:
        return "—"
    mean, sd, _ = s[m]
    return f"{mean:.2f}±{sd:.2f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stale-dir", default=str(STALE_DIR))
    ap.add_argument("--fill-dir", default=str(FILL_DIR))
    ap.add_argument("--out", default=None)
    ap.add_argument("--markdown", default=None)
    args = ap.parse_args()

    stale = collect(Path(args.stale_dir))
    fill = collect(Path(args.fill_dir))
    scenarios = sorted({k[0] for k in stale} | {k[0] for k in fill})
    lines = []
    payload = {}

    lines.append("| scenario | D | mode | ATT | delay | throughput | completion | n_veh | incomplete_eps |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    header = lines[0]

    for scen in scenarios:
        delays = sorted({k[1] for k in stale} | {k[1] for k in fill})
        for delay in delays:
            ref = cell_stats(stale, scen, delay)
            if ref is None:
                continue
            if delay == 0:
                lines.append(
                    f"| {scen} | 0 | CoTV baseline | {fmt(ref, 'att')} | "
                    f"{fmt(ref, 'delay')} | {fmt(ref, 'thr')} | "
                    f"{fmt(ref, 'comp')} | {fmt(ref, 'n')} | "
                    f"{ref['incomplete_eps']}/{ref['n_eps']} |"
                )
                payload[f"{scen}_d0"] = ref
                continue
            f = cell_stats(fill, scen, delay)
            lines.append(
                f"| {scen} | {delay} | stale (no fill) | {fmt(ref, 'att')} | "
                f"{fmt(ref, 'delay')} | {fmt(ref, 'thr')} | "
                f"{fmt(ref, 'comp')} | {fmt(ref, 'n')} | "
                f"{ref['incomplete_eps']}/{ref['n_eps']} |"
            )
            if f is not None:
                lines.append(
                    f"| {scen} | {delay} | RetroMend fill | {fmt(f, 'att')} | "
                    f"{fmt(f, 'delay')} | {fmt(f, 'thr')} | "
                    f"{fmt(f, 'comp')} | {fmt(f, 'n')} | "
                    f"{f['incomplete_eps']}/{f['n_eps']} |"
                )
            payload[f"{scen}_d{delay}"] = {"stale": ref, "fill": f}

    # Paired per-policy-seed deltas (fill - stale, negative ATT/delay better).
    lines.append("")
    lines.append("Per-policy-seed paired deltas (fill vs stale, %; negative ATT/delay is better):")
    lines.append("| scenario | D | policy_seed | ΔATT% | Δdelay% | Δcompletion |")
    lines.append("|---|---|---|---|---|---|")
    deltas = {}
    for scen in scenarios:
        for delay in delays:
            for ps in ("42", "43", "44"):
                s = cell_stats(stale, scen, delay, ps)
                f = cell_stats(fill, scen, delay, ps)
                if s is None or f is None:
                    continue
                d_att = 100.0 * (f["att"][0] - s["att"][0]) / max(s["att"][0], 1e-9)
                d_del = 100.0 * (f["delay"][0] - s["delay"][0]) / max(s["delay"][0], 1e-9)
                d_comp = f["comp"][0] - s["comp"][0]
                lines.append(
                    f"| {scen} | {delay} | {ps} | {d_att:+.1f} | {d_del:+.1f} | {d_comp:+.3f} |"
                )
                deltas[f"{scen}_d{delay}_ps{ps}"] = {
                    "att_pct": d_att, "delay_pct": d_del, "completion": d_comp,
                }

    lines.append("")
    lines.append("Paired episode test (fill vs stale; complete pairs only):")
    lines.append("| scenario | D | n_pairs | mean ΔATT | p(ATT) | mean Δdelay | p(delay) |")
    lines.append("|---|---|---|---|---|---|---|")
    tests = {}
    for scen in scenarios:
        for delay in delays:
            if not fill:
                continue
            pairs = paired_tests(stale, fill, scen, delay)
            if not pairs:
                continue
            d_att = [p["d_att"] for p in pairs]
            d_del = [p["d_delay"] for p in pairs]
            p_att = _wilcoxon_p(d_att)
            p_del = _wilcoxon_p(d_del)
            fmtp = lambda p: "n/a" if p is None else f"{p:.3g}"
            lines.append(
                f"| {scen} | {delay} | {len(pairs)} | "
                f"{np.mean(d_att):+.2f} | {fmtp(p_att)} | "
                f"{np.mean(d_del):+.2f} | {fmtp(p_del)} |"
            )
            tests[f"{scen}_d{delay}"] = {
                "n_pairs": len(pairs), "pairs": pairs,
                "p_att": p_att, "p_delay": p_del,
            }

    table = "\n".join(lines)
    print(table)
    if args.markdown:
        Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown).write_text(table + "\n", encoding="utf-8")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(
                {"cells": payload, "paired": deltas, "tests": tests},
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
