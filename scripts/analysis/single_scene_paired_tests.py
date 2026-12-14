#!/usr/bin/env python3
"""Paired statistical tests for the single-intersection RetroMend results.

Pairs each RetroMend ``clipgreen`` episode with the no-fill / repeat baseline run
that used the same scene, SUMO seed and route (and policy seed where the
baseline exists for that training seed).  Reports Wilcoxon signed-rank tests,
effect sizes, bootstrap CIs and Holm-adjusted p-values.

Outputs:
  results/methods/stats/single_scene_paired_tests.json
  results/methods/stats/single_scene_paired_tests.md
"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "artifacts" / "tscdl" / "eval_full"
CLIP = ROOT / "results/methods/tsc_delaylight_delayfill/clipped_rerun_clipgreen_summary.json"
OUT_DIR = ROOT / "results/methods/stats"

SCENES = ["ENV-1", "ENV-2", "ENV-3", "cologne1", "ingolstadt1"]
MODES = ["nofill", "repeat"]
DELAYS = [10, 20, 40, 60, 80, 100]

TAG_TO_SCENE = {
    "tdl_env1_three_1m": ("ENV-1", "s1"),
    "tdl_env1_three_1m_s2": ("ENV-1", "s2"),
    "tdl_env1_three_1m_s3": ("ENV-1", "s3"),
    "tdl_env3_six_1m": ("ENV-3", "s1"),
    "tdl_env3_six_1m_s2": ("ENV-3", "s2"),
    "tdl_env3_six_1m_s3": ("ENV-3", "s3"),
    "tdl_e1_codehp_1m_v1": ("ENV-2", "s1"),
    "tdl_cologne1_d0_1m": ("cologne1", "s1"),
    "tdl_ingolstadt1_d0_1m": ("ingolstadt1", "s1"),
}

# Canonical baseline directory names (final values used in docs/39).
PAT_ENV = re.compile(
    r"^s(?P<seed>\d+)_(?P<tag>tdl_env[13]_(?:three|six)_1m(?:_s[23])?)"
    r"_d(?P<frame>\d+)_(?P<mode>nofill|repeat)_r(?P<route>\d+)$"
)
PAT_INTER = re.compile(
    r"^intermediate_(?P<tag>tdl_env[13]_(?:three|six)_1m"
    r"|tdl_e1_codehp_1m_v1|tdl_cologne1_d0_1m|tdl_ingolstadt1_d0_1m)"
    r"_d(?P<frame>\d+)_(?P<mode>nofill|repeat)_s(?P<seed>\d+)_r(?P<route>\d+)$"
)
PAT_REAL = re.compile(
    r"^s(?P<seed>\d+)_(?P<tag>tdl_cologne1_d0_1m|tdl_ingolstadt1_d0_1m)"
    r"_d(?P<frame>\d+)_(?P<mode>nofill|repeat)$"
)
# Real-scene repeat runs use a different order and encode *frames*:
# ``tdl_cologne1_d0_1m_repeat_d4_s1001`` = 4 frames = D20.
PAT_REAL_REPEAT = re.compile(
    r"^tdl_(?P<tag>cologne1_d0_1m|ingolstadt1_d0_1m)"
    r"_repeat_d(?P<frame>\d+)_s(?P<seed>\d+)$"
)
# ENV-2 legacy main-point runs: s1/s1002/s1003, either d20_<mode>_rN or
# <mode>_d100_rN.
PAT_ENV2 = re.compile(
    r"^s(?P<seed>1|1002|1003)"
    r"(?:_d(?P<frame_a>\d+)_(?P<mode_a>nofill|repeat)"
    r"|_(?P<mode_b>nofill|repeat)_d(?P<frame_b>\d+))_r(?P<route>\d+)$"
)


def _seed_num(value: str) -> int:
    value = str(value)
    return 1001 if value == "s1" else int(value)


def load_clip() -> dict[tuple, dict]:
    rows = json.loads(CLIP.read_text(encoding="utf-8"))
    out: dict[tuple, dict] = {}
    for r in rows:
        key = (
            r["scene"],
            r["policy_seed"],
            int(r["delay_s"]),
            int(r["sumo_seed"]),
            int(r["route"]),
        )
        out[key] = r
    return out


def load_baselines() -> dict[tuple, dict]:
    """(scene, policy_seed, delay_s, seed, route) -> episode row."""
    out: dict[tuple, dict] = {}
    for d in sorted(glob.glob(str(RAW / "*"))):
        name = Path(d).name
        if "invalid" in name:
            continue
        m3 = PAT_REAL_REPEAT.match(name)
        m = PAT_ENV.match(name) or PAT_INTER.match(name) or PAT_REAL.match(name)
        scene = policy = delay_s = seed = route = mode = None
        if m3:
            tag = m3.group("tag")
            scene = "cologne1" if tag.startswith("cologne1") else "ingolstadt1"
            policy = "s1"
            delay_s = int(m3.group("frame")) * 5
            seed = int(m3.group("seed"))
            route = 0
            mode = "repeat"
        elif m:
            tag = m.group("tag")
            scene, policy = TAG_TO_SCENE[tag]
            # Two naming conventions coexist: the main D20/D100 baseline
            # directories encode delay in seconds (``..._d20_nofill`` =
            # D=20 s), while the intermediate sweep encodes frames
            # (``..._d8_...`` = 8 frames = 40 s).
            scale = 5 if name.startswith("intermediate_") else 1
            delay_s = int(m.group("frame")) * scale
            seed = int(m.group("seed"))
            route = int(m.groupdict().get("route") or 0)
            mode = m.group("mode")
        else:
            m2 = PAT_ENV2.match(name)
            if not m2:
                continue
            if m2.group("frame_a") is not None:
                frame = int(m2.group("frame_a"))
                mode = m2.group("mode_a")
            else:
                frame = int(m2.group("frame_b"))
                mode = m2.group("mode_b")
            scene, policy = TAG_TO_SCENE["tdl_e1_codehp_1m_v1"]
            # Legacy ENV-2 main-point dirs encode delay in seconds.
            delay_s = frame
            seed = _seed_num(m2.group("seed"))
            route = int(m2.group("route"))
        p = Path(d) / "summary.json"
        if not p.exists():
            continue
        payload = json.loads(p.read_text(encoding="utf-8"))
        for e in payload.get("episodes", []):
            s = int(e.get("seed", seed))
            key = (scene, policy, delay_s, s, route, mode)
            # Legacy ENV-2 baseline summaries do not carry expected_vehicles.
            exp = e.get("expected_vehicles")
            ins = e.get("inserted")
            arr = e.get("arrived")
            severe = None
            if exp and ins is not None and arr is not None:
                severe = (ins / exp < 0.95) or (arr / max(ins, 1) < 0.90)
            out[key] = {
                "waiting": e.get("waiting_time_mean"),
                "incomplete": bool(e.get("incomplete", False)),
                "severe": severe,
                "inserted": ins,
                "arrived": arr,
                "expected": exp,
            }
    return out


def holm(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(n)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (n - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj.tolist()


def paired_stats(retromend: list[float], base: list[float], base_meta: list[dict],
                 routes: list[int] | None = None) -> dict:
    a = np.asarray(retromend, dtype=float)
    b = np.asarray(base, dtype=float)
    diff = a - b
    n = len(diff)
    out = {
        "n": n,
        "retromend_mean": float(a.mean()),
        "base_mean": float(b.mean()),
        "retromend_median": float(np.median(a)),
        "base_median": float(np.median(b)),
        "mean_diff": float(diff.mean()),
        "median_diff": float(np.median(diff)),
        "pct_reduction": float((b.mean() - a.mean()) / b.mean() * 100.0)
        if b.mean() != 0 else None,
        "retromend_incomplete": int(sum(1 for r in base_meta if r.get("retromend_incomplete"))),
        "base_incomplete": int(sum(1 for r in base_meta if r.get("base_incomplete"))),
        "retromend_severe": int(sum(1 for r in base_meta if r.get("retromend_severe"))),
        "base_severe": int(sum(1 for r in base_meta if r.get("base_severe"))),
    }
    if n < 2:
        out.update({"p_two_sided": None, "p_less": None, "effect_r": None,
                    "cohen_dz": None, "ci95_low": None, "ci95_high": None})
        return out
    if np.allclose(diff, 0.0):
        out.update({"p_two_sided": 1.0, "p_less": 1.0, "effect_r": 0.0,
                    "cohen_dz": 0.0, "ci95_low": 0.0, "ci95_high": 0.0})
        return out
    try:
        w = wilcoxon(diff, zero_method="wilcox", alternative="two-sided",
                     correction=False, method="auto")
        wl = wilcoxon(diff, zero_method="wilcox", alternative="less",
                      correction=False, method="auto")
        out["p_two_sided"] = float(w.pvalue)
        out["p_less"] = float(wl.pvalue)
        out["wilcoxon_stat"] = float(w.statistic)
    except ValueError as exc:
        out["p_two_sided"] = None
        out["p_less"] = None
        out["wilcoxon_error"] = str(exc)
    # Paired rank-biserial correlation from the signed ranks.
    nz = diff[~np.isclose(diff, 0.0)]
    if len(nz):
        ranks = np.argsort(np.argsort(np.abs(nz))) + 1.0  # average ties not critical here
        pos = ranks[nz > 0].sum()
        neg = ranks[nz < 0].sum()
        out["effect_r"] = float((pos - neg) / ranks.sum())
    else:
        out["effect_r"] = 0.0
    sd = diff.std(ddof=1)
    out["cohen_dz"] = float(diff.mean() / sd) if sd > 0 else None
    # Percentile bootstrap CI of the paired mean difference.
    rng = np.random.default_rng(20261214)
    boots = []
    for _ in range(10000):
        idx = rng.integers(0, n, n)
        boots.append(diff[idx].mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    out["ci95_low"] = float(lo)
    out["ci95_high"] = float(hi)
    # Route-cluster bootstrap: routes (demand patterns) are the sampling unit,
    # episodes within a route share demand and are therefore not independent.
    if routes is not None and len(set(routes)) > 1:
        route_arr = np.asarray(routes)
        uniq = np.unique(route_arr)
        cluster_boots = []
        for _ in range(10000):
            chosen = rng.choice(uniq, size=len(uniq), replace=True)
            vals = np.concatenate([diff[route_arr == c] for c in chosen])
            cluster_boots.append(vals.mean())
        clo, chi = np.percentile(cluster_boots, [2.5, 97.5])
        out["ci95_route_cluster_low"] = float(clo)
        out["ci95_route_cluster_high"] = float(chi)
        out["n_routes"] = int(len(uniq))
    return out


def main() -> int:
    clip = load_clip()
    base = load_baselines()
    results: list[dict] = []
    skipped: list[dict] = []
    for scene in SCENES:
        for delay_s in DELAYS:
            for mode in MODES:
                keys = [k for k in clip if k[0] == scene and k[2] == delay_s]
                keys.sort()
                pa, pb, meta, proutes = [], [], [], []
                for k in keys:
                    scene_, policy, ds, seed, route = k
                    retromend = clip[k]
                    bkey = (scene, policy, delay_s, seed, route, mode)
                    b = base.get(bkey)
                    if not b or b.get("waiting") is None:
                        skipped.append({"scene": scene, "delay_s": delay_s,
                                        "mode": mode, "policy_seed": policy,
                                        "seed": seed, "route": route})
                        continue
                    pa.append(float(retromend["waiting"]))
                    pb.append(float(b["waiting"]))
                    proutes.append(route)
                    meta.append({
                        "retromend_incomplete": bool(retromend.get("incomplete")),
                        "retromend_severe": bool(retromend.get("severe")),
                        "base_incomplete": bool(b.get("incomplete")),
                        "base_severe": bool(b.get("severe")),
                    })
                if not pa:
                    continue
                st = paired_stats(pa, pb, meta, proutes)
                st.update({"scene": scene, "delay_s": delay_s, "mode": mode,
                           "caution": None})
                if st["n"] < 15 and scene in ("ENV-1", "ENV-2", "ENV-3"):
                    st["caution"] = "n<15 (seed1 curve or missing baseline cells)"
                results.append(st)

    # Holm correction across the primary no-fill headline tests (D20/D100).
    primary = [r for r in results if r["mode"] == "nofill"
               and r["delay_s"] in (20, 100) and r.get("p_two_sided") is not None]
    adj = holm([r["p_two_sided"] for r in primary])
    for r, p in zip(primary, adj):
        r["p_holm_nofill_headline"] = p

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "single_scene_paired_tests.json").write_text(
        json.dumps({"results": results, "skipped_pairs": skipped}, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Single-intersection paired statistical tests",
        "",
        "> Generated by `scripts/analysis/single_scene_paired_tests.py`. Pairing: same scene,",
        "> policy seed (where available), SUMO seed and route; RetroMend = `clipgreen`",
        "> rerun, baseline = final no-fill/repeat run used in `docs/39`.",
        "> `p` is two-sided Wilcoxon signed-rank; `p_less` is the one-sided",
        "> hypothesis RetroMend < baseline. `r` is paired rank-biserial; `dz` is Cohen's dz.",
        "> CI is a 10k percentile bootstrap of the paired mean difference (RetroMend-baseline).",
        "",
        "## Headline (D20/D100, no-fill)",
        "",
        "| Scene | D (s) | n | RetroMend mean | no-fill mean | mean diff [95% CI] | route-cluster 95% CI | median diff | reduction | p (2-sided) | p_less | Holm | r | dz |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in primary:
        if "ci95_route_cluster_low" in r:
            cluster = (f"[{r['ci95_route_cluster_low']:+.2f}, "
                       f"{r['ci95_route_cluster_high']:+.2f}]")
        else:
            cluster = "—"
        lines.append(
            f"| {r['scene']} | {r['delay_s']} | {r['n']} | {r['retromend_mean']:.2f} | "
            f"{r['base_mean']:.2f} | {r['mean_diff']:+.2f} "
            f"[{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] | "
            f"{cluster} | "
            f"{r['median_diff']:+.2f} | {r['pct_reduction']:+.1f}% | "
            f"{r['p_two_sided']:.2e} | {r['p_less']:.2e} | "
            f"{r.get('p_holm_nofill_headline', float('nan')):.2e} | "
            f"{r['effect_r']:+.2f} | {r['cohen_dz']:+.2f} |"
        )
    lines += [
        "",
        "## Full curve (all delays; no-fill and repeat)",
        "",
        "| Scene | D (s) | baseline | n | RetroMend mean | base mean | mean diff | reduction | p (2-sided) | r | dz |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        p = r.get("p_two_sided")
        p_txt = "n/a" if p is None else f"{p:.2e}"
        lines.append(
            f"| {r['scene']} | {r['delay_s']} | {r['mode']} | {r['n']} | "
            f"{r['retromend_mean']:.2f} | {r['base_mean']:.2f} | "
            f"{r['mean_diff']:+.2f} | {r['pct_reduction']:+.1f}% | {p_txt} | "
            f"{r['effect_r'] if r['effect_r'] is not None else float('nan'):+.2f} | "
            f"{r['cohen_dz'] if r['cohen_dz'] is not None else float('nan'):+.2f} |"
        )
    lines += [
        "",
        "## Notes",
        "",
        "- ENV-1/ENV-3 D20/D100 are pooled over 3 policy seeds; their intermediate",
        "  points and all real-scene points use the seed-1 policy only.",
        "- ENV-2 baseline runs use the legacy `s1/s1002/s1003` naming; these are the",
        "  final no-fill/repeat runs behind `docs/39` (15 episodes per cell).",
        "- Holm adjustment is applied only to the 10 primary no-fill D20/D100 tests.",
        "- Effect sizes: |r|≈0.1 small, 0.3 medium, 0.5 large; dz≈0.2/0.5/0.8.",
        "",
        f"Skipped pairs (no matching baseline): {len(skipped)}",
    ]
    (OUT_DIR / "single_scene_paired_tests.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"results: {len(results)}; skipped pairs: {len(skipped)}")
    print(f"wrote {OUT_DIR/'single_scene_paired_tests.json'}")
    print(f"wrote {OUT_DIR/'single_scene_paired_tests.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
