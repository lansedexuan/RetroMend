#!/usr/bin/env python
"""Write a morning-readable summary of the continuation experiments."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _fmt(v, nd=3):
    if v is None:
        return "—"
    try:
        return f"{float(v):.{nd}f}"
    except Exception:
        return str(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/methods/continuation_summary.md")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    lines = [f"# Continuation experiment summary ({datetime.now():%Y-%m-%d %H:%M})", ""]

    # PressLight 2x2 (signal-only DQN)
    pl_path = root / "results/methods/presslight/T52_presslight_2x2_eval/summary.json"
    pl = _read_json(pl_path)
    lines += ["## PressLight 2×2 (DQN, signal-only; stale observations)", ""]
    if not pl:
        lines += [f"Missing `{pl_path}` (evaluation may have failed).", ""]
    else:
        lines += ["| D | AWT (s) | ATT (s) | arrived n | completion |", "|---:|---:|---:|---:|---:|"]
        by_delay = pl.get("by_delay") or {}
        for d in sorted(by_delay, key=lambda x: int(x)):
            row = by_delay[d]
            awt = (row.get("awt") or {}).get("mean")
            att = (row.get("att") or {}).get("mean")
            n = (row.get("n") or {}).get("mean")
            comp = (row.get("completion_rate") or {}).get("mean")
            lines.append(f"| {d} | {_fmt(awt)} | {_fmt(att)} | {_fmt(n, 1)} | {_fmt(comp, 2)} |")
        lines += [
            "",
            "Caveat: PressLight is signal-only (no CAV control) and the training reward stayed near the random-start level; treat it as a weak/reference baseline unless the evaluation shows otherwise.",
            "",
        ]

    # Hybrid / TG D0 evaluations (ENV-1/3)
    eval_paths = [
        ("Hybrid ENV-1", root / "results/methods/hybrid_cnn_lstm_ppo/hybrid_env1_d0_1m_eval/summary.json"),
        ("TG ENV-1", root / "results/methods/tg_maddpg_adapted/tg_maddpg_adapted_env1_d0_1m_eval/summary.json"),
        ("Hybrid ENV-3", root / "results/methods/hybrid_cnn_lstm_ppo/hybrid_env3_d0_1m_eval/summary.json"),
        ("TG ENV-3", root / "results/methods/tg_maddpg_adapted/tg_maddpg_adapted_env3_d0_1m_eval/summary.json"),
        ("Hybrid cologne1", root / "results/methods/hybrid_cnn_lstm_ppo/hybrid_cologne1_d0_1m_eval/summary.json"),
        ("TG cologne1", root / "results/methods/tg_maddpg_adapted/tg_maddpg_adapted_cologne1_d0_1m_eval/summary.json"),
        ("Hybrid ingolstadt1", root / "results/methods/hybrid_cnn_lstm_ppo/hybrid_ingolstadt1_d0_1m_eval/summary.json"),
        ("TG ingolstadt1", root / "results/methods/tg_maddpg_adapted/tg_maddpg_adapted_ingolstadt1_d0_1m_eval/summary.json"),
    ]
    lines += ["## Hybrid / TG-adapted, ENV-1 and ENV-3 (D0 + full delay sweep)", ""]
    for label, path in eval_paths:
        d = _read_json(path)
        lines += [f"### {label}", ""]
        if not d:
            lines += [f"Missing `{path.relative_to(root)}`.", ""]
            continue
        points = d.get("points")
        if points:
            lines += ["| D (s) | mode | waiting mean (s) | std | n | incomplete |", "|---:|---|---:|---:|---:|---:|"]
            for key, p in sorted(points.items(), key=lambda kv: (kv[1].get("delay_s", 0), str(kv[1].get("mode", "")))):
                lines.append(
                    f"| {p.get('delay_s', 0)} | {p.get('mode', '—')} | {_fmt(p.get('waiting_mean'))} | "
                    f"{_fmt(p.get('waiting_std'))} | {p.get('n', '—')} | {p.get('incomplete', '—')} |"
                )
        else:
            lines += [
                "| D (s) | waiting mean (s) | std | n | incomplete |",
                "|---:|---:|---:|---:|---:|",
                f"| 0 | {_fmt(d.get('waiting_mean'))} | {_fmt(d.get('waiting_std'))} | {d.get('n', '—')} | {d.get('incomplete', '—')} |",
            ]
        lines += [""]
    lines += ["Artifacts: `artifacts/methods/hybrid_cnn_lstm_ppo/`, `artifacts/methods/tg_maddpg_adapted/`, `results/methods/`.", ""]
    lines += ["Full log: `artifacts/methods/continuation.log`.", ""]

    out = root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
