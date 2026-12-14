#!/usr/bin/env bash
# Evaluate T37 Hybrid CNN-LSTM + PPO on ENV-2 D0 (5 routes x seeds 1001-1003).
# Usage: scripts/evaluate/eval_hybrid_env2.sh [tag] [out_dir]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TAG="${1:-hybrid_env2_d0_1m}"
OUT="${2:-${ROOT}/results/T37__hybrid_cnn_lstm_ppo__env2_d0__20261213}"
PY="${PY:-python}"
MODEL="${ROOT}/artifacts/methods/hybrid_cnn_lstm_ppo/${TAG}/model/final_model.zip"
VEC="${ROOT}/artifacts/methods/hybrid_cnn_lstm_ppo/${TAG}/model/vec_normalize.pkl"
PRED="${ROOT}/checkpoints/methods/hybrid_cnn_lstm_ppo/hybrid_cnn_lstm_env2.pt"
mkdir -p "${OUT}"
: "${SUMO_HOME:?SUMO_HOME is not set; export it to your SUMO installation}"
export PYTHONPATH="${ROOT}/src:${ROOT}/projects/cotv/src:${SUMO_HOME}/tools:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

[ -f "${MODEL}" ] || { echo "missing ${MODEL}" >&2; exit 1; }
[ -f "${PRED}" ] || { echo "missing ${PRED}" >&2; exit 1; }

for r in 0 1 2 3 4; do
  echo "[hybrid-eval] route ${r} $(date '+%T')"
  "${PY}" "${ROOT}/src/RetroMend/tsc_delaylight/eval_full.py" \
    --scenario train_four_345 --model "${MODEL}" --vecnorm "${VEC}" \
    --model_name etrans --refine 0 --statistic 1 \
    --route "${r}.rou.xml" --episodes 3 --seed_start 1001 \
    --tag "${TAG}_r${r}" --predictor "${PRED}" --predictor_type cnn_lstm \
    --out_dir "${OUT}/eval_r${r}"
done

"${PY}" - "${OUT}" <<'PY'
import json, statistics, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = []
for d in sorted(out.glob("eval_r*")):
    p = d / "summary.json"
    if not p.exists():
        continue
    data = json.loads(p.read_text())
    rows.extend(data.get("episodes", []))
wait = [float(r["waiting_time_mean"]) for r in rows]
wait_fn = [float(r["waiting_time_mean"]) for r in rows if not r.get("incomplete")]
summary = {
    "n": len(rows),
    "waiting_mean": statistics.mean(wait) if wait else None,
    "waiting_std": statistics.pstdev(wait) if len(wait) > 1 else 0.0,
    "waiting_mean_complete": statistics.mean(wait_fn) if wait_fn else None,
    "incomplete": sum(bool(r.get("incomplete")) for r in rows),
    "episodes": rows,
}
(out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2))
PY
