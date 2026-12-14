#!/usr/bin/env bash
# Evaluate T38 TG-MADDPG adapted on ENV-2 D0 (5 routes x seeds 1001-1003).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TAG="${1:-tg_maddpg_adapted_env2_d0_1m}"
OUT="${2:-${ROOT}/results/T38__tg_maddpg_adapted__env2_d0__20261213}"
PY="${PY:-python}"
BASE="${ROOT}/artifacts/methods/tg_maddpg_adapted/${TAG}"
MODEL="${BASE}/model/final_model.zip"
VEC="${BASE}/model/vec_normalize.pkl"
PRED="${ROOT}/checkpoints/methods/hybrid_cnn_lstm_ppo/hybrid_cnn_lstm_env2.pt"
mkdir -p "${OUT}"
: "${SUMO_HOME:?SUMO_HOME is not set; export it to your SUMO installation}"
export PYTHONPATH="${ROOT}/src:${ROOT}/projects/cotv/src:${SUMO_HOME}/tools:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
[ -f "${MODEL}" ] || { echo "missing ${MODEL}" >&2; exit 1; }

for r in 0 1 2 3 4; do
  echo "[tg-eval] route ${r} $(date '+%T')"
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
out=Path(sys.argv[1]); rows=[]
for d in sorted(out.glob("eval_r*")):
    p=d/"summary.json"
    if p.exists(): rows.extend(json.loads(p.read_text()).get("episodes", []))
wait=[float(r["waiting_time_mean"]) for r in rows]
wait_fn=[float(r["waiting_time_mean"]) for r in rows if not r.get("incomplete")]
summary={"n":len(rows),"waiting_mean":statistics.mean(wait) if wait else None,
         "waiting_std":statistics.pstdev(wait) if len(wait)>1 else 0.0,
         "waiting_mean_complete":statistics.mean(wait_fn) if wait_fn else None,
         "incomplete":sum(bool(r.get("incomplete")) for r in rows),"episodes":rows}
(out/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
print(json.dumps({k:v for k,v in summary.items() if k!="episodes"},indent=2))
PY
