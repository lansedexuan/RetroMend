#!/usr/bin/env bash
# Stage C evaluation: CoTV 1x6 / Dublin RetroMend fill at D20/D100.
# Same checkpoints and evaluation seeds (1001-1003) as the Stage B stale suite,
# so fill vs no-fill is paired.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
exec 9>"${ROOT}/artifacts/methods/cotv/.retromend_fill.lock"
flock -n 9 || { echo "[cotv-RetroMend] another fill evaluator is running; exit"; exit 3; }
PY="${PY:-python}"
OUT="${COTV_RETROMEND_FILL_DIR:-${ROOT}/artifacts/methods/cotv/RetroMend_fill}"
PRED="${COTV_RETROMEND_PRED_DIR:-${ROOT}/checkpoints/methods/cotv_RetroMend}"
mkdir -p "${OUT}"
export USE_ITS=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

scripts/ops/ensure_progress_window.sh || true

run_one() {
  local scen="$1" ckpt="$2" pseed="$3" dsteps="$4"
  local d="$OUT/${scen}_d${dsteps}_ps${pseed}"
  local tl="$PRED/${scen}_d${dsteps}_tl.pt"
  local cav="$PRED/${scen}_d${dsteps}_cav.pt"
  if [ ! -f "$tl" ] || [ ! -f "$cav" ]; then
    echo "[cotv-RetroMend] MISSING predictor for ${scen} d=${dsteps}: $tl / $cav"
    return 1
  fi
  mkdir -p "$d"
  echo "[cotv-RetroMend] ${scen} d=${dsteps} policy_seed=${pseed} $(date '+%T')"
  "$PY" scripts/evaluate/evaluate.py \
    --checkpoint "$ckpt" --scenario "$scen" \
    --episodes 3 --seed-start 1001 --no-ttc \
    --delay-steps "$dsteps" \
    --tl-predictor "$tl" --cav-predictor "$cav" \
    --output-dir "$d" > "$d/eval.log" 2>&1 || true
}

declare -A CK1 CK2
CK1[42]="artifacts/runs/E00__CoTV_grid_16__none__hna__s42__20261208-174055/checkpoint"
CK1[43]="artifacts/runs/E00__CoTV_grid_16__none__hna__s43__20261208-180234/checkpoint"
CK1[44]="artifacts/runs/E00__CoTV_grid_16__none__hna__s44__20261208-182737/checkpoint"
CK2[42]="artifacts/runs/E00__CoTV_Dublin__none__hna__s42__20261208-190327/checkpoint"
CK2[43]="artifacts/runs/E00__CoTV_Dublin__none__hna__s43__20261208-193038/checkpoint"
CK2[44]="artifacts/runs/E00__CoTV_Dublin__none__hna__s44__20261208-200303/checkpoint"

for d in 20 100; do
  for ps in 42 43 44; do
    run_one CoTV_grid_16 "${CK1[$ps]}" "$ps" "$d"
    run_one CoTV_Dublin "${CK2[$ps]}" "$ps" "$d"
  done
done

"$PY" - "$OUT" <<'PY'
import json, sys
from pathlib import Path

out = Path(sys.argv[1])
rows = []
for d in sorted(out.glob("*_d*_ps*")):
    p = d / "eval_summary.json"
    if not p.exists():
        continue
    s = json.loads(p.read_text())
    rows.append({
        "dir": d.name,
        "scenario": s.get("scenario"),
        "delay_steps": s.get("delay_steps"),
        "policy_seed": d.name.split("_ps")[-1],
        "fill_mode": s.get("fill_mode"),
        "aggregate": s.get("aggregate", {}),
        "per_episode": s.get("per_episode", []),
    })
(out / "summary.json").write_text(
    json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(f"[cotv-RetroMend] {len(rows)} runs -> {out / 'summary.json'}")
PY

echo "[cotv-RetroMend] ALL DONE $(date '+%F %T')"
