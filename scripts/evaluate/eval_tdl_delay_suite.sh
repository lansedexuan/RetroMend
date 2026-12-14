#!/usr/bin/env bash
# Delay-robustness suite for a TSC-DelayLight policy, with a fixed SUMO seed.
#
# Usage: scripts/evaluate/eval_tdl_delay_suite.sh <model.zip> <vecnorm.pkl> <tag_prefix> [seed]
#
# Runs 5 routes x 4000 s per configuration:
#   D0, D20 no-fill, D20 action-conditioned fill, D20 repeat fill, D20 no-action
#   fill, D100 fill, and the fill/no-fill delay sweeps (5/10/15/40/60/80 s).
# The eval is SUMO-seeded after the TransSimHub --seed fix (2026-12-12).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
"${ROOT}/scripts/ops/ensure_progress_window.sh" >/dev/null 2>&1 || true
MODEL="$1"
VECNORM="$2"
PREFIX="$3"
SEED="${4:-1001}"
ROUTES="${ROUTES:-0 1 2 3 4}"
CPU_SET="${CPU_SET:-12-15}"
PY="${PY:-python}"
PRED="${PREDICTOR:-checkpoints/tdl_ga_acp_codehp_v1.pt}"
NOACT="${NOACTION_PREDICTOR:-checkpoints/tdl_ga_acp_noaction_codehp_v1.pt}"

: "${SUMO_HOME:?SUMO_HOME is not set; export it to your SUMO installation}"
export PYTHONPATH="${ROOT}/src:${ROOT}/projects/cotv/src:${SUMO_HOME}/tools:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
cd "${ROOT}"

run_one() {
  local tag="$1"; shift
  taskset -c "${CPU_SET}" timeout 900 "${PY}" \
    src/RetroMend/tsc_delaylight/eval_full.py \
    --model "${MODEL}" --vecnorm "${VECNORM}" \
    --scenario train_four_345 --model_name etrans --refine 0 \
    --num_seconds 4000 --episodes 1 --seed_start "${SEED}" \
    --tag "${tag}" "$@" > "/tmp/${tag}.log" 2>&1
}

suite() {
  local name="$1"; shift
  for R in ${ROUTES}; do
    (run_one "${PREFIX}_${name}_r${R}" --route "${R}.rou.xml" "$@") &
  done
  wait
  echo "[suite] ${PREFIX}_${name} done $(date +%H:%M:%S)"
}

suite d0 --delay 0
suite d20_nofill --delay 4
suite d20_fill --delay 4 --retromend_predictor "${PRED}"
suite d20_repeat --delay 4 --retromend_mode repeat
suite d20_noaction --delay 4 --retromend_predictor "${NOACT}"
suite d100_fill --delay 20 --retromend_predictor "${PRED}"
for D in 1 2 3 8 12 16; do
  suite "fill_d${D}" --delay "${D}" --retromend_predictor "${PRED}"
done
for D in 1 2 3 8; do
  suite "nofill_d${D}" --delay "${D}"
done
echo "[suite] ${PREFIX} ALL DONE $(date +%H:%M:%S)"
