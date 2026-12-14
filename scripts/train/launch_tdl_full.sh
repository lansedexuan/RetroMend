#!/usr/bin/env bash
# Launch the full TSC-DelayLight baseline (tshub choose_next_phase) in a terminal.
# Usage: scripts/train/launch_tdl_full.sh [scenario] [model] [steps] [envs] [seed] [tag] [n_steps]
# Default is 2 envs after the 2026-12-11 hard freezes (seen at 3 and 8 envs).
# Example (paper-aligned E1: ETrans encoder, 1e6 steps, 2 envs, seed 1):
#   scripts/train/launch_tdl_full.sh train_four_345 etrans 1000000 2 1 \
#     tdl_full_train_four_345_etrans_1m
#
# Safety (2026-12-11 hard-freeze mitigation): training is pinned to CPU_SET
# (default 0-11, leaving 4 of 16 threads to the desktop), runs at nice 10, and
# a telemetry/guard sidecar (scripts/ops/tdl_guard.py) samples RAM/load/temps and
# kills the run before memory pressure can take down the whole machine.
# Override with CPU_SET=0-15 NICE_LEVEL=0 GUARD=0.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCENARIO="${1:-train_four_345}"
MODEL="${2:-etrans}"
STEPS="${3:-1000000}"
ENVS="${4:-2}"
SEED="${5:-1}"
TAG="${6:-tdl_full_${SCENARIO}_${MODEL}_${STEPS}}"
N_STEPS="${7:-2048}"
CPU_SET="${CPU_SET:-0-11}"
NICE_LEVEL="${NICE_LEVEL:-10}"
GUARD="${GUARD:-1}"
CHECKPOINT_FREQ="${CHECKPOINT_FREQ:-10000}"
ENV_START_DELAY="${ENV_START_DELAY:-1.0}"
VF_COEF="${VF_COEF:-1.0}"
BATCH_SIZE="${BATCH_SIZE:-256}"
DELAY="${DELAY:-0}"
PREDICTOR="${PREDICTOR:-}"
PREDICTOR_TYPE="${PREDICTOR_TYPE:-ga_acp}"
OUT_DIR="${OUT_DIR:-}"
RETROMEND_PREDICTOR="${RETROMEND_PREDICTOR:-${DELAY_FILL_PREDICTOR:-}}"
RETROMEND_MODE="${RETROMEND_MODE:-${DELAY_FILL_MODE:-gaacp}}"
PYTHON="${PYTHON:-python}"

: "${SUMO_HOME:?SUMO_HOME is not set; export it to your SUMO installation}"
export PYTHONPATH="${ROOT}/src:${ROOT}/projects/cotv/src:${SUMO_HOME}/tools:${PYTHONPATH:-}"
export PATH="${SUMO_HOME}/bin:${PATH}"
# Small transformer/MLP PPO updates on CPU: single-threaded BLAS avoids
# oversubscription (16 threads on tiny ops is slower and starves SUMO).
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
# Line-buffer stdout so artifacts/tscdl/*.log and the progress window update
# every iteration instead of every ~8 KB.
export PYTHONUNBUFFERED=1

cd "${ROOT}"
RUN_ROOT="${RUN_ROOT:-artifacts/tscdl}"
mkdir -p "${RUN_ROOT}"

LOG="${RUN_ROOT}/${TAG}.log"
PIDFILE="${RUN_ROOT}/${TAG}.pid"
GUARDFILE="${RUN_ROOT}/${TAG}.guard.jsonl"

if [ "${ENVS}" -gt 2 ]; then
  echo "[TDL] NOTE: ${ENVS} envs requested; safe default is 2 after the 2026-12-11 hard freezes (seen at 3 and 8 envs). Guard + CPU affinity + staggered startup are enabled."
fi

# Low priority + restricted CPU set so the desktop and the guard stay
# responsive even when all SUMO workers are busy.
RUNNER=(nice -n "${NICE_LEVEL}")
if command -v ionice >/dev/null 2>&1; then
  RUNNER=(ionice -c2 -n7 "${RUNNER[@]}")
fi
if command -v taskset >/dev/null 2>&1 && [ -n "${CPU_SET}" ]; then
  RUNNER=(taskset -c "${CPU_SET}" "${RUNNER[@]}")
fi

# Detached training: closing the terminal/progress window must not kill the
# run (same detached pattern as the other launchers).
nohup "${RUNNER[@]}" "${PYTHON}" src/RetroMend/tsc_delaylight/train_full.py \
  --scenario "${SCENARIO}" \
  --model "${MODEL}" \
  --total_timesteps "${STEPS}" \
  --num_envs "${ENVS}" \
  --vec_env subproc \
  --n_steps "${N_STEPS}" \
  --batch_size "${BATCH_SIZE}" \
  --env_start_delay "${ENV_START_DELAY}" \
  --delay "${DELAY}" \
  --predictor "${PREDICTOR}" \
  --predictor_type "${PREDICTOR_TYPE}" \
  ${OUT_DIR:+--out_dir "${OUT_DIR}"} \
  --retromend_predictor "${RETROMEND_PREDICTOR}" \
  --retromend_mode "${RETROMEND_MODE}" \
  --vf_coef "${VF_COEF}" \
  --eval_freq 0 \
  --checkpoint_freq "${CHECKPOINT_FREQ}" \
  --seed "${SEED}" \
  --tag "${TAG}" > "${LOG}" 2>&1 &
PID=$!
echo "${PID}" > "${PIDFILE}"
echo "[TDL] launched pid=${PID} log=${LOG} cpu=${CPU_SET} nice=${NICE_LEVEL}"

# Telemetry/guard sidecar: JSONL sample stream, fsynced, survives hard resets.
if [ "${GUARD}" = "1" ]; then
  nohup "${PYTHON}" "${ROOT}/scripts/ops/tdl_guard.py" \
    --pid "${PID}" --log "${GUARDFILE}" --train-log "${LOG}" \
    --interval 5 >/dev/null 2>&1 &
  GUARDPID=$!
  echo "${GUARDPID}" > "${RUN_ROOT}/${TAG}.guard.pid"
  echo "[TDL] guard pid=${GUARDPID} log=${GUARDFILE}"
fi

# One reusable progress window per run; idempotent (scripts/ops/ensure_progress_window.sh).
"${ROOT}/scripts/ops/ensure_progress_window.sh" >/dev/null 2>&1 || true
