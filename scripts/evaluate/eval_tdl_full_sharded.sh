#!/usr/bin/env bash
# Deterministic tripinfo eval for a full TSC-DelayLight run, split into shards.
# Usage: scripts/evaluate/eval_tdl_full_sharded.sh <tag> [scenario] [episodes] [seed_start] [shards]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
"${ROOT}/scripts/ops/ensure_progress_window.sh" >/dev/null 2>&1 || true
TAG="${1:?tag required (artifacts/tscdl/<tag>/model)}"
SCENARIO="${2:-train_four_345}"
EPISODES="${3:-20}"
SEED_START="${4:-1001}"
SHARDS="${5:-4}"
PYTHON="${PYTHON:-python}"

: "${SUMO_HOME:?SUMO_HOME is not set; export it to your SUMO installation}"
export PYTHONPATH="${ROOT}/src:${ROOT}/projects/cotv/src:${SUMO_HOME}/tools:${PYTHONPATH:-}"
export PATH="${SUMO_HOME}/bin:${PATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

MODEL_DIR="${ROOT}/artifacts/tscdl/${TAG}/model"
MODEL="${MODEL_DIR}/final_model.zip"
VECNORM="${MODEL_DIR}/vec_normalize.pkl"
if [ ! -f "${MODEL}" ] || [ ! -f "${VECNORM}" ]; then
  echo "[eval] missing ${MODEL} or ${VECNORM}" >&2
  exit 2
fi

PER=$(( (EPISODES + SHARDS - 1) / SHARDS ))
PIDS=()
SUMMARIES=()
for i in $(seq 0 $((SHARDS - 1))); do
  START=$(( SEED_START + i * PER ))
  if [ "${START}" -ge $(( SEED_START + EPISODES )) ]; then break; fi
  N=$(( EPISODES - i * PER )); [ "${N}" -gt "${PER}" ] && N="${PER}"
  SHARD_TAG="${TAG}_eval_p${i}"
  SUMMARIES+=("${ROOT}/artifacts/tscdl/eval_full/${SHARD_TAG}/summary.json")
  (
    cd "${ROOT}"
    "${PYTHON}" src/RetroMend/tsc_delaylight/eval_full.py \
      --model "${MODEL}" --vecnorm "${VECNORM}" --scenario "${SCENARIO}" \
      --model_name etrans --refine 1 --episodes "${N}" --seed_start "${START}" \
      --tag "${SHARD_TAG}"
  ) >"${ROOT}/artifacts/tscdl/${SHARD_TAG}.log" 2>&1 &
  PIDS+=("$!")
done

for pid in "${PIDS[@]}"; do
  if ! wait "${pid}"; then
    echo "[eval] shard pid ${pid} failed" >&2
  fi
done

OUT_DIR="${ROOT}/results/${TAG}_eval"
mkdir -p "${OUT_DIR}"
"${PYTHON}" scripts/evaluate/merge_tdl_eval.py --inputs "${SUMMARIES[@]}" --out "${OUT_DIR}/summary.json"
echo "[eval] merged -> ${OUT_DIR}/summary.json"
