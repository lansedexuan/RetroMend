#!/usr/bin/env bash
# Launch T37 Hybrid CNN-LSTM + PPO (ENV-2, D0) in its method-specific dirs.
# Usage: scripts/launch_hybrid_env2.sh [tag] [predictor_ckpt] [steps]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TAG="${1:-hybrid_env2_d0_1m}"
CKPT="${2:-${ROOT}/checkpoints/methods/hybrid_cnn_lstm_ppo/hybrid_cnn_lstm_env2.pt}"
STEPS="${3:-1000000}"
OUT="${ROOT}/artifacts/methods/hybrid_cnn_lstm_ppo/${TAG}"
mkdir -p "${OUT}" "${ROOT}/artifacts/methods/hybrid_cnn_lstm_ppo"

if [ ! -f "${CKPT}" ]; then
  echo "[hybrid] missing predictor ${CKPT}" >&2
  exit 1
fi

PREDICTOR="${CKPT}" \
PREDICTOR_TYPE=cnn_lstm \
OUT_DIR="${OUT}" \
RUN_ROOT="${ROOT}/artifacts/methods/hybrid_cnn_lstm_ppo" \
BATCH_SIZE="${BATCH_SIZE:-64}" \
VF_COEF="${VF_COEF:-0.5}" \
"${ROOT}/scripts/train/launch_tdl_full.sh" train_four_345 etrans "${STEPS}" 3 1 "${TAG}" 2048
