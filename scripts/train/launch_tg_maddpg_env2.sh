#!/usr/bin/env bash
# Launch T38 TG-MADDPG adapted (GAT + CNN-LSTM prediction + PPO, ENV-2 D0).
# This is a documented single-intersection adaptation, not the original 9-intersection code.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TAG="${1:-tg_maddpg_adapted_env2_d0_1m}"
CKPT="${2:-${ROOT}/checkpoints/methods/hybrid_cnn_lstm_ppo/hybrid_cnn_lstm_env2.pt}"
STEPS="${3:-1000000}"
OUT="${ROOT}/artifacts/methods/tg_maddpg_adapted/${TAG}"
mkdir -p "${OUT}" "${ROOT}/artifacts/methods/tg_maddpg_adapted"
[ -f "${CKPT}" ] || { echo "missing predictor ${CKPT}" >&2; exit 1; }

PREDICTOR="${CKPT}" \
PREDICTOR_TYPE=cnn_lstm \
OUT_DIR="${OUT}" \
RUN_ROOT="${ROOT}/artifacts/methods/tg_maddpg_adapted" \
BATCH_SIZE="${BATCH_SIZE:-64}" \
VF_COEF="${VF_COEF:-0.5}" \
"${ROOT}/scripts/train/launch_tdl_full.sh" train_four_345 gat "${STEPS}" 3 1 "${TAG}" 2048
