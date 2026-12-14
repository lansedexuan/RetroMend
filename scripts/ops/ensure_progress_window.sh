#!/usr/bin/env bash
# Ensure exactly one live progress window exists for the current experiment.
# Safe to call before every training/evaluation launch; idempotent.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
mkdir -p artifacts

if [ "${PROGRESS_WINDOW:-1}" = "0" ]; then
  echo "[progress] disabled by PROGRESS_WINDOW=0"
  exit 0
fi
if pgrep -f "[s]cripts/ops/progress.py --watch" >/dev/null 2>&1; then
  # A live watch process can be orphaned behind a closed/hidden terminal.
  # If the dedicated window title is absent, restart it so the user can see it.
  if command -v xwininfo >/dev/null 2>&1 && [ -n "${DISPLAY:-}" ] \
     && ! xwininfo -root -tree 2>/dev/null | grep -q '"TSC progress"'; then
    echo "[progress] watch exists but no visible 'TSC progress' window; restarting"
    pkill -f "[s]cripts/ops/progress.py --watch" 2>/dev/null || true
    sleep 1
  else
    echo "[progress] already running; reuse existing window"
    exit 0
  fi
fi

nohup setsid "${ROOT}/scripts/ops/open_progress_window.sh" \
  > "${ROOT}/artifacts/progress_window.log" 2>&1 < /dev/null &
echo "[progress] launched; log=artifacts/progress_window.log"
