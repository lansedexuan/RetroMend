#!/usr/bin/env bash
# Open (or print) a terminal window running scripts/ops/progress.py --watch.
#
#   scripts/ops/open_progress_window.sh          # try to open a GUI terminal
#   scripts/ops/open_progress_window.sh --print  # print the command only
#
# Opt out with PROGRESS_WINDOW=0.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PROGRESS_PY:-python}"
[ -x "$PY" ] || PY="python"
CMD="cd '$ROOT' && exec '$PY' scripts/ops/progress.py --watch --max-finished 5"

if [ "${1:-}" = "--print" ]; then
  echo "$CMD"
  exit 0
fi

if pgrep -f "scripts/ops/progress.py --watch" >/dev/null 2>&1; then
  echo "[progress] already running; reuse the existing window"
  exit 0
fi
if [ "${PROGRESS_WINDOW:-1}" = "0" ]; then
  echo "[progress] PROGRESS_WINDOW=0; run manually: python scripts/ops/progress.py --watch"
  exit 0
fi

# The viewer auto-detects the newest active experiment, so one window can stay
# open across RL training, collection, predictor training and evaluation.
# Prefer a dedicated, maximized, focused GNOME window; the old generic
# "终端" window could end up hidden behind PyCharm.
if command -v gnome-terminal >/dev/null 2>&1; then
  exec gnome-terminal --window --maximize --title='TSC progress' \
    -- bash -lc "$CMD"
fi
for term in /usr/bin/x-terminal-emulator /usr/bin/gnome-terminal \
            /usr/bin/konsole /usr/bin/xfce4-terminal /usr/bin/xterm; do
  [ -x "$term" ] || continue
  case "$term" in
    *gnome-terminal*|*x-terminal-emulator*)
      exec "$term" -e bash -lc "$CMD" ;;
    *konsole*|*xterm*)
      exec "$term" -e bash -lc "$CMD" ;;
    *xfce4-terminal*)
      exec "$term" -x bash -lc "$CMD" ;;
  esac
done

echo "[progress] no terminal emulator found; run manually:"
echo "  python scripts/ops/progress.py --watch"
