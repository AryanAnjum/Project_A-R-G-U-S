#!/usr/bin/env bash
# A.R.G.U.S. server on Linux: the counterpart of ARGUS.bat. Run setup_linux.sh once first.
#
#   ./run_argus.sh            start, and restart by itself if it crashes (Ctrl+C stops it)
#   ./run_argus.sh --once     start once (used by the auto-start service, which restarts it itself)
#
# Settings are the same ARGUS_* environment variables as on Windows, e.g.
#   ARGUS_PORT=8000 ARGUS_ADAPTER_PATH=/path/to/part_5_adapter ./run_argus.sh
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${ARGUS_VENV:-$ROOT/venv}"
PY="$VENV/bin/python"
ONCE=0
[ "${1:-}" = "--once" ] && { ONCE=1; shift; }

if [ ! -x "$PY" ]; then
    echo "No Python environment at $VENV. Run this once first:  bash setup_linux.sh"
    exit 1
fi

# faster-whisper (speech recognition) needs the CUDA libraries that PyTorch installed into the venv.
NV_LIBS="$(find "$VENV"/lib/python3*/site-packages/nvidia -maxdepth 2 -type d -name lib 2>/dev/null | paste -sd: -)"
[ -n "$NV_LIBS" ] && export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VIRTUAL_ENV="$VENV"
export PATH="$VENV/bin:$PATH"
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8   # Bangla text in the log

PORT="${ARGUS_PORT:-8000}"
if command -v ss >/dev/null && ss -ltn "sport = :$PORT" 2>/dev/null | grep -q LISTEN; then
    echo "Port $PORT is already in use: ARGUS (or the auto-start service) is probably running already."
    echo "Stop the service with:  systemctl --user stop argus      or pick another port: ARGUS_PORT=8001 ./run_argus.sh"
    exit 1
fi

echo "A.R.G.U.S. server, port $PORT. Dashboard: http://localhost:$PORT"
if command -v tailscale >/dev/null; then
    TS_IP="$(tailscale ip -4 2>/dev/null | head -1)"
    [ -n "$TS_IP" ] && echo "Phones on other networks: type $TS_IP in the app's server address (Tailscale on)."
fi

cd "$ROOT/src" || exit 1
if [ "$ONCE" = 1 ]; then
    exec "$PY" allnew.py "$@"
fi

trap 'echo; echo "Stopped."; exit 0' INT TERM
while true; do
    "$PY" allnew.py "$@"
    code=$?
    if [ "$code" = 0 ] || [ "$code" = 130 ]; then
        break
    fi
    echo "[$(date '+%H:%M:%S')] ARGUS stopped with exit code $code. Restarting in 5 seconds (Ctrl+C to quit)..."
    sleep 5
done
