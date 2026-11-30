#!/usr/bin/env bash
# One-command launcher for the live EVM demo (scripts/live_evm.py).
#
#   ./evm.sh              camera 0
#   ./evm.sh 2            camera 2
#   ./evm.sh clip.mp4     video file instead of the camera
#   ./evm.sh 0 --record evm.mp4   also save what is shown (e.g. for a README GIF)
#
# Works from any directory and needs no "source .venv/bin/activate": it calls the venv's
# Python directly, which keeps working even if the repo folder is moved or renamed.
# If the venv is missing or broken, it is rebuilt from requirements.txt (needs internet).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$REPO/.venv/bin/python"

if ! "$PY" -c "import cv2, mediapipe, matplotlib, scipy, PIL" 2>/dev/null; then
    echo ">> Środowisko .venv nie działa - tworzę je od nowa (kilka minut, potrzebny internet)..."
    python3 -m venv --clear "$REPO/.venv"
    "$PY" -m pip install --quiet --upgrade pip
    "$PY" -m pip install --quiet -r "$REPO/requirements.txt"
fi

exec "$PY" "$REPO/scripts/live_evm.py" --source "${1:-0}" "${@:2}"
