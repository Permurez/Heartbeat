#!/usr/bin/env bash
# One-command launcher for the EVM demo of the back / side of the head (scripts/live_evm_head.py).
#
#   ./evm_head.sh                    camera 0, back of the head (mark the head with the mouse)
#   ./evm_head.sh 0 bok              camera 0, side of the head
#   ./evm_head.sh clip.mp4 tyl       video file instead of the camera
#   ./evm_head.sh clip.mp4 tyl --record evm.mp4 --summary evm.png   also save what is shown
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

exec "$PY" "$REPO/scripts/live_evm_head.py" --source "${1:-0}" --view "${2:-tyl}" "${@:3}"
