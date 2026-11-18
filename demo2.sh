#!/usr/bin/env bash
# One-command launcher for the live rPPG demo (scripts/live_demo2.py).
#
#   ./demo2.sh              camera 0
#   ./demo2.sh 2            camera 2
#   ./demo2.sh clip.mp4     video file instead of the camera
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

exec "$PY" "$REPO/scripts/live_demo2.py" --source "${1:-0}"
