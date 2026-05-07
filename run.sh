#!/usr/bin/env bash
# One-shot launcher for the cable inspection demo.
#
# Steps:
#   1. (optional) train weights if missing
#   2. start FastAPI backend on :8000
#   3. start Vite frontend dev server on :5173
#
# Trapping SIGINT cleanly stops both processes.

set -e

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PY="${PY:-/home/zyc/miniconda3/envs/cable/bin/python}"

WEIGHTS="$ROOT/weights"
mkdir -p "$WEIGHTS"

if [ ! -f "$WEIGHTS/diameter_net.pt" ] || [ ! -f "$WEIGHTS/multitask_net.pt" ] || [ ! -f "$WEIGHTS/ocr_crnn.pt" ]; then
  echo "[run] training missing weights..."
  PYTHONUNBUFFERED=1 "$PY" -m cable_system.training.train_all \
    --diameter-steps 800 --multitask-steps 350 --ocr-steps 1500
fi

echo "[run] starting FastAPI on :8000"
PYTHONUNBUFFERED=1 "$PY" -m uvicorn cable_system.api.main:app --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

cleanup() {
  echo "[run] shutting down (pid=$BACKEND_PID, $FRONTEND_PID)"
  kill "$BACKEND_PID" 2>/dev/null || true
  if [ -n "${FRONTEND_PID:-}" ]; then
    kill "$FRONTEND_PID" 2>/dev/null || true
  fi
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[run] starting Vite frontend on :5173"
(cd frontend && npm run dev -- --host 0.0.0.0) &
FRONTEND_PID=$!

echo
echo "================================================================"
echo " Open http://localhost:5173 in your browser."
echo " Backend:  http://localhost:8000"
echo " Press Ctrl-C to stop."
echo "================================================================"
echo
wait
