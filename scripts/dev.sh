#!/usr/bin/env bash
# Start the ModelAtlas backend (FastAPI) and frontend (Vite) together.
# Usage: ./scripts/dev.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ ! -x .venv/bin/uvicorn ]]; then
  echo "backend venv missing. Run:" >&2
  echo "  uv venv .venv --python 3.12" >&2
  echo "  uv pip install --python .venv/bin/python -r backend/requirements.txt" >&2
  exit 1
fi

if [[ ! -d frontend/node_modules ]]; then
  echo "frontend dependencies missing. Run: (cd frontend && npm install)" >&2
  exit 1
fi

BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"
BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
  [[ -n "$BACKEND_PID" ]] && kill "$BACKEND_PID" 2>/dev/null || true
  [[ -n "$FRONTEND_PID" ]] && kill "$FRONTEND_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "ModelAtlas backend  -> http://127.0.0.1:${BACKEND_PORT}"
echo "ModelAtlas frontend -> http://localhost:${FRONTEND_PORT}"

.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port "$BACKEND_PORT" --reload &
BACKEND_PID=$!

# exec so $! is the Vite process itself and cleanup can stop it precisely.
(cd frontend && exec node node_modules/vite/bin/vite.js --port "$FRONTEND_PORT" --strictPort) &
FRONTEND_PID=$!

wait -n "$BACKEND_PID" "$FRONTEND_PID"
