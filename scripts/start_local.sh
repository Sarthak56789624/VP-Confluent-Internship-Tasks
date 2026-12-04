#!/usr/bin/env bash
set -euo pipefail

# Cross-platform macOS/Linux server launcher (local or LAN mode)
# Usage:
#   ./scripts/start_local.sh [--lan] [--cpu-only] [--port 8000] [--workers 1]

LAN="false"
CPU_ONLY="false"
PORT="8000"
WORKERS="1"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --lan) LAN="true"; shift ;;
    --cpu-only) CPU_ONLY="true"; shift ;;
    --port) PORT="${2:-8000}"; shift 2 ;;
    --workers) WORKERS="${2:-1}"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

if [[ ! -x ".venv/bin/python" ]]; then
  echo "[ERROR] .venv not found. Run ./scripts/setup_linux.sh or ./scripts/setup_macos.sh first." >&2
  exit 1
fi

if [[ "$CPU_ONLY" == "true" ]]; then
  export FORCE_CPU="true"
fi

BIND_HOST="127.0.0.1"
if [[ "$LAN" == "true" || "${LAN_MODE:-false}" == "true" ]]; then
  export LAN_MODE="true"
  BIND_HOST="0.0.0.0"
fi

echo "[STEP] Ensuring database schema is up to date..."
.venv/bin/python -m alembic upgrade head

echo "[START] Listening on http://${BIND_HOST}:${PORT} (workers=${WORKERS})"
exec .venv/bin/python -m uvicorn backend.main:app --host "$BIND_HOST" --port "$PORT" --workers "$WORKERS"

