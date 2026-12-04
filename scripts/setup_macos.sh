#!/usr/bin/env bash
set -euo pipefail

# macOS setup script for AI Resume Intelligence Agent (Apple Silicon & Intel)
# Usage:
#   ./scripts/setup_macos.sh [--cpu-only] [--lan] [--network-dirs "/Volumes/HR/Resumes"] [--skip-frontend]

CPU_ONLY="false"
LAN_MODE="false"
NETWORK_DIRS=""
SKIP_FRONTEND="false"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu-only) CPU_ONLY="true"; shift ;;
    --lan) LAN_MODE="true"; shift ;;
    --network-dirs) NETWORK_DIRS="${2:-}"; shift 2 ;;
    --skip-frontend) SKIP_FRONTEND="true"; shift ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

echo "=== AI Resume Intelligence Agent - macOS Setup ==="

# 1. Detect Python >= 3.11 (supports Homebrew on Apple Silicon /opt/homebrew or Intel /usr/local)
PYTHON_BIN=""
for candidate in python3.12 python3.11 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" -c 'import sys; exit(0 if sys.version_info >= (3, 11) else 1)'; then
      PYTHON_BIN="$candidate"
      break
    fi
  fi
done

if [[ -z "$PYTHON_BIN" ]]; then
  echo "[ERROR] Python 3.11+ is required. Install via Homebrew: brew install python@3.12" >&2
  exit 1
fi
echo "[OK] Using Python: $($PYTHON_BIN --version)"

# 2. Report optional tools (never fail if absent)
for tool in brew node npm docker ollama tesseract psql; do
  if command -v "$tool" >/dev/null 2>&1; then
    echo "[OK] Optional tool found: $tool"
  else
    echo "[INFO] Optional tool absent: $tool"
  fi
done

# 3. Create .venv & install Python packages
if [[ ! -x ".venv/bin/python" ]]; then
  echo "[STEP] Creating .venv..."
  "$PYTHON_BIN" -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

# 4. Initialize .env only if missing
if [[ ! -f ".env" ]]; then
  cp .env.example .env
  SECRET="$(.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(48))')"
  .venv/bin/python - "$SECRET" "$CPU_ONLY" "$LAN_MODE" "$NETWORK_DIRS" <<'PYEOF'
import sys
from pathlib import Path

secret, cpu_only, lan_mode, net_dirs = sys.argv[1:5]
env_path = Path(".env")
text = env_path.read_text(encoding="utf-8")
lines = []
seen = set()
for line in text.splitlines():
    key = line.split("=", 1)[0].strip() if "=" in line else ""
    if key == "AUTH_SECRET_KEY":
        lines.append(f"AUTH_SECRET_KEY={secret}")
        seen.add(key)
    elif key == "FORCE_CPU" and cpu_only == "true":
        lines.append("FORCE_CPU=true")
        seen.add(key)
    elif key == "LAN_MODE" and lan_mode == "true":
        lines.append("LAN_MODE=true")
        seen.add(key)
    elif key == "NETWORK_RESUME_DIRS" and net_dirs:
        lines.append(f"NETWORK_RESUME_DIRS={net_dirs}")
        seen.add(key)
    else:
        lines.append(line)
if "AUTH_SECRET_KEY" not in seen:
    lines.append(f"AUTH_SECRET_KEY={secret}")
env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
PYEOF
  echo "[OK] Created .env with generated AUTH_SECRET_KEY."
else
  echo "[OK] Existing .env preserved."
fi

# 5. Run database migrations
echo "[STEP] Running Alembic database migrations..."
.venv/bin/python -m alembic upgrade head

# 6. Build React frontend
if [[ "$SKIP_FRONTEND" != "true" ]] && command -v npm >/dev/null 2>&1; then
  echo "[STEP] Installing and building React frontend..."
  (cd frontend && npm install && npm run build)
fi

# 7. Verify environment
echo "[STEP] Running installation verification..."
.venv/bin/python scripts/verify_install.py

echo ""
echo "Setup complete. Start the server with: ./scripts/start_local.sh"

