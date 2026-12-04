# Deployment and Operations Guide

This guide covers installation, configuration, CPU fallback, network storage, local/LAN access, Docker Compose, backups, upgrades, multi-server scaling, health checks, and troubleshooting across **Windows**, **macOS**, and **Linux**.

No minimum resume count or dedicated GPU is assumed: small collections run cleanly on a laptop CPU with SQLite, while large enterprise archives scale to PostgreSQL + `pgvector` across multiple worker nodes.

---

## 1. Supported Operating Systems & Dependencies

| Component | Required / Optional | Notes |
|---|---|---|
| Python 3.11+ | Required (native install) | Tested on Python 3.11 and 3.12 (Windows, macOS Intel/Apple Silicon, Linux x86_64/ARM64) |
| Node.js 18+ & npm | Optional (built-in UI dev/build) | Needed only to build `frontend/` locally; prebuilt inside Docker frontend image |
| Docker & Docker Compose | Optional | Recommended for PostgreSQL + `pgvector` and single-command containerized stacks |
| PostgreSQL 16 + `pgvector` | Optional (SQLite default locally) | Recommended for production, multi-user concurrency, and large semantic vector indexes |
| Ollama | Optional | Local LLM runtime (`OLLAMA_BASE_URL=http://localhost:11434`); heuristic/rule fallback works offline without it |
| `sentence-transformers` / PyTorch | Optional | Local neural embeddings; deterministic hashing vector fallback runs on any CPU without PyTorch |
| Tesseract OCR | Optional | Used for scanned image PDFs when selectable text is absent |

Run the built-in dependency, database, AI runtime, and hardware verifier at any time:

```bash
python scripts/verify_install.py
python scripts/verify_install.py --json
```

---

## 2. Native OS Installation

### Windows (PowerShell)

```powershell
# Standard install (auto-detects GPU if present, otherwise falls back to CPU)
.\scripts\setup_windows.ps1

# CPU-only workstation with network shared folder and LAN hosting
.\scripts\setup_windows.ps1 -CpuOnly -LanMode -NetworkResumeDirs "\\fileserver\HR\Resumes;E:\ArchiveCVs"

# Start API server (localhost only)
.\scripts\start_local.ps1

# Start API server accessible on your local network
.\scripts\start_local.ps1 -Lan -Port 8000
```

> **Windows ExecutionPolicy note:** If PowerShell blocks script execution, run:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

### macOS (Apple Silicon & Intel)

```bash
chmod +x scripts/setup_macos.sh scripts/start_local.sh

# Standard install
./scripts/setup_macos.sh

# CPU-only with mounted SMB share and LAN mode
./scripts/setup_macos.sh --cpu-only --lan --network-dirs "/Volumes/HR_Share/Resumes"

# Start server
./scripts/start_local.sh            # localhost only (127.0.0.1:8000)
./scripts/start_local.sh --lan      # LAN access (0.0.0.0:8000)
```

### Linux (Ubuntu / Debian / RHEL / Fedora)

```bash
chmod +x scripts/setup_linux.sh scripts/start_local.sh

# Standard install
./scripts/setup_linux.sh

# CPU-only server with NFS/CIFS mount
./scripts/setup_linux.sh --cpu-only --lan --network-dirs "/mnt/hr_resumes"

# Start server
./scripts/start_local.sh --lan --port 8000 --workers 2
```

All three setup scripts:
1. Verify Python 3.11+ and inspect optional binaries (`node`, `npm`, `docker`, `ollama`, `tesseract`, `psql`).
2. Create `.venv` and install `requirements.txt`.
3. Create `.env` from `.env.example` **only if `.env` does not already exist**, automatically generating a random `AUTH_SECRET_KEY`.
4. Run `alembic upgrade head`.
5. Build the React frontend (`frontend/dist`) if `npm` is present.
6. Run `scripts/verify_install.py`.

---

## 3. Docker Compose Deployment (PostgreSQL + pgvector + Backend + Nginx UI)

From the repository root:

```bash
# 1. Initialize .env if you have not already done so
cp .env.example .env
# Edit .env to set a strong AUTH_SECRET_KEY and strong POSTGRES_PASSWORD

# 2. Build and start PostgreSQL (pgvector), FastAPI backend (with automatic migrations), and Nginx frontend
docker compose -f infrastructure/docker-compose.yml up -d --build
```

Access the application:
- **Web UI**: `http://localhost:8080`
- **API Docs**: `http://localhost:8000/docs`
- **Readiness Health Check**: `http://localhost:8000/health/ready`

### CPU-Only Docker Mode

```bash
FORCE_CPU=true docker compose -f infrastructure/docker-compose.yml up -d --build
```

### Mounting Shared / External Resume Directories in Docker

Set `NETWORK_RESUME_DIR_HOST` in `.env` before starting Compose:

```env
NETWORK_RESUME_DIR_HOST=/mnt/company_resumes
NETWORK_RESUME_DIRS=/mnt/network_resumes
```

The directory is mounted read-only (`:ro`) into `/mnt/network_resumes` inside the backend container.

---

## 4. Local vs. LAN Access & Secure Configuration

By default, services bind to `127.0.0.1` so nothing is exposed outside your machine.

To allow colleagues on the same office LAN/VPN to access the UI & API:
1. Generate a strong secret key in `.env`:
   ```bash
   python -c "import secrets; print(secrets.token_urlsafe(48))"
   ```
   Set `AUTH_SECRET_KEY=<generated-value>`.
2. Set `LAN_MODE=true`.
3. Update `CORS_ORIGINS` to include the LAN URL of the host (for example `http://192.168.1.50:8080`).
4. For Docker Compose on LAN, set `BIND_ADDRESS=0.0.0.0` in `.env`.
5. For native startup, pass `--lan` (macOS/Linux) or `-Lan` (Windows).
6. Terminate TLS with Nginx, Caddy, or a corporate reverse proxy when deploying outside a trusted local subnet.

> **Security check:** `/health/ready` and `scripts/verify_install.py` inspect `settings.security_warnings()` and flag when `LAN_MODE=true` is paired with the default `AUTH_SECRET_KEY` or wildcard CORS `*`.

---

## 5. CPU Fallback Behavior

- Every GPU-optional component routes through `ai/device.py::resolve_execution_device()`.
- Set `FORCE_CPU=true` (or pass `-CpuOnly` / `--cpu-only`) to guarantee CPU execution even if CUDA/MPS libraries are installed.
- `backend/core/resources.py` dynamically scales `worker_concurrency`, `parse_batch_size`, and `embedding_batch_size` to fit available CPU cores and free RAM without failing on low-memory machines.
- If `sentence-transformers` is unavailable or `EMBEDDING_PROVIDER=hashing`, the RAG pipeline uses deterministic CPU hashing embeddings cleanly.
- If Ollama is unreachable and `ALLOW_CLOUD_LLM=false`, extraction and query parsing fall back gracefully to deterministic local rules/extractors.

---

## 6. Health Checks

| Endpoint | Purpose | Checks |
|---|---|---|
| `GET /health` | Detailed system status | DB connectivity, storage & `NETWORK_RESUME_DIRS`, CPU/GPU fallback device, resource plan, Ollama reachability, security warnings |
| `GET /health/live` | Container liveness probe | Fast process check (`{"status": "alive"}`) |
| `GET /health/ready` | Load balancer / Compose readiness | Database connectivity + writable storage directory (`503` if degraded) |

---

## 7. Database Backup and Restoration

`scripts/db_backup.py` supports both **SQLite** (online atomic `.backup()`) and **PostgreSQL** (`pg_dump` / `psql`, including automatic `docker compose exec` fallback when `pg_dump` is not installed on the host). Every backup writes a `.manifest.json` containing its SHA-256 checksum, verified automatically during restore.

```bash
# Create a timestamped backup + SHA-256 manifest in data/backups/
python scripts/db_backup.py backup

# Restore a SQLite or PostgreSQL backup (verifies SHA-256 & creates pre-restore snapshot for SQLite)
python scripts/db_backup.py restore data/backups/resume_db_20261204T120000Z.sqlite
```

---

## 8. Upgrades & Schema Migrations

Use `scripts/upgrade.py` before deploying new releases:

```bash
# Automatically takes a pre-upgrade backup, applies Alembic migrations (`upgrade head`), and runs verification
python scripts/upgrade.py
```

For Docker deployments:

```bash
python scripts/db_backup.py backup
git pull
docker compose -f infrastructure/docker-compose.yml up -d --build
```

(`Dockerfile.backend` runs `alembic upgrade head` automatically on container startup.)

---

## 9. Multi-Server & Horizontal Scaling

A single machine can run SQLite or Docker Compose for thousands of resumes. When scaling across multiple servers or high ingestion volume:

1. **Dedicated Database Server (Node 1)**: Run `postgres` (`pgvector/pgvector:pg16`) on a private subnet with scheduled `scripts/db_backup.py backup`.
2. **Shared Resume Storage (NAS / SMB / NFS)**: Mount the shared resume archive at the same path or set `NETWORK_RESUME_DIRS` on each worker.
3. **Stateless API & Ingestion Nodes (Nodes 2..N)**: Run multiple backend instances or `infrastructure/docker-compose.scale.yml` pointing `DATABASE_URL` to Node 1:
   ```bash
   docker compose -f infrastructure/docker-compose.yml -f infrastructure/docker-compose.scale.yml up -d --scale worker=3
   ```
4. **Reverse Proxy**: Place Nginx/HAProxy/Traefik in front of the API nodes and probe `GET /health/ready`.

---

## 10. Troubleshooting

- **`python scripts/verify_install.py` fails on `database.connected`**:
  Check `DATABASE_URL` in `.env`. If using PostgreSQL, ensure the container is healthy (`docker compose ps`) and port `5432` is reachable.
- **Permission denied on `NETWORK_RESUME_DIRS`**:
  Verify the service user / Docker container has read permissions to the UNC/SMB/NFS mount. Avoid storing live resume uploads inside synced folders without write permissions.
- **Out of memory (OOM) during large PDF ingestion or embeddings**:
  Set `FORCE_CPU=true`, lower `MAX_WORKERS=1` and `EMBEDDING_BATCH_SIZE=4` in `.env`, or set `EMBEDDING_PROVIDER=hashing` on ultra-low-RAM hosts.
- **CORS blocked in browser on LAN**:
  Ensure the browser's exact origin (`http://<server-ip>:8080` or `:5173`) is listed in `CORS_ORIGINS` inside `.env`, then restart the backend.
- **Ollama unreachable from Docker backend on Linux**:
  Confirm `extra_hosts: ["host.docker.internal:host-gateway"]` is present in `docker-compose.yml` (already configured) and Ollama is listening on `0.0.0.0:11434` (`OLLAMA_HOST=0.0.0.0`).

