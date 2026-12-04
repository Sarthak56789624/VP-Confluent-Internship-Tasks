# AI Resume Intelligence Agent

A privacy-first, cross-platform enterprise AI recruitment intelligence platform for ingesting, extracting, indexing, searching, comparing, and ranking candidate resumes across local folders, external drives, network shares, and shared storage.

> **Core guarantees:** Works on **Windows, macOS, and Linux** · **CPU-first with optional GPU acceleration** · **Zero hardcoded paths or artificial resume limits** · **Local-first AI with opt-in cloud providers** · **Evidence-backed ranking with mandatory human review**.

---

## Architecture Overview

```
├── app.py / resume_agent.py      # Standalone Google Drive + Gemini/Claude Web UI prototype
├── backend/                      # FastAPI REST API, Auth & RBAC, Hardware & Resource Manager, Ranking
│   ├── api/routes/               # Health, Auth, System, Resumes, Ingestion, Search, Agent, Audit, Config
│   └── core/                     # Settings, cross-platform hardware profiler, logging, exceptions
├── ingestion/                    # Multi-format parsers (PDF/OCR, DOCX, DOC, TXT/MD), deduplication, batch runner
├── ai/                           # Configurable LLM extraction, RAG embeddings, LangGraph recruitment agent
├── database/                     # SQLAlchemy models, PostgreSQL+pgvector / SQLite sessions, Alembic migrations
├── frontend/                     # React + Vite + Tailwind CSS Enterprise HR Dashboard (14 views)
├── infrastructure/               # Dockerfiles, Nginx reverse proxy, Docker Compose + horizontal scale overrides
├── scripts/                      # Windows/macOS/Linux setup, local/LAN runners, verify_install, backup, upgrade
├── docs/                         # Architecture, hardware/OS notes, and deployment/operations runbooks
└── tests/                        # Automated pytest suite across Phases 1–10
```

---

## Quick Start by Operating System

### Windows (PowerShell)

```powershell
.\scripts\setup_windows.ps1
.\scripts\start_local.ps1
```

### macOS (Apple Silicon & Intel)

```bash
chmod +x scripts/setup_macos.sh scripts/start_local.sh
./scripts/setup_macos.sh
./scripts/start_local.sh
```

### Linux (Ubuntu / Debian / RHEL / Fedora)

```bash
chmod +x scripts/setup_linux.sh scripts/start_local.sh
./scripts/setup_linux.sh
./scripts/start_local.sh
```

Then start the React dev server (for hot reload) or serve the built frontend:

```bash
cd frontend && npm run dev
```

Default endpoints:
- **React Dashboard (dev)**: `http://localhost:5173`
- **FastAPI Backend & OpenAPI Docs**: `http://127.0.0.1:8000/docs`
- **Health & Readiness**: `http://127.0.0.1:8000/health/ready`

---

## Docker Compose Deployment (PostgreSQL + pgvector + Backend + Web UI)

```bash
cp .env.example .env
# Edit .env to set a strong AUTH_SECRET_KEY before exposing on a network
docker compose -f infrastructure/docker-compose.yml up -d --build
```

- **Production Web UI (Nginx)**: `http://localhost:8080`
- **API**: `http://localhost:8000`
- **Scale horizontally**:
  ```bash
  docker compose -f infrastructure/docker-compose.yml -f infrastructure/docker-compose.scale.yml up -d --scale worker=3
  ```

See [docs/DEPLOYMENT_AND_OPERATIONS.md](docs/DEPLOYMENT_AND_OPERATIONS.md) for LAN hosting, `NETWORK_RESUME_DIRS` mounts, CPU-only overrides, PostgreSQL backups, upgrades, and troubleshooting.

---

## Key Operational Commands

| Task | Command |
|---|---|
| Verify dependencies, DB, AI runtime & hardware | `python scripts/verify_install.py` |
| Back up database (SQLite or PostgreSQL + SHA-256) | `python scripts/db_backup.py backup` |
| Restore database with checksum check | `python scripts/db_backup.py restore <backup-file>` |
| Safe upgrade (backup -> Alembic `head` -> verify) | `python scripts/upgrade.py` |
| Run full backend test suite | `pytest -v` |
| Build frontend bundle | `npm --prefix frontend run build` |
| Legacy Google Drive prototype Web UI | `python app.py` |

---

## Documentation

- [Deployment & Operations Guide (Windows, macOS, Linux, Docker, Backup, Upgrades, Scaling)](docs/DEPLOYMENT_AND_OPERATIONS.md)
- [Supported OS & Hardware Fallback Behavior](docs/OS_AND_HARDWARE.md)
- [Environment Configuration Reference](.env.example)
