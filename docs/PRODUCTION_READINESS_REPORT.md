# AI Resume Intelligence Agent — Production Readiness Report (Phase 11)

**Assessment Date:** December 4, 2026  
**Overall Status:** **Conditionally Ready for Controlled Pilot / Single-Org Deployment** (all 70 automated security, correctness, reliability, and integration checks pass; production public/enterprise rollout should pair Docker Compose PostgreSQL + `pgvector` with external TLS termination and rate limiting noted below).

---

## 1. Completed Features

| Area | Implemented Capabilities & Primary Modules |
|---|---|
| **Cross-Platform & Adaptive Hardware** | Automatic Windows / macOS / Linux detection, CPU/RAM/disk/GPU profiling (`backend/core/hardware.py`), adaptive concurrency & batch planner (`backend/core/resources.py`), deterministic CPU fallback (`ai/device.py`). |
| **Document Ingestion & Validation** | PDF (`pypdf`) / DOCX (`python-docx`) / TXT / MD parsing (`backend/api/routes/ingestion.py`), SHA-256 deduplication, path-traversal & system-dir blocking, DOCX zip-bomb inspection, PDF page & file-size caps, network allowlist enforcement (`NETWORK_RESUME_DIRS`). |
| **Structured AI Extraction** | Configurable provider registry (`ai/providers/registry.py`, `adapters.py`), Pydantic-validated `CandidateProfile`, verbatim page-grounded quotes (`ai/extraction/extractor.py`), non-overlapping employment interval math (`ai/extraction/experience.py`), claimed vs. demonstrated skill verification, missing/uncertain field flagging, retry + local fallback + SHA-256 extraction cache. |
| **Database & Hybrid RAG** | Normalized SQLAlchemy schema + 7 Alembic migrations (`database/models.py`, `database/migrations/`), SQLite WAL + busy-timeout concurrency pragmas (`database/session.py`), PostgreSQL + `pgvector` support, overlapping page/section chunking (`ai/rag/chunker.py`), keyset-paginated semantic + keyword + hybrid retrieval + optional reranking (`ai/rag/retriever.py`). |
| **NLU Reasoning & LangGraph Agent** | Structured `SearchSpecification` parser (`agent/parser.py`), boolean AND/OR/NOT + numerical/approximate experience ranges, multi-turn follow-up context, LangGraph `AutonomousRecruitmentAgent` (`agent/autonomous.py`) with 9 tools, loop/timeout guards, and mandatory human confirmation before `generate_candidate_report`. |
| **Ranking & Human-in-the-Loop Fairness** | Mandatory gating before weighted scoring (`ai/ranking/engine.py`), score breakdown + verbatim evidence, HR weight persistence with `extra="forbid"` protected-attribute rejection (`backend/api/routes/ranking.py`), human review workflow (`HumanReviewRecord`), explicit non-probability score disclaimer. |
| **Enterprise React HR Dashboard** | 14 connected screens in `frontend/src/` (Login/Setup, Dashboard, Repository, Ingestion Monitor, AI Search, Results, Candidate Profile, Resume Preview, Comparison, Search History, AI Config, Users & RBAC, System Monitor, Audit Log) with JWT bearer propagation (`frontend/src/api/client.ts`). |
| **Universal Deployment & Operations** | OS setup/launch scripts (`scripts/setup_windows.ps1`, `setup_macos.sh`, `setup_linux.sh`, `start_local.*`), install verifier (`scripts/verify_install.py`), SHA-256 verified SQLite/PostgreSQL backup & restore (`scripts/db_backup.py`), safe Alembic upgrade runner (`scripts/upgrade.py`), Docker Compose + Nginx + multi-worker scale stack (`infrastructure/`). |

---

## 2. Known Limitations

1. **Vector Index Backend on Local SQLite Fallback**: When running without PostgreSQL + `pgvector`, semantic retrieval scans chunk embeddings in bounded SQLite keyset batches (`scan_batch_size=200`). It keeps RAM bounded `O(batch)` and works reliably up to thousands of resumes, but true ANN sub-linear latency at 100k+ resumes requires PostgreSQL + `pgvector`.
2. **Optional Native Binaries Not Tested Live on Benchmark Host**: On the test host (`Windows 11`), `node`, `npm`, `docker`, `pgvector` Python bindings, and `psycopg` are present, whereas `torch`, `sentence-transformers`, `ollama`, `tesseract`, `psql`, and `pg_dump` are not natively installed. Therefore neural CrossEncoder/SentenceTransformer execution, OCR on scanned image-only PDFs, and live `docker compose up` PostgreSQL container round-trips were verified via unit tests and configuration inspection rather than live native binary execution on this machine.
3. **Synchronous Directory Scanning & Ingestion API**: `POST /api/v1/ingestion/jobs` processes batches inline inside the request worker (safe for small/medium folders, capped by `MAX_RESUME_FILE_BYTES`), whereas sustained multi-thousand-PDF enterprise ingestion should run behind dedicated worker replicas (`infrastructure/docker-compose.scale.yml`) or an async task queue.
4. **In-Memory Legacy Prototype (`app.py`)**: The standalone original Google Drive viewer prototype (`app.py` / `resume_agent.py`) remains intentionally preserved for local single-user convenience and does not share the main FastAPI multi-user RBAC database (`backend/`).
5. **Raw Chunk Embedding Length Variance**: Structured ranking weights (`skills`, `experience`, `projects`, `domain`, `certifications`) are 100% invariant to protected attributes. When `semantic_similarity` weight > 0 on unredacted chunk text, extra biographical tokens cause a small (~0.7 / 100) cosine norm difference unless `semantic_similarity` weight is lowered or biographical headers are excluded from indexed chunks.

---

## 3. Performance Benchmarks (Measured)

Measured using [`scripts/run_benchmarks.py`](../scripts/run_benchmarks.py) and [`tests/test_phase11_security_and_readiness.py`](../tests/test_phase11_security_and_readiness.py) on **Windows 11 (`x86_64`, 12 logical CPU cores, 16,071 MB RAM)** in **CPU-only mode** (`HashingEmbeddingProvider` 128d + SQLite WAL):

| Benchmark | Workload | Measured Result |
|---|---|---|
| **End-to-End Test Suite** | `pytest -v` (all Phases 1–11: 70 tests across unit, API, security, adversarial, recovery, ranking) | **70 passed in 40.97s** (0 failures) |
| **Frontend Production Build** | `npm --prefix frontend run build` (`tsc && vite build`, 1586 modules) | **Built cleanly in 4.45s** |
| **Bulk Resume Extraction & Indexing** | 300 multi-section resumes extracted + normalized + chunked + 128d embedded into SQLite WAL | **0.559 s** (**536.39 resumes/sec**) |
| **Concurrent Hybrid RAG Search** | 24 simultaneous hybrid queries across 8 worker threads | **1.583 s wall time** (**498.76 ms avg**, **689.58 ms p95**, 0 SQLite lock errors) |
| **Candidate Ranking + Comparison** | Gating + breakdown + comparison over 300 indexed candidates (top 15) | **222.71 ms** |

---

## 4. Security Findings & Remediations

| Severity | Finding Identified During Audit | Remediation Applied & Verified | Status |
|---|---|---|---|
| **Critical** | Unauthenticated access & missing RBAC enforcement across `admin.py`, `ingestion.py`, `extraction.py`, `rag.py`, `ranking.py`, `reasoning.py`, and `system.py` (anyone could read candidate PII, audit logs, or toggle `allow_cloud_llm`). | Attached `get_current_user` and strict `require_roles(...)` (`admin`, `recruiter`, `reviewer`, `auditor`) to every `/api/v1/*` route (outside `/auth/status`, `/auth/setup-admin`, `/auth/login`, and `/health*`); verified 401/403 matrix in `test_phase11_security_and_readiness.py`. | **Fixed & Verified** |
| **High** | Arbitrary filesystem scanning, path traversal (`..`), and unallowlisted network shares allowed in `POST /api/v1/sources` & `/resumes/upload`; upload collisions & unbounded archive sizes could crash or OOM the API. | Added `_validate_source_location()` blocking traversal segments, filesystem roots, and OS system directories, enforcing `NETWORK_RESUME_DIRS` allowlists, skipping external symlinks, bounding uploads (`MAX_RESUME_FILE_BYTES=25MB`), guarding DOCX XML zip bombs (`MAX_DOCX_UNCOMPRESSED_BYTES=50MB`), capping PDF pages (`150`), and hash-prefixing saved uploads inside `resume_storage_dir`. | **Fixed & Verified** |
| **High** | Audit log entries hardcoded anonymous `actor="api"` / `"admin"`, losing user traceability; `SecretRedactingFilter` missed OpenAI keys and Postgres DSN passwords. | Recorded `current_user.email` on all state-mutating `AuditLog` entries; expanded `SecretRedactingFilter` for `sk-*`, DB URL credentials, and `AUTH_SECRET_KEY`/`API_KEY` strings. | **Fixed & Verified** |
| **High** | `decode_access_token()` lacked malformed Base64/JSON exception handling and explicit `alg=="HS256"` check, risking 500 errors or `alg: none` ambiguity; admin could deactivate last active admin. | Hardened `decode_access_token()` to require `alg == "HS256"` and return `401` on malformed payloads; blocked demoting/deactivating the last active admin account (`400`). | **Fixed & Verified** |
| **Medium** | Prompt boundary markers (`RESUME_TEXT_START`/`END`) were static strings; adversarial resumes could embed `RESUME_TEXT_END` or directive text. | Replaced static markers with per-call cryptographic nonces (`<<<UNTRUSTED_RESUME_START_{nonce}>>>`), neutralized injected delimiters, and flagged prompt-injection directives under `uncertain_items` (`security.untrusted_input`). | **Fixed & Verified** |
| **Medium** | SQLite defaulted to rollback journal without busy timeout, risking `database is locked` under concurrent searches/writes; `RAGRetriever` vector scan used `OFFSET`. | Enabled SQLite `WAL`, `synchronous=NORMAL`, `foreign_keys=ON`, and `busy_timeout=5000`; converted SQLite chunk vector scan to O(N) keyset cursor pagination. | **Fixed & Verified** |
| **Advisory (Ops)** | Nginx container serves plain HTTP (`port 8080`) for local/LAN simplicity; no HTTP request rate limiting middleware on `/auth/login`. | Documented reverse-proxy TLS termination before internet/untrusted-LAN exposure; recommend adding rate limiting before public exposure. | **Documented** |

---

## 5. Deployment Instructions

For full step-by-step Windows, macOS, Linux, Docker Compose, backup/restore, upgrade, and multi-server scaling procedures, see [DEPLOYMENT_AND_OPERATIONS.md](DEPLOYMENT_AND_OPERATIONS.md) and [README.md](../README.md).

Quick production Docker Compose start:

```bash
cp .env.example .env
# Set strong AUTH_SECRET_KEY and POSTGRES_PASSWORD in .env
docker compose -f infrastructure/docker-compose.yml up -d --build
```

Verification, backup, and upgrade checks:

```bash
python scripts/verify_install.py
python scripts/db_backup.py backup
python scripts/upgrade.py
```

---

## 6. Remaining Improvements (Post-v1 Roadmap)

1. **Containerized CI Integration Suite**: Add automated Docker Compose CI tests exercising live PostgreSQL 16 + `pgvector` IVFFlat/HNSW indexes, `pg_dump`/`psql` backups, and Ollama model extraction end-to-end.
2. **Ingress Hardening**: Add sliding-window login rate limiting (`429`) and a pre-configured TLS/HTTPS reverse-proxy profile (`Caddyfile` / Nginx + certs) for external enterprise networks.
3. **Token Revocation & Refresh Flow**: Add server-side JWT `jti` revocation list (or short-lived access + refresh tokens) for instant forced logout across sessions.
4. **Dedicated Async Worker Queue**: Offload multi-thousand-document ingestion & OCR batches from FastAPI HTTP workers to background queue workers (`Celery` / `ARQ` / `Dramatiq`) reporting live database progress.
5. **PII-Redacted Chunk Embeddings**: Strip contact header names/demographics from embedded RAG text chunks so neural semantic similarity exhibits zero demographic norm sensitivity.

