"""Cross-platform installation, dependency, hardware, and CPU-fallback verification script.

Usage:
  python scripts/verify_install.py
  python scripts/verify_install.py --json
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
from pathlib import Path

# Ensure repository root is importable regardless of cwd
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
from sqlalchemy import text  # noqa: E402

from ai.device import resolve_execution_device  # noqa: E402
from backend.core.config import get_settings  # noqa: E402
from backend.core.hardware import HardwareProfiler  # noqa: E402
from backend.core.resources import ResourceManager  # noqa: E402
from database.session import check_db_connection, get_engine, init_db_session  # noqa: E402

REQUIRED_PYTHON_MODULES = [
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("pydantic", "pydantic"),
    ("pydantic-settings", "pydantic_settings"),
    ("psutil", "psutil"),
    ("sqlalchemy", "sqlalchemy"),
    ("alembic", "alembic"),
    ("httpx", "httpx"),
    ("python-docx", "docx"),
    ("pypdf", "pypdf"),
    ("requests", "requests"),
]

OPTIONAL_PYTHON_MODULES = [
    ("torch (optional GPU)", "torch"),
    ("onnxruntime (optional CPU/DirectML)", "onnxruntime"),
    ("sentence-transformers (Phase 4 embeddings)", "sentence_transformers"),
    ("pgvector (PostgreSQL vector support)", "pgvector"),
    ("psycopg (PostgreSQL driver)", "psycopg"),
    ("PyMuPDF (Phase 2 PDF parser)", "fitz"),
    ("pytesseract (Phase 2 OCR)", "pytesseract"),
    ("langgraph (Phase 6 agent)", "langgraph"),
]

OPTIONAL_SYSTEM_BINARIES = [
    ("node", "React/Vite frontend build"),
    ("npm", "Frontend package manager"),
    ("docker", "Containerized PostgreSQL + pgvector deployment"),
    ("psql", "PostgreSQL client CLI"),
    ("pg_dump", "PostgreSQL database backup utility"),
    ("tesseract", "Local OCR binary"),
    ("ollama", "Local LLM runtime"),
]


def _check_module(import_name: str) -> tuple[bool, str]:
    try:
        mod = importlib.import_module(import_name)
        version = getattr(mod, "__version__", "installed")
        return True, str(version)
    except ImportError:
        return False, "missing"


def _check_ollama(base_url: str) -> dict:
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        resp = httpx.get(url, timeout=0.75)
        if resp.status_code == 200:
            data = resp.json()
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            return {"reachable": True, "url": base_url, "models": models}
        return {"reachable": False, "url": base_url, "detail": f"HTTP {resp.status_code}", "models": []}
    except Exception as exc:
        return {"reachable": False, "url": base_url, "detail": str(exc), "models": []}


def _check_pgvector_extension(database_url: str) -> bool | None:
    if not database_url.startswith("postgresql"):
        return None
    try:
        engine = get_engine()
        with engine.connect() as conn:
            row = conn.execute(text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")).fetchone()
            return row is not None
    except Exception:
        return False


def run_verification() -> dict:
    settings = get_settings()
    settings.ensure_directories()

    py_ok = sys.version_info >= (3, 11)
    required_results = {pkg: _check_module(mod) for pkg, mod in REQUIRED_PYTHON_MODULES}
    optional_py = {pkg: _check_module(mod) for pkg, mod in OPTIONAL_PYTHON_MODULES}
    system_bins = {
        name: {"available": shutil.which(name) is not None, "path": shutil.which(name), "purpose": purpose}
        for name, purpose in OPTIONAL_SYSTEM_BINARIES
    }

    profile = HardwareProfiler.collect(settings.resume_storage_dir)
    plan = ResourceManager.build_plan(profile, settings)
    resolved_device = resolve_execution_device(
        profile, allow_gpu=settings.allow_gpu, force_cpu=settings.force_cpu
    )

    init_db_session(settings)
    db_ok, db_detail = check_db_connection()
    pgvector_ready = _check_pgvector_extension(settings.database_url) if db_ok else None

    ollama_status = _check_ollama(settings.ollama_base_url)
    network_dirs_status = [
        {
            "path": str(p),
            "exists": p.exists(),
            "readable": os.access(p, os.R_OK) if p.exists() else False,
        }
        for p in settings.network_resume_path_list
    ]
    sec_warnings = settings.security_warnings()

    missing_required = [pkg for pkg, (ok, _) in required_results.items() if not ok]
    overall_ok = py_ok and not missing_required and db_ok

    return {
        "ok": overall_ok,
        "python": {
            "version": sys.version.split()[0],
            "meets_minimum_3_11": py_ok,
        },
        "required_packages": {k: {"installed": ok, "version": ver} for k, (ok, ver) in required_results.items()},
        "optional_packages": {k: {"installed": ok, "version": ver} for k, (ok, ver) in optional_py.items()},
        "system_binaries": system_bins,
        "database": {
            "connected": db_ok,
            "detail": db_detail,
            "dialect": "postgresql" if settings.database_url.startswith("postgresql") else "sqlite",
            "pgvector_extension": pgvector_ready,
        },
        "ai_runtimes": {
            "llm_provider": settings.llm_provider,
            "allow_cloud_llm": settings.allow_cloud_llm,
            "embedding_provider": settings.embedding_provider,
            "embedding_model": settings.embedding_model,
            "ollama": ollama_status,
            "configured_cloud_keys_present": {
                "gemini": bool(os.getenv("GEMINI_API_KEY", "").strip()),
                "openai": bool(os.getenv("OPENAI_API_KEY", "").strip()),
                "anthropic": bool(os.getenv("ANTHROPIC_API_KEY", "").strip()),
            },
        },
        "network_resume_dirs": network_dirs_status,
        "security": {
            "lan_mode": settings.lan_mode,
            "warnings": sec_warnings,
        },
        "hardware_profile": profile.model_dump(),
        "resource_plan": plan.model_dump(),
        "resolved_execution_device": resolved_device,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify AI Resume Intelligence Agent environment.")
    parser.add_argument("--json", action="store_true", help="Print full verification report as JSON.")
    args = parser.parse_args()

    report = run_verification()
    if args.json:
        print(json.dumps(report, indent=2))
        sys.exit(0 if report["ok"] else 1)

    print(f"Python: {report['python']['version']} ({'OK' if report['python']['meets_minimum_3_11'] else 'FAIL >=3.11 required'})")
    print("\nRequired Python Packages:")
    for pkg, info in report["required_packages"].items():
        tag = "OK" if info["installed"] else "MISSING"
        print(f"  [{tag:7}] {pkg} ({info['version']})")

    print("\nOptional AI/Parser Packages:")
    for pkg, info in report["optional_packages"].items():
        tag = "OK" if info["installed"] else "ABSENT"
        print(f"  [{tag:7}] {pkg} ({info['version']})")

    print("\nOptional System Binaries:")
    for name, info in report["system_binaries"].items():
        tag = "OK" if info["available"] else "ABSENT"
        print(f"  [{tag:7}] {name:10} - {info['purpose']}")

    hw = report["hardware_profile"]
    plan = report["resource_plan"]
    print("\nDetected OS & Hardware:")
    print(f"  OS       : {hw['os']['family']} ({hw['os']['system']} {hw['os']['release']})")
    print(f"  CPU      : {hw['cpu']['architecture']} | logical={hw['cpu']['logical_cores']} physical={hw['cpu']['physical_cores']}")
    print(f"  RAM      : {hw['memory']['available_bytes'] // (1024**2)} MB free / {hw['memory']['total_bytes'] // (1024**2)} MB total")
    print(f"  Disk     : {hw['disk']['free_bytes'] // (1024**2)} MB free at {hw['disk']['path']}")
    print(f"  GPU      : available={hw['gpu']['available']} vendor={hw['gpu']['vendor']} backend={hw['gpu']['backend']}")
    print(f"             ({hw['gpu']['detection_note']})")

    print("\nAdaptive Resource Plan & Fallback:")
    print(f"  Device   : {plan['execution_device']} (resolved={report['resolved_execution_device']})")
    print(f"  Workers  : {plan['worker_concurrency']} | OCR workers: {plan['ocr_concurrency']}")
    print(f"  Batches  : parse={plan['parse_batch_size']} | embedding={plan['embedding_batch_size']}")
    print(f"  Database : connected={report['database']['connected']} ({report['database']['detail']})")
    if report["database"].get("pgvector_extension") is not None:
        print(f"  pgvector : installed={report['database']['pgvector_extension']}")
    for reason in plan["throttle_reasons"]:
        print(f"  Note     : {reason}")

    ai_rt = report["ai_runtimes"]
    print("\nAI Runtime Availability:")
    print(f"  LLM      : provider={ai_rt['llm_provider']} | cloud_enabled={ai_rt['allow_cloud_llm']}")
    print(f"  Embedder : provider={ai_rt['embedding_provider']} | model={ai_rt['embedding_model']}")
    print(f"  Ollama   : reachable={ai_rt['ollama']['reachable']} ({ai_rt['ollama']['url']})")
    if report["network_resume_dirs"]:
        print("\nConfigured Network/Shared Resume Directories:")
        for nd in report["network_resume_dirs"]:
            print(f"  - {nd['path']} (exists={nd['exists']}, readable={nd['readable']})")
    if report["security"]["warnings"]:
        print("\nSecurity Warnings:")
        for w in report["security"]["warnings"]:
            print(f"  [WARN] {w}")

    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()

