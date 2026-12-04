"""Liveness, readiness, database, storage, and AI runtime health endpoints."""
import requests
from fastapi import APIRouter

from ai.device import resolve_execution_device
from backend.core.config import get_settings
from backend.core.hardware import HardwareProfiler, detect_os_info
from database.session import check_db_connection

router = APIRouter(tags=["health"])


def _probe_ollama(base_url: str) -> bool:
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=1.5)
        return resp.ok
    except requests.RequestException:
        return False


@router.get("/health")
def health_check() -> dict:
    """Return service liveness, OS summary, and database connectivity."""
    settings = get_settings()
    db_ok, db_detail = check_db_connection()
    os_info = detect_os_info()
    return {
        "status": "ok" if db_ok else "degraded",
        "app_name": settings.app_name,
        "environment": settings.app_env,
        "os": os_info.family,
        "database": {"connected": db_ok, "dialect_or_error": db_detail},
    }


@router.get("/health/live")
def liveness_check() -> dict:
    """Fast process liveness probe for Docker/load balancers."""
    return {"status": "alive"}


@router.get("/health/ready")
def readiness_check() -> dict:
    """Comprehensive readiness probe covering DB, storage paths, device fallback, and AI runtime."""
    settings = get_settings()
    db_ok, db_detail = check_db_connection()
    profile = HardwareProfiler.collect(settings.resume_storage_dir)
    device = resolve_execution_device(
        profile, allow_gpu=settings.allow_gpu, force_cpu=settings.force_cpu
    )

    storage_ok = settings.resume_storage_dir.exists()
    network_dirs = [
        {"path": str(p), "accessible": p.exists() and p.is_dir()}
        for p in settings.network_resume_path_list
    ]
    ollama_ready = _probe_ollama(settings.ollama_base_url)

    return {
        "status": "ready" if (db_ok and storage_ok) else "not_ready",
        "database": {"connected": db_ok, "detail": db_detail},
        "storage": {"local_dir": str(settings.resume_storage_dir), "accessible": storage_ok, "network_dirs": network_dirs},
        "ai_runtime": {
            "execution_device": device,
            "ollama_available": ollama_ready,
            "cloud_llm_opt_in": settings.allow_cloud_llm,
        },
        "security_warnings": settings.security_warnings(),
    }
