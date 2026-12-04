"""System hardware profile and adaptive resource plan endpoints."""
from fastapi import APIRouter, Depends

from backend.core.auth import get_current_user
from backend.core.config import get_settings
from backend.core.hardware import HardwareProfiler
from backend.core.resources import ResourceManager
from database.models import UserRecord

router = APIRouter(prefix="/api/v1/system", tags=["system"])


@router.get("/profile")
def get_system_profile(_user: UserRecord = Depends(get_current_user)) -> dict:
    """Return detected OS, hardware capabilities, safe resource plan, and non-secret policy flags."""
    settings = get_settings()
    profile = HardwareProfiler.collect(settings.resume_storage_dir)
    plan = ResourceManager.build_plan(profile, settings)
    return {
        "hardware": profile.model_dump(),
        "resource_plan": plan.model_dump(),
        "policy": {
            "allow_cloud_llm": settings.allow_cloud_llm,
            "llm_provider": settings.llm_provider,
            "embedding_model": settings.embedding_model,
            "ocr_engine": settings.ocr_engine,
            "force_cpu": settings.force_cpu,
        },
    }

