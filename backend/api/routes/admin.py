"""Dashboard summary, AI configuration, and audit log endpoints."""
import json
from datetime import datetime, timezone
from typing import Literal, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.core.auth import get_current_user, require_roles
from backend.core.config import get_settings
from database.models import (
    AuditLog,
    CandidateProfileRecord,
    ConversationRecord,
    IngestionJob,
    ResumeChunkRecord,
    ResumeRecord,
    StorageSource,
    SystemConfigRecord,
    UserRecord,
)
from database.session import get_db

router = APIRouter(prefix="/api/v1", tags=["admin"])


class AIConfigPayload(BaseModel):
    allow_cloud_llm: bool
    llm_provider: str
    embedding_provider: Literal["auto", "sentence_transformers", "hashing"]
    embedding_model: str
    chunk_size_chars: int
    chunk_overlap_chars: int
    reranker_enabled: bool
    force_cpu: bool


@router.get("/dashboard/summary")
def dashboard_summary(
    _user: UserRecord = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Return live KPI metrics and recent activity from the database."""
    resumes_count = db.execute(select(func.count(ResumeRecord.id))).scalar_one()
    candidates_count = db.execute(select(func.count(CandidateProfileRecord.id))).scalar_one()
    chunks_count = db.execute(select(func.count(ResumeChunkRecord.id))).scalar_one()
    sources_count = db.execute(select(func.count(StorageSource.id))).scalar_one()
    jobs_count = db.execute(select(func.count(IngestionJob.id))).scalar_one()
    conversations_count = db.execute(select(func.count(ConversationRecord.id))).scalar_one()

    recent_convs = (
        db.execute(select(ConversationRecord).order_by(ConversationRecord.updated_at.desc()).limit(5))
        .scalars()
        .all()
    )
    recent_audits = (
        db.execute(select(AuditLog).order_by(AuditLog.id.desc()).limit(8))
        .scalars()
        .all()
    )
    return {
        "counts": {
            "resumes": resumes_count,
            "candidates": candidates_count,
            "chunks": chunks_count,
            "sources": sources_count,
            "ingestion_jobs": jobs_count,
            "conversations": conversations_count,
        },
        "recent_searches": [
            {
                "conversation_id": c.id,
                "title": c.title or "Untitled search",
                "updated_at": c.updated_at.isoformat(),
            }
            for c in recent_convs
        ],
        "recent_audits": [
            {
                "id": a.id,
                "actor": a.actor,
                "action": a.action,
                "resource_type": a.resource_type,
                "created_at": a.created_at.isoformat(),
            }
            for a in recent_audits
        ],
    }


@router.get("/system/ai-config")
def get_ai_config(
    _user: UserRecord = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Return active non-secret AI configuration and cloud key presence indicators."""
    settings = get_settings()
    cloud_keys = {
        "gemini": bool((settings.gemini_api_key or "").strip()),
        "anthropic": bool((settings.anthropic_api_key or "").strip()),
        "openai": bool((settings.openai_api_key or "").strip()),
    }
    row = db.get(SystemConfigRecord, "ai_config")
    if row is not None:
        cfg = json.loads(row.value_json)
        cfg["available_cloud_keys"] = cloud_keys
        return cfg
    return {
        "allow_cloud_llm": settings.allow_cloud_llm,
        "llm_provider": settings.llm_provider,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "chunk_size_chars": settings.chunk_size_chars,
        "chunk_overlap_chars": settings.chunk_overlap_chars,
        "reranker_enabled": settings.reranker_enabled,
        "force_cpu": settings.force_cpu,
        "available_cloud_keys": cloud_keys,
    }


@router.put("/system/ai-config")
def update_ai_config(
    payload: AIConfigPayload,
    admin_user: UserRecord = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict:
    """Persist updated AI configuration and apply safely to runtime settings."""
    data = payload.model_dump()
    now = datetime.now(timezone.utc)
    row = db.get(SystemConfigRecord, "ai_config")
    if row is None:
        db.add(SystemConfigRecord(key="ai_config", value_json=json.dumps(data), updated_at=now))
    else:
        row.value_json = json.dumps(data)
        row.updated_at = now

    settings = get_settings()
    settings.allow_cloud_llm = payload.allow_cloud_llm
    settings.llm_provider = payload.llm_provider
    settings.embedding_provider = payload.embedding_provider
    settings.embedding_model = payload.embedding_model
    settings.chunk_size_chars = payload.chunk_size_chars
    settings.chunk_overlap_chars = payload.chunk_overlap_chars
    settings.reranker_enabled = payload.reranker_enabled
    settings.force_cpu = payload.force_cpu

    db.add(
        AuditLog(
            actor=admin_user.email,
            action="update_ai_config",
            resource_type="system_config",
            resource_id="ai_config",
            details_json=json.dumps(data),
        )
    )
    db.commit()
    return data


@router.get("/audit-logs")
def list_audit_logs(
    action: Optional[str] = None,
    actor: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    _auditor: UserRecord = Depends(require_roles("admin", "auditor")),
    db: Session = Depends(get_db),
) -> dict:
    """Paginated audit log viewer endpoint."""
    stmt = select(AuditLog).order_by(AuditLog.id.desc())
    if action:
        stmt = stmt.where(AuditLog.action.like(f"%{action.strip()}%"))
    if actor:
        stmt = stmt.where(AuditLog.actor.like(f"%{actor.strip()}%"))

    total = db.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
    rows = db.execute(stmt.offset(offset).limit(min(limit, 200))).scalars().all()
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": [
            {
                "id": r.id,
                "actor": r.actor,
                "action": r.action,
                "resource_type": r.resource_type,
                "resource_id": r.resource_id,
                "details": json.loads(r.details_json),
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ],
    }

