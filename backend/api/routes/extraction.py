"""Extraction API endpoints for converting resume text/pages into validated candidate records."""
import json
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ai.extraction.extractor import ResumeExtractor
from backend.core.auth import get_current_user, require_roles
from backend.core.config import get_settings
from database.models import AuditLog, CandidateProfileRecord, UserRecord
from database.session import get_db

router = APIRouter(prefix="/api/v1", tags=["extraction"])


class ExtractRequest(BaseModel):
    text: Optional[str] = None
    pages: Optional[list[str]] = None
    provider: Optional[str] = None
    use_cache: bool = True
    persist: bool = True
    resume_id: Optional[str] = None


class ExtractResponse(BaseModel):
    candidate_id: Optional[str] = None
    profile: dict = Field(default_factory=dict)


@router.post("/extract", response_model=ExtractResponse)
def extract_resume(
    payload: ExtractRequest,
    current_user: UserRecord = Depends(require_roles("admin", "recruiter")),
    db: Session = Depends(get_db),
) -> ExtractResponse:
    """Extract structured, evidence-grounded candidate fields from resume text or pages."""
    settings = get_settings()
    extractor = ResumeExtractor(settings=settings)
    profile = extractor.extract(
        text=payload.text,
        pages=payload.pages,
        provider_name=payload.provider,
        use_cache=payload.use_cache,
    )

    candidate_id: Optional[str] = None
    if payload.persist:
        meta = profile.extraction_metadata
        record = CandidateProfileRecord(
            resume_id=payload.resume_id,
            content_hash=meta.content_hash if meta else "",
            full_name=profile.contact.full_name,
            total_full_time_months=profile.experience_summary.total_full_time_months,
            total_full_time_years=profile.experience_summary.total_full_time_years,
            has_uncertain_fields=bool(profile.uncertain_items),
            provider=meta.provider if meta else "unknown",
            schema_version=profile.schema_version,
            profile_json=json.dumps(profile.model_dump(mode="json"), ensure_ascii=False),
        )
        db.add(record)
        db.flush()
        candidate_id = record.id
        db.add(
            AuditLog(
                actor=current_user.email,
                action="extract_resume",
                resource_type="candidate",
                resource_id=candidate_id,
                details_json=json.dumps(
                    {
                        "provider": record.provider,
                        "cache_hit": meta.cache_hit if meta else False,
                        "uncertain_count": len(profile.uncertain_items),
                    }
                ),
            )
        )
        db.commit()

    return ExtractResponse(candidate_id=candidate_id, profile=profile.model_dump(mode="json"))


@router.get("/candidates")
def list_candidates(
    limit: int = 50,
    offset: int = 0,
    _user: UserRecord = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """List persisted candidate extraction summaries with pagination."""
    rows = (
        db.execute(
            select(CandidateProfileRecord)
            .order_by(CandidateProfileRecord.created_at.desc())
            .offset(offset)
            .limit(min(limit, 200))
        )
        .scalars()
        .all()
    )
    return {
        "items": [
            {
                "id": row.id,
                "resume_id": row.resume_id,
                "full_name": row.full_name,
                "total_full_time_months": row.total_full_time_months,
                "total_full_time_years": row.total_full_time_years,
                "has_uncertain_fields": row.has_uncertain_fields,
                "provider": row.provider,
                "content_hash": row.content_hash,
                "created_at": row.created_at.isoformat(),
            }
            for row in rows
        ],
        "limit": limit,
        "offset": offset,
    }


@router.get("/candidates/{candidate_id}")
def get_candidate(
    candidate_id: str,
    _user: UserRecord = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Return full validated candidate extraction JSON."""
    row = db.get(CandidateProfileRecord, candidate_id)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Candidate not found")
    return {"id": row.id, "resume_id": row.resume_id, "profile": json.loads(row.profile_json)}

