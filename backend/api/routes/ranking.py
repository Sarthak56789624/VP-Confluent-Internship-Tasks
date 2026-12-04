"""Candidate ranking, HR weight configuration, comparison, and human review endpoints."""
import json
from datetime import datetime, timezone
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.orm import Session

from agent.spec import SearchSpecification
from ai.embeddings.providers import build_embedding_provider
from ai.ranking.engine import CandidateRankingEngine
from ai.ranking.models import RankingWeights
from backend.core.auth import get_current_user, require_roles
from backend.core.config import get_settings
from database.models import AuditLog, CandidateProfileRecord, HumanReviewRecord, RankingConfigRecord, UserRecord
from database.session import get_db

router = APIRouter(prefix="/api/v1/ranking", tags=["ranking"])


class RankRequest(BaseModel):
    query: str
    specification: Optional[SearchSpecification] = None
    weights: Optional[RankingWeights] = None
    include_unmet_for_review: bool = True
    include_comparison: bool = True
    limit: int = 20


class UpdateWeightsRequest(RankingWeights):
    model_config = ConfigDict(extra="forbid")  # Prevents injecting protected or unknown weight keys


class HumanReviewRequest(BaseModel):
    candidate_id: str
    reviewer: str = "hr_user"
    decision: Literal["pending_review", "shortlisted", "hold", "interviewed", "declined_by_hr"]
    notes: str = ""


def _get_active_weights(db: Session) -> RankingWeights:
    row = (
        db.execute(select(RankingConfigRecord).where(RankingConfigRecord.name == "default"))
        .scalars()
        .first()
    )
    if row is None:
        return RankingWeights()
    return RankingWeights.model_validate_json(row.weights_json)


@router.get("/weights")
def get_ranking_weights(
    _user: UserRecord = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Return current HR-configured ranking weights."""
    weights = _get_active_weights(db)
    return {"weights": weights.model_dump(), "normalized": weights.normalized()}


@router.put("/weights")
def update_ranking_weights(
    payload: UpdateWeightsRequest,
    admin_user: UserRecord = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict:
    """Persist HR-configured ranking weights (protected attributes strictly forbidden)."""
    weights = RankingWeights.model_validate(payload.model_dump())
    row = (
        db.execute(select(RankingConfigRecord).where(RankingConfigRecord.name == "default"))
        .scalars()
        .first()
    )
    now = datetime.now(timezone.utc)
    if row is None:
        row = RankingConfigRecord(
            name="default",
            weights_json=json.dumps(weights.model_dump()),
            is_active=True,
            updated_at=now,
        )
        db.add(row)
    else:
        row.weights_json = json.dumps(weights.model_dump())
        row.updated_at = now

    db.add(
        AuditLog(
            actor=admin_user.email,
            action="update_ranking_weights",
            resource_type="ranking_config",
            resource_id="default",
            details_json=row.weights_json,
        )
    )
    db.commit()
    return {"weights": weights.model_dump(), "normalized": weights.normalized()}


@router.post("/rank")
def rank_candidates(
    payload: RankRequest,
    current_user: UserRecord = Depends(require_roles("admin", "recruiter", "reviewer")),
    db: Session = Depends(get_db),
) -> dict:
    """Rank candidates with mandatory gating first, score breakdown, and comparison."""
    settings = get_settings()
    embedder = build_embedding_provider(settings)
    engine = CandidateRankingEngine(db, embedder)
    weights = payload.weights or _get_active_weights(db)

    res = engine.rank(
        payload.query,
        spec=payload.specification,
        weights=weights,
        include_unmet_for_review=payload.include_unmet_for_review,
        include_comparison=payload.include_comparison,
        limit=payload.limit,
    )
    db.add(
        AuditLog(
            actor=current_user.email,
            action="rank_candidates",
            resource_type="ranking",
            details_json=json.dumps(
                {
                    "query": payload.query,
                    "recommended_count": len(res.recommended_for_review),
                    "needs_clarification_count": len(res.needs_human_clarification),
                }
            ),
        )
    )
    db.commit()
    return res.model_dump(mode="json")


@router.post("/reviews")
def submit_human_review(
    payload: HumanReviewRequest,
    current_user: UserRecord = Depends(require_roles("admin", "recruiter", "reviewer")),
    db: Session = Depends(get_db),
) -> dict:
    """Record human HR review decision/notes (final hiring workflow remains human-controlled)."""
    cand = db.get(CandidateProfileRecord, payload.candidate_id)
    if cand is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Candidate not found")

    reviewer_name = payload.reviewer.strip() or current_user.email
    review = HumanReviewRecord(
        candidate_id=payload.candidate_id,
        reviewer=reviewer_name,
        decision=payload.decision,
        notes=payload.notes,
        updated_at=datetime.now(timezone.utc),
    )
    db.add(review)
    db.flush()
    db.add(
        AuditLog(
            actor=current_user.email,
            action="hr_review_submitted",
            resource_type="candidate",
            resource_id=payload.candidate_id,
            details_json=json.dumps({"decision": payload.decision, "review_id": review.id}),
        )
    )
    db.commit()
    return {
        "review_id": review.id,
        "candidate_id": review.candidate_id,
        "decision": review.decision,
        "reviewer": review.reviewer,
        "notes": review.notes,
    }


@router.get("/reviews/{candidate_id}")
def list_candidate_reviews(
    candidate_id: str,
    _user: UserRecord = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """List human HR review history for a candidate."""
    rows = (
        db.execute(
            select(HumanReviewRecord)
            .where(HumanReviewRecord.candidate_id == candidate_id)
            .order_by(HumanReviewRecord.updated_at.desc())
        )
        .scalars()
        .all()
    )
    return {
        "candidate_id": candidate_id,
        "reviews": [
            {
                "id": r.id,
                "reviewer": r.reviewer,
                "decision": r.decision,
                "notes": r.notes,
                "updated_at": r.updated_at.isoformat(),
            }
            for r in rows
        ],
    }

