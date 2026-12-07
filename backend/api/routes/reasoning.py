"""Natural-language HR reasoning, autonomous LangGraph agent, confirmation, and audit endpoints."""
import json
from datetime import datetime, timezone
from typing import Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from agent.autonomous import AutonomousRecruitmentAgent
from agent.graph import ResumeReasoningAgent
from agent.spec import SearchSpecification
from agent.spelling import suggest_autocomplete
from ai.embeddings.providers import build_embedding_provider
from backend.core.auth import get_current_user, require_roles
from backend.core.config import get_settings
from database.models import AuditLog, ConversationMessageRecord, ConversationRecord, UserRecord
from database.session import get_db

router = APIRouter(prefix="/api/v1/agent", tags=["agent"])


class AgentQueryRequest(BaseModel):
    query: str
    conversation_id: Optional[str] = None
    provider: Optional[str] = None
    confirmed: bool = False


class ConfirmActionRequest(BaseModel):
    conversation_id: str
    approved: bool = True


@router.post("/query")
def run_agent_query(
    payload: AgentQueryRequest,
    current_user: UserRecord = Depends(require_roles("admin", "recruiter", "reviewer")),
    db: Session = Depends(get_db),
) -> dict:
    """Process a natural-language HR query or follow-up with persisted conversation context."""
    settings = get_settings()
    conv_id = payload.conversation_id or str(uuid4())

    conv = db.get(ConversationRecord, conv_id)
    prior_spec: Optional[SearchSpecification] = None
    prior_candidates: list[dict] = []

    if conv is None:
        conv = ConversationRecord(id=conv_id, title=payload.query[:120])
        db.add(conv)
        db.flush()
    else:
        if conv.active_spec_json:
            prior_spec = SearchSpecification.model_validate_json(conv.active_spec_json)
        if conv.last_candidates_json:
            prior_candidates = json.loads(conv.last_candidates_json)

    db.add(ConversationMessageRecord(conversation_id=conv_id, role="user", content=payload.query))

    embedder = build_embedding_provider(settings)
    agent = ResumeReasoningAgent(db, embedder, settings=settings)
    response = agent.run(
        conversation_id=conv_id,
        query=payload.query,
        prior_spec=prior_spec,
        prior_candidates=prior_candidates,
        provider_name=payload.provider,
    )

    if not response.needs_clarification:
        conv.active_spec_json = json.dumps(response.specification.model_dump(mode="json"), ensure_ascii=False)
        if response.matches:
            conv.last_candidates_json = json.dumps(
                [{"candidate_id": m.candidate_id, "full_name": m.full_name} for m in response.matches],
                ensure_ascii=False,
            )
    conv.updated_at = datetime.now(timezone.utc)

    res_dump = response.model_dump(mode="json")
    db.add(
        ConversationMessageRecord(
            conversation_id=conv_id,
            role="assistant",
            content=response.summary_text,
            response_json=json.dumps(res_dump, ensure_ascii=False),
        )
    )
    db.add(
        AuditLog(
            actor=current_user.email,
            action="agent_query",
            resource_type="conversation",
            resource_id=conv_id,
            details_json=json.dumps(
                {
                    "intent": response.intent,
                    "provider_used": response.provider_used,
                    "match_count": len(response.matches),
                    "needs_clarification": response.needs_clarification,
                }
            ),
        )
    )
    db.commit()
    return res_dump


@router.post("/autonomous")
def run_autonomous_agent(
    payload: AgentQueryRequest,
    current_user: UserRecord = Depends(require_roles("admin", "recruiter", "reviewer")),
    db: Session = Depends(get_db),
) -> dict:
    """Execute multi-step autonomous LangGraph recruitment workflow with confirmation and audit trail."""
    settings = get_settings()
    conv_id = payload.conversation_id or str(uuid4())

    conv = db.get(ConversationRecord, conv_id)
    prior_spec: Optional[SearchSpecification] = None
    prior_candidates: list[dict] = []
    pending: Optional[dict] = None

    if conv is None:
        conv = ConversationRecord(id=conv_id, title=payload.query[:120])
        db.add(conv)
        db.flush()
    else:
        if conv.active_spec_json:
            prior_spec = SearchSpecification.model_validate_json(conv.active_spec_json)
        if conv.last_candidates_json:
            prior_candidates = json.loads(conv.last_candidates_json)
        if conv.pending_action_json:
            pending = json.loads(conv.pending_action_json)

    db.add(ConversationMessageRecord(conversation_id=conv_id, role="user", content=payload.query))

    embedder = build_embedding_provider(settings)
    agent = AutonomousRecruitmentAgent(db, embedder, settings=settings)
    response = agent.run(
        conversation_id=conv_id,
        query=payload.query,
        prior_spec=prior_spec,
        prior_candidates=prior_candidates,
        pending_confirmation=pending,
        confirmed=payload.confirmed,
        provider_name=payload.provider,
    )

    if not response.needs_clarification:
        conv.active_spec_json = json.dumps(response.specification.model_dump(mode="json"), ensure_ascii=False)
        if response.matches:
            conv.last_candidates_json = json.dumps(
                [{"candidate_id": m["candidate_id"], "full_name": m.get("full_name")} for m in response.matches],
                ensure_ascii=False,
            )

    conv.pending_action_json = (
        json.dumps(response.pending_confirmation, ensure_ascii=False)
        if response.awaiting_confirmation and response.pending_confirmation
        else None
    )
    conv.updated_at = datetime.now(timezone.utc)

    res_dump = response.model_dump(mode="json")
    db.add(
        ConversationMessageRecord(
            conversation_id=conv_id,
            role="assistant",
            content=response.summary_text,
            response_json=json.dumps(res_dump, ensure_ascii=False),
        )
    )
    db.commit()
    return res_dump


@router.post("/confirm")
def confirm_pending_action(
    payload: ConfirmActionRequest,
    current_user: UserRecord = Depends(require_roles("admin", "recruiter", "reviewer")),
    db: Session = Depends(get_db),
) -> dict:
    """Approve or reject a pending sensitive action (e.g., generate_candidate_report)."""
    conv = db.get(ConversationRecord, payload.conversation_id)
    if conv is None or not conv.pending_action_json:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No pending action found")

    pending = json.loads(conv.pending_action_json)
    if not payload.approved:
        conv.pending_action_json = None
        db.add(
            AuditLog(
                actor=current_user.email,
                action="confirmation_rejected",
                resource_type="conversation",
                resource_id=conv.id,
                details_json=json.dumps({"tool": pending.get("tool"), "action_id": pending.get("action_id")}),
            )
        )
        db.commit()
        return {"conversation_id": conv.id, "status": "rejected", "cancelled_tool": pending.get("tool")}

    settings = get_settings()
    embedder = build_embedding_provider(settings)
    agent = AutonomousRecruitmentAgent(db, embedder, settings=settings)
    prior_spec = SearchSpecification.model_validate_json(conv.active_spec_json) if conv.active_spec_json else None
    prior_cands = json.loads(conv.last_candidates_json) if conv.last_candidates_json else []

    response = agent.run(
        conversation_id=conv.id,
        query="confirm",
        prior_spec=prior_spec,
        prior_candidates=prior_cands,
        pending_confirmation=pending,
        confirmed=True,
    )
    conv.pending_action_json = None
    conv.updated_at = datetime.now(timezone.utc)
    db.commit()
    return response.model_dump(mode="json")


@router.get("/suggest")
def get_search_suggestions(
    q: str = "",
    limit: int = 8,
    _user: UserRecord = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Return Google-style live autocomplete suggestions from indexed candidates and skills."""
    items = suggest_autocomplete(q, db=db, limit=limit)
    return {"query": q, "items": [item.model_dump(mode="json") for item in items]}


@router.get("/conversations")
def list_conversations(
    limit: int = 50,
    offset: int = 0,
    _user: UserRecord = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """List past recruitment search sessions for the Search History screen."""
    rows = (
        db.execute(
            select(ConversationRecord)
            .order_by(ConversationRecord.updated_at.desc())
            .offset(offset)
            .limit(min(limit, 200))
        )
        .scalars()
        .all()
    )
    return {
        "items": [
            {
                "conversation_id": c.id,
                "title": c.title or "Untitled search",
                "active_spec": json.loads(c.active_spec_json) if c.active_spec_json else None,
                "last_candidates": json.loads(c.last_candidates_json),
                "has_pending_confirmation": bool(c.pending_action_json),
                "created_at": c.created_at.isoformat(),
                "updated_at": c.updated_at.isoformat(),
            }
            for c in rows
        ]
    }


@router.get("/conversations/{conversation_id}")
def get_conversation(
    conversation_id: str,
    _user: UserRecord = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Inspect preserved SearchSpecification context, pending confirmation, and message history."""
    conv = db.get(ConversationRecord, conversation_id)
    if conv is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")
    msgs = (
        db.execute(
            select(ConversationMessageRecord)
            .where(ConversationMessageRecord.conversation_id == conversation_id)
            .order_by(ConversationMessageRecord.created_at.asc())
        )
        .scalars()
        .all()
    )
    return {
        "conversation_id": conv.id,
        "title": conv.title,
        "active_spec": json.loads(conv.active_spec_json) if conv.active_spec_json else None,
        "last_candidates": json.loads(conv.last_candidates_json),
        "pending_confirmation": json.loads(conv.pending_action_json) if conv.pending_action_json else None,
        "messages": [
            {
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "data": json.loads(m.response_json) if m.response_json else None,
                "created_at": m.created_at.isoformat(),
            }
            for m in msgs
        ],
    }


@router.get("/audit/{conversation_id}")
def get_agent_audit_trail(
    conversation_id: str,
    _user: UserRecord = Depends(require_roles("admin", "recruiter", "auditor")),
    db: Session = Depends(get_db),
) -> dict:
    """Return chronological audit trail of autonomous agent tool calls and confirmations."""
    rows = (
        db.execute(
            select(AuditLog)
            .where(AuditLog.resource_id == conversation_id)
            .order_by(AuditLog.id.asc())
        )
        .scalars()
        .all()
    )
    return {
        "conversation_id": conversation_id,
        "events": [
            {
                "id": r.id,
                "actor": r.actor,
                "action": r.action,
                "details": json.loads(r.details_json),
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ],
    }
