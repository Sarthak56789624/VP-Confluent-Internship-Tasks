"""Knowledge base indexing, hybrid RAG search, and model re-embedding endpoints."""
import json
from typing import Literal, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ai.embeddings.providers import build_embedding_provider
from ai.extraction.cache import compute_content_hash
from ai.extraction.extractor import ResumeExtractor
from ai.extraction.schema import CandidateProfile
from ai.rag.indexer import KnowledgeBaseIndexer
from ai.rag.retriever import RAGRetriever, SearchFilters
from backend.core.auth import get_current_user, require_roles
from backend.core.config import get_settings
from database.models import AuditLog, UserRecord
from database.session import get_db

router = APIRouter(prefix="/api/v1/knowledge-base", tags=["knowledge-base"])


class IndexCandidateRequest(BaseModel):
    pages: list[str]
    profile: Optional[dict] = None
    provider: Optional[str] = None
    resume_id: Optional[str] = None
    candidate_id: Optional[str] = None


class SearchRequest(BaseModel):
    query: str
    mode: Literal["hybrid", "keyword", "semantic"] = "hybrid"
    min_years: Optional[float] = None
    max_years: Optional[float] = None
    skills: list[str] = Field(default_factory=list)
    competency_type: Optional[Literal["demonstrated", "claimed"]] = None
    industry: Optional[str] = None
    certification: Optional[str] = None
    section: Optional[str] = None
    page_number: Optional[int] = None
    rerank: bool = False
    limit: int = Field(default=10, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


class ReembedRequest(BaseModel):
    batch_size: int = Field(default=32, ge=1, le=256)


@router.post("/index")
def index_candidate_knowledge(
    payload: IndexCandidateRequest,
    current_user: UserRecord = Depends(require_roles("admin", "recruiter")),
    db: Session = Depends(get_db),
) -> dict:
    """Persist normalized candidate facts and incrementally index overlapping page chunks."""
    settings = get_settings()
    embedder = build_embedding_provider(settings)
    indexer = KnowledgeBaseIndexer(db, embedder)

    if payload.profile is not None:
        profile = CandidateProfile.model_validate(payload.profile)
        content_hash = compute_content_hash(payload.pages)
    else:
        profile = ResumeExtractor(settings=settings).extract(
            pages=payload.pages, provider_name=payload.provider
        )
        content_hash = (
            profile.extraction_metadata.content_hash
            if profile.extraction_metadata
            else compute_content_hash(payload.pages)
        )

    cand_row = indexer.upsert_candidate(
        profile,
        content_hash=content_hash,
        resume_id=payload.resume_id,
        candidate_id=payload.candidate_id,
    )
    stats = indexer.index_chunks(
        candidate_id=cand_row.id,
        pages=payload.pages,
        resume_id=payload.resume_id,
        chunk_size=settings.chunk_size_chars,
        chunk_overlap=settings.chunk_overlap_chars,
        embed_batch_size=settings.embedding_batch_size or 16,
    )
    db.add(
        AuditLog(
            actor=current_user.email,
            action="index_knowledge_base",
            resource_type="candidate",
            resource_id=cand_row.id,
            details_json=json.dumps(
                {
                    "total_chunks": stats.total_chunks,
                    "embedded_chunks": stats.embedded_chunks,
                    "reused_chunks": stats.reused_chunks,
                    "embedding_model": embedder.model_name,
                }
            ),
        )
    )
    db.commit()
    return {
        "candidate_id": cand_row.id,
        "total_chunks": stats.total_chunks,
        "embedded_chunks": stats.embedded_chunks,
        "reused_chunks": stats.reused_chunks,
        "deleted_chunks": stats.deleted_chunks,
        "embedding_model": embedder.model_name,
        "embedding_dimension": embedder.dimension,
    }


@router.post("/search")
def search_knowledge_base(
    payload: SearchRequest,
    _user: UserRecord = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Execute paginated hybrid, keyword, or semantic search with SQL metadata filters."""
    settings = get_settings()
    embedder = build_embedding_provider(settings)
    retriever = RAGRetriever(db, embedder)
    filters = SearchFilters(
        min_years=payload.min_years,
        max_years=payload.max_years,
        skills=payload.skills,
        competency_type=payload.competency_type,
        industry=payload.industry,
        certification=payload.certification,
        section=payload.section,
        page_number=payload.page_number,
    )
    page = retriever.search(
        payload.query,
        mode=payload.mode,
        filters=filters,
        limit=payload.limit,
        offset=payload.offset,
        rerank=payload.rerank or settings.reranker_enabled,
    )
    return {
        "total": page.total,
        "limit": page.limit,
        "offset": page.offset,
        "mode": page.mode,
        "items": [
            {
                "chunk_id": item.chunk_id,
                "candidate_id": item.candidate_id,
                "full_name": item.full_name,
                "total_full_time_years": item.total_full_time_years,
                "page_number": item.page_number,
                "section": item.section,
                "content": item.content,
                "score": item.score,
                "keyword_score": item.keyword_score,
                "semantic_score": item.semantic_score,
                "rerank_score": item.rerank_score,
            }
            for item in page.items
        ],
    }


@router.post("/reembed")
def reembed_knowledge_base(
    payload: ReembedRequest,
    admin_user: UserRecord = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict:
    """Incrementally re-embed chunks whose model/version differs from active config."""
    settings = get_settings()
    embedder = build_embedding_provider(settings)
    indexer = KnowledgeBaseIndexer(db, embedder)
    updated = indexer.reembed_outdated_chunks(batch_size=payload.batch_size)
    db.add(
        AuditLog(
            actor=admin_user.email,
            action="reembed_knowledge_base",
            resource_type="knowledge_base",
            details_json=json.dumps({"updated_chunks": updated, "embedding_model": embedder.model_name}),
        )
    )
    db.commit()
    return {
        "updated_chunks": updated,
        "embedding_model": embedder.model_name,
        "embedding_version": getattr(embedder, "model_version", "v1"),
        "embedding_dimension": embedder.dimension,
    }

