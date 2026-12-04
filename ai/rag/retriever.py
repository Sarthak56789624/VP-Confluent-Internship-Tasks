"""Hybrid keyword + semantic pgvector retrieval with SQL metadata filtering, reranking, and pagination."""
from __future__ import annotations

import heapq
import math
import re
from dataclasses import dataclass, field
from typing import Literal, Optional

from sqlalchemy import func, or_, select, text
from sqlalchemy.orm import Session

from ai.device import run_with_cpu_fallback
from ai.embeddings.base import EmbeddingProvider
from ai.embeddings.providers import validate_embedding_dimensions
from database.models import (
    CandidateCertificationRecord,
    CandidateExperienceRecord,
    CandidateProfileRecord,
    CandidateSkillRecord,
    ResumeChunkRecord,
)


@dataclass
class SearchFilters:
    min_years: Optional[float] = None
    max_years: Optional[float] = None
    skills: list[str] = field(default_factory=list)
    competency_type: Optional[Literal["demonstrated", "claimed"]] = None
    industry: Optional[str] = None
    certification: Optional[str] = None
    section: Optional[str] = None
    page_number: Optional[int] = None
    embedding_model: Optional[str] = None
    embedding_version: Optional[str] = None


@dataclass
class RetrievalHit:
    chunk_id: str
    candidate_id: str
    full_name: Optional[str]
    total_full_time_years: float
    page_number: int
    section: str
    content: str
    score: float
    keyword_score: float = 0.0
    semantic_score: float = 0.0
    rerank_score: Optional[float] = None


@dataclass
class RetrievalPage:
    total: int
    limit: int
    offset: int
    mode: str
    items: list[RetrievalHit]


class BaseReranker:
    """Optional reranker contract with CPU fallback support."""

    def score_pairs(self, query: str, documents: list[str]) -> list[float]:
        raise NotImplementedError


class LexicalOverlapReranker(BaseReranker):
    """Fast CPU-only lexical proximity reranker (used when CrossEncoder is absent/disabled)."""

    def score_pairs(self, query: str, documents: list[str]) -> list[float]:
        q_tokens = set(re.findall(r"[a-zA-Z0-9+#.]{2,}", query.lower()))
        if not q_tokens:
            return [0.0] * len(documents)
        q_norm = re.sub(r"\s+", " ", query.lower()).strip()
        scores: list[float] = []
        for doc in documents:
            doc_lower = doc.lower()
            d_tokens = set(re.findall(r"[a-zA-Z0-9+#.]{2,}", doc_lower))
            overlap = len(q_tokens & d_tokens) / len(q_tokens)
            phrase_bonus = 0.35 if q_norm in re.sub(r"\s+", " ", doc_lower) else 0.0
            scores.append(round(overlap + phrase_bonus, 6))
        return scores


class CrossEncoderReranker(BaseReranker):
    """Optional sentence-transformers CrossEncoder reranker with CPU fallback."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        from sentence_transformers import CrossEncoder  # type: ignore

        self._cls = CrossEncoder
        self._model_name = model_name

    def score_pairs(self, query: str, documents: list[str]) -> list[float]:
        pairs = [(query, doc) for doc in documents]
        scores, _ = run_with_cpu_fallback(
            lambda: [float(s) for s in self._cls(self._model_name).predict(pairs)],
            lambda: [float(s) for s in self._cls(self._model_name, device="cpu").predict(pairs)],
            operation_name="cross_encoder_rerank",
        )
        return scores


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class RAGRetriever:
    """Scalable keyword, semantic, and hybrid retriever using bounded SQL queries."""

    def __init__(
        self,
        db: Session,
        embedding_provider: EmbeddingProvider,
        *,
        reranker: Optional[BaseReranker] = None,
        scan_batch_size: int = 200,
    ) -> None:
        self.db = db
        self.embedding_provider = embedding_provider
        self.reranker = reranker
        self.scan_batch_size = max(1, scan_batch_size)

    def _filtered_candidate_ids_stmt(self, filters: SearchFilters):
        stmt = select(CandidateProfileRecord.id)
        if filters.min_years is not None:
            stmt = stmt.where(CandidateProfileRecord.total_full_time_years >= filters.min_years)
        if filters.max_years is not None:
            stmt = stmt.where(CandidateProfileRecord.total_full_time_years <= filters.max_years)

        for skill in filters.skills:
            norm_skill = skill.strip().lower()
            skill_sub = select(CandidateSkillRecord.candidate_id).where(
                CandidateSkillRecord.normalized_name == norm_skill
            )
            if filters.competency_type:
                skill_sub = skill_sub.where(
                    CandidateSkillRecord.competency_type == filters.competency_type
                )
            stmt = stmt.where(CandidateProfileRecord.id.in_(skill_sub))

        if filters.industry:
            ind_sub = select(CandidateExperienceRecord.candidate_id).where(
                func.lower(CandidateExperienceRecord.industry) == filters.industry.strip().lower()
            )
            stmt = stmt.where(CandidateProfileRecord.id.in_(ind_sub))

        if filters.certification:
            cert_token = f"%{filters.certification.strip().lower()}%"
            cert_sub = select(CandidateCertificationRecord.candidate_id).where(
                CandidateCertificationRecord.normalized_name.like(cert_token)
            )
            stmt = stmt.where(CandidateProfileRecord.id.in_(cert_sub))

        return stmt

    def _apply_chunk_filters(self, stmt, filters: SearchFilters):
        cand_ids_sub = self._filtered_candidate_ids_stmt(filters)
        stmt = stmt.where(ResumeChunkRecord.candidate_id.in_(cand_ids_sub))
        if filters.section:
            stmt = stmt.where(ResumeChunkRecord.section == filters.section.strip().lower())
        if filters.page_number is not None:
            stmt = stmt.where(ResumeChunkRecord.page_number == filters.page_number)
        if filters.embedding_model:
            stmt = stmt.where(ResumeChunkRecord.embedding_model == filters.embedding_model)
        if filters.embedding_version:
            stmt = stmt.where(ResumeChunkRecord.embedding_version == filters.embedding_version)
        return stmt

    def _keyword_search_pool(
        self, query: str, filters: SearchFilters, *, pool_size: int
    ) -> list[tuple[ResumeChunkRecord, CandidateProfileRecord, float]]:
        tokens = re.findall(r"[a-zA-Z0-9+#.]{2,}", query.lower())
        if not tokens:
            return []

        dialect = self.db.bind.dialect.name if self.db.bind is not None else "sqlite"
        if dialect == "postgresql":
            ts_vec = func.to_tsvector("english", ResumeChunkRecord.content)
            ts_q = func.plainto_tsquery("english", query)
            rank_col = func.ts_rank_cd(ts_vec, ts_q).label("kw_score")
            stmt = (
                select(ResumeChunkRecord, CandidateProfileRecord, rank_col)
                .join(
                    CandidateProfileRecord,
                    CandidateProfileRecord.id == ResumeChunkRecord.candidate_id,
                )
                .where(ts_vec.op("@@")(ts_q))
            )
            stmt = self._apply_chunk_filters(stmt, filters)
            stmt = stmt.order_by(rank_col.desc()).limit(pool_size)
            return [(row[0], row[1], float(row[2])) for row in self.db.execute(stmt).all()]

        # Cross-dialect SQL prefilter (bounded pool, never scans whole collection into RAM)
        like_clauses = [func.lower(ResumeChunkRecord.content).like(f"%{tok}%") for tok in tokens[:8]]
        stmt = (
            select(ResumeChunkRecord, CandidateProfileRecord)
            .join(
                CandidateProfileRecord,
                CandidateProfileRecord.id == ResumeChunkRecord.candidate_id,
            )
            .where(or_(*like_clauses))
        )
        stmt = self._apply_chunk_filters(stmt, filters).limit(pool_size * 3)

        scored: list[tuple[ResumeChunkRecord, CandidateProfileRecord, float]] = []
        for chunk, cand in self.db.execute(stmt).all():
            lower_content = chunk.content.lower()
            hits = sum(
                1
                for tok in tokens
                if re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", lower_content)
            )
            if hits > 0:
                score = hits / len(tokens)
                scored.append((chunk, cand, float(score)))
        scored.sort(key=lambda item: item[2], reverse=True)
        return scored[:pool_size]

    def _semantic_search_pool(
        self, query: str, filters: SearchFilters, *, pool_size: int
    ) -> list[tuple[ResumeChunkRecord, CandidateProfileRecord, float]]:
        q_vecs = self.embedding_provider.embed_texts([query], batch_size=1)
        validate_embedding_dimensions(q_vecs, self.embedding_provider.dimension)
        q_vec = q_vecs[0]

        dialect = self.db.bind.dialect.name if self.db.bind is not None else "sqlite"
        if dialect == "postgresql":
            dist_col = ResumeChunkRecord.embedding.cosine_distance(q_vec).label("cos_dist")
            stmt = (
                select(ResumeChunkRecord, CandidateProfileRecord, (1.0 - dist_col).label("sim"))
                .join(
                    CandidateProfileRecord,
                    CandidateProfileRecord.id == ResumeChunkRecord.candidate_id,
                )
                .where(ResumeChunkRecord.embedding.is_not(None))
                .where(ResumeChunkRecord.embedding_dim == self.embedding_provider.dimension)
            )
            stmt = self._apply_chunk_filters(stmt, filters)
            stmt = stmt.order_by(dist_col.asc()).limit(pool_size)
            return [(row[0], row[1], float(row[2])) for row in self.db.execute(stmt).all()]

        # Keyset cursor pagination for SQLite fallback: O(N) time and O(scan_batch_size + pool_size) RAM
        top_heap: list[tuple[float, str, ResumeChunkRecord, CandidateProfileRecord]] = []
        last_id: Optional[str] = None
        base_stmt = (
            select(ResumeChunkRecord, CandidateProfileRecord)
            .join(
                CandidateProfileRecord,
                CandidateProfileRecord.id == ResumeChunkRecord.candidate_id,
            )
            .where(ResumeChunkRecord.embedding.is_not(None))
            .where(ResumeChunkRecord.embedding_dim == self.embedding_provider.dimension)
            .order_by(ResumeChunkRecord.id)
        )
        base_stmt = self._apply_chunk_filters(base_stmt, filters)

        while True:
            page_stmt = base_stmt if last_id is None else base_stmt.where(ResumeChunkRecord.id > last_id)
            batch = self.db.execute(page_stmt.limit(self.scan_batch_size)).all()
            if not batch:
                break
            for chunk, cand in batch:
                last_id = chunk.id
                if chunk.embedding is None or len(chunk.embedding) != len(q_vec):
                    continue
                sim = _cosine_similarity(q_vec, chunk.embedding)
                entry = (sim, chunk.id, chunk, cand)
                if len(top_heap) < pool_size:
                    heapq.heappush(top_heap, entry)
                elif sim > top_heap[0][0]:
                    heapq.heapreplace(top_heap, entry)
            if len(batch) < self.scan_batch_size:
                break

        top_sorted = sorted(top_heap, key=lambda item: item[0], reverse=True)
        return [(chunk, cand, float(sim)) for sim, _cid, chunk, cand in top_sorted]

    def search(
        self,
        query: str,
        *,
        mode: Literal["hybrid", "keyword", "semantic"] = "hybrid",
        filters: Optional[SearchFilters] = None,
        limit: int = 10,
        offset: int = 0,
        rerank: bool = False,
        min_score: float = 0.0,
    ) -> RetrievalPage:
        """Retrieve relevant resume chunks using keyword, semantic, or RRF hybrid search."""
        active_filters = filters or SearchFilters()
        safe_limit = max(1, min(limit, 100))
        safe_offset = max(0, offset)
        pool_size = max(safe_limit + safe_offset, 25) * 2

        kw_hits = (
            self._keyword_search_pool(query, active_filters, pool_size=pool_size)
            if mode in ("keyword", "hybrid")
            else []
        )
        sem_hits = (
            self._semantic_search_pool(query, active_filters, pool_size=pool_size)
            if mode in ("semantic", "hybrid")
            else []
        )

        merged: dict[str, RetrievalHit] = {}
        rrf_k = 60.0

        for rank, (chunk, cand, kw_score) in enumerate(kw_hits, start=1):
            hit = RetrievalHit(
                chunk_id=chunk.id,
                candidate_id=cand.id,
                full_name=cand.full_name,
                total_full_time_years=cand.total_full_time_years,
                page_number=chunk.page_number,
                section=chunk.section,
                content=chunk.content,
                score=kw_score if mode == "keyword" else (1.0 / (rrf_k + rank)),
                keyword_score=kw_score,
            )
            merged[chunk.id] = hit

        for rank, (chunk, cand, sem_score) in enumerate(sem_hits, start=1):
            rrf_add = 1.0 / (rrf_k + rank)
            if chunk.id in merged:
                merged[chunk.id].semantic_score = sem_score
                if mode == "hybrid":
                    merged[chunk.id].score += rrf_add
            else:
                merged[chunk.id] = RetrievalHit(
                    chunk_id=chunk.id,
                    candidate_id=cand.id,
                    full_name=cand.full_name,
                    total_full_time_years=cand.total_full_time_years,
                    page_number=chunk.page_number,
                    section=chunk.section,
                    content=chunk.content,
                    score=sem_score if mode == "semantic" else rrf_add,
                    semantic_score=sem_score,
                )

        ranked = [h for h in merged.values() if h.score >= min_score]
        ranked.sort(key=lambda h: h.score, reverse=True)

        if rerank and ranked:
            reranker = self.reranker or LexicalOverlapReranker()
            rerank_cap = min(len(ranked), max(safe_limit + safe_offset, 20))
            head = ranked[:rerank_cap]
            rr_scores = reranker.score_pairs(query, [h.content for h in head])
            for hit, rr_score in zip(head, rr_scores):
                hit.rerank_score = rr_score
                hit.score = round(0.6 * rr_score + 0.4 * hit.score, 6)
            head.sort(key=lambda h: h.score, reverse=True)
            ranked = head + ranked[rerank_cap:]

        total = len(ranked)
        paged_items = ranked[safe_offset : safe_offset + safe_limit]
        return RetrievalPage(
            total=total,
            limit=safe_limit,
            offset=safe_offset,
            mode=mode,
            items=paged_items,
        )

