"""Incremental knowledge-base indexer, normalized persistence, and model re-embedding."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

from sqlalchemy import delete, or_, select
from sqlalchemy.orm import Session

from ai.embeddings.base import EmbeddingProvider
from ai.embeddings.providers import validate_embedding_dimensions
from ai.extraction.schema import CandidateProfile
from ai.rag.chunker import ChunkPayload, chunk_pages
from database.models import (
    CandidateCertificationRecord,
    CandidateExperienceRecord,
    CandidateProfileRecord,
    CandidateProjectRecord,
    CandidateSkillRecord,
    EmbeddingModelVersion,
    ResumeChunkRecord,
)


@dataclass
class IndexStats:
    candidate_id: str
    total_chunks: int
    embedded_chunks: int
    reused_chunks: int
    deleted_chunks: int


class KnowledgeBaseIndexer:
    """Persists normalized candidate records and incrementally indexes versioned embeddings."""

    def __init__(self, db: Session, embedding_provider: EmbeddingProvider) -> None:
        self.db = db
        self.embedding_provider = embedding_provider
        self.model_name = embedding_provider.model_name
        self.model_version = getattr(embedding_provider, "model_version", "v1")
        self.dimension = embedding_provider.dimension

    def ensure_model_registered(self) -> EmbeddingModelVersion:
        existing = self.db.execute(
            select(EmbeddingModelVersion).where(
                EmbeddingModelVersion.model_name == self.model_name,
                EmbeddingModelVersion.model_version == self.model_version,
            )
        ).scalar_one_or_none()
        if existing is not None:
            if existing.dimension != self.dimension:
                raise ValueError(
                    f"Registered dimension ({existing.dimension}) for {self.model_name}@{self.model_version} "
                    f"does not match provider dimension ({self.dimension})."
                )
            return existing

        row = EmbeddingModelVersion(
            model_name=self.model_name,
            model_version=self.model_version,
            dimension=self.dimension,
            is_active=True,
        )
        self.db.add(row)
        self.db.flush()
        return row

    def upsert_candidate(
        self,
        profile: CandidateProfile,
        *,
        content_hash: str,
        resume_id: Optional[str] = None,
        candidate_id: Optional[str] = None,
    ) -> CandidateProfileRecord:
        """Create or update a CandidateProfileRecord and its normalized child tables."""
        record: Optional[CandidateProfileRecord] = None
        if candidate_id:
            record = self.db.get(CandidateProfileRecord, candidate_id)
        elif resume_id:
            record = self.db.execute(
                select(CandidateProfileRecord).where(CandidateProfileRecord.resume_id == resume_id)
            ).scalar_one_or_none()

        meta = profile.extraction_metadata
        serialized = json.dumps(profile.model_dump(mode="json"), ensure_ascii=False)

        if record is None:
            record = CandidateProfileRecord(
                resume_id=resume_id,
                content_hash=content_hash,
                full_name=profile.contact.full_name,
                location=profile.contact.location,
                total_full_time_months=profile.experience_summary.total_full_time_months,
                total_full_time_years=profile.experience_summary.total_full_time_years,
                has_uncertain_fields=bool(profile.uncertain_items),
                provider=meta.provider if meta else "unknown",
                schema_version=profile.schema_version,
                profile_json=serialized,
            )
            self.db.add(record)
            self.db.flush()
        else:
            record.content_hash = content_hash
            record.full_name = profile.contact.full_name
            record.location = profile.contact.location
            record.total_full_time_months = profile.experience_summary.total_full_time_months
            record.total_full_time_years = profile.experience_summary.total_full_time_years
            record.has_uncertain_fields = bool(profile.uncertain_items)
            record.provider = meta.provider if meta else record.provider
            record.schema_version = profile.schema_version
            record.profile_json = serialized

            # Replace normalized child records cleanly
            for model_cls in (
                CandidateExperienceRecord,
                CandidateSkillRecord,
                CandidateProjectRecord,
                CandidateCertificationRecord,
            ):
                self.db.execute(delete(model_cls).where(model_cls.candidate_id == record.id))

        for exp in profile.experience:
            self.db.add(
                CandidateExperienceRecord(
                    candidate_id=record.id,
                    company=exp.company,
                    job_title=exp.job_title,
                    start_ym=exp.start_ym,
                    end_ym=exp.end_ym,
                    is_current=exp.is_current,
                    is_internship=exp.is_internship,
                    industry=exp.industry,
                    missing_dates=exp.missing_dates,
                    page_number=exp.evidence[0].page_number if exp.evidence else None,
                    responsibilities_json=json.dumps(exp.responsibilities, ensure_ascii=False),
                )
            )

        for sk in profile.skills:
            self.db.add(
                CandidateSkillRecord(
                    candidate_id=record.id,
                    skill_name=sk.name,
                    normalized_name=sk.name.strip().lower(),
                    category=sk.category.strip().lower(),
                    competency_type=sk.competency_type,
                    page_number=sk.evidence[0].page_number if sk.evidence else None,
                )
            )

        for proj in profile.projects:
            self.db.add(
                CandidateProjectRecord(
                    candidate_id=record.id,
                    name=proj.name,
                    role=proj.role,
                    description=proj.description,
                    technologies_json=json.dumps(proj.technologies, ensure_ascii=False),
                    page_number=proj.evidence[0].page_number if proj.evidence else None,
                )
            )

        for cert in profile.certifications:
            self.db.add(
                CandidateCertificationRecord(
                    candidate_id=record.id,
                    name=cert.name,
                    normalized_name=cert.name.strip().lower(),
                    issuer=cert.issuer,
                    year=cert.year,
                    page_number=cert.evidence[0].page_number if cert.evidence else None,
                )
            )

        self.db.flush()
        return record

    def index_chunks(
        self,
        *,
        candidate_id: str,
        pages: list[str],
        resume_id: Optional[str] = None,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        embed_batch_size: int = 16,
        metadata: Optional[dict] = None,
    ) -> IndexStats:
        """Incrementally update chunks and embeddings for a candidate without re-embedding unchanged chunks."""
        self.ensure_model_registered()
        new_chunks: list[ChunkPayload] = chunk_pages(
            pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

        existing_rows = (
            self.db.execute(
                select(ResumeChunkRecord)
                .where(ResumeChunkRecord.candidate_id == candidate_id)
                .order_by(ResumeChunkRecord.chunk_index)
            )
            .scalars()
            .all()
        )
        by_index = {row.chunk_index: row for row in existing_rows}

        to_embed: list[ChunkPayload] = []
        reused = 0
        for ch in new_chunks:
            old = by_index.get(ch.chunk_index)
            if (
                old is not None
                and old.chunk_hash == ch.chunk_hash
                and old.embedding_model == self.model_name
                and old.embedding_version == self.model_version
                and old.embedding_dim == self.dimension
                and old.embedding is not None
            ):
                reused += 1
            else:
                to_embed.append(ch)

        if to_embed:
            vectors = self.embedding_provider.embed_texts(
                [c.content for c in to_embed], batch_size=embed_batch_size
            )
            validate_embedding_dimensions(vectors, self.dimension)

            for ch, vec in zip(to_embed, vectors):
                meta_json = json.dumps(
                    {**(metadata or {}), "page_number": ch.page_number, "section": ch.section},
                    ensure_ascii=False,
                )
                old = by_index.get(ch.chunk_index)
                if old is not None:
                    old.resume_id = resume_id
                    old.chunk_hash = ch.chunk_hash
                    old.content = ch.content
                    old.page_number = ch.page_number
                    old.section = ch.section
                    old.metadata_json = meta_json
                    old.embedding_model = self.model_name
                    old.embedding_version = self.model_version
                    old.embedding_dim = self.dimension
                    old.embedding = vec
                else:
                    self.db.add(
                        ResumeChunkRecord(
                            resume_id=resume_id,
                            candidate_id=candidate_id,
                            chunk_index=ch.chunk_index,
                            chunk_hash=ch.chunk_hash,
                            content=ch.content,
                            page_number=ch.page_number,
                            section=ch.section,
                            metadata_json=meta_json,
                            embedding_model=self.model_name,
                            embedding_version=self.model_version,
                            embedding_dim=self.dimension,
                            embedding=vec,
                        )
                    )

        # Delete stale trailing chunks if the updated resume became shorter
        valid_indices = {c.chunk_index for c in new_chunks}
        deleted = 0
        for idx, old in by_index.items():
            if idx not in valid_indices:
                self.db.delete(old)
                deleted += 1

        self.db.flush()
        return IndexStats(
            candidate_id=candidate_id,
            total_chunks=len(new_chunks),
            embedded_chunks=len(to_embed),
            reused_chunks=reused,
            deleted_chunks=deleted,
        )

    def reembed_outdated_chunks(self, *, batch_size: int = 32) -> int:
        """Stream outdated chunks in bounded batches and re-embed with the current model version."""
        self.ensure_model_registered()
        updated = 0
        step = max(1, batch_size)
        while True:
            batch = (
                self.db.execute(
                    select(ResumeChunkRecord)
                    .where(
                        or_(
                            ResumeChunkRecord.embedding_model != self.model_name,
                            ResumeChunkRecord.embedding_version != self.model_version,
                            ResumeChunkRecord.embedding_dim != self.dimension,
                            ResumeChunkRecord.embedding.is_(None),
                        )
                    )
                    .order_by(ResumeChunkRecord.id)
                    .limit(step)
                )
                .scalars()
                .all()
            )
            if not batch:
                break

            vectors = self.embedding_provider.embed_texts(
                [row.content for row in batch], batch_size=step
            )
            validate_embedding_dimensions(vectors, self.dimension)

            for row, vec in zip(batch, vectors):
                row.embedding_model = self.model_name
                row.embedding_version = self.model_version
                row.embedding_dim = self.dimension
                row.embedding = vec
                updated += 1
            self.db.flush()

        return updated

