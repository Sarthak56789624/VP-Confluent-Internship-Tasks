"""Tests for Phase 4 normalized schema, chunking, embeddings, incremental indexing, and API."""
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import select

from ai.embeddings.providers import HashingEmbeddingProvider, validate_embedding_dimensions
from ai.extraction.schema import (
    CandidateProfile,
    CertificationEntry,
    ContactInfo,
    EmploymentEntry,
    EvidenceSpan,
    ExperienceSummary,
    ProjectEntry,
    SkillEntry,
)
from ai.rag.chunker import chunk_pages
from ai.rag.indexer import KnowledgeBaseIndexer
from ai.rag.retriever import RAGRetriever
from backend.core.config import get_settings
from backend.core.exceptions import AIProviderError
from backend.main import create_app
from database.models import (
    CandidateCertificationRecord,
    CandidateExperienceRecord,
    CandidateProjectRecord,
    CandidateSkillRecord,
    ResumeChunkRecord,
)
from database.session import init_db_session


def test_chunker_respects_size_overlap_page_and_section():
    pages = [
        "SUMMARY\nExperienced engineer building distributed systems.\n\n"
        "EXPERIENCE\n" + " ".join(["Implemented FastAPI PostgreSQL pipelines."] * 15),
        "PROJECTS\nBuilt pgvector semantic search service.",
    ]
    chunks = chunk_pages(pages, chunk_size=180, chunk_overlap=40)

    assert len(chunks) >= 3
    assert chunks[0].page_number == 1
    assert chunks[0].section == "summary"
    exp_chunks = [c for c in chunks if c.section == "experience"]
    assert len(exp_chunks) >= 2
    # Verify overlap exists between consecutive chunks within the same section
    tail = exp_chunks[0].content[-20:]
    assert tail.split()[-1] in exp_chunks[1].content

    proj_chunks = [c for c in chunks if c.section == "projects"]
    assert proj_chunks[0].page_number == 2


def test_embedding_dimension_validation():
    provider = HashingEmbeddingProvider(dimension=128)
    vecs = provider.embed_texts(["Python FastAPI pgvector"], batch_size=2)
    assert len(vecs) == 1
    assert len(vecs[0]) == 128

    with pytest.raises(AIProviderError):
        validate_embedding_dimensions([[0.1, 0.2, 0.3]], expected_dim=128)

    with pytest.raises(AIProviderError):
        validate_embedding_dimensions([[float("nan")] * 4], expected_dim=4)


def test_incremental_indexing_normalized_tables_and_model_reembedding(tmp_path, monkeypatch):
    db_path = tmp_path / "phase4_kb.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    get_settings.cache_clear()
    command.upgrade(Config("alembic.ini"), "head")

    session_factory = init_db_session(get_settings())
    db = session_factory()
    try:
        v1 = HashingEmbeddingProvider(model_name="hash-test", model_version="v1", dimension=64)
        indexer = KnowledgeBaseIndexer(db, v1)

        profile = CandidateProfile(
            contact=ContactInfo(full_name="Maya Lin", location="Seattle"),
            skills=[
                SkillEntry(name="Python", category="lang", competency_type="demonstrated", evidence=[EvidenceSpan(quote="Python", page_number=1)]),
                SkillEntry(name="Rust", category="lang", competency_type="claimed", evidence=[EvidenceSpan(quote="Rust", page_number=1)]),
            ],
            experience=[
                EmploymentEntry(company="BioHealth", job_title="ML Lead", start_ym="2021-01", end_ym="2024-01", industry="Healthcare")
            ],
            experience_summary=ExperienceSummary(total_full_time_months=36, total_full_time_years=3.0),
            projects=[ProjectEntry(name="FHIR API", technologies=["Python", "AWS"])],
            certifications=[CertificationEntry(name="AWS ML Specialty", issuer="AWS", year="2022")],
        )
        pages = ["SKILLS\nPython, Rust", "PROJECTS\nFHIR API on AWS"]

        cand = indexer.upsert_candidate(profile, content_hash="hash1")
        stats1 = indexer.index_chunks(candidate_id=cand.id, pages=pages, chunk_size=200, chunk_overlap=30)
        db.commit()

        assert stats1.total_chunks == 2
        assert stats1.embedded_chunks == 2
        assert stats1.reused_chunks == 0
        assert len(db.execute(select(CandidateSkillRecord)).scalars().all()) == 2
        assert len(db.execute(select(CandidateExperienceRecord)).scalars().all()) == 1
        assert len(db.execute(select(CandidateProjectRecord)).scalars().all()) == 1
        assert len(db.execute(select(CandidateCertificationRecord)).scalars().all()) == 1

        # Edit only page 2 -> page 1 chunk is reused incrementally!
        pages_updated = ["SKILLS\nPython, Rust", "PROJECTS\nFHIR API on AWS with Kubernetes"]
        stats2 = indexer.index_chunks(candidate_id=cand.id, pages=pages_updated, chunk_size=200, chunk_overlap=30)
        db.commit()
        assert stats2.reused_chunks == 1
        assert stats2.embedded_chunks == 1

        # Upgrade model version v1 -> v2 and verify bounded batch re-embedding
        v2 = HashingEmbeddingProvider(model_name="hash-test", model_version="v2", dimension=96)
        indexer_v2 = KnowledgeBaseIndexer(db, v2)
        reembedded = indexer_v2.reembed_outdated_chunks(batch_size=1)
        db.commit()
        assert reembedded == 2

        rows = db.execute(select(ResumeChunkRecord)).scalars().all()
        assert all(r.embedding_version == "v2" and r.embedding_dim == 96 and len(r.embedding) == 96 for r in rows)
    finally:
        db.close()
        get_settings.cache_clear()


def test_bounded_scan_batching_retrieves_across_batches(tmp_path, monkeypatch):
    db_path = tmp_path / "bounded_scan.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    get_settings.cache_clear()
    command.upgrade(Config("alembic.ini"), "head")

    db = init_db_session(get_settings())()
    try:
        embedder = HashingEmbeddingProvider(dimension=64)
        indexer = KnowledgeBaseIndexer(db, embedder)
        for i in range(6):
            cand = indexer.upsert_candidate(
                CandidateProfile(
                    contact=ContactInfo(full_name=f"Cand {i}"),
                    experience_summary=ExperienceSummary(total_full_time_months=24, total_full_time_years=2.0),
                ),
                content_hash=f"h{i}",
            )
            text = "Kubernetes Python microservices" if i == 5 else f"Accounting ledger audit {i}"
            indexer.index_chunks(candidate_id=cand.id, pages=[text], chunk_size=200, chunk_overlap=20)
        db.commit()

        # Scan in tiny batches of 2 and still find Cand 5 at the end
        retriever = RAGRetriever(db, embedder, scan_batch_size=2)
        res = retriever.search("Kubernetes Python microservices", mode="semantic", limit=1)
        assert len(res.items) == 1
        assert res.items[0].full_name == "Cand 5"
    finally:
        db.close()
        get_settings.cache_clear()


def test_knowledge_base_api_index_search_and_reembed(tmp_path, monkeypatch):
    db_path = tmp_path / "rag_api.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RESUME_STORAGE_DIR", str(tmp_path / "data" / "resumes"))
    monkeypatch.setenv("EXTRACTION_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    monkeypatch.setenv("EMBEDDING_DIMENSION", "64")
    get_settings.cache_clear()

    command.upgrade(Config("alembic.ini"), "head")
    app = create_app()

    with TestClient(app) as client:
        tok = client.post(
            "/api/v1/auth/setup-admin",
            json={"email": "admin@test.local", "full_name": "Admin", "password": "secret123"},
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {tok}"}

        profile_json = CandidateProfile(
            contact=ContactInfo(full_name="Priya Nair", location="Bengaluru"),
            skills=[SkillEntry(name="PyTorch", category="ml", competency_type="demonstrated")],
            experience=[EmploymentEntry(company="CareAI", job_title="ML Engineer", start_ym="2020-01", end_ym="2025-01", industry="Healthcare")],
            experience_summary=ExperienceSummary(total_full_time_months=60, total_full_time_years=5.0),
        ).model_dump(mode="json")

        idx_resp = client.post(
            "/api/v1/knowledge-base/index",
            headers=headers,
            json={
                "pages": ["EXPERIENCE\nBuilt PyTorch radiology models for Healthcare diagnostics."],
                "profile": profile_json,
            },
        )
        assert idx_resp.status_code == 200
        assert idx_resp.json()["embedded_chunks"] >= 1
        assert idx_resp.json()["embedding_dimension"] == 64

        search_resp = client.post(
            "/api/v1/knowledge-base/search",
            headers=headers,
            json={
                "query": "PyTorch healthcare diagnostics",
                "mode": "hybrid",
                "min_years": 4.0,
                "skills": ["PyTorch"],
                "competency_type": "demonstrated",
                "industry": "Healthcare",
                "rerank": True,
                "limit": 5,
                "offset": 0,
            },
        )
        assert search_resp.status_code == 200
        data = search_resp.json()
        assert data["total"] == 1
        assert data["items"][0]["full_name"] == "Priya Nair"
        assert data["items"][0]["rerank_score"] is not None

        reembed_resp = client.post("/api/v1/knowledge-base/reembed", headers=headers, json={"batch_size": 10})
        assert reembed_resp.status_code == 200
        assert reembed_resp.json()["updated_chunks"] == 0

    get_settings.cache_clear()

