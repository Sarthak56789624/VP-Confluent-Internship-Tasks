"""Scale & performance regression tests for 1,000+ resume readiness."""
from alembic import command
from alembic.config import Config

from agent.spelling import _VOCAB_CACHE, resolve_query_spelling
from agent.tools import RecruitmentToolkit
from ai.embeddings.providers import HashingEmbeddingProvider, build_embedding_provider
from ai.extraction.schema import CandidateProfile, ContactInfo, ExperienceSummary, SkillEntry
from ai.rag.indexer import KnowledgeBaseIndexer
from backend.core.config import Settings, get_settings
from database.session import init_db_session


def test_embedding_provider_cache_and_high_volume_tool_pagination(tmp_path, monkeypatch):
    db_path = tmp_path / "scale_250.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    get_settings.cache_clear()
    command.upgrade(Config("alembic.ini"), "head")

    # Provider singleton cache returns identical instance for identical config
    cfg = Settings(_env_file=None, embedding_provider="hashing", embedding_dimension=64)
    e1 = build_embedding_provider(cfg)
    e2 = build_embedding_provider(cfg)
    assert e1 is e2

    db = init_db_session(get_settings())()
    try:
        embedder = HashingEmbeddingProvider(dimension=64)
        indexer = KnowledgeBaseIndexer(db, embedder)

        # Seed 225 candidates (> old 200 cap) to ensure tool pagination scans past 200
        for idx in range(225):
            skill_name = "Kubernetes" if idx == 224 else "Java"
            prof = CandidateProfile(
                contact=ContactInfo(full_name=f"Candidate {idx:03d}"),
                skills=[SkillEntry(name=skill_name, competency_type="demonstrated")],
                experience_summary=ExperienceSummary(total_full_time_months=60, total_full_time_years=5.0),
            )
            row = indexer.upsert_candidate(prof, content_hash=f"scale_{idx}")
            indexer.index_chunks(
                candidate_id=row.id,
                pages=[f"Candidate {idx:03d} {skill_name} engineer with 5 years experience"],
                chunk_size=400,
                chunk_overlap=40,
            )
        db.commit()

        tk = RecruitmentToolkit(db, embedder)
        res = tk.search_skills(skills=["Kubernetes"])
        assert res["count"] == 1
        assert len(res["candidate_ids"]) == 1

        # Spell-check vocabulary caches by DB + row count and finds misspelled Kubernetes across >200 candidates
        _VOCAB_CACHE.clear()
        s1 = resolve_query_spelling("Find Kubernets engineers", db=db)
        assert s1.corrected_query == "Find kubernetes engineers"
        assert any(sg.corrected == "kubernetes" for sg in s1.suggestions)
        cache_size_after_first = len(_VOCAB_CACHE)
        s2 = resolve_query_spelling("Find Kubernets engineers", db=db)
        assert s2.corrected_query == s1.corrected_query
        assert len(_VOCAB_CACHE) == cache_size_after_first
    finally:
        db.close()
        get_settings.cache_clear()


def test_vercel_entrypoint_and_serverless_config(monkeypatch):
    from api.index import app as vercel_app

    assert vercel_app is not None
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("DATABASE_URL", "postgres://user:pass@ep-cool-db.neon.tech/neondb?sslmode=require")
    get_settings.cache_clear()
    cfg = Settings(_env_file=None)
    assert cfg.database_url.startswith("postgresql+psycopg://")
    assert str(cfg.data_dir).replace("\\", "/").startswith("/tmp/resume_intel")
    get_settings.cache_clear()
