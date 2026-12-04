"""Retrieval evaluation tests using relevant, irrelevant, filtered, and paginated queries."""
from alembic import command
from alembic.config import Config

from ai.embeddings.providers import HashingEmbeddingProvider
from ai.extraction.schema import (
    CandidateProfile,
    CertificationEntry,
    ContactInfo,
    EmploymentEntry,
    ExperienceSummary,
    SkillEntry,
)
from ai.rag.indexer import KnowledgeBaseIndexer
from ai.rag.retriever import RAGRetriever, SearchFilters
from backend.core.config import get_settings
from database.session import init_db_session


def _seed_evaluation_corpus(db, embedder):
    indexer = KnowledgeBaseIndexer(db, embedder)
    corpus = [
        (
            CandidateProfile(
                contact=ContactInfo(full_name="Dr. Maya Lin"),
                skills=[
                    SkillEntry(name="Python", competency_type="demonstrated"),
                    SkillEntry(name="PyTorch", competency_type="demonstrated"),
                    SkillEntry(name="Rust", competency_type="claimed"),
                ],
                experience=[
                    EmploymentEntry(company="BioHealth", job_title="Lead ML Engineer", start_ym="2020-01", end_ym="2025-01", industry="Healthcare")
                ],
                experience_summary=ExperienceSummary(total_full_time_months=60, total_full_time_years=5.0),
                certifications=[CertificationEntry(name="AWS Certified Machine Learning")],
            ),
            [
                "EXPERIENCE\nLead ML Engineer at BioHealth deploying clinical NLP PyTorch models on AWS EKS Kubernetes.",
                "SKILLS\nPython, PyTorch, AWS, Rust.",
            ],
        ),
        (
            CandidateProfile(
                contact=ContactInfo(full_name="Shrawan Kumar"),
                skills=[
                    SkillEntry(name="Ultrasonic Testing", competency_type="demonstrated"),
                    SkillEntry(name="ASME", competency_type="demonstrated"),
                ],
                experience=[
                    EmploymentEntry(company="Offshore Co", job_title="Inspection Engineer", start_ym="2016-05", end_ym="2026-05", industry="Oil & Gas")
                ],
                experience_summary=ExperienceSummary(total_full_time_months=120, total_full_time_years=10.0),
                certifications=[CertificationEntry(name="ASNT Level II Radiography and Ultrasonic Testing")],
            ),
            [
                "EXPERIENCE\nInspection Engineer handling offshore piping, ASME pressure vessels, and ultrasonic testing.",
                "CERTIFICATIONS\nASNT Level II Radiography and Ultrasonic Testing.",
            ],
        ),
        (
            CandidateProfile(
                contact=ContactInfo(full_name="Elena Rostova"),
                skills=[
                    SkillEntry(name="React", competency_type="demonstrated"),
                    SkillEntry(name="TypeScript", competency_type="demonstrated"),
                ],
                experience=[
                    EmploymentEntry(company="ShopFlow", job_title="Frontend Architect", start_ym="2021-01", end_ym="2025-01", industry="E-Commerce")
                ],
                experience_summary=ExperienceSummary(total_full_time_months=48, total_full_time_years=4.0),
            ),
            [
                "EXPERIENCE\nFrontend Architect building accessible React, TypeScript, and Vite e-commerce storefronts.",
            ],
        ),
        (
            CandidateProfile(
                contact=ContactInfo(full_name="Carlos Mendez"),
                skills=[
                    SkillEntry(name="Java", competency_type="demonstrated"),
                    SkillEntry(name="Spring Boot", competency_type="demonstrated"),
                ],
                experience=[
                    EmploymentEntry(company="BankCore", job_title="Backend Engineer", start_ym="2019-01", end_ym="2025-01", industry="FinTech")
                ],
                experience_summary=ExperienceSummary(total_full_time_months=72, total_full_time_years=6.0),
            ),
            [
                "EXPERIENCE\nBackend Engineer developing high-throughput Java Spring Boot payment clearing ledgers.",
            ],
        ),
    ]

    for idx, (profile, pages) in enumerate(corpus):
        cand = indexer.upsert_candidate(profile, content_hash=f"eval_{idx}")
        indexer.index_chunks(candidate_id=cand.id, pages=pages, chunk_size=400, chunk_overlap=60)
    db.commit()


def test_retrieval_evaluation_relevant_vs_irrelevant_queries(tmp_path, monkeypatch):
    db_path = tmp_path / "eval.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    get_settings.cache_clear()
    command.upgrade(Config("alembic.ini"), "head")

    db = init_db_session(get_settings())()
    try:
        embedder = HashingEmbeddingProvider(dimension=256)
        _seed_evaluation_corpus(db, embedder)
        retriever = RAGRetriever(db, embedder)

        relevant_cases = [
            ("clinical NLP PyTorch AWS Kubernetes", "Dr. Maya Lin"),
            ("offshore piping ASME pressure vessels ultrasonic testing", "Shrawan Kumar"),
            ("React TypeScript Vite storefronts", "Elena Rostova"),
            ("Java Spring Boot payment clearing ledgers", "Carlos Mendez"),
        ]

        # Evaluate top-1 accuracy across keyword, semantic, and hybrid+rerank modes
        for mode in ("keyword", "semantic", "hybrid"):
            top1_hits = 0
            for query, expected_name in relevant_cases:
                res = retriever.search(query, mode=mode, rerank=(mode == "hybrid"), limit=3)
                assert res.items, f"Expected hits for relevant query '{query}' in mode={mode}"
                if res.items[0].full_name == expected_name:
                    top1_hits += 1
            assert top1_hits == len(relevant_cases), f"Expected 100% top-1 accuracy in mode={mode}"

        # Irrelevant queries must return zero keyword matches and strictly lower semantic similarity
        irrelevant_queries = [
            "marine biologist coral reef scuba diving",
            "aerospace liquid rocket propulsion turbopump",
        ]
        for irr_q in irrelevant_queries:
            kw_res = retriever.search(irr_q, mode="keyword", limit=5)
            assert kw_res.total == 0
            sem_res = retriever.search(irr_q, mode="semantic", limit=5)
            max_irr_sim = max((h.semantic_score for h in sem_res.items), default=0.0)
            assert max_irr_sim < 0.25
    finally:
        db.close()
        get_settings.cache_clear()


def test_retrieval_metadata_filters_and_pagination(tmp_path, monkeypatch):
    db_path = tmp_path / "eval_filters.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    get_settings.cache_clear()
    command.upgrade(Config("alembic.ini"), "head")

    db = init_db_session(get_settings())()
    try:
        embedder = HashingEmbeddingProvider(dimension=128)
        _seed_evaluation_corpus(db, embedder)
        retriever = RAGRetriever(db, embedder)

        # Claimed vs demonstrated skill filter: Rust is only 'claimed', not 'demonstrated'
        demo_rust = retriever.search(
            "Rust Python",
            mode="hybrid",
            filters=SearchFilters(skills=["Rust"], competency_type="demonstrated"),
        )
        assert demo_rust.total == 0

        claimed_rust = retriever.search(
            "Rust Python",
            mode="hybrid",
            filters=SearchFilters(skills=["Rust"], competency_type="claimed"),
        )
        assert claimed_rust.total >= 1
        assert all(item.full_name == "Dr. Maya Lin" for item in claimed_rust.items)

        # Certification + experience + page_number filter
        cert_filtered = retriever.search(
            "ultrasonic testing",
            mode="hybrid",
            filters=SearchFilters(min_years=8.0, certification="ASNT Level II", page_number=2),
        )
        assert cert_filtered.total == 1
        assert cert_filtered.items[0].full_name == "Shrawan Kumar"
        assert cert_filtered.items[0].page_number == 2

        # Pagination check across all candidates with >= 4 years experience
        page1 = retriever.search("Engineer", mode="keyword", filters=SearchFilters(min_years=4.0), limit=1, offset=0)
        page2 = retriever.search("Engineer", mode="keyword", filters=SearchFilters(min_years=4.0), limit=1, offset=1)
        assert page1.total >= 2
        assert len(page1.items) == 1
        assert len(page2.items) == 1
        assert page1.items[0].chunk_id != page2.items[0].chunk_id
    finally:
        db.close()
        get_settings.cache_clear()

