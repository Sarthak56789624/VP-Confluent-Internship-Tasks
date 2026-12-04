"""Evaluation and compliance tests for Phase 7 Candidate Ranking & Recommendation Engine."""
import math

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from agent.spec import MandatoryCriteria, PreferredCriteria, SearchSpecification
from ai.embeddings.providers import HashingEmbeddingProvider
from ai.extraction.schema import (
    CandidateProfile,
    CertificationEntry,
    ContactInfo,
    EmploymentEntry,
    EvidencedValue,
    EvidenceSpan,
    ExperienceSummary,
    ProjectEntry,
    SkillEntry,
    UncertainFlag,
)
from ai.rag.indexer import KnowledgeBaseIndexer
from ai.ranking.engine import CandidateRankingEngine
from ai.ranking.models import SCORE_DISCLAIMER, RankingWeights
from ai.ranking.scorers import LearningToRankAdapter
from backend.core.config import get_settings
from backend.main import create_app
from database.session import init_db_session


def _ndcg_at_k(predicted_ids: list[str], relevance_by_id: dict[str, int], k: int = 4) -> float:
    def _dcg(order: list[str]) -> float:
        return sum(
            (2 ** relevance_by_id[cid] - 1) / math.log2(idx + 2)
            for idx, cid in enumerate(order[:k])
        )

    ideal_order = sorted(predicted_ids, key=lambda cid: relevance_by_id[cid], reverse=True)
    idcg = _dcg(ideal_order)
    return 1.0 if idcg == 0 else _dcg(predicted_ids) / idcg


def _seed_labelled_ranking_pool(db, embedder) -> dict[str, str]:
    """Seed 4 candidates with clear human-labelled ordering for Python + Healthcare ML search."""
    indexer = KnowledgeBaseIndexer(db, embedder)
    specs = [
        (
            "maya",
            CandidateProfile(
                contact=ContactInfo(full_name="Dr. Maya Lin"),
                skills=[
                    SkillEntry(name="Python", competency_type="demonstrated", evidence=[EvidenceSpan(quote="Python", page_number=1)]),
                    SkillEntry(name="PyTorch", competency_type="demonstrated", evidence=[EvidenceSpan(quote="PyTorch", page_number=1)]),
                    SkillEntry(name="Kubernetes", competency_type="demonstrated", evidence=[EvidenceSpan(quote="Kubernetes", page_number=1)]),
                ],
                experience=[EmploymentEntry(company="BioHealth", job_title="Lead ML", start_ym="2019-01", end_ym="2026-01", industry="Healthcare")],
                experience_summary=ExperienceSummary(total_full_time_months=84, total_full_time_years=7.0),
                projects=[ProjectEntry(name="Clinical NLP", description="Healthcare clinical NLP triage on AWS", technologies=["Python", "PyTorch"])],
                industries=[EvidencedValue(value="Healthcare")],
                certifications=[CertificationEntry(name="AWS Certified ML Specialty")],
            ),
            ["EXPERIENCE\nDr. Maya Lin Lead ML BioHealth Healthcare Python PyTorch Kubernetes clinical NLP AWS."],
        ),
        (
            "arjun",
            CandidateProfile(
                contact=ContactInfo(full_name="Arjun Mehta"),
                skills=[
                    SkillEntry(name="Python", competency_type="demonstrated", evidence=[EvidenceSpan(quote="Python", page_number=1)]),
                    SkillEntry(name="PyTorch", competency_type="claimed"),
                    SkillEntry(name="Kubernetes", competency_type="claimed"),
                ],
                experience=[EmploymentEntry(company="CarePulse", job_title="Python Dev", start_ym="2021-01", end_ym="2026-01", industry="Healthcare")],
                experience_summary=ExperienceSummary(total_full_time_months=60, total_full_time_years=5.0),
                projects=[ProjectEntry(name="Patient Portal", description="REST API", technologies=["Python"])],
                industries=[EvidencedValue(value="Healthcare")],
                uncertain_items=[UncertainFlag(field_path="experience", reason="Verify exact start month")],
                missing_information=["certifications"],
            ),
            ["EXPERIENCE\nArjun Mehta Python Dev CarePulse Healthcare REST API."],
        ),
        (
            "claimed_only",
            CandidateProfile(
                contact=ContactInfo(full_name="Claimed Chris"),
                skills=[
                    SkillEntry(name="Python", competency_type="claimed"),
                    SkillEntry(name="PyTorch", competency_type="claimed"),
                ],
                experience=[EmploymentEntry(company="MedOps", job_title="Analyst", start_ym="2023-01", end_ym="2025-01", industry="Healthcare")],
                experience_summary=ExperienceSummary(total_full_time_months=24, total_full_time_years=2.0),
                industries=[EvidencedValue(value="Healthcare")],
            ),
            ["SUMMARY\nAnalyst at MedOps Healthcare. Skills: Python, PyTorch."],
        ),
        (
            "unmet_mandatory",
            CandidateProfile(
                contact=ContactInfo(full_name="Carlos Mendez"),
                skills=[
                    SkillEntry(name="Java", competency_type="demonstrated"),
                    SkillEntry(name="Kubernetes", competency_type="demonstrated"),
                ],
                experience=[EmploymentEntry(company="BankCore", job_title="Java Lead", start_ym="2015-01", end_ym="2026-01", industry="FinTech")],
                experience_summary=ExperienceSummary(total_full_time_months=132, total_full_time_years=11.0),
                certifications=[CertificationEntry(name="AWS Certified ML Specialty")],
            ),
            ["EXPERIENCE\nCarlos Mendez Java Lead FinTech Kubernetes AWS Certified ML Specialty."],
        ),
    ]

    ids: dict[str, str] = {}
    for key, profile, pages in specs:
        row = indexer.upsert_candidate(profile, content_hash=f"rank_{key}")
        indexer.index_chunks(candidate_id=row.id, pages=pages, chunk_size=400, chunk_overlap=50)
        ids[key] = row.id
    db.commit()
    return ids


def test_human_labelled_ranking_quality_ndcg_and_mandatory_gating(tmp_path, monkeypatch):
    db_path = tmp_path / "rank_eval.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    get_settings.cache_clear()
    command.upgrade(Config("alembic.ini"), "head")

    db = init_db_session(get_settings())()
    try:
        embedder = HashingEmbeddingProvider(dimension=128)
        ids = _seed_labelled_ranking_pool(db, embedder)
        engine = CandidateRankingEngine(db, embedder)

        spec = SearchSpecification(
            mandatory=MandatoryCriteria(skills=["Python"], industries=["Healthcare"]),
            preferred=PreferredCriteria(skills=["PyTorch", "Kubernetes"], certifications=["AWS Certified ML"]),
            semantic_query="Python PyTorch clinical NLP Healthcare",
        )
        res = engine.rank("Python Healthcare ML", spec=spec, include_comparison=True)

        # Mandatory gating: Carlos (no Python, no Healthcare) MUST NOT appear in recommended_for_review,
        # and is preserved in needs_human_clarification (never auto-rejected).
        rec_ids = [c.candidate_id for c in res.recommended_for_review]
        unmet_ids = [c.candidate_id for c in res.needs_human_clarification]
        assert rec_ids == [ids["maya"], ids["arjun"], ids["claimed_only"]]
        assert unmet_ids == [ids["unmet_mandatory"]]
        assert res.needs_human_clarification[0].review_bucket == "needs_human_clarification"

        # Verify NDCG@3 against human-labelled relevance grades (Maya=3, Arjun=2, Claimed=1)
        human_labels = {ids["maya"]: 3, ids["arjun"]: 2, ids["claimed_only"]: 1}
        ndcg = _ndcg_at_k(rec_ids, human_labels, k=3)
        assert ndcg >= 0.99

        # Demonstrated skills > claimed-only skills, transparent breakdown & disclaimers present
        maya = res.recommended_for_review[0]
        arjun = res.recommended_for_review[1]
        assert maya.relevance_index > arjun.relevance_index
        assert "Python" in maya.demonstrated_skills_matched
        assert "PyTorch" in arjun.claimed_skills_matched
        assert len(maya.score_breakdown) == 6
        assert maya.score_disclaimer == SCORE_DISCLAIMER
        assert "hiring probability" not in maya.explanation.lower()
        assert arjun.missing_information == ["certifications"]
        assert arjun.uncertain_items == ["Verify exact start month"]
        assert res.comparison is not None
        assert res.comparison.leaders_by_criterion["skills"] == "Dr. Maya Lin"
    finally:
        db.close()
        get_settings.cache_clear()


def test_protected_characteristics_never_affect_ranking(tmp_path, monkeypatch):
    db_path = tmp_path / "fairness.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    get_settings.cache_clear()
    command.upgrade(Config("alembic.ini"), "head")

    db = init_db_session(get_settings())()
    try:
        embedder = HashingEmbeddingProvider(dimension=128)
        indexer = KnowledgeBaseIndexer(db, embedder)

        p1 = CandidateProfile(
            contact=ContactInfo(full_name="Candidate A"),
            skills=[SkillEntry(name="Python", competency_type="demonstrated")],
            experience_summary=ExperienceSummary(total_full_time_months=48, total_full_time_years=4.0),
            extensions={"age": 24, "gender": "Female", "nationality": "Indian", "religion": "X"},
        )
        p2 = CandidateProfile(
            contact=ContactInfo(full_name="Candidate B"),
            skills=[SkillEntry(name="Python", competency_type="demonstrated")],
            experience_summary=ExperienceSummary(total_full_time_months=48, total_full_time_years=4.0),
            extensions={"age": 54, "gender": "Male", "nationality": "Canadian", "religion": "Y"},
        )
        c1 = indexer.upsert_candidate(p1, content_hash="fair1")
        c2 = indexer.upsert_candidate(p2, content_hash="fair2")
        indexer.index_chunks(candidate_id=c1.id, pages=["Python backend API developer"])
        indexer.index_chunks(candidate_id=c2.id, pages=["Python backend API developer"])
        db.commit()

        engine = CandidateRankingEngine(db, embedder)
        res = engine.rank("Python backend API developer")
        assert len(res.recommended_for_review) == 2
        assert res.recommended_for_review[0].relevance_index == res.recommended_for_review[1].relevance_index
    finally:
        db.close()
        get_settings.cache_clear()


def test_modular_learning_to_rank_adapter_and_fallback(tmp_path, monkeypatch):
    db_path = tmp_path / "ltr.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    get_settings.cache_clear()
    command.upgrade(Config("alembic.ini"), "head")

    db = init_db_session(get_settings())()
    try:
        embedder = HashingEmbeddingProvider(dimension=64)
        _seed_labelled_ranking_pool(db, embedder)

        # Untrained LTR adapter cleanly falls back to WeightedLinearRanker
        ltr = LearningToRankAdapter()
        assert ltr.is_trained is False
        res_untrained = CandidateRankingEngine(db, embedder, ranker=ltr).rank("Python Healthcare")
        assert res_untrained.recommended_for_review[0].full_name == "Dr. Maya Lin"

        # Attach supervised LTR model stub and verify modular plug-in swap
        class _MockSupervisedModel:
            def predict(self, feature_rows: list[list[float]]) -> list[float]:
                # Favor index 1 (or weight demonstrated skill count heavily)
                return [min(100.0, row[7] * 25.0 + row[1] * 20.0) for row in feature_rows]

        ltr.attach_model(_MockSupervisedModel())
        assert ltr.is_trained is True
        res_trained = CandidateRankingEngine(db, embedder, ranker=ltr).rank("Python Healthcare")
        assert res_trained.recommended_for_review[0].full_name == "Dr. Maya Lin"
    finally:
        db.close()
        get_settings.cache_clear()


def test_hr_weight_configuration_and_human_review_api(tmp_path, monkeypatch):
    db_path = tmp_path / "rank_api.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RESUME_STORAGE_DIR", str(tmp_path / "data" / "resumes"))
    monkeypatch.setenv("EXTRACTION_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    monkeypatch.setenv("EMBEDDING_DIMENSION", "128")
    get_settings.cache_clear()

    command.upgrade(Config("alembic.ini"), "head")
    db = init_db_session(get_settings())()
    ids = _seed_labelled_ranking_pool(db, HashingEmbeddingProvider(dimension=128))
    db.close()

    app = create_app()
    with TestClient(app) as client:
        tok = client.post(
            "/api/v1/auth/setup-admin",
            json={"email": "admin@test.local", "full_name": "Admin", "password": "secret123"},
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {tok}"}

        # Reject protected/unknown keys in ranking weight config
        bad_w = client.put("/api/v1/ranking/weights", headers=headers, json={"skills": 0.5, "age": 0.5})
        assert bad_w.status_code == 422

        # HR updates weights to prioritize certifications and skills
        w_resp = client.put(
            "/api/v1/ranking/weights",
            headers=headers,
            json={
                "skills": 0.4,
                "experience": 0.1,
                "projects": 0.1,
                "domain": 0.1,
                "certifications": 0.25,
                "semantic_similarity": 0.05,
            },
        )
        assert w_resp.status_code == 200
        assert abs(w_resp.json()["normalized"]["certifications"] - 0.25) < 1e-6

        # Human HR review decision recorded and reflected in subsequent ranking
        rev = client.post(
            "/api/v1/ranking/reviews",
            headers=headers,
            json={
                "candidate_id": ids["maya"],
                "reviewer": "hr_lead",
                "decision": "shortlisted",
                "notes": "Strong clinical NLP evidence on page 1.",
            },
        )
        assert rev.status_code == 200

        rank_resp = client.post(
            "/api/v1/ranking/rank",
            headers=headers,
            json={"query": "Python Healthcare", "include_comparison": True},
        )
        assert rank_resp.status_code == 200
        top = rank_resp.json()["recommended_for_review"][0]
        assert top["full_name"] == "Dr. Maya Lin"
        assert top["human_review_status"] == "shortlisted"
        assert rank_resp.json()["score_disclaimer"] == SCORE_DISCLAIMER

        hist = client.get(f"/api/v1/ranking/reviews/{ids['maya']}", headers=headers)
        assert hist.status_code == 200
        assert len(hist.json()["reviews"]) == 1

    get_settings.cache_clear()

