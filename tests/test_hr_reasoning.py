"""Diverse HR natural-language reasoning tests covering all 8 examples and 12 requirements."""
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from agent.graph import ResumeReasoningAgent
from agent.spec import BooleanNode, ExperienceRange, SearchSpecification
from ai.embeddings.providers import HashingEmbeddingProvider
from ai.extraction.schema import (
    CandidateProfile,
    CloudDeploymentEntry,
    ContactInfo,
    EmploymentEntry,
    EvidencedValue,
    EvidenceSpan,
    ExperienceSummary,
    LeadershipEntry,
    ProjectEntry,
    SkillEntry,
)
from ai.llm.client import StructuredLLMClient
from ai.providers.base import LLMProvider
from ai.providers.registry import ProviderRegistry
from ai.rag.indexer import KnowledgeBaseIndexer
from backend.core.config import Settings, get_settings
from backend.core.exceptions import AuthorizationError
from backend.main import create_app
from database.session import init_db_session


def _seed_hr_candidates(db, embedder):
    indexer = KnowledgeBaseIndexer(db, embedder)
    candidates = [
        (
            CandidateProfile(
                contact=ContactInfo(full_name="Dr. Maya Lin", location="Seattle"),
                skills=[
                    SkillEntry(name="Python", competency_type="demonstrated", evidence=[EvidenceSpan(quote="Python", page_number=1)]),
                    SkillEntry(name="PyTorch", competency_type="demonstrated", evidence=[EvidenceSpan(quote="PyTorch", page_number=1)]),
                    SkillEntry(name="Kubernetes", competency_type="demonstrated", evidence=[EvidenceSpan(quote="Kubernetes", page_number=1)]),
                    SkillEntry(name="AWS", competency_type="demonstrated", evidence=[EvidenceSpan(quote="AWS", page_number=1)]),
                ],
                experience=[
                    EmploymentEntry(
                        company="BioHealth Systems",
                        job_title="Lead ML Engineer",
                        start_ym="2019-01",
                        end_ym="2026-01",
                        industry="Healthcare",
                        responsibilities=["Led a team of 8 engineers deploying PyTorch models on AWS EKS Kubernetes."],
                        evidence=[EvidenceSpan(quote="Lead ML Engineer at BioHealth", page_number=1)],
                    )
                ],
                experience_summary=ExperienceSummary(total_full_time_months=84, total_full_time_years=7.0),
                projects=[
                    ProjectEntry(
                        name="Clinical NLP Pipeline",
                        description="Built deep learning triage models in PyTorch for hospital ERs.",
                        technologies=["Python", "PyTorch", "AWS"],
                        evidence=[EvidenceSpan(quote="Clinical NLP Pipeline", page_number=2)],
                    )
                ],
                industries=[EvidencedValue(value="Healthcare")],
                leadership_experience=[
                    LeadershipEntry(
                        role="Lead ML Engineer",
                        scope="Managed a team of 8 engineers",
                        team_size=8,
                        evidence=[EvidenceSpan(quote="Managed a team of 8 engineers", page_number=1)],
                    )
                ],
                cloud_and_deployment=[
                    CloudDeploymentEntry(
                        platform="AWS",
                        services_and_tools=["AWS EKS", "Kubernetes"],
                        description="Production model deployment on AWS EKS",
                        evidence=[EvidenceSpan(quote="AWS EKS", page_number=1)],
                    )
                ],
            ),
            [
                "EXPERIENCE\nDr. Maya Lin Lead ML Engineer BioHealth Healthcare. Managed a team of 8 engineers. Deployed PyTorch models on AWS EKS Kubernetes.",
                "PROJECTS\nClinical NLP Pipeline using Python and PyTorch.",
            ],
        ),
        (
            CandidateProfile(
                contact=ContactInfo(full_name="Arjun Mehta", location="Bengaluru"),
                skills=[
                    SkillEntry(name="Python", competency_type="demonstrated", evidence=[EvidenceSpan(quote="Python", page_number=1)]),
                    SkillEntry(name="FastAPI", competency_type="demonstrated", evidence=[EvidenceSpan(quote="FastAPI", page_number=1)]),
                ],
                experience=[
                    EmploymentEntry(
                        company="CarePulse",
                        job_title="Senior Python Developer",
                        start_ym="2020-01",
                        end_ym="2025-07",
                        industry="Healthcare",
                        responsibilities=["Built Python FastAPI APIs for electronic health records."],
                    )
                ],
                experience_summary=ExperienceSummary(total_full_time_months=66, total_full_time_years=5.5),
                industries=[EvidencedValue(value="Healthcare")],
            ),
            [
                "EXPERIENCE\nArjun Mehta Senior Python Developer at CarePulse Healthcare building Python FastAPI EHR APIs.",
            ],
        ),
        (
            CandidateProfile(
                contact=ContactInfo(full_name="Samira Khan", location="Toronto"),
                skills=[
                    SkillEntry(name="Python", competency_type="demonstrated"),
                    SkillEntry(name="TensorFlow", competency_type="demonstrated"),
                    SkillEntry(name="GCP", competency_type="demonstrated"),
                ],
                experience=[
                    EmploymentEntry(
                        company="CloudML Labs",
                        job_title="AI Engineer",
                        start_ym="2022-01",
                        end_ym="2025-01",
                        industry="FinTech",
                        responsibilities=["Trained TensorFlow fraud models deployed on GCP."],
                    )
                ],
                experience_summary=ExperienceSummary(total_full_time_months=36, total_full_time_years=3.0),
                projects=[
                    ProjectEntry(
                        name="Realtime Fraud AI",
                        description="Machine learning anomaly detection deployed on GCP Cloud Run.",
                        technologies=["Python", "TensorFlow", "GCP"],
                        evidence=[EvidenceSpan(quote="Machine learning anomaly detection", page_number=1)],
                    )
                ],
                cloud_and_deployment=[
                    CloudDeploymentEntry(platform="GCP", services_and_tools=["Cloud Run"], description="Cloud deployment")
                ],
            ),
            [
                "EXPERIENCE\nSamira Khan AI Engineer FinTech. Python TensorFlow machine learning models deployed on GCP Cloud Run.",
            ],
        ),
        (
            CandidateProfile(
                contact=ContactInfo(full_name="Carlos Mendez", location="Madrid"),
                skills=[
                    SkillEntry(name="Java", competency_type="demonstrated"),
                    SkillEntry(name="Spring Boot", competency_type="demonstrated"),
                ],
                experience=[
                    EmploymentEntry(
                        company="BankCore",
                        job_title="Principal Java Engineer",
                        start_ym="2014-01",
                        end_ym="2025-01",
                        industry="FinTech",
                        responsibilities=["Architected Java payment systems."],
                    )
                ],
                experience_summary=ExperienceSummary(total_full_time_months=132, total_full_time_years=11.0),
            ),
            [
                "EXPERIENCE\nCarlos Mendez Principal Java Engineer FinTech Java Spring Boot payment systems.",
            ],
        ),
    ]

    for idx, (prof, pages) in enumerate(candidates):
        row = indexer.upsert_candidate(prof, content_hash=f"hr_{idx}")
        indexer.index_chunks(candidate_id=row.id, pages=pages, chunk_size=500, chunk_overlap=50)
    db.commit()


def test_diverse_hr_queries_all_eight_examples(tmp_path, monkeypatch):
    db_path = tmp_path / "hr_reasoning.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    get_settings.cache_clear()
    command.upgrade(Config("alembic.ini"), "head")

    db = init_db_session(get_settings())()
    try:
        embedder = HashingEmbeddingProvider(dimension=128)
        _seed_hr_candidates(db, embedder)
        agent = ResumeReasoningAgent(db, embedder, settings=Settings(_env_file=None))

        # 1. 5–9 years of experience -> Maya (7.0) and Arjun (5.5), NOT Samira (3.0) or Carlos (11.0)
        r1 = agent.run(conversation_id="c1", query="Find candidates with 5–9 years of experience.")
        assert {m.full_name for m in r1.matches} == {"Dr. Maya Lin", "Arjun Mehta"}

        # 2. Approximately seven years -> Maya (7.0) ranked #1, Arjun (5.5) within tolerance
        r2 = agent.run(conversation_id="c2", query="Find candidates with approximately seven years of experience.")
        assert r2.matches[0].full_name == "Dr. Maya Lin"
        assert "Arjun Mehta" in {m.full_name for m in r2.matches}

        # 3. Python developers with healthcare experience
        r3 = agent.run(conversation_id="c3", query="Find Python developers with healthcare experience.")
        assert {m.full_name for m in r3.matches} == {"Dr. Maya Lin", "Arjun Mehta"}

        # 4. Strong AI and machine learning projects
        r4 = agent.run(conversation_id="c4", query="Find candidates with strong AI and machine learning projects.")
        assert {m.full_name for m in r4.matches} == {"Dr. Maya Lin", "Samira Khan"}

        # 5. Cloud deployment experience
        r5 = agent.run(conversation_id="c5", query="Find candidates with cloud deployment experience.")
        assert {m.full_name for m in r5.matches} == {"Dr. Maya Lin", "Samira Khan"}

        # 6. Managed teams (leadership)
        r6 = agent.run(conversation_id="c6", query="Find candidates who have managed teams.")
        assert [m.full_name for m in r6.matches] == ["Dr. Maya Lin"]
        assert r6.matches[0].evidence

        # 7. Similar to a selected person (Samira Khan -> finds Maya Lin with shared Python/AI/Cloud, excludes Samira)
        r7 = agent.run(conversation_id="c7", query="Find candidates similar to Samira Khan.")
        names7 = [m.full_name for m in r7.matches]
        assert "Samira Khan" not in names7
        assert "Dr. Maya Lin" in names7

        # 8. Satisfy mandatory requirements (Python) but lack preferred skills (Kubernetes)
        r8 = agent.run(
            conversation_id="c8",
            query="Find candidates with Python who satisfy mandatory requirements but lack preferred Kubernetes.",
        )
        names8 = {m.full_name for m in r8.matches}
        assert "Arjun Mehta" in names8
        assert "Samira Khan" in names8
        assert "Dr. Maya Lin" not in names8
        for m in r8.matches:
            assert "kubernetes" in m.missing_preferred
    finally:
        db.close()
        get_settings.cache_clear()


def test_boolean_and_or_not_ambiguous_and_sql_safety(tmp_path, monkeypatch):
    db_path = tmp_path / "hr_bool.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    get_settings.cache_clear()
    command.upgrade(Config("alembic.ini"), "head")

    db = init_db_session(get_settings())()
    try:
        embedder = HashingEmbeddingProvider(dimension=128)
        _seed_hr_candidates(db, embedder)
        agent = ResumeReasoningAgent(db, embedder, settings=Settings(_env_file=None))

        # AND / OR / NOT expression
        r_bool = agent.run(
            conversation_id="b1",
            query="Python AND (Kubernetes OR GCP) NOT Java",
        )
        assert {m.full_name for m in r_bool.matches} == {"Dr. Maya Lin", "Samira Khan"}

        # Ambiguous query triggers clarification instead of guessing
        r_ambig = agent.run(conversation_id="b2", query="Find good people")
        assert r_ambig.needs_clarification is True
        assert len(r_ambig.clarification_questions) >= 2
        assert r_ambig.matches == []

        # Schema validation rejects invalid range and deep ASTs
        with pytest.raises(ValueError):
            ExperienceRange(min_years=10.0, max_years=4.0)

        deep = BooleanNode(op="TERM", term="Python")
        for _ in range(7):
            deep = BooleanNode(op="NOT", children=[deep])
        with pytest.raises(ValueError):
            SearchSpecification(mandatory={"boolean_expr": deep})
    finally:
        db.close()
        get_settings.cache_clear()


class _MockNLUProvider(LLMProvider):
    name = "mock_nlu"
    is_cloud = False

    def __init__(self) -> None:
        self.calls = 0

    def generate_json(self, prompt: str, *, schema=None):
        self.calls += 1
        if self.calls == 1:
            return {"mandatory": {"experience_range": {"min_years": 9, "max_years": 5}}}  # invalid -> triggers repair retry
        return {
            "intent": "search",
            "mandatory": {"skills": ["Python"], "industries": ["Healthcare"]},
            "preferred": {"skills": ["Kubernetes"]},
            "semantic_query": "Python healthcare",
        }

    def health_check(self) -> bool:
        return True


def test_structured_llm_client_retries_and_blocks_cloud_when_disabled():
    reg = ProviderRegistry()
    mock_prov = _MockNLUProvider()
    reg.register(mock_prov)

    client = StructuredLLMClient(
        settings=Settings(_env_file=None, allow_cloud_llm=False, llm_provider="mock_nlu", extraction_max_retries=2),
        registry=reg,
        sleep_fn=lambda _s: None,
    )
    spec, used = client.generate_structured(
        prompt_builder=lambda _fb: "Find Python healthcare",
        schema_model=SearchSpecification,
    )
    assert mock_prov.calls == 2
    assert used == "mock_nlu"
    assert spec.mandatory.skills == ["Python"]

    with pytest.raises(AuthorizationError):
        StructuredLLMClient(settings=Settings(_env_file=None, allow_cloud_llm=False)).resolve_chain("gemini")


def test_conversational_follow_up_and_compare_api(tmp_path, monkeypatch):
    db_path = tmp_path / "conv_api.db"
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
    _seed_hr_candidates(db, HashingEmbeddingProvider(dimension=128))
    db.close()

    app = create_app()
    with TestClient(app) as client:
        tok = client.post(
            "/api/v1/auth/setup-admin",
            json={"email": "admin@test.local", "full_name": "Admin", "password": "secret123"},
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {tok}"}

        # Turn 1: broad Python search (3 matches)
        t1 = client.post("/api/v1/agent/query", headers=headers, json={"query": "Find Python developers"})
        assert t1.status_code == 200
        d1 = t1.json()
        conv_id = d1["conversation_id"]
        assert {m["full_name"] for m in d1["matches"]} == {"Dr. Maya Lin", "Arjun Mehta", "Samira Khan"}

        # Turn 2: follow-up preserving Python constraint + adding Healthcare
        t2 = client.post(
            "/api/v1/agent/query",
            headers=headers,
            json={"conversation_id": conv_id, "query": "Only keep those with healthcare experience"},
        )
        assert t2.status_code == 200
        d2 = t2.json()
        assert d2["specification"]["is_follow_up"] is True
        assert {m["full_name"] for m in d2["matches"]} == {"Dr. Maya Lin", "Arjun Mehta"}

        # Turn 3: follow-up compare shortlisted candidates from prior turn
        t3 = client.post(
            "/api/v1/agent/query",
            headers=headers,
            json={"conversation_id": conv_id, "query": "Compare these candidates"},
        )
        assert t3.status_code == 200
        d3 = t3.json()
        assert len(d3["comparison"]) == 2

        conv_resp = client.get(f"/api/v1/agent/conversations/{conv_id}", headers=headers)
        assert conv_resp.status_code == 200
        msgs_out = conv_resp.json()["messages"]
        assert len(msgs_out) == 6
        assert msgs_out[1]["data"] is not None
        assert len(msgs_out[1]["data"]["matches"]) == 3

    get_settings.cache_clear()

