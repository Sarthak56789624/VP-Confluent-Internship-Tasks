"""Complex multi-step recruitment scenario tests for Phase 6 Autonomous LangGraph Agent."""
import time

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from agent.autonomous import AutonomousRecruitmentAgent
from agent.tools import RecruitmentToolkit, ToolRunner
from ai.embeddings.providers import HashingEmbeddingProvider
from backend.core.config import Settings, get_settings
from backend.main import create_app
from database.session import init_db_session
from tests.test_hr_reasoning import _seed_hr_candidates


def test_all_nine_recruitment_tools(tmp_path, monkeypatch):
    db_path = tmp_path / "tools_test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    get_settings.cache_clear()
    command.upgrade(Config("alembic.ini"), "head")

    db = init_db_session(get_settings())()
    try:
        embedder = HashingEmbeddingProvider(dimension=128)
        _seed_hr_candidates(db, embedder)
        tk = RecruitmentToolkit(db, embedder)

        # 1. search_candidates
        s_res = tk.search_candidates(query="Healthcare Python")
        assert s_res["count"] >= 2

        # 2. filter_by_experience
        exp_res = tk.filter_by_experience(min_years=5.0, max_years=8.0, exclude_internships=True)
        assert {c["full_name"] for c in exp_res["candidates"]} == {"Dr. Maya Lin", "Arjun Mehta"}

        # 3. search_skills
        sk_res = tk.search_skills(skills=["Python", "PyTorch"], competency_type="demonstrated")
        assert sk_res["count"] == 1
        maya_id = sk_res["candidate_ids"][0]

        # 4. search_industry
        ind_res = tk.search_industry(industries=["Healthcare"])
        assert ind_res["count"] == 2
        assert maya_id in ind_res["candidate_ids"]

        # 5. search_projects
        proj_res = tk.search_projects(query="Clinical NLP", require_ai_ml=True)
        assert maya_id in proj_res["candidate_ids"]

        # 6. calculate_experience
        calc = tk.calculate_experience(candidate_id=maya_id)
        assert calc["total_full_time_years"] == 7.0
        assert calc["total_full_time_months"] == 84

        # 7. compare_candidates
        comp = tk.compare_candidates(candidate_ids=ind_res["candidate_ids"])
        assert comp["count"] == 2

        # 8. get_resume_evidence
        ev = tk.get_resume_evidence(candidate_id=maya_id, topic="PyTorch")
        assert ev["full_name"] == "Dr. Maya Lin"
        assert len(ev["evidence"]) >= 1

        # 9. generate_candidate_report
        rep = tk.generate_candidate_report(candidate_id=maya_id, requirement="Lead ML Engineer")
        assert rep["full_name"] == "Dr. Maya Lin"
        assert rep["human_review_required"] is True
        assert len(rep["supporting_evidence"]) >= 1
    finally:
        db.close()
        get_settings.cache_clear()


def test_multi_step_workflow_and_add_remove_modify_followups(tmp_path, monkeypatch):
    db_path = tmp_path / "multi_step.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    get_settings.cache_clear()
    command.upgrade(Config("alembic.ini"), "head")

    db = init_db_session(get_settings())()
    try:
        embedder = HashingEmbeddingProvider(dimension=128)
        _seed_hr_candidates(db, embedder)
        agent = AutonomousRecruitmentAgent(db, embedder, settings=Settings(_env_file=None))

        # Multi-step workflow chaining skills -> experience -> industry -> projects -> evidence -> compare
        res = agent.run(
            conversation_id="ms-1",
            query="Find Python developers with 5-9 years in Healthcare with strong AI and machine learning projects and compare",
        )
        assert res.status == "completed"
        executed_tools = [t["tool"] for t in res.tool_history]
        assert "search_skills" in executed_tools
        assert "filter_by_experience" in executed_tools
        assert "search_industry" in executed_tools
        assert "search_projects" in executed_tools
        assert "calculate_experience" in executed_tools
        assert "get_resume_evidence" in executed_tools
        assert "compare_candidates" in executed_tools
        assert [m["full_name"] for m in res.matches] == ["Dr. Maya Lin"]

        # Follow-up Turn 1: initial search
        t1 = agent.run(conversation_id="ms-follow", query="Find Python developers in Healthcare")
        assert {m["full_name"] for m in t1.matches} == {"Dr. Maya Lin", "Arjun Mehta"}

        # Follow-up Turn 2 (MODIFY): change experience range to 2-6 years
        t2 = agent.run(
            conversation_id="ms-follow",
            query="Change experience to 2-6 years",
            prior_spec=t1.specification,
            prior_candidates=t1.matches,
        )
        assert {m["full_name"] for m in t2.matches} == {"Arjun Mehta"}

        # Follow-up Turn 3 (REMOVE): remove Healthcare requirement -> Samira (3.0) + Arjun (5.5)
        t3 = agent.run(
            conversation_id="ms-follow",
            query="Remove Healthcare requirement",
            prior_spec=t2.specification,
            prior_candidates=t2.matches,
        )
        assert {m["full_name"] for m in t3.matches} == {"Arjun Mehta", "Samira Khan"}

        # Follow-up Turn 4 (ADD): also require FastAPI -> narrows to Arjun
        t4 = agent.run(
            conversation_id="ms-follow",
            query="Also require FastAPI",
            prior_spec=t3.specification,
            prior_candidates=t3.matches,
        )
        assert [m["full_name"] for m in t4.matches] == ["Arjun Mehta"]
    finally:
        db.close()
        get_settings.cache_clear()


def test_tool_failure_timeout_and_loop_guards(tmp_path, monkeypatch):
    db_path = tmp_path / "guards.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    get_settings.cache_clear()
    command.upgrade(Config("alembic.ini"), "head")

    db = init_db_session(get_settings())()
    try:
        embedder = HashingEmbeddingProvider(dimension=128)
        _seed_hr_candidates(db, embedder)
        tk = RecruitmentToolkit(db, embedder)

        # Simulate tool exception & tool timeout via ToolRunner
        def boom(**_kw):
            raise RuntimeError("Simulated parser crash")

        def slow(**_kw):
            time.sleep(0.3)
            return {"candidate_ids": []}

        tk.tool_map = lambda: {**RecruitmentToolkit.tool_map(tk), "search_projects": boom, "search_skills": slow}
        runner = ToolRunner(tk, timeout_seconds=0.05)

        err_res = runner.execute("search_projects", {"query": "AI"})
        assert err_res.status == "error"
        assert "Simulated parser crash" in (err_res.error or "")

        to_res = runner.execute("search_skills", {"skills": ["Python"]})
        assert to_res.status == "timeout"

        # Agent handles tool errors gracefully without crashing or inventing matches
        agent = AutonomousRecruitmentAgent(
            db, embedder, settings=Settings(_env_file=None), toolkit=tk, tool_runner=runner
        )
        res_err = agent.run(conversation_id="err-1", query="Find Python developers")
        assert res_err.status == "failed"
        assert len(res_err.errors) >= 1
        assert res_err.matches == []

        # Max steps guard prevents excessive multi-step loops
        clean_agent = AutonomousRecruitmentAgent(db, embedder, settings=Settings(_env_file=None))
        res_cap = clean_agent.run(
            conversation_id="cap-1",
            query="Find Python developers with 5-9 years in Healthcare",
            max_steps=2,
        )
        assert res_cap.loop_stopped_reason is not None
        assert "max_steps=2" in res_cap.loop_stopped_reason

        # Execution timeout guard stops cleanly
        res_time = clean_agent.run(
            conversation_id="time-1",
            query="Find Python developers",
            execution_timeout_seconds=-0.01,
        )
        assert res_time.loop_stopped_reason is not None
        assert "timeout" in res_time.loop_stopped_reason.lower()
    finally:
        db.close()
        get_settings.cache_clear()


def test_human_confirmation_and_audit_trail_api(tmp_path, monkeypatch):
    db_path = tmp_path / "confirm_api.db"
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

        # 1. Request report -> must pause for human confirmation before running generate_candidate_report
        r1 = client.post(
            "/api/v1/agent/autonomous",
            headers=headers,
            json={"query": "Find Python developers who managed teams and generate candidate report"},
        )
        assert r1.status_code == 200
        d1 = r1.json()
        conv_id = d1["conversation_id"]
        assert d1["status"] == "awaiting_confirmation"
        assert d1["awaiting_confirmation"] is True
        assert d1["pending_confirmation"]["tool"] == "generate_candidate_report"
        assert d1["reports"] == []

        # 2. Confirm via /api/v1/agent/confirm -> executes report with verbatim evidence
        r2 = client.post(
            "/api/v1/agent/confirm",
            headers=headers,
            json={"conversation_id": conv_id, "approved": True},
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["status"] == "completed"
        assert len(d2["reports"]) == 1
        assert d2["reports"][0]["full_name"] == "Dr. Maya Lin"
        assert len(d2["reports"][0]["supporting_evidence"]) >= 1

        # 3. Audit trail records tool calls, confirmation request, and approval
        audit = client.get(f"/api/v1/agent/audit/{conv_id}", headers=headers)
        assert audit.status_code == 200
        actions = [e["action"] for e in audit.json()["events"]]
        assert "confirmation_requested" in actions
        assert "confirmation_approved" in actions
        assert "tool_executed" in actions

        # 4. Rejection flow
        r3 = client.post(
            "/api/v1/agent/autonomous",
            headers=headers,
            json={"conversation_id": conv_id, "query": "Generate candidate report for Dr. Maya Lin"},
        )
        assert r3.json()["awaiting_confirmation"] is True
        r4 = client.post("/api/v1/agent/confirm", headers=headers, json={"conversation_id": conv_id, "approved": False})
        assert r4.status_code == 200
        assert r4.json()["status"] == "rejected"

    get_settings.cache_clear()


def test_conversational_spelling_correction_and_related_words(tmp_path, monkeypatch):
    db_path = tmp_path / "spelling_agent.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    get_settings.cache_clear()
    command.upgrade(Config("alembic.ini"), "head")

    db = init_db_session(get_settings())()
    try:
        embedder = HashingEmbeddingProvider(dimension=128)
        _seed_hr_candidates(db, embedder)
        agent = AutonomousRecruitmentAgent(db, embedder, settings=Settings(_env_file=None))

        # 1. Misspelled skills, role, and industry ("Pyton", "Kubernets", "develpers", "Helthcare")
        r1 = agent.run(
            conversation_id="sp-1",
            query="Find Pyton and Kubernets develpers in Helthcare",
        )
        assert r1.status == "completed"
        assert [m["full_name"] for m in r1.matches] == ["Dr. Maya Lin"]
        corrected_map = {s["original"].lower(): s["corrected"] for s in r1.spelling_suggestions}
        assert corrected_map.get("pyton") == "python"
        assert corrected_map.get("kubernets") == "kubernetes"
        assert corrected_map.get("helthcare") == "healthcare"
        assert "Detected spelling related words" in r1.summary_text
        for s in r1.spelling_suggestions:
            assert s["corrected"] in s["related_words"]

        # 2. Conversational phrasing with misspelled skill/name ("Give me resume of Arjun Mhta")
        r2 = agent.run(
            conversation_id="sp-2",
            query="Give me resume of Arjun Mhta",
        )
        assert [m["full_name"] for m in r2.matches] == ["Arjun Mehta"]
        assert any(s["corrected"] == "mehta" for s in r2.spelling_suggestions)

        # 3. Similar-to name with spelling mistake ("Samra Khan")
        r3 = agent.run(
            conversation_id="sp-3",
            query="Find candidates similar to Samra Khan",
        )
        assert any(m["full_name"] == "Dr. Maya Lin" for m in r3.matches)
        assert any(s["corrected"] == "samira" for s in r3.spelling_suggestions)

        # 4. Ambiguous prompt without typos must still request clarification with no bogus suggestions
        r4 = agent.run(conversation_id="sp-4", query="Find good people")
        assert r4.needs_clarification is True
        assert r4.spelling_suggestions == []
    finally:
        db.close()
        get_settings.cache_clear()


def test_live_google_style_autocomplete_suggest_api(tmp_path, monkeypatch):
    db_path = tmp_path / "suggest_api.db"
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

        # 1. Partial skill prefix
        s_py = client.get("/api/v1/agent/suggest", params={"q": "py"}, headers=headers)
        assert s_py.status_code == 200
        texts_py = [i["text"].lower() for i in s_py.json()["items"]]
        assert any("python" in t for t in texts_py)

        # 2. Candidate name prefix
        s_name = client.get("/api/v1/agent/suggest", params={"q": "arju"}, headers=headers)
        assert s_name.status_code == 200
        assert any(i["text"] == "Arjun Mehta" and i["category"] == "candidate" for i in s_name.json()["items"])

        # 3. Typo live suggestion ("pyton" -> "python")
        s_typo = client.get("/api/v1/agent/suggest", params={"q": "pyton"}, headers=headers)
        assert s_typo.status_code == 200
        assert any(i["text"].lower() == "python" and i["category"] == "spelling" for i in s_typo.json()["items"])

        # 4. Multi-word trailing completion ("Python in heal" -> "Python in Healthcare")
        s_multi = client.get("/api/v1/agent/suggest", params={"q": "Python in heal"}, headers=headers)
        assert s_multi.status_code == 200
        assert any(i["text"].lower() == "python in healthcare" for i in s_multi.json()["items"])

        # 5. Ranking endpoint also handles typo queries directly
        rk = client.post(
            "/api/v1/ranking/rank",
            headers=headers,
            json={"query": "Find Pyton developer in Helthcare"},
        )
        assert rk.status_code == 200
        rec_names = {c["full_name"] for c in rk.json()["recommended_for_review"]}
        assert {"Dr. Maya Lin", "Arjun Mehta"}.issubset(rec_names)

    get_settings.cache_clear()


