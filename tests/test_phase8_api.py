"""Integration tests for Phase 8 Auth/RBAC, Repository/Ingestion, Dashboard, AI Config, and Audit APIs."""
import base64

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from backend.core.config import get_settings
from backend.main import create_app


def test_auth_rbac_repository_ingestion_and_admin_endpoints(tmp_path, monkeypatch):
    db_path = tmp_path / "phase8.db"
    sample_dir = tmp_path / "local_resumes"
    sample_dir.mkdir()
    (sample_dir / "alex_cv.txt").write_text(
        "Alex Rivera\nalex@example.com\nSenior Python Engineer at FinTech Co (2020-01 to 2024-01)\nBuilt FastAPI APIs.",
        encoding="utf-8",
    )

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
        # 1. Auth setup & login
        st = client.get("/api/v1/auth/status")
        assert st.status_code == 200
        assert st.json()["initialized"] is False

        setup = client.post(
            "/api/v1/auth/setup-admin",
            json={"email": "admin@hr.org", "full_name": "HR Admin", "password": "secret123"},
        )
        assert setup.status_code == 200
        admin_token = setup.json()["access_token"]
        admin_headers = {"Authorization": f"Bearer {admin_token}"}

        # Second setup-admin blocked
        dup_setup = client.post(
            "/api/v1/auth/setup-admin",
            json={"email": "hacker@hr.org", "full_name": "Bad", "password": "secret123"},
        )
        assert dup_setup.status_code == 400

        # Create recruiter user & verify RBAC blocks recruiter from /users
        u_create = client.post(
            "/api/v1/users",
            headers=admin_headers,
            json={"email": "rec@hr.org", "full_name": "Recruiter One", "password": "secret123", "role": "recruiter"},
        )
        assert u_create.status_code == 200
        rec_login = client.post("/api/v1/auth/login", json={"email": "rec@hr.org", "password": "secret123"})
        assert rec_login.status_code == 200
        rec_headers = {"Authorization": f"Bearer {rec_login.json()['access_token']}"}
        assert client.get("/api/v1/users", headers=rec_headers).status_code == 403
        assert client.get("/api/v1/users", headers=admin_headers).status_code == 200

        # 2. Storage source (admin) + local folder ingestion (recruiter) + pause/resume
        src_resp = client.post(
            "/api/v1/sources",
            headers=admin_headers,
            json={"name": "Local Pool", "source_type": "local", "location_uri": str(sample_dir)},
        )
        assert src_resp.status_code == 200
        source_id = src_resp.json()["id"]

        job_resp = client.post("/api/v1/ingestion/jobs", headers=rec_headers, json={"source_id": source_id})
        assert job_resp.status_code == 200
        assert job_resp.json()["processed_count"] == 1
        job_id = job_resp.json()["id"]

        assert client.post(f"/api/v1/ingestion/jobs/{job_id}/pause", headers=rec_headers).json()["status"] == "paused"
        assert client.post(f"/api/v1/ingestion/jobs/{job_id}/resume", headers=rec_headers).json()["status"] == "completed"

        # 3. Upload resume & preview (recruiter)
        b64_txt = base64.b64encode(b"Sam Lee\nsam@example.com\nPython Kubernetes developer").decode()
        up_resp = client.post(
            "/api/v1/resumes/upload",
            headers=rec_headers,
            json={"file_name": "sam_lee.txt", "content_base64": b64_txt},
        )
        assert up_resp.status_code == 200
        resume_id = up_resp.json()["resume_id"]

        res_list = client.get("/api/v1/resumes", headers=rec_headers)
        assert res_list.status_code == 200
        assert res_list.json()["total"] == 2

        prev = client.get(f"/api/v1/resumes/{resume_id}/preview", headers=rec_headers)
        assert prev.status_code == 200
        assert len(prev.json()["pages"]) >= 1

        # 4. Dashboard summary, AI config (RBAC: recruiter read-only, admin write), Audit logs (RBAC)
        dash = client.get("/api/v1/dashboard/summary", headers=rec_headers)
        assert dash.status_code == 200
        assert dash.json()["counts"]["resumes"] == 2

        cfg = client.get("/api/v1/system/ai-config", headers=rec_headers).json()
        cfg["reranker_enabled"] = True
        assert client.put("/api/v1/system/ai-config", headers=rec_headers, json=cfg).status_code == 403
        upd = client.put("/api/v1/system/ai-config", headers=admin_headers, json=cfg)
        assert upd.status_code == 200
        assert upd.json()["reranker_enabled"] is True

        convs = client.get("/api/v1/agent/conversations", headers=rec_headers)
        assert convs.status_code == 200

        assert client.get("/api/v1/audit-logs", headers=rec_headers).status_code == 403
        audits = client.get("/api/v1/audit-logs", headers=admin_headers)
        assert audits.status_code == 200
        assert audits.json()["total"] >= 3

        # 5. Delete resume & storage source cleanly (origin directory stays intact)
        del_r = client.delete(f"/api/v1/resumes/{resume_id}", headers=rec_headers)
        assert del_r.status_code == 200
        assert del_r.json()["deleted"] is True
        assert client.get(f"/api/v1/resumes/{resume_id}/preview", headers=rec_headers).status_code == 404

        del_s = client.delete(f"/api/v1/sources/{source_id}", headers=admin_headers)
        assert del_s.status_code == 200
        assert (sample_dir / "alex_cv.txt").exists()  # Original file on disk never deleted!

    get_settings.cache_clear()

