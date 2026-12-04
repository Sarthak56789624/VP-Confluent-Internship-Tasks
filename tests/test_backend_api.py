import logging

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from backend.core.config import Settings, get_settings
from backend.core.exceptions import StorageAccessError
from backend.core.logging import SecretRedactingFilter
from backend.main import create_app
from database.session import init_db_session
from scripts.verify_install import run_verification


def test_fastapi_health_and_system_profile(tmp_path, monkeypatch):
    db_path = tmp_path / "test_phase1.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RESUME_STORAGE_DIR", str(tmp_path / "data" / "resumes"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    get_settings.cache_clear()

    command.upgrade(Config("alembic.ini"), "head")
    app = create_app()

    @app.get("/_test_err")
    def raise_err():
        raise StorageAccessError("Folder unavailable", details={"source": "local"})

    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"
        assert "X-Request-ID" in r_health.headers

        assert client.get("/api/v1/system/profile").status_code == 401
        tok = client.post(
            "/api/v1/auth/setup-admin",
            json={"email": "admin@test.local", "full_name": "Admin", "password": "secret123"},
        ).json()["access_token"]
        r_profile = client.get("/api/v1/system/profile", headers={"Authorization": f"Bearer {tok}"})
        assert r_profile.status_code == 200
        payload = r_profile.json()
        assert "hardware" in payload
        assert "resource_plan" in payload
        assert payload["policy"]["allow_cloud_llm"] is False

        r_err = client.get("/_test_err")
        assert r_err.status_code == 400
        err_json = r_err.json()
        assert err_json["error_code"] == "STORAGE_ACCESS_ERROR"
        assert err_json["details"] == {"source": "local"}

    get_settings.cache_clear()


def test_secret_redacting_log_filter():
    flt = SecretRedactingFilter()
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Using key sk-ant-secret12345 and AIzaSyAbCdEfGhIjKlMnOpQrStUv",
        args=(),
        exc_info=None,
    )
    assert flt.filter(record) is True
    assert "sk-ant-secret12345" not in record.msg
    assert "AIzaSyAbCdEfGhIjKlMnOpQrStUv" not in record.msg


def test_alembic_migrations_upgrade_and_downgrade(tmp_path, monkeypatch):
    db_path = tmp_path / "alembic_test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    get_settings.cache_clear()

    cfg = Config("alembic.ini")
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    get_settings.cache_clear()


def test_verify_install_script_reports_ok(tmp_path, monkeypatch):
    db_path = tmp_path / "verify_test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RESUME_STORAGE_DIR", str(tmp_path / "data" / "resumes"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    get_settings.cache_clear()

    report = run_verification()
    assert report["ok"] is True
    assert report["database"]["connected"] is True
    assert report["resolved_execution_device"] in {"cpu", "cuda", "rocm", "mps", "xpu", "directml", "openvino"}

    get_settings.cache_clear()
    init_db_session(Settings(_env_file=None))

