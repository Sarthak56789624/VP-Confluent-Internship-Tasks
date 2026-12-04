"""Phase 10 tests: universal setup, deployment artifacts, health probes, backup/restore, upgrades."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.core.config import Settings, get_settings
from backend.main import create_app
from scripts.db_backup import backup_database, restore_database
from scripts.upgrade import run_upgrade
from scripts.verify_install import run_verification

ROOT = Path(__file__).resolve().parent.parent


def test_phase10_deployment_files_exist() -> None:
    expected = [
        ROOT / "scripts" / "setup_windows.ps1",
        ROOT / "scripts" / "setup_macos.sh",
        ROOT / "scripts" / "setup_linux.sh",
        ROOT / "scripts" / "start_local.ps1",
        ROOT / "scripts" / "start_local.sh",
        ROOT / "scripts" / "db_backup.py",
        ROOT / "scripts" / "upgrade.py",
        ROOT / "scripts" / "verify_install.py",
        ROOT / "infrastructure" / "Dockerfile.backend",
        ROOT / "infrastructure" / "Dockerfile.frontend",
        ROOT / "infrastructure" / "nginx.conf",
        ROOT / "infrastructure" / "docker-compose.yml",
        ROOT / "infrastructure" / "docker-compose.scale.yml",
        ROOT / "docs" / "DEPLOYMENT_AND_OPERATIONS.md",
        ROOT / "README.md",
        ROOT / ".env.example",
    ]
    for path in expected:
        assert path.exists(), f"Missing Phase 10 deliverable: {path}"


def test_settings_network_resume_dirs_and_security_warnings(tmp_path: Path) -> None:
    dir_a = tmp_path / "share_a"
    dir_b = tmp_path / "share_b"
    settings = Settings(
        network_resume_dirs=f"{dir_a};{dir_b}",
        lan_mode=True,
        _env_file=None,
    )
    assert settings.network_resume_path_list == [dir_a, dir_b]
    warnings = settings.security_warnings()
    assert any("AUTH_SECRET_KEY" in w for w in warnings)

    secure = Settings(
        network_resume_dirs="",
        lan_mode=True,
        auth_secret_key="a-very-strong-random-secret-key-for-lan",
        _env_file=None,
    )
    assert secure.security_warnings() == []


def test_health_live_and_ready_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    net_dir = tmp_path / "network_share"
    net_dir.mkdir(parents=True)
    db_file = tmp_path / "health_test.db"

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RESUME_STORAGE_DIR", str(tmp_path / "data" / "resumes"))
    monkeypatch.setenv("EXTRACTION_CACHE_DIR", str(tmp_path / "data" / "cache"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("NETWORK_RESUME_DIRS", str(net_dir))
    monkeypatch.setenv("FORCE_CPU", "true")
    monkeypatch.setenv("LAN_MODE", "false")
    get_settings.cache_clear()

    try:
        app = create_app()
        with TestClient(app) as client:
            live = client.get("/health/live")
            assert live.status_code == 200
            assert live.json() == {"status": "alive"}

            ready = client.get("/health/ready")
            assert ready.status_code == 200
            payload = ready.json()
            assert payload["status"] == "ready"
            assert payload["database"]["connected"] is True
            assert payload["ai_runtime"]["execution_device"] == "cpu"
            assert payload["storage"]["network_dirs"] == [
                {"path": str(net_dir), "accessible": True}
            ]
    finally:
        get_settings.cache_clear()


def test_verify_install_includes_ai_runtimes_and_never_leaks_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    net_dir = tmp_path / "shared_cvs"
    net_dir.mkdir()
    secret_sentinel = "SUPER_SECRET_KEY_VALUE_DO_NOT_LEAK"
    monkeypatch.setenv("GEMINI_API_KEY", secret_sentinel)
    monkeypatch.setenv("NETWORK_RESUME_DIRS", str(net_dir))
    monkeypatch.setenv("FORCE_CPU", "true")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'verify.db').as_posix()}")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RESUME_STORAGE_DIR", str(tmp_path / "data" / "resumes"))
    monkeypatch.setenv("EXTRACTION_CACHE_DIR", str(tmp_path / "data" / "cache"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    get_settings.cache_clear()

    try:
        report = run_verification()
        assert report["ok"] is True
        assert report["resolved_execution_device"] == "cpu"
        assert report["ai_runtimes"]["configured_cloud_keys_present"]["gemini"] is True
        assert report["network_resume_dirs"] == [
            {"path": str(net_dir), "exists": True, "readable": True}
        ]
        assert secret_sentinel not in json.dumps(report)
    finally:
        get_settings.cache_clear()


def test_sqlite_backup_tamper_detection_and_restore(tmp_path: Path) -> None:
    db_file = tmp_path / "live.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    with sqlite3.connect(db_file) as conn:
        conn.execute("CREATE TABLE candidates (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("INSERT INTO candidates (id, name) VALUES (1, 'Alice Rao')")
        conn.commit()

    backup_dir = tmp_path / "backups"
    manifest = backup_database(database_url=db_url, output_dir=backup_dir)
    bak_path = Path(manifest["backup_file"])
    assert bak_path.exists()
    assert Path(manifest["manifest_file"]).exists()

    # Mutate live database to simulate accidental deletion
    with sqlite3.connect(db_file) as conn:
        conn.execute("DELETE FROM candidates")
        conn.commit()

    # Verify checksum tamper detection rejects corrupted backup
    tampered_copy = tmp_path / "tampered.sqlite"
    tampered_copy.write_bytes(bak_path.read_bytes() + b"corrupt")
    tampered_manifest = tampered_copy.with_suffix(".sqlite.manifest.json")
    tampered_manifest.write_text(json.dumps({"sha256": manifest["sha256"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum verification failed"):
        restore_database(tampered_copy, database_url=db_url, verify_checksum=True)

    # Restore valid verified backup
    restored = restore_database(bak_path, database_url=db_url, verify_checksum=True)
    assert restored["restored"] is True
    assert restored["checksum_verified"] is True
    assert restored["pre_restore_snapshot"] is not None
    assert Path(restored["pre_restore_snapshot"]).exists()

    with sqlite3.connect(db_file) as conn:
        rows = conn.execute("SELECT id, name FROM candidates").fetchall()
    assert rows == [(1, "Alice Rao")]


def test_upgrade_runner_backs_up_and_migrates_sqlite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "upgrade_target.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    with sqlite3.connect(db_file) as conn:
        conn.execute("CREATE TABLE pre_existing_marker (id INTEGER PRIMARY KEY)")
        conn.commit()

    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RESUME_STORAGE_DIR", str(tmp_path / "data" / "resumes"))
    monkeypatch.setenv("EXTRACTION_CACHE_DIR", str(tmp_path / "data" / "cache"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    get_settings.cache_clear()

    try:
        result = run_upgrade(database_url=db_url, backup_dir=tmp_path / "bak")
        assert result["ok"] is True
        assert result["migrated_to"] == "head"
        assert result["backup"] is not None
        assert Path(result["backup"]["backup_file"]).exists()

        with sqlite3.connect(db_file) as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
        assert "alembic_version" in tables
        assert "candidates" in tables
        assert "resumes" in tables
    finally:
        get_settings.cache_clear()

