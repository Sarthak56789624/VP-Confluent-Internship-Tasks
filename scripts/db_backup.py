"""Cross-platform database backup and restore utility (SQLite & PostgreSQL).

Features:
- Online atomic SQLite backups via ``sqlite3.Connection.backup()``.
- PostgreSQL backups via ``pg_dump`` (or ``docker compose exec`` fallback).
- SHA-256 integrity manifest written beside every backup and verified on restore.
- Pre-restore safety snapshot for SQLite targets before overwriting.

Usage:
  python scripts/db_backup.py backup
  python scripts/db_backup.py restore data/backups/resume_db_20260101T000000Z.sqlite
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.core.config import get_settings  # noqa: E402


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sqlite_path_from_url(database_url: str) -> Path:
    # Handle sqlite:///relative/path.db, sqlite:////abs/path.db, sqlite:///C:/abs/path.db
    for prefix in ("sqlite+pysqlite:///", "sqlite:///"):
        if database_url.startswith(prefix):
            raw = unquote(database_url[len(prefix) :])
            p = Path(raw)
            return p if p.is_absolute() else (ROOT / p).resolve()
    raise ValueError(f"Unsupported SQLite URL format: {database_url}")


def _manifest_path_for(backup_path: Path) -> Path:
    return backup_path.with_suffix(backup_path.suffix + ".manifest.json")


def backup_database(
    database_url: str | None = None,
    output_dir: Path | None = None,
) -> dict:
    settings = get_settings()
    db_url = database_url or settings.database_url
    target_dir = Path(output_dir) if output_dir else (settings.data_dir / "backups")
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    if db_url.startswith("sqlite"):
        src_path = _sqlite_path_from_url(db_url)
        if not src_path.exists():
            raise FileNotFoundError(f"SQLite database not found at {src_path}")
        backup_path = target_dir / f"resume_db_{stamp}.sqlite"
        with sqlite3.connect(src_path) as src_conn, sqlite3.connect(backup_path) as dst_conn:
            src_conn.backup(dst_conn)
        dialect = "sqlite"
    elif db_url.startswith("postgresql"):
        backup_path = target_dir / f"resume_db_{stamp}.sql"
        parsed = urlparse(db_url.replace("postgresql+psycopg://", "postgresql://"))
        env = os.environ.copy()
        if parsed.password:
            env["PGPASSWORD"] = unquote(parsed.password)
        pg_dump_bin = shutil.which("pg_dump")
        if pg_dump_bin:
            cmd = [
                pg_dump_bin,
                "-h",
                parsed.hostname or "localhost",
                "-p",
                str(parsed.port or 5432),
                "-U",
                unquote(parsed.username or "resume_user"),
                "-d",
                parsed.path.lstrip("/") or "resume_intelligence",
                "-f",
                str(backup_path),
            ]
            subprocess.run(cmd, env=env, check=True)
        elif shutil.which("docker"):
            cmd = [
                "docker",
                "compose",
                "-f",
                str(ROOT / "infrastructure" / "docker-compose.yml"),
                "exec",
                "-T",
                "postgres",
                "pg_dump",
                "-U",
                unquote(parsed.username or "resume_user"),
                parsed.path.lstrip("/") or "resume_intelligence",
            ]
            result = subprocess.run(cmd, env=env, check=True, capture_output=True)
            backup_path.write_bytes(result.stdout)
        else:
            raise RuntimeError(
                "Neither pg_dump nor docker is available on PATH to back up PostgreSQL."
            )
        dialect = "postgresql"
    else:
        raise ValueError(f"Unsupported database dialect in URL: {db_url}")

    checksum = _sha256_file(backup_path)
    manifest = {
        "backup_file": str(backup_path.resolve()),
        "dialect": dialect,
        "sha256": checksum,
        "size_bytes": backup_path.stat().st_size,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = _manifest_path_for(backup_path)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_file"] = str(manifest_path.resolve())
    return manifest


def restore_database(
    backup_path: Path,
    database_url: str | None = None,
    verify_checksum: bool = True,
) -> dict:
    backup_path = Path(backup_path).resolve()
    if not backup_path.exists():
        raise FileNotFoundError(f"Backup file does not exist: {backup_path}")

    manifest_path = _manifest_path_for(backup_path)
    checksum_verified = False
    if verify_checksum and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = manifest.get("sha256")
        actual = _sha256_file(backup_path)
        if expected and actual != expected:
            raise ValueError(
                f"Backup checksum verification failed for {backup_path.name}: "
                f"expected {expected}, got {actual}"
            )
        checksum_verified = True

    settings = get_settings()
    db_url = database_url or settings.database_url

    if db_url.startswith("sqlite"):
        dst_path = _sqlite_path_from_url(db_url)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        # Validate SQLite backup integrity before touching live database
        with sqlite3.connect(backup_path) as check_conn:
            row = check_conn.execute("PRAGMA integrity_check").fetchone()
            if not row or row[0] != "ok":
                raise ValueError(f"SQLite backup integrity check failed: {row}")

        pre_restore_copy: str | None = None
        if dst_path.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            safety_path = dst_path.with_name(f"{dst_path.stem}.pre_restore_{stamp}.sqlite")
            with sqlite3.connect(dst_path) as live_conn, sqlite3.connect(safety_path) as safe_conn:
                live_conn.backup(safe_conn)
            pre_restore_copy = str(safety_path)

        with sqlite3.connect(backup_path) as src_conn, sqlite3.connect(dst_path) as dst_conn:
            src_conn.backup(dst_conn)
        return {
            "restored": True,
            "dialect": "sqlite",
            "target": str(dst_path),
            "backup_file": str(backup_path),
            "checksum_verified": checksum_verified,
            "pre_restore_snapshot": pre_restore_copy,
        }

    if db_url.startswith("postgresql"):
        parsed = urlparse(db_url.replace("postgresql+psycopg://", "postgresql://"))
        env = os.environ.copy()
        if parsed.password:
            env["PGPASSWORD"] = unquote(parsed.password)
        psql_bin = shutil.which("psql")
        if psql_bin:
            cmd = [
                psql_bin,
                "-v",
                "ON_ERROR_STOP=1",
                "-h",
                parsed.hostname or "localhost",
                "-p",
                str(parsed.port or 5432),
                "-U",
                unquote(parsed.username or "resume_user"),
                "-d",
                parsed.path.lstrip("/") or "resume_intelligence",
                "-f",
                str(backup_path),
            ]
            subprocess.run(cmd, env=env, check=True)
        elif shutil.which("docker"):
            sql_bytes = backup_path.read_bytes()
            cmd = [
                "docker",
                "compose",
                "-f",
                str(ROOT / "infrastructure" / "docker-compose.yml"),
                "exec",
                "-T",
                "postgres",
                "psql",
                "-v",
                "ON_ERROR_STOP=1",
                "-U",
                unquote(parsed.username or "resume_user"),
                "-d",
                parsed.path.lstrip("/") or "resume_intelligence",
            ]
            subprocess.run(cmd, env=env, input=sql_bytes, check=True)
        else:
            raise RuntimeError(
                "Neither psql nor docker is available on PATH to restore PostgreSQL."
            )
        return {
            "restored": True,
            "dialect": "postgresql",
            "target": parsed.path.lstrip("/") or "resume_intelligence",
            "backup_file": str(backup_path),
            "checksum_verified": checksum_verified,
            "pre_restore_snapshot": None,
        }

    raise ValueError(f"Unsupported database dialect in URL: {db_url}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Database backup & restore for AI Resume Intelligence Agent.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bak = sub.add_parser("backup", help="Create a verified database backup.")
    p_bak.add_argument("--output-dir", type=Path, default=None, help="Directory for backup files.")
    p_bak.add_argument("--database-url", type=str, default=None, help="Override DATABASE_URL.")
    p_bak.add_argument("--json", action="store_true", help="Output result as JSON.")

    p_res = sub.add_parser("restore", help="Restore database from a backup file.")
    p_res.add_argument("backup_path", type=Path, help="Path to .sqlite or .sql backup file.")
    p_res.add_argument("--database-url", type=str, default=None, help="Override DATABASE_URL.")
    p_res.add_argument("--no-verify", action="store_true", help="Skip SHA-256 manifest verification.")
    p_res.add_argument("--json", action="store_true", help="Output result as JSON.")

    args = parser.parse_args()
    if args.command == "backup":
        res = backup_database(database_url=args.database_url, output_dir=args.output_dir)
    else:
        res = restore_database(
            backup_path=args.backup_path,
            database_url=args.database_url,
            verify_checksum=not args.no_verify,
        )

    if args.json:
        print(json.dumps(res, indent=2))
    else:
        for k, v in res.items():
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()

