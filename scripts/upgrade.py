"""Safe application upgrade and database migration runner.

Workflow:
1. Create a pre-upgrade database backup (if an existing database is reachable).
2. Run Alembic schema migrations up to ``head``.
3. Run environment, database, and CPU-fallback verification checks.

Usage:
  python scripts/upgrade.py
  python scripts/upgrade.py --skip-backup --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.core.config import get_settings  # noqa: E402
from scripts.db_backup import backup_database  # noqa: E402
from scripts.verify_install import run_verification  # noqa: E402


def run_upgrade(
    skip_backup: bool = False,
    database_url: str | None = None,
    backup_dir: Path | None = None,
) -> dict:
    settings = get_settings()
    target_db_url = database_url or settings.database_url

    backup_info: dict | None = None
    backup_note: str | None = None
    if not skip_backup:
        try:
            backup_info = backup_database(database_url=target_db_url, output_dir=backup_dir)
        except FileNotFoundError:
            backup_note = "No pre-existing database file found; skipped pre-upgrade backup."

    alembic_ini = ROOT / "alembic.ini"
    alembic_cfg = AlembicConfig(str(alembic_ini))
    alembic_cfg.set_main_option("script_location", str(ROOT / "database" / "migrations"))
    alembic_cfg.set_main_option("sqlalchemy.url", target_db_url)
    alembic_command.upgrade(alembic_cfg, "head")

    verification = run_verification()
    return {
        "ok": bool(verification.get("ok")),
        "backup": backup_info,
        "backup_note": backup_note,
        "migrated_to": "head",
        "verification": verification,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Safely upgrade schema and verify AI Resume Intelligence Agent.")
    parser.add_argument("--skip-backup", action="store_true", help="Skip pre-upgrade database backup.")
    parser.add_argument("--database-url", type=str, default=None, help="Override DATABASE_URL.")
    parser.add_argument("--backup-dir", type=Path, default=None, help="Override backup directory.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args()

    result = run_upgrade(
        skip_backup=args.skip_backup,
        database_url=args.database_url,
        backup_dir=args.backup_dir,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Upgrade ok: {result['ok']}")
        if result["backup"]:
            print(f"Pre-upgrade backup: {result['backup']['backup_file']}")
        elif result["backup_note"]:
            print(f"Note: {result['backup_note']}")
        print("Alembic migrated to: head")
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()

