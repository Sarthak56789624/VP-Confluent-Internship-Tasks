"""One-command data migration utility from SQLite to PostgreSQL + pgvector."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from database.models import (  # noqa: E402
    AuditLog,
    CandidateCertificationRecord,
    CandidateExperienceRecord,
    CandidateProfileRecord,
    CandidateProjectRecord,
    CandidateSkillRecord,
    ConversationMessageRecord,
    ConversationRecord,
    EmbeddingModelVersion,
    HumanReviewRecord,
    IngestionJob,
    RankingConfigRecord,
    ResumeChunkRecord,
    ResumeRecord,
    StorageSource,
    SystemConfigRecord,
    UserRecord,
)

ORDERED_MODELS = [
    UserRecord,
    SystemConfigRecord,
    RankingConfigRecord,
    StorageSource,
    IngestionJob,
    ResumeRecord,
    CandidateProfileRecord,
    CandidateExperienceRecord,
    CandidateSkillRecord,
    CandidateProjectRecord,
    CandidateCertificationRecord,
    EmbeddingModelVersion,
    ResumeChunkRecord,
    ConversationRecord,
    ConversationMessageRecord,
    HumanReviewRecord,
    AuditLog,
]


def _clone_row_values(model_cls, row) -> dict:
    values = {}
    for col in model_cls.__table__.columns:
        val = getattr(row, col.name)
        if model_cls is ResumeChunkRecord and col.name == "embedding" and isinstance(val, str):
            val = [float(x) for x in json.loads(val)]
        values[col.name] = val
    return values


def migrate_database(source_url: str, target_url: str, *, batch_size: int = 250) -> dict[str, int]:
    """Upgrade target PostgreSQL schema via Alembic and copy all rows idempotently."""
    os.environ["DATABASE_URL"] = target_url
    cfg = Config(str(ROOT_DIR / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", target_url)
    command.upgrade(cfg, "head")

    src_engine = create_engine(source_url, future=True)
    dst_engine = create_engine(target_url, future=True)
    counts: dict[str, int] = {}

    with Session(src_engine) as src_db, Session(dst_engine) as dst_db:
        for model_cls in ORDERED_MODELS:
            table_name = model_cls.__tablename__
            pk_cols = list(model_cls.__table__.primary_key.columns)
            copied = 0
            offset = 0
            while True:
                rows = (
                    src_db.execute(select(model_cls).offset(offset).limit(batch_size))
                    .scalars()
                    .all()
                )
                if not rows:
                    break
                for row in rows:
                    vals = _clone_row_values(model_cls, row)
                    if len(pk_cols) == 1:
                        pk_val = vals[pk_cols[0].name]
                        if dst_db.get(model_cls, pk_val) is not None:
                            continue
                    dst_db.add(model_cls(**vals))
                    copied += 1
                dst_db.commit()
                if len(rows) < batch_size:
                    break
                offset += len(rows)
            counts[table_name] = copied
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Migrate AI Resume Intelligence Agent data from SQLite to PostgreSQL + pgvector."
    )
    parser.add_argument(
        "--source",
        default="sqlite:///./data/resume_intelligence.db",
        help="Source SQLAlchemy URL (default: sqlite:///./data/resume_intelligence.db)",
    )
    parser.add_argument(
        "--target",
        required=True,
        help="Target PostgreSQL URL (e.g. postgresql+psycopg://resume_user:resume_password@127.0.0.1:5432/resume_intelligence)",
    )
    args = parser.parse_args()
    migrated = migrate_database(args.source, args.target)
    print("Migration completed successfully:")
    for tbl, count in migrated.items():
        print(f"  {tbl}: {count} row(s) copied")


if __name__ == "__main__":
    main()
