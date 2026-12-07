"""Phase 9 scale indexes and PostgreSQL trigram search indexes for 1,000+ resumes.

Revision ID: 0008_phase9_scale_indexes
Revises: 0007_phase8_auth_and_users
Create Date: 2026-12-07
"""
from typing import Sequence, Union

from alembic import op

revision: str = "0008_phase9_scale_indexes"
down_revision: Union[str, Sequence[str], None] = "0007_phase8_auth_and_users"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    is_pg = bind.dialect.name == "postgresql"

    op.create_index("ix_candidates_resume_id", "candidates", ["resume_id"])
    op.create_index("ix_candidates_full_name", "candidates", ["full_name"])
    op.create_index("ix_resumes_source_hash", "resumes", ["source_id", "file_hash"])
    op.create_index("ix_chunks_resume_id", "resume_chunks", ["resume_id"])
    op.create_index("ix_audit_logs_created_at", "audit_logs", ["created_at"])
    op.create_index("ix_conversations_updated_at", "conversations", ["updated_at"])

    if is_pg:
        op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
        op.execute(
            "CREATE INDEX IF NOT EXISTS ix_candidates_fullname_trgm "
            "ON candidates USING GIN (lower(full_name) gin_trgm_ops)"
        )
        op.execute(
            "CREATE INDEX IF NOT EXISTS ix_cand_skills_norm_trgm "
            "ON candidate_skills USING GIN (normalized_name gin_trgm_ops)"
        )
        op.execute(
            "CREATE INDEX IF NOT EXISTS ix_resume_chunks_content_trgm "
            "ON resume_chunks USING GIN (content gin_trgm_ops)"
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("DROP INDEX IF EXISTS ix_resume_chunks_content_trgm")
        op.execute("DROP INDEX IF EXISTS ix_cand_skills_norm_trgm")
        op.execute("DROP INDEX IF EXISTS ix_candidates_fullname_trgm")

    op.drop_index("ix_conversations_updated_at", table_name="conversations")
    op.drop_index("ix_audit_logs_created_at", table_name="audit_logs")
    op.drop_index("ix_chunks_resume_id", table_name="resume_chunks")
    op.drop_index("ix_resumes_source_hash", table_name="resumes")
    op.drop_index("ix_candidates_full_name", table_name="candidates")
    op.drop_index("ix_candidates_resume_id", table_name="candidates")
