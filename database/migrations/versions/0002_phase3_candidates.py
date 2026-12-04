"""Phase 3 candidate extraction persistence table.

Revision ID: 0002_phase3_candidates
Revises: 0001_phase1_initial
Create Date: 2026-12-04
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0002_phase3_candidates"
down_revision: Union[str, Sequence[str], None] = "0001_phase1_initial"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "candidates",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("resume_id", sa.String(length=36), sa.ForeignKey("resumes.id"), nullable=True),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("full_name", sa.String(length=255), nullable=True),
        sa.Column("total_full_time_months", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("total_full_time_years", sa.Float(), nullable=False, server_default="0"),
        sa.Column("has_uncertain_fields", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column("schema_version", sa.String(length=16), nullable=False, server_default="3.0"),
        sa.Column("profile_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_candidates_content_hash", "candidates", ["content_hash"])


def downgrade() -> None:
    op.drop_index("ix_candidates_content_hash", table_name="candidates")
    op.drop_table("candidates")

