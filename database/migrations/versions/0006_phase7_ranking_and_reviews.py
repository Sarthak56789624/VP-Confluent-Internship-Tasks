"""Phase 7 ranking weight configs and human HR review workflow tables.

Revision ID: 0006_phase7_ranking_and_reviews
Revises: 0005_phase6_agent_actions
Create Date: 2026-12-04
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0006_phase7_ranking_and_reviews"
down_revision: Union[str, Sequence[str], None] = "0005_phase6_agent_actions"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "ranking_configs",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("name", sa.String(length=64), unique=True, nullable=False),
        sa.Column("weights_json", sa.Text(), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "hr_reviews",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("candidate_id", sa.String(length=36), sa.ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False),
        sa.Column("reviewer", sa.String(length=255), nullable=False),
        sa.Column("decision", sa.String(length=32), nullable=False),
        sa.Column("notes", sa.Text(), nullable=False, server_default=""),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_hr_reviews_cand_id", "hr_reviews", ["candidate_id"])


def downgrade() -> None:
    op.drop_index("ix_hr_reviews_cand_id", table_name="hr_reviews")
    op.drop_table("hr_reviews")
    op.drop_table("ranking_configs")

