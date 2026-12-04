"""Phase 5 conversational search context tables.

Revision ID: 0004_phase5_conversations
Revises: 0003_phase4_rag_knowledge_base
Create Date: 2026-12-04
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0004_phase5_conversations"
down_revision: Union[str, Sequence[str], None] = "0003_phase4_rag_knowledge_base"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "conversations",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("title", sa.String(length=255), nullable=True),
        sa.Column("active_spec_json", sa.Text(), nullable=True),
        sa.Column("last_candidates_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "conversation_messages",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("conversation_id", sa.String(length=36), sa.ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("role", sa.String(length=24), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("response_json", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_conv_msg_conv_id", "conversation_messages", ["conversation_id", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_conv_msg_conv_id", table_name="conversation_messages")
    op.drop_table("conversation_messages")
    op.drop_table("conversations")

