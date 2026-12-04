"""Phase 6 pending human confirmation column on conversations.

Revision ID: 0005_phase6_agent_actions
Revises: 0004_phase5_conversations
Create Date: 2026-12-04
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0005_phase6_agent_actions"
down_revision: Union[str, Sequence[str], None] = "0004_phase5_conversations"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("conversations", sa.Column("pending_action_json", sa.Text(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("conversations") as batch_op:
        batch_op.drop_column("pending_action_json")

