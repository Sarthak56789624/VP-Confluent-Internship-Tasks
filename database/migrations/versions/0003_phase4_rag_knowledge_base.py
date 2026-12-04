"""Phase 4 normalized candidate tables, resume chunks, pgvector & full-text indexes.

Revision ID: 0003_phase4_rag_knowledge_base
Revises: 0002_phase3_candidates
Create Date: 2026-12-04
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0003_phase4_rag_knowledge_base"
down_revision: Union[str, Sequence[str], None] = "0002_phase3_candidates"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    is_pg = bind.dialect.name == "postgresql"

    if is_pg:
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.add_column("candidates", sa.Column("location", sa.String(length=255), nullable=True))
    op.create_index("ix_candidates_total_years", "candidates", ["total_full_time_years"])

    op.create_table(
        "candidate_experiences",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("candidate_id", sa.String(length=36), sa.ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False),
        sa.Column("company", sa.String(length=255), nullable=True),
        sa.Column("job_title", sa.String(length=255), nullable=True),
        sa.Column("start_ym", sa.String(length=7), nullable=True),
        sa.Column("end_ym", sa.String(length=7), nullable=True),
        sa.Column("is_current", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("is_internship", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("industry", sa.String(length=128), nullable=True),
        sa.Column("missing_dates", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("page_number", sa.Integer(), nullable=True),
        sa.Column("responsibilities_json", sa.Text(), nullable=False, server_default="[]"),
    )
    op.create_index("ix_cand_exp_cand_id", "candidate_experiences", ["candidate_id"])
    op.create_index("ix_cand_exp_industry", "candidate_experiences", ["industry"])
    op.create_index("ix_cand_exp_job_title", "candidate_experiences", ["job_title"])

    op.create_table(
        "candidate_skills",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("candidate_id", sa.String(length=36), sa.ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False),
        sa.Column("skill_name", sa.String(length=128), nullable=False),
        sa.Column("normalized_name", sa.String(length=128), nullable=False),
        sa.Column("category", sa.String(length=64), nullable=False, server_default="general"),
        sa.Column("competency_type", sa.String(length=24), nullable=False, server_default="claimed"),
        sa.Column("page_number", sa.Integer(), nullable=True),
    )
    op.create_index("ix_cand_skill_norm_type", "candidate_skills", ["normalized_name", "competency_type"])
    op.create_index("ix_cand_skill_cand_id", "candidate_skills", ["candidate_id"])

    op.create_table(
        "candidate_projects",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("candidate_id", sa.String(length=36), sa.ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("role", sa.String(length=128), nullable=True),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("technologies_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("page_number", sa.Integer(), nullable=True),
    )
    op.create_index("ix_cand_proj_cand_id", "candidate_projects", ["candidate_id"])

    op.create_table(
        "candidate_certifications",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("candidate_id", sa.String(length=36), sa.ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("normalized_name", sa.String(length=255), nullable=False),
        sa.Column("issuer", sa.String(length=255), nullable=True),
        sa.Column("year", sa.String(length=16), nullable=True),
        sa.Column("page_number", sa.Integer(), nullable=True),
    )
    op.create_index("ix_cand_cert_norm", "candidate_certifications", ["normalized_name"])
    op.create_index("ix_cand_cert_cand_id", "candidate_certifications", ["candidate_id"])

    op.create_table(
        "embedding_models",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("model_name", sa.String(length=255), nullable=False),
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.Column("dimension", sa.Integer(), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "resume_chunks",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("resume_id", sa.String(length=36), sa.ForeignKey("resumes.id"), nullable=True),
        sa.Column("candidate_id", sa.String(length=36), sa.ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("chunk_hash", sa.String(length=64), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("section", sa.String(length=64), nullable=False, server_default="other"),
        sa.Column("metadata_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("embedding_model", sa.String(length=255), nullable=False),
        sa.Column("embedding_version", sa.String(length=64), nullable=False),
        sa.Column("embedding_dim", sa.Integer(), nullable=False),
        sa.Column("embedding", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_chunks_candidate_idx", "resume_chunks", ["candidate_id", "chunk_index"])
    op.create_index("ix_chunks_model_ver", "resume_chunks", ["embedding_model", "embedding_version"])
    op.create_index("ix_chunks_section_page", "resume_chunks", ["section", "page_number"])

    if is_pg:
        # Convert embedding column to pgvector and add full-text GIN index for hybrid RAG
        op.execute("ALTER TABLE resume_chunks ALTER COLUMN embedding TYPE vector USING embedding::vector")
        op.execute(
            "CREATE INDEX IF NOT EXISTS ix_resume_chunks_fts "
            "ON resume_chunks USING GIN (to_tsvector('english', content))"
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("DROP INDEX IF EXISTS ix_resume_chunks_fts")

    op.drop_index("ix_chunks_section_page", table_name="resume_chunks")
    op.drop_index("ix_chunks_model_ver", table_name="resume_chunks")
    op.drop_index("ix_chunks_candidate_idx", table_name="resume_chunks")
    op.drop_table("resume_chunks")
    op.drop_table("embedding_models")

    op.drop_index("ix_cand_cert_cand_id", table_name="candidate_certifications")
    op.drop_index("ix_cand_cert_norm", table_name="candidate_certifications")
    op.drop_table("candidate_certifications")

    op.drop_index("ix_cand_proj_cand_id", table_name="candidate_projects")
    op.drop_table("candidate_projects")

    op.drop_index("ix_cand_skill_cand_id", table_name="candidate_skills")
    op.drop_index("ix_cand_skill_norm_type", table_name="candidate_skills")
    op.drop_table("candidate_skills")

    op.drop_index("ix_cand_exp_job_title", table_name="candidate_experiences")
    op.drop_index("ix_cand_exp_industry", table_name="candidate_experiences")
    op.drop_index("ix_cand_exp_cand_id", table_name="candidate_experiences")
    op.drop_table("candidate_experiences")

    op.drop_index("ix_candidates_total_years", table_name="candidates")
    with op.batch_alter_table("candidates") as batch_op:
        batch_op.drop_column("location")

