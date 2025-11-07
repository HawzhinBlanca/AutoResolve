"""Initial schema: projects and clips tables

Revision ID: 26609d722922
Revises:
Create Date: 2025-11-07 19:24:39.942753

"""

from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "26609d722922"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # CRITICAL FIX: Create initial schema for projects and clips tables
    # Projects table
    op.create_table(
        "projects",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("project_id", sa.String(length=255), nullable=False),
        sa.Column("name", sa.String(length=500), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column(
            "modified_at",
            sa.DateTime(),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column("metadata", sa.JSON(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("project_id"),
    )
    op.create_index(op.f("ix_projects_project_id"), "projects", ["project_id"], unique=False)

    # Clips table
    op.create_table(
        "clips",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("project_id", sa.String(length=255), nullable=False),
        sa.Column("clip_id", sa.String(length=255), nullable=False),
        sa.Column("track", sa.String(length=50), nullable=False),
        sa.Column("start_time", sa.Float(), nullable=False),
        sa.Column("end_time", sa.Float(), nullable=False),
        sa.Column("duration", sa.Float(), nullable=False),
        sa.Column("source_url", sa.Text(), nullable=True),
        sa.Column("clip_type", sa.String(length=50), nullable=False),
        sa.Column("data", sa.JSON(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_clips_project_id"), "clips", ["project_id"], unique=False)
    op.create_index("idx_clips_project_start", "clips", ["project_id", "start_time"], unique=False)
    op.create_index("idx_clips_project_clipid", "clips", ["project_id", "clip_id"], unique=False)
    op.create_index("idx_clips_project_track", "clips", ["project_id", "track"], unique=False)
    op.create_index("idx_clips_created", "clips", ["created_at"], unique=False)


def downgrade() -> None:
    # CRITICAL FIX: Drop tables in reverse order (clips first due to foreign key constraints)
    op.drop_index("idx_clips_created", table_name="clips")
    op.drop_index("idx_clips_project_track", table_name="clips")
    op.drop_index("idx_clips_project_clipid", table_name="clips")
    op.drop_index("idx_clips_project_start", table_name="clips")
    op.drop_index(op.f("ix_clips_project_id"), table_name="clips")
    op.drop_table("clips")

    op.drop_index(op.f("ix_projects_project_id"), table_name="projects")
    op.drop_table("projects")
