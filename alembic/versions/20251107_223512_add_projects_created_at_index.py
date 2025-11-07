"""Add created_at index on projects table

Revision ID: 20251107_223512
Revises: 26609d722922
Create Date: 2025-11-07 22:35:12

PERFORMANCE FIX: Add index on created_at for faster ORDER BY queries
Estimated gain: 10-50x faster project listing queries
"""

from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "20251107_223512"
down_revision: Union[str, None] = "26609d722922"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # PERFORMANCE FIX: Add index on created_at for ORDER BY created_at DESC queries
    # This dramatically speeds up /api/projects endpoint which sorts by created_at
    op.create_index(
        "idx_projects_created_at",
        "projects",
        ["created_at"],
        unique=False,
        postgresql_ops={"created_at": "DESC"},  # Optimize for DESC sorting
    )


def downgrade() -> None:
    op.drop_index("idx_projects_created_at", table_name="projects")
