"""Full-text search over transcript chunks: a generated tsvector column with a GIN index.

Revision ID: 5b1e0c7a9d42
Revises: d7626a143c38
Create Date: 2026-12-23 15:00:00

The column is computed by PostgreSQL (``GENERATED ALWAYS ... STORED``), so existing rows are
filled by the migration itself and new chunks need no application code.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "5b1e0c7a9d42"
down_revision: str | Sequence[str] | None = "d7626a143c38"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "transcript_chunks",
        sa.Column(
            "search_vector",
            postgresql.TSVECTOR(),
            sa.Computed("to_tsvector('english'::regconfig, text)", persisted=True),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_transcript_chunks_search_vector",
        "transcript_chunks",
        ["search_vector"],
        postgresql_using="gin",
    )


def downgrade() -> None:
    op.drop_index("ix_transcript_chunks_search_vector", table_name="transcript_chunks")
    op.drop_column("transcript_chunks", "search_vector")
