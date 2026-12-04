"""Add config_json on processing_jobs and metadata_json on export_artifacts.

Revision ID: 0002_cpu_opt_and_annotated_video
Revises: 0001_pipeline_extensions
Create Date: 2026-12-04

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect

revision: str = "0002_cpu_opt_and_annotated_video"
down_revision: Union[str, Sequence[str], None] = "0001_pipeline_extensions"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = inspect(bind)
    if "processing_jobs" in inspector.get_table_names():
        cols = {c["name"] for c in inspector.get_columns("processing_jobs")}
        if "config_json" not in cols:
            op.add_column("processing_jobs", sa.Column("config_json", sa.Text(), nullable=True))
    if "export_artifacts" in inspector.get_table_names():
        cols = {c["name"] for c in inspector.get_columns("export_artifacts")}
        if "metadata_json" not in cols:
            op.add_column("export_artifacts", sa.Column("metadata_json", sa.Text(), nullable=True))


def downgrade() -> None:
    bind = op.get_bind()
    inspector = inspect(bind)
    if "export_artifacts" in inspector.get_table_names():
        cols = {c["name"] for c in inspector.get_columns("export_artifacts")}
        if "metadata_json" in cols:
            op.drop_column("export_artifacts", "metadata_json")
    if "processing_jobs" in inspector.get_table_names():
        cols = {c["name"] for c in inspector.get_columns("processing_jobs")}
        if "config_json" in cols:
            op.drop_column("processing_jobs", "config_json")

