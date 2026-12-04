"""Ensure baseline tables exist and add pipeline/asset persistence tables.

Revision ID: 0001_pipeline_extensions
Revises:
Create Date: 2026-12-03

"""
from typing import Sequence, Union

from alembic import op
from sqlalchemy import inspect

from backend.app.database import models  # noqa: F401
from backend.app.database.session import Base

revision: str = "0001_pipeline_extensions"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = inspect(bind)
    existing = set(inspector.get_table_names())
    # Create only missing tables so existing SQLite databases preserve all prior data
    for table in Base.metadata.sorted_tables:
        if table.name not in existing:
            table.create(bind=bind, checkfirst=True)


def downgrade() -> None:
    bind = op.get_bind()
    extension_tables = [
        "export_artifacts",
        "review_records",
        "attribute_predictions",
        "classification_results",
        "geolocation_estimates",
        "selected_observations",
        "physical_assets",
        "detected_asset_tracks",
        "processing_stage_results",
        "processing_jobs",
        "video_srt_pairs",
        "recording_sessions",
        "source_files",
    ]
    inspector = inspect(bind)
    existing = set(inspector.get_table_names())
    for name in extension_tables:
        if name in existing:
            Base.metadata.tables[name].drop(bind=bind, checkfirst=True)
