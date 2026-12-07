
import logging

from sqlalchemy import inspect, text

from backend.app.database.session import Base, engine
from backend.app.database import models


logger = logging.getLogger(__name__)


def _ensure_missing_columns() -> None:
    """Safely add nullable extension columns to existing SQLite tables if missing."""
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    alter_stmts: list[tuple[str, str, str]] = [
        ("survey_runs", "input_type", "VARCHAR(32) NOT NULL DEFAULT 'video_srt'"),
        ("survey_runs", "image_processing_mode", "VARCHAR(40)"),
        ("survey_runs", "recursive_scan", "BOOLEAN NOT NULL DEFAULT 1"),
        ("processing_jobs", "config_json", "TEXT"),
        ("export_artifacts", "metadata_json", "TEXT"),
        ("physical_assets", "source_type", "VARCHAR(32) NOT NULL DEFAULT 'video_srt'"),
        ("physical_assets", "source_image_path", "TEXT"),
        ("physical_assets", "source_image_filename", "VARCHAR(300)"),
        ("physical_assets", "capture_timestamp", "VARCHAR(64)"),
        ("physical_assets", "coordinate_source", "VARCHAR(64)"),
        ("physical_assets", "coordinate_provenance_json", "TEXT"),
    ]
    with engine.begin() as conn:
        for table_name, col_name, col_type in alter_stmts:
            if table_name not in existing_tables:
                continue
            cols = {c["name"] for c in inspector.get_columns(table_name)}
            if col_name not in cols:
                conn.execute(
                    text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_type}")
                )
                logger.info("Added missing column %s.%s (%s)", table_name, col_name, col_type)


def initialize_database() -> None:

    Base.metadata.create_all(bind=engine)
    _ensure_missing_columns()

    logger.info(
        "Database tables initialized successfully"
    )
