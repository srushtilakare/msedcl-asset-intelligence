# Database Schema

The SQLite database (`data/msedcl.db` by default) is managed with SQLAlchemy ORM (`backend/app/database/models.py`) and Alembic migrations (`alembic/`).

## 1. Existing Hierarchy (Preserved)

- `substations` (`id`, `name`, `code`, `created_at`)
- `feeders` (`id`, `substation_id`, `name`, `code`, `created_at`)
- `survey_workspaces` (`id`, `feeder_id`, `network_type` in `{'HT', 'LT'}`, `created_at`)
- `survey_runs` (`id`, `workspace_id`, `name`, `source_folder`, `status`, `created_at`)

## 2. Pipeline & Asset Persistence Tables

- `source_files`: Registered video and SRT files with sizes, timestamps, validation status, and JSON metadata.
- `recording_sessions`: Validated continuous sessions per survey run with artifact paths (`merged_video_path`, `master_srt_path`, `master_telemetry_path`, `frame_mapping_path`).
- `video_srt_pairs`: Paired video/SRT records linked to `recording_sessions` and `source_files`.
- `processing_jobs`: Job execution state (`mode`, `status`, `device`, `sample_interval`, `current_stage`, `progress_percent`, `cancel_requested`, `error_message`).
- `processing_stage_results`: Per-stage execution state, start/end times, stats, warnings, and artifact references.
- `detected_asset_tracks`: Multi-object track summaries and observation histories.
- `physical_assets`: Unique deduplicated electrical poles (`asset_code`, `predicted_class`, `detection_confidence`, `classification_confidence`, `latitude`, `longitude`, `coordinate_method`, `coordinate_status`, `coordinate_quality_score`, `gps_dispersion_meters`, `pole_material`, evidence image paths, frame/SRT provenance, `review_required`, `review_reason`, model versions).
- `selected_observations`: Top-view and classification-view selections with suitability scores and evidence JSON.
- `geolocation_estimates`: Neighbourhood GPS clustering metrics and diagnostic window summaries.
- `classification_results`: Predicted class, confidence, probability distribution, model metadata, and HT/LT contextual mismatch flag.
- `attribute_predictions`: Optional infrastructure attribute results (`available`, `unavailable`, or `failed`).
- `review_records`: Authorized human review decisions (`approved`, `corrected`, `rejected`) updating `physical_assets`.
- `export_artifacts`: Generated Excel, CSV, KML, GeoJSON, JSON, and report file references.

## 3. Running Migrations

```powershell
.\.venv\Scripts\alembic.exe upgrade head
```

Migration `0001_pipeline_extensions` inspects existing tables and creates only missing tables, preserving existing database records.
