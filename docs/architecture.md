# System Architecture — MSEDCL Asset Intelligence

## 1. Overview

MSEDCL Asset Intelligence automates electrical distribution infrastructure inventory creation from DJI drone survey videos (`.MP4` / `.MOV`) and sidecar `.SRT` telemetry files.

The backend is built on a single unified FastAPI + SQLAlchemy + SQLite architecture with a modular engine layer (`backend/app/engines/`) and a persistent pipeline orchestrator (`backend/app/services/pipeline_orchestrator.py`) executable both from the CLI (`python -m backend.app.pipeline`) and via REST endpoints (`/api/v1/...`).

## 2. Package Layout

- `backend/app/core/` — Centralized Pydantic settings (`config.py`) and rotating file/console logging (`logging_config.py`).
- `backend/app/database/` — SQLite engine (`session.py`), ORM models (`models.py`), and database initializer (`init_db.py`), managed via `alembic/` migrations.
- `backend/app/engines/`
  - `input/` — Recursive folder scanner, video-SRT pair matching, validation manifest (`folder_scanner.py`).
  - `video/` — FFprobe metadata extraction (`metadata.py`), session continuity validator (`session_validator.py`), FFmpeg concat/timeline merger (`merger.py`), sequential frame decoder (`frame_processor.py`).
  - `telemetry/` — Streaming DJI SRT parser (`srt_parser.py`), master SRT/JSONL generator (`master_srt.py`), PTS-based frame-to-telemetry synchronizer (`synchronizer.py`).
  - `models/` — YAML model config validator (`config_loader.py`), adapter base contracts (`base.py`), concrete YOLO/ConvNeXt/Attribute adapters (`adapters.py`), registry & device resolver (`registry.py`).
  - `detection/` — Pole detector wrapper, bbox clipping, NMS, optional tiling, crop & sharpness scoring (`pole_detector.py`).
  - `tracking/` — ByteTrack-style tracker (`tracker.py`), physical pole deduplicator & cross-clip associator (`asset_associator.py`), independent top-view and classification-view selectors (`view_selector.py`).
  - `geolocation/` — Geospatial utilities (`geo_utils.py`) and detection-guided neighbouring GPS consistency estimator (`pole_geolocation.py`).
  - `classification/` — Hierarchical pole classifier runner (`pole_classifier.py`) and optional attribute inference (`attribute_inference.py`).
  - `export/` — OpenPyXL multi-sheet Excel generator with thumbnails (`excel_exporter.py`) and CSV/KML/GeoJSON/JSON/Report exporters (`gis_exporter.py`).
- `backend/app/repositories/` — Transactional persistence layer (`pipeline_repository.py`).
- `backend/app/services/` — Survey management (`survey_service.py`) and pipeline orchestration (`pipeline_orchestrator.py`).
- `backend/app/workers/` — Single-worker local background job runner (`pipeline_worker.py`).
- `backend/app/api/` — Health, survey hierarchy, and pipeline/asset/export FastAPI routers.
- `backend/app/pipeline.py` — Offline CLI entry point.

## 3. Data & Artifact Separation

High-volume binary/frame data is never stored inside SQLite. SQLite stores structured entities, job/stage state, tracks, physical assets, geolocation estimates, classifications, reviews, and artifact file paths.

Artifacts are isolated per `survey_run_id`:
- `data/processed/<survey_run_id>/manifests/`
- `data/processed/<survey_run_id>/sessions/<session_id>/{video,telemetry,synchronization}/`
- `data/processed/<survey_run_id>/detections/`
- `data/processed/<survey_run_id>/tracks/`
- `data/processed/<survey_run_id>/assets/<asset_id>/{top_view.jpg,classification_view.jpg,evidence.json}`
- `data/outputs/<survey_run_id>/{asset_inventory.xlsx,asset_inventory.csv,assets.kml,assets.geojson,assets.json,processing_report.json}`
