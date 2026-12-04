# Backend Implementation Report — MSEDCL Asset Intelligence

## 1. Existing Functionality Preserved

- FastAPI application initialization, CORS middleware, lifespan management (`backend/app/main.py`).
- Health check endpoints (`GET /`, `GET /api/v1/health`).
- SQLite connection, foreign-key pragma, and session lifecycle (`backend/app/database/session.py`).
- Substation, Feeder, automatic HT/LT SurveyWorkspace creation, and SurveyRun management (`backend/app/api/survey.py`, `backend/app/services/survey_service.py`).
- Existing SQLite database (`data/msedcl.db`) and existing records (`Test Substation`) preserved via non-destructive Alembic migration `0001_pipeline_extensions`.
- Existing frontend (`frontend/`), `.gitignore`, and Git history left completely untouched.

## 2. Implemented Architecture & Modules

### Data Preparation & Synchronization
- `backend/app/engines/input/folder_scanner.py` — Recursive scanning, case-insensitive pairing, missing/duplicate/empty/unreadable/ambiguous detection, chronological sorting, `input_manifest.json`.
- `backend/app/engines/video/metadata.py` — FFprobe metadata extraction (4K HEVC, fractional FPS e.g. `60000/1001`, attached cover pic filtering, DJI `djmd`/`dbgi` metadata stream detection, packet PTS extraction, stream-copy compatibility checks).
- `backend/app/engines/telemetry/srt_parser.py` — Streaming DJI SRT parser (`iter_parse_srt`, `parse_srt_file`) handling multiline entries, HTML tags, coordinates, altitudes, camera metadata, and anomaly validation.
- `backend/app/engines/video/session_validator.py` — Recording session continuity grouping (date, temporal gap, spatial discontinuity, codec/resolution compatibility) and `session_manifest.json`.
- `backend/app/engines/video/merger.py` — Lossless FFmpeg concat stream copy (and configurable reencode fallback or `logical_merge_only` mode) with FFprobe verification.
- `backend/app/engines/telemetry/master_srt.py` — Verified clip-offset master SRT (`master.srt`), `master_telemetry.jsonl`, and `srt_merge_report.json`.
- `backend/app/engines/telemetry/synchronizer.py` — Presentation-timestamp frame synchronization (`frame_mapping.jsonl`, `sync_report.json`) without silent coordinate interpolation.

### Model Registry, CV Processing, Geolocation & Classification
- `configs/models.yaml` — Declarative model configuration outside `models/`.
- `backend/app/engines/models/{config_loader.py,base.py,adapters.py,registry.py}` — YAML validation, YOLO detection adapter, hierarchical ConvNeXt-Tiny classifier adapter contract, optional attribute adapter, device selector, and availability checks.
- `backend/app/engines/video/frame_processor.py` — Sequential memory-efficient frame decoding with configurable sampling, resizing, and cancellation.
- `backend/app/engines/detection/pole_detector.py` — Bounding box validation/clipping, NMS, optional tiled inference, crop extraction, and Laplacian sharpness scoring.
- `backend/app/engines/tracking/tracker.py` — Two-stage ByteTrack-style multi-object tracker.
- `backend/app/engines/tracking/asset_associator.py` — Physical pole deduplication preventing same-frame co-occurrence merges and flagging ambiguous cross-clip associations.
- `backend/app/engines/tracking/view_selector.py` — Independent top-view and classification-view selectors saving `top_view.jpg`, `classification_view.jpg`, and `evidence.json`.
- `backend/app/engines/geolocation/{geo_utils.py,pole_geolocation.py}` — Haversine clustering, neighbouring GPS consistency (`±6` primary + `15/30/60` diagnostics), multi-pole ambiguity review flagging, and future geometric ray-projection extension interface.
- `backend/app/engines/classification/{pole_classifier.py,attribute_inference.py}` — 4-class classification (`11kv_pole`, `33kv_pole`, `dtc`, `lt_pole`), HT/LT contextual mismatch flagging, and non-blocking optional attribute inference.

### Persistence, Exports, Orchestration, CLI & API
- `backend/app/database/models.py` & `alembic/` — 13 new pipeline, tracking, asset, review, and export tables.
- `configs/excel_mapping.yaml` & `backend/app/engines/export/{excel_exporter.py,gis_exporter.py}` — 5-sheet OpenPyXL Excel inventory with embedded thumbnails, CSV, KML, GeoJSON, JSON, and processing reports.
- `backend/app/repositories/pipeline_repository.py` — Transactional database persistence.
- `backend/app/services/pipeline_orchestrator.py` — 10-stage orchestrator with fingerprinting, resume/retry, cancellation, and strict missing-model blocking.
- `backend/app/workers/pipeline_worker.py` — Single-worker local background job executor.
- `backend/app/api/pipeline.py` & `backend/app/schemas/pipeline.py` — REST endpoints for input validation, processing control, assets, manual review, and path-guarded downloads.
- `backend/app/pipeline.py` — Standalone CLI.

## 3. Real-Data Validation Results (`data/raw/Video`)

Validated against real DJI Mavic 4 Pro footage (`DJI_20261015103036_0002_D.MP4` + `.SRT`, 1,801.04 MB, `3840x2160` 10-bit HEVC at `60000/1001` FPS, 10,079 frames, 168.151317 s):
- `input_scan`: `valid`, 1 matched pair.
- `metadata_and_srt`: extracted exact `60000/1001` FPS, detected `attached_pic` and DJI `djmd`/`dbgi` metadata streams; parsed all 10,079 SRT entries (`0` malformed, `0` invalid coordinates).
- `session_validation`: grouped into `session_001` (`stream_copy_compatible=True`).
- `master_srt_and_sync`: generated `master.srt` and `master_telemetry.jsonl` (10,079 entries); synchronized all 10,079 frames via `ffprobe_packet_pts` with `0` unmatched frames and `0.0 ms` max sync error.
- Resuming full inference without model weights cleanly entered `blocked` status at `model_availability_check`, reporting missing `pole_detector` and `pole_classifier` without fabricating predictions.

## 4. Component Status Matrix

| Component | Status | Notes |
| --- | --- | --- |
| Existing Survey APIs & DB | Preserved & Tested | 15 baseline tests passing |
| Input Scanner & Metadata | Implemented, Unit-Tested & Real-Data Verified | Verified on 4K HEVC `60000/1001` DJI video |
| SRT Parser, Master SRT & PTS Sync | Implemented, Unit-Tested & Real-Data Verified | 10,079/10,079 frames matched at `0.0 ms` error |
| Session Validation & FFmpeg Merge | Implemented, Unit-Tested & Real-Data Verified | Logical timeline verified on real data; concat verified on synthetic clips |
| Model Registry & Inference Adapters | Implemented & Unit-Tested | Awaiting trained `pole_detector.pt` and `pole_classifier.pth` + architecture module |
| Detection, Tracking & View Selection | Implemented & Unit-Tested (Mock Adapter) | Awaiting real weights for end-to-end field run |
| Neighbouring GPS Geolocation | Implemented & Unit-Tested | Requires field ground-truth for meter-level accuracy validation |
| Hierarchical Classification & Attributes | Implemented & Unit-Tested (Mock Adapter) | Awaiting trained ConvNeXt-Tiny checkpoint & architecture module |
| Excel & GIS Exports | Implemented & Unit-Tested | Verified 5-sheet workbook, thumbnails, CSV, KML/GeoJSON lon-lat order |
| Orchestrator, CLI, Background Worker & API | Implemented & Integration-Tested | Verified preparation, blocked, resume, review, and download flows |
