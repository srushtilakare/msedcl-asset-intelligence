# Testing Strategy

## 1. Test Separation

- **Unit Tests (`tests/unit/`)**: Test individual engines in isolation using temporary directories, FFmpeg-generated synthetic clips, and isolated mock adapters. Never modify `data/msedcl.db` or real survey directories.
- **Integration Tests (`tests/integration/`)**: Test end-to-end orchestrator stages, blocking when required models are missing, resume/artifact reuse, CLI exit codes, and FastAPI endpoints against temporary SQLite databases.

## 2. Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## 3. Coverage Areas

- `tests/unit/test_health.py`: Root & FFmpeg/FFprobe health checks.
- `tests/unit/test_survey.py`: Substation, Feeder, automatic HT/LT workspaces, SurveyRun CRUD & isolation.
- `tests/unit/test_input_and_metadata.py`: Recursive scanning, case-insensitive matching, duplicates/missing/empty/ambiguous files, FFprobe fractional FPS & compatibility checks.
- `tests/unit/test_srt_and_merging.py`: Multiline DJI SRT parsing, anomaly validation, session grouping/splitting, FFmpeg concat with spaces in paths, master SRT offsets, PTS frame synchronization.
- `tests/unit/test_cv_and_geolocation.py`: BBox clipping, NMS, ByteTrack-style missed-frame recovery, co-occurring pole isolation, cross-clip review flagging, independent top/classification views, neighbouring GPS clustering & multi-pole review triggers.
- `tests/unit/test_models_and_exports.py`: `models.yaml` schema validation, missing weights handling, confidence/context checks, optional attributes, 5-sheet Excel with thumbnails, CSV, KML, GeoJSON coordinate order.
- `tests/integration/test_pipeline_and_api.py`: Preparation-only pipeline, blocked full run without weights, mock-adapter full pipeline, background worker polling, manual review & verification, export downloads, CLI `--check-models`.
