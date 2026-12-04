# Local Setup Guide (Windows & Linux)

## 1. Prerequisites

- Python 3.12+
- FFmpeg and FFprobe installed and on `PATH` (or configured via `FFMPEG_PATH` / `FFPROBE_PATH` in `.env`)
- Existing `.venv` virtual environment

## 2. Install Core Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For ML inference (when running actual trained models on CPU or CUDA):
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
```

## 3. Database Migration

Apply Alembic migrations without deleting existing survey records:
```powershell
.\.venv\Scripts\alembic.exe upgrade head
```

## 4. Configuration Reference (`.env` / `Settings`)

Key parameters in `backend/app/core/config.py`:
- `FFMPEG_PATH` (`ffmpeg`), `FFPROBE_PATH` (`ffprobe`)
- `MAX_PROCESSING_WORKERS` (`1` — safe default for 8 GB RAM systems)
- `INFERENCE_DEVICE` (`cpu` — set `cuda` or `auto` on GPU servers)
- `FRAME_SAMPLE_INTERVAL` (`1` — increase e.g. `5` or `10` to sample frames on CPU)
- `LOGICAL_MERGE_ONLY` (`false` — set `true` to skip writing duplicate `merged_video.mp4` bytes)
- `SESSION_MAX_TEMPORAL_GAP_SECONDS` (`120.0`), `SESSION_MAX_SPATIAL_GAP_METERS` (`500.0`), `SESSION_REQUIRE_SAME_DATE` (`true`)
- `SYNC_TOLERANCE_MS` (`50.0`), `SYNC_ALLOW_INTERPOLATION` (`false`)
- `GPS_NEIGHBOURHOOD_FRAMES` (`6`), `GPS_CLUSTER_RADIUS_METERS` (`5.0`), `GPS_MAX_DISPERSION_METERS` (`15.0`)
- `DETECTION_CONFIDENCE_THRESHOLD` (`0.25`), `DETECTION_IOU_THRESHOLD` (`0.45`)
- `CLASSIFICATION_MIN_CONFIDENCE` (`0.60`), `CLASSIFICATION_LOW_MARGIN_THRESHOLD` (`0.15`)
- `EXCEL_EMBED_THUMBNAILS` (`true`), `EXCEL_THUMBNAIL_WIDTH` (`160`), `EXCEL_THUMBNAIL_HEIGHT` (`120`)

## 5. Starting the API Server

```powershell
.\.venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000
```
