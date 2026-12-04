# Pipeline Workflow

## 1. Stage Sequence

The `PipelineOrchestrator` executes the following 10 stages in order:

1. `input_scan`: Recursively scans the registered folder (case-insensitive extensions), pairs matching video and SRT files in the same directory, flags missing/duplicate/empty/unreadable/ambiguous files, sorts chronologically, and saves `manifests/input_manifest.json`.
2. `metadata_and_srt`: Uses FFprobe to extract exact stream metadata (rational FPS such as `60000/1001`, codec, profile, pixel format, resolution, `time_base`, rotation, attached cover pictures, DJI `djmd`/`dbgi` metadata streams) and streams each SRT file via `iter_parse_srt` to validate timestamps, indices, and GPS coordinates.
3. `session_validation`: Groups clips into continuous recording sessions using calendar date, temporal gap (`session_max_temporal_gap_seconds`), spatial discontinuity (`session_max_spatial_gap_meters`), and stream compatibility. Writes `manifests/session_manifest.json`.
4. `video_merge`: Concatenates compatible clips per session using lossless FFmpeg stream copy (`-c copy`, mapping `0:v:0` and optional `0:a?`) or builds a logical timeline when `--logical-merge-only` is set. Verifies output with FFprobe.
5. `master_srt_and_sync`: Generates `master.srt` and `master_telemetry.jsonl` using verified clip duration offsets, then matches video frame presentation timestamps (from FFprobe packet PTS or exact rational FPS fallback) against SRT intervals to write `frame_mapping.jsonl`.
6. `model_availability_check`: Checks `configs/models.yaml` weights, architecture modules, and ML runtimes. When `--prepare-only` is enabled, downstream inference stages are marked `skipped`. Otherwise, missing required models mark this and downstream stages `blocked` without fabricating any predictions.
7. `detection_and_tracking`: Streams frames sequentially (`frame_sample_interval` configurable), runs `PoleDetectorEngine` + `ByteTrackStyleTracker`, and writes detections and track histories.
8. `asset_association_and_views`: Consolidates tracks into unique physical poles (`PhysicalPoleAsset`), runs independent `select_best_top_view` and `select_best_classification_view`, and saves `top_view.jpg`, `classification_view.jpg`, and `evidence.json`.
9. `geolocation_and_classification`: Estimates pole-specific coordinates using neighbouring GPS consistency, classifies poles via the hierarchical ConvNeXt-Tiny adapter (`11kv_pole`, `33kv_pole`, `dtc`, `lt_pole`), runs any available optional attribute models, and persists results to SQLite.
10. `export_inventory`: Generates `asset_inventory.xlsx`, `asset_inventory.csv`, `assets.kml`, `assets.geojson`, `assets.json`, and `processing_report.json`.

## 2. Resume, Retry, and Cancellation

- Each run stores an input + configuration SHA-256 fingerprint (`manifests/fingerprint.json`).
- `--resume` and `--retry-failed` reuse validated completed stage artifacts only when the fingerprint matches and artifact files exist on disk.
- Cancellation sets `cancel_requested = True` on `ProcessingJob` and halts cleanly between frames and stages.
