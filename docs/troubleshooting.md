# Troubleshooting Guide

## 1. Pipeline Status is `blocked`
- **Cause**: Required detection or classification model weights/architecture/runtime are missing.
- **Resolution**: Run `python -m backend.app.pipeline --check-models` to see exact missing files, `architecture_module`, or runtime dependencies (`requirements-ml.txt`). Use `--prepare-only` to run data preparation without models.

## 2. `FFprobe` / `FFmpeg` Not Found
- **Cause**: `ffmpeg` or `ffprobe` not in `PATH`.
- **Resolution**: Install FFmpeg and verify `ffmpeg -version`, or set `FFMPEG_PATH` and `FFPROBE_PATH` in `.env`.

## 3. Stream-Copy Video Merge Fails
- **Cause**: Clips have mismatched codecs, resolutions, frame rates, or pixel formats, or `VIDEO_MERGE_FALLBACK_STRATEGY=fail`.
- **Resolution**: Inspect `manifests/session_manifest.json` for incompatibility reasons. Clips from distinct settings are intentionally separated into distinct sessions.

## 4. Large Memory or Slow Processing on 4K HEVC Video
- **Resolution**: Use `--sample-interval 5` (or higher), set `INFERENCE_RESIZE_WIDTH=1280` in `.env`, and optionally `--logical-merge-only` to avoid duplicating large MP4 files during testing.

## 5. High Number of Assets Flagged `Review Required`
- **Cause**: Low classification confidence, HT/LT workspace mismatch, multiple poles sharing one frame, sparse GPS, or low top-view suitability.
- **Resolution**: Review flagged items in the `Review Required` Excel sheet or via `GET /api/v1/surveys/{id}/assets/review-required` and record decisions via `POST /api/v1/assets/{asset_id}/review`.
