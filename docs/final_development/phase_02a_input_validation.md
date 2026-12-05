# Phase 2A — Input Video/SRT Pairing and Recording Sequence Validation

> **Date:** 2026-12-05  
> **Baseline Commit:** `5685ce3`  
> **Scope:** Pre-merge input scanning, video/SRT pairing, chronological ordering, per-pair validation, and recording session validation.

---

## 1. Existing Functionality Reviewed

- **`backend/app/engines/input/folder_scanner.py`**: Recursive directory scanner (`scan_input_folder`) pairing videos and SRTs by case-insensitive stem within the same directory, flagging missing counterparts, duplicates, empty/unreadable files, and cross-directory stem ambiguities, with 14-digit DJI filename timestamp sorting.
- **`backend/app/engines/video/metadata.py`**: Non-decoding FFprobe metadata extractor (`extract_video_metadata`) inspecting duration, rational FPS (`r_frame_rate` / `avg_frame_rate`), frame count, resolution, codec, pixel format, `creation_time`, and `check_video_compatibility`.
- **`backend/app/engines/telemetry/srt_parser.py`**: Streaming block-by-block DJI SRT parser (`iter_parse_srt`, `parse_srt_file`) validating timecodes, subtitle indices, GPS coordinate bounds (`is_valid_coordinate`), missing telemetry, and playback timestamp gaps/ordering.
- **`backend/app/engines/video/session_validator.py`**: Chronological sorter and session grouper (`validate_and_group_sessions`) splitting clips on calendar date changes, temporal gaps/large overlaps, spatial jumps, and stream-copy incompatibility.
- **`backend/app/services/pipeline_orchestrator.py` & `backend/app/api/pipeline.py`**: Orchestration stages (`input_scan`, `metadata_and_srt`, `session_validation`) and REST endpoints (`POST /surveys/{id}/scan`, `GET /surveys/{id}/input-validation`, `GET /surveys/{id}/sessions`) plus `frontend/components/input/InputValidationPanel.tsx` and `frontend/types/index.ts`.

---

## 2. Problems Identified

1. **Filename-only chronological ordering during scan**: `scan_input_folder` relied solely on 14-digit `YYYYMMDDHHMMSS` filename patterns and fell back to alphabetical sorting when filenames lacked that exact format, even when the SRT contained original recording timestamps.
2. **Incomplete cross-directory ambiguity & duplicate recording checks**: Cross-directory ambiguity detection only checked unmatched-vs-unmatched files (missing cases where an unmatched orphan shared a stem with a paired clip in another directory), and matched pairs across subdirectories with identical stems or identical recording timestamps/durations were not flagged as duplicate recording candidates.
3. **Missing SRT recording-timestamp ordering & interval checks**: `parse_srt_file` detected backwards playback timecodes (`start_ms < prev.start_ms`), but did not flag inverted timecode intervals (`end_ms < start_ms`), backwards `recording_timestamp` progression, or empty-GPS files cleanly in `SrtParseReport.status` and `warnings`.
4. **Timezone/fallback ambiguity in session validation**: `_clip_start_dt` checked `filename_timestamp` before `container_creation_time` without inferring UTC-to-local offsets, and `_clip_end_dt` could return a single-entry SRT's start timestamp instead of using video duration (`start_dt + duration_seconds`).
5. **No unified per-pair Video/SRT validation**: There was no structured check combining video readability, FPS, duration, frame count, SRT readability/entries, duration mismatch, non-1:1 frame-count compatibility, and intra-clip filename-vs-SRT-vs-metadata timestamp conflicts.
6. **Uncaught metadata read failures in orchestration**: `PipelineOrchestrator._execute_stage("metadata_and_srt")` did not catch `VideoMetadataError` / `OSError` per clip to emit structured `blocking_errors` and `quality_issues`.

---

## 3. Changes Implemented

1. **SRT Parser & Lightweight Peek (`backend/app/engines/telemetry/srt_parser.py`)**:
   - Added backward-compatible fields (with defaults) on `SrtParseReport`: `inverted_timecode_entries`, `out_of_order_recording_timestamps`, `missing_recording_timestamp_count`, `valid_coordinate_count`, `min_start_ms`, `max_end_ms`, `max_frame_cnt`, and `srt_duration_seconds`.
   - Added `peek_srt_recording_metadata()` to read only initial blocks (with guaranteed handle closure) for scan-time SRT timestamp discovery and readability verification.
   - Enforced tracking of inverted timecodes, backwards recording timestamps, missing telemetry, and invalid lat/lon ranges while preserving all repeated GPS coordinates without deduplication.

2. **Video Metadata Validation (`backend/app/engines/video/metadata.py`)**:
   - Added `is_readable: bool = True` on `VideoMetadata` and explicit warnings for non-positive duration, missing/non-positive FPS, and zero frame count.

3. **Input Scanner & Pairing (`backend/app/engines/input/folder_scanner.py`)**:
   - Extended `extract_recording_timestamp()` to support compact (`YYYYMMDDHHMMSS`), separated (`YYYYMMDD_HHMMSS`), and human-readable (`YYYY-MM-DD HH-MM-SS`) filename timestamps.
   - Added lightweight SRT timestamp precedence (`srt_recording_timestamp` → `filename_timestamp` → `unavailable`), scan-time filename-vs-SRT conflict detection (`timestamp_conflicts`), alphabetical-vs-chronological sequence mismatch detection (`sequence_reordered_from_alphabetical`), cross-directory orphan-vs-paired ambiguity detection, and duplicate stem detection across subdirectories.
   - Extended manifest output (preserving all existing keys) with `ordered_sequence`, `unmatched_files`, `blocking_errors`, `warnings`, and `decision_reasons`.

4. **Pair & Session Validation (`backend/app/engines/video/session_validator.py`)**:
   - Added `validate_video_srt_pair()` checking video readability/duration/FPS/frame count, SRT readability/entries/ordering/coordinates, video-vs-SRT duration & frame-count consistency (explicitly allowing non-1:1 telemetry rates such as 1 Hz / 10 Hz SRTs on 30/60 FPS video), and intra-clip timestamp conflicts.
   - Updated timestamp resolution precedence to `srt_recording_timestamp` → `container_creation_time` (with consistent batch UTC offset inference via `_infer_container_utc_offset`) → `filename_timestamp` → `unavailable`.
   - Updated `_clip_end_dt()` to use `max(duration_end, srt_end)` so single-entry or sparse SRTs do not under-estimate clip end times.
   - Added detection and reporting of `incorrect_sequence`, `timestamp_conflicts`, `temporal_gaps` (minor warning vs session split), `temporal_overlaps` (minor warning vs session split), `duplicate_recordings`, `blocking_errors`, `non_blocking_warnings`, `pair_validations`, `ordered_sequence`, and `decision_reasons`.

5. **Pipeline & API Wiring (`backend/app/services/pipeline_orchestrator.py`, `backend/app/api/pipeline.py`)**:
   - Caught per-clip `VideoMetadataError`/`OSError` in `metadata_and_srt` to persist diagnostic `metadata_summary.json` and fail cleanly with structured `quality_issues`.
   - Propagated `blocking_errors` and `non_blocking_warnings` in `input_scan` and `session_validation`.
   - Extended `_enrich_input_report_with_metadata` (backward-compatibly) to attach `detected_sessions`, `session_validation_summary`, `chronology_issues`, and `pair_validation` when available on `GET /surveys/{id}/input-validation`.

---

## 4. Files Modified

- `backend/app/engines/telemetry/srt_parser.py`
- `backend/app/engines/video/metadata.py`
- `backend/app/engines/input/folder_scanner.py`
- `backend/app/engines/video/session_validator.py`
- `backend/app/services/pipeline_orchestrator.py`
- `backend/app/api/pipeline.py`
- `tests/unit/test_phase2a_input_and_sequence_validation.py` (added)
- `docs/final_development/phase_02a_input_validation.md` (added)
- `docs/final_development/requirements_gap_analysis.md` (updated)

---

## 5. Tests Executed and Actual Results

1. **Unit & Phase 2A Validation Tests**:
   ```
   .venv\Scripts\python.exe -m pytest tests\unit\test_phase2a_input_and_sequence_validation.py tests\unit\test_input_and_metadata.py tests\unit\test_srt_and_merging.py -v
   ```
   - **Result:** `14 passed in 2.90s` (`6/6` in `test_phase2a_input_and_sequence_validation.py`, `6/6` in `test_input_and_metadata.py`, `2/2` in `test_srt_and_merging.py`).
   - Covered: spaces & special characters in filenames, case-insensitive extensions, multiple timestamp filename formats, missing counterparts, same-dir duplicate candidates & cross-dir ambiguities, alphabetical-vs-chronological reordering via SRT + container UTC metadata fallback, multiple sessions across dates, intra-session gaps & overlaps, filename-vs-SRT timestamp conflicts, duplicate recordings, malformed SRT / inverted timecodes / backwards recording timestamps / invalid GPS, repeated GPS coordinate preservation, non-1:1 SRT-to-frame counts, and unreadable video blocking errors.

2. **API & Pipeline Integration Regression Tests**:
   ```
   .venv\Scripts\python.exe -m pytest tests\integration\test_pipeline_and_api.py tests\integration\test_new_endpoints_and_security.py -v
   ```
   - **Result:** `6 passed, 1 warning in 87.13s` (`4/4` in `test_pipeline_and_api.py`, `2/2` in `test_new_endpoints_and_security.py`).
   - Verified full backward compatibility with DB persistence, `/scan`, `/input-validation`, `/sessions`, preparation-only & mock-full orchestration, resume, review, and exports.

---

## 6. Remaining Limitations

- **Scan-time FFprobe not executed**: `POST /surveys/{id}/scan` intentionally remains lightweight and does not invoke `ffprobe` on multi-GB clips during directory scanning; video readability, FPS, duration, and frame-count cross-checks execute during `metadata_and_srt` and `session_validation` (and are reflected in `GET /surveys/{id}/input-validation` once preparation runs).
- **Frontend display of new fields**: Existing `InputValidationPanel.tsx` continues to render all existing summary cards, pairs, and sessions cleanly; optional UI surface for `ordered_sequence`, `chronology_issues`, and `decision_reasons` was intentionally deferred per Phase 2A scope.
- **Real DJI multi-clip footage validation**: Synthetic and mocked metadata tests passed; validation against multi-GB real survey footage on the second laptop remains part of Phase 2B / field testing.

---

## 7. Readiness for Phase 2B

**Ready for Phase 2B (Master Video & Master SRT Merging / Synchronization Hardening).**  
Matched pairs are now deterministically paired, validated at the pair and chronology levels, protected against silent mis-pairing or silent cross-date merging, and ordered with explicit timestamp fallback rules before `video_merge` and `master_srt_and_sync` execute.
