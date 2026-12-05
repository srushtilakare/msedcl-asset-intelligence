# Phase 2B — Master Video and Master SRT Merging Correctness

> **Date:** 2026-12-05  
> **Previous Phase:** Phase 2A (`docs/final_development/phase_02a_input_validation.md`)  
> **Scope:** Video merging correctness, post-merge FFprobe verification, master SRT generation, provenance preservation, and clip boundary validation.

---

## 1. Existing Implementation Reviewed

- **`backend/app/engines/video/merger.py`**: FFmpeg `concat` demuxer stream-copy merging with re-encode fallback and `logical_merge_only` timeline computation (`_compute_logical_clip_offsets`, `merge_session_videos`).
- **`backend/app/engines/video/metadata.py` & `backend/app/engines/video/session_validator.py`**: Phase 2A FFprobe metadata extraction, packet PTS probing (`extract_frame_timestamps`), per-pair validation, and chronological session grouping.
- **`backend/app/engines/telemetry/master_srt.py` & `backend/app/engines/telemetry/srt_parser.py`**: Sequential `master.srt` and `master_telemetry.jsonl` generator (`generate_master_srt`, `_build_master_srt_body`).
- **`backend/app/engines/telemetry/synchronizer.py` & `backend/app/engines/video/frame_processor.py`**: Frame-to-telemetry synchronization and sequential frame decoding (`iter_session_frames`).
- **`backend/app/services/pipeline_orchestrator.py` & `backend/app/api/pipeline.py`**: `video_merge` and `master_srt_and_sync` stage orchestration and `GET /surveys/{id}/sessions`.

---

## 2. Actual Correctness Gaps Identified

1. **Insufficient post-merge verification in `merger.py`**: `merge_session_videos()` only checked `merged_video.mp4` existence/size and emitted a warning if `abs(frame_count - total_frames) > len(clips)`. It did not check duration discrepancies, frame drops vs duplications, packet PTS discontinuities/duplicates, or severe duration truncation, and returned `"status": "completed"` without a structured `verification_status`.
2. **Missing blocking session & source clip guards**: `merge_session_videos()` did not reject sessions carrying Phase 2A `status == "invalid"` or `blocking_errors`, nor verify each ordered source file was non-empty and readable before invoking FFmpeg.
3. **Accumulated float drift & missing FPS-vs-duration cross-check**: `_compute_logical_clip_offsets()` accumulated `float` milliseconds directly and did not compare container `duration_seconds` against `frame_count / r_frame_rate` for fractional FPS clips.
4. **Silent frame-count changes under re-encoding**: In re-encode fallback mode, `-r <first_meta.r_frame_rate>` was forced even when clips had differing frame rates, silently dropping/duplicating frames without reporting `reencode_mapping_affected`.
5. **1:1 assumption & precision truncation in `master_srt.py`**:
   - When `entry.frame_count` was `None` (e.g., 1 Hz / 10 Hz SRT without `FrameCnt`), `master_srt.py` fell back to `entry.subtitle_index - 1`, fabricating 1:1 frame indices.
   - `_build_master_srt_body()` rounded `latitude`/`longitude` to 6 decimal places (`:.6f`), `rel_alt`/`abs_alt` to `:.3f`, and `focal_len` to `:.2f` instead of preserving exact original values.
   - Missing/malformed telemetry counts from `SrtParseReport` and repeated GPS preservation counts were not tracked in `srt_merge_report.json`.
   - Adjacent-clip playback overlaps from small container rounding overflow and real-world recording gaps (`recording_gap_from_previous_clip_ms`) were not tracked at clip boundaries.
6. **No clip-boundary validation**: Neither `video_merge_report.json` nor `srt_merge_report.json` validated last/first frame indices, last/first subtitle indices, timeline offset continuity, and recording timestamp gaps across every adjacent clip pair.

---

## 3. Changes Implemented

1. **Video Merging & FFprobe Verification (`backend/app/engines/video/merger.py`)**:
   - Enforced blocking session/source file guards before merging (`session["status"] == "invalid"`, `blocking_errors`, missing/empty clip files, unreadable/zero-duration/zero-frame clips).
   - Used `Decimal` accumulation in `_compute_logical_clip_offsets()` to prevent rounding drift, added exact `first_global_frame_index` / `last_global_frame_index`, and cross-checked container duration against `Fraction(r_frame_rate)` for fractional FPS clips.
   - Added `_validate_video_boundaries()` checking every adjacent clip seam for offset continuity (`master_timeline_offset_gap_ms == 0.0`), contiguous global frame indices (`first == prev_last + 1`), and real-world recording timestamp continuity/gap/overlap.
   - Updated re-encode fallback to use `-vsync vfr` when clips have differing FPS so frames are not silently dropped/duplicated, and flagged `reencode_mapping_affected` if output frame count differs from source sum.
   - Added `_verify_merged_output()` inspecting output duration, frame count, frame drops/duplications, and (when `verify_packets=True`) FFprobe packet PTS continuity/duplicate PTS, raising `VideoMergeError` on severe truncation and setting `verification_status` (`"verified"`, `"verified_with_warnings"`, or `"failed"`).
   - Extended `video_merge_report.json` (preserving all existing keys) with `ordered_source_clips`, `merge_method`, `source_frame_counts`, `output_frame_count`, `source_durations_ms`, `output_duration_ms`, `per_clip_playback_offsets`, `source_recording_timestamp_ranges`, `boundary_validations`, `discrepancies`, `blocking_errors`, `packet_verification`, `verification_status`, `limitations`, and `reencode_mapping_affected`.

2. **Master SRT Generation & Provenance (`backend/app/engines/telemetry/master_srt.py`)**:
   - Guarded against failed merge reports (`merge_report["status"] == "failed"` or `blocking_errors`).
   - Used `Decimal` arithmetic for playback offsets, handled inverted entry timecodes and small (`<= 250ms`) boundary rounding overlaps cleanly, and preserved exact numeric precision for GPS coordinates, altitudes, focal length, camera orientation, extra telemetry, and original recording timestamps.
   - Supported non-1:1 SRT-to-video-frame entries cleanly by recording `frame_reference_source` (`"srt_frame_cnt"` vs `"subtitle_playback_time"`) and avoiding fabricated `global_frame_index` values when `FrameCnt` is absent.
   - Added structured provenance in `master_telemetry.jsonl`: `session_id`, `source_video_filename`, `source_srt_filename`, `playback_timeline_offset_ms`, `recording_gap_from_previous_clip_ms`, and `frame_reference_source`.
   - Added `srt_reports_map` integration, missing/invalid/malformed/repeated-GPS reporting, and per-seam `boundary_validations` in `srt_merge_report.json`.

3. **Orchestrator & API Wiring (`backend/app/services/pipeline_orchestrator.py`, `backend/app/api/pipeline.py`)**:
   - Passed `verify_packets=probe_packets` to `merge_session_videos()` and `srt_reports_map=state.get("srt_reports_map")` to `generate_master_srt()`.
   - Logged merge discrepancies and master SRT telemetry notes into `quality_issues` and stage stats.
   - Exposed `master_srt_entry_count` on `merge_report` in `GET /surveys/{id}/sessions` while preserving existing response structure.

---

## 4. Files Modified

- `backend/app/engines/video/merger.py`
- `backend/app/engines/telemetry/master_srt.py`
- `backend/app/services/pipeline_orchestrator.py`
- `backend/app/api/pipeline.py`
- `tests/unit/test_phase2b_master_merging.py` (added)
- `docs/final_development/phase_02b_master_merging.md` (added)
- `docs/final_development/requirements_gap_analysis.md` (updated)

---

## 5. Tests Executed and Actual Results

1. **Phase 2B, Phase 2A, Input/Metadata, and SRT/Merging Unit Tests**:
   ```
   .venv\Scripts\python.exe -m pytest tests\unit\test_phase2b_master_merging.py tests\unit\test_phase2a_input_and_sequence_validation.py tests\unit\test_input_and_metadata.py tests\unit\test_srt_and_merging.py -v
   ```
   - **Result:** `17 passed in 4.07s` (`3/3` Phase 2B tests, `6/6` Phase 2A tests, `6/6` input/metadata tests, `2/2` SRT/merging tests).

2. **API & Pipeline Integration Regression Tests**:
   ```
   .venv\Scripts\python.exe -m pytest tests\integration\test_pipeline_and_api.py tests\integration\test_new_endpoints_and_security.py -v
   ```
   - **Result:** `6 passed, 1 warning in 52.79s` (`4/4` `test_pipeline_and_api.py`, `2/2` `test_new_endpoints_and_security.py`).

---

## 6. Physical and Logical Merging Verification

- Verified in `test_real_ffmpeg_three_clips_fractional_fps_spaces_boundaries_and_logical_consistency` using **actual FFmpeg and FFprobe** on 3 consecutive `30000/1001` (29.97 FPS) synthetic MP4 clips with different durations (`0.4004s`, `0.6006s`, `0.3003s`) in a directory with spaces and special characters (`Drone Survey (Batch #1) & Clips`):
  - Physical stream-copy merge (`mode="stream_copy"`, `reencoded=False`) produced `merged_video.mp4` whose FFprobe `output_frame_count` matched `expected_total_frames`, `output_duration_ms` matched `expected_total_duration_ms` within `< 100ms`, and `packet_verification["checked"] is True` with `verification_status == "verified"`.
  - Logical merge (`logical_merge_only=True`) produced identical `clip_offsets` and `boundary_validations` (`phys_rep["clip_offsets"] == logical_rep["clip_offsets"]`), while leaving original source clips unmodified.
- Verified in `test_blocking_error_and_discrepancy_detection` that blocking session errors raise `VideoMergeError` and mocked FFprobe frame drops / duration truncation (`270` vs `300` frames, `9.0s` vs `10.0s`) trigger `verification_status == "verified_with_warnings"` with `frame_drop_detected` and `duration_discrepancy` rather than reporting an unverified success.

---

## 7. Clip Boundary Verification

- Verified across all adjacent clip seams in both `video_merge_report.json` and `srt_merge_report.json`:
  - `master_timeline_offset_gap_ms == 0.0` and `frame_index_contiguous == True` across all 3 clips.
  - Sequential `global_subtitle_index` (`1..N`) and `subtitle_index_contiguous == True` with zero playback overlap at clip boundaries.
  - Real-world recording gap (~4.6s between Clip 1 and Clip 2) explicitly preserved in `boundary_validations[0]["recording_continuity"] == "gap"` and `recording_gap_from_previous_clip_ms > 3000.0` while playback offsets remained continuous.

---

## 8. Remaining Limitations

- **Frame-level synchronization improvements deferred to Phase 2C**: `synchronizer.py` was inspected and left unmodified per scope; handling re-encoded frame count shifts or sparse non-1:1 SRT-to-frame alignment improvements belongs to Phase 2C.
- **Multi-GB real DJI footage validation**: Verification on actual multi-GB field recordings (including real H.264/H.265 DJI stream-copy concatenation and `djmd` data streams) remains part of second-laptop field testing.
- **Re-encode `frame_processor.py` alignment**: If re-encoding is ever forced on clips that change output frame count (`reencode_mapping_affected=True`), `synchronizer.py` / `frame_processor.py` alignment for re-encoded outputs should be addressed in Phase 2C.

---

## 9. Readiness for Phase 2C

**Ready for Phase 2C (Frame-to-Telemetry Synchronization Verification and Hardening).**  
Sessions are now guarded against invalid inputs, video merges are verified with FFprobe stream and packet checks, clip boundaries are audited, and `master.srt` / `master_telemetry.jsonl` preserve exact provenance, original recording timestamps, and non-interpolated telemetry.
