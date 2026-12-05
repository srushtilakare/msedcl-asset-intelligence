# Phase 2C — Frame-to-Telemetry Synchronization and Boundary Verification

> **Date:** 2026-12-05  
> **Previous Phases:** Phase 2A (`docs/final_development/phase_02a_input_validation.md`), Phase 2B (`docs/final_development/phase_02b_master_merging.md`)  
> **Scope:** Frame-to-telemetry contract, packet PTS accuracy, validated `FrameCnt` & timestamp matching, clip boundary overlap handling, sampling provenance, and synchronization diagnostics.

---

## 1. Existing Implementation Reviewed

- **`backend/app/engines/telemetry/synchronizer.py`**: Packet-PTS / rational-FPS timeline builder and interval-containment + tolerance-based matcher emitting `frame_mapping.jsonl` and `sync_report.json`.
- **`backend/app/engines/telemetry/master_srt.py` & `backend/app/engines/telemetry/srt_parser.py`**: Master SRT / `master_telemetry.jsonl` builder and DJI SRT parser.
- **`backend/app/engines/video/metadata.py` & `backend/app/engines/video/merger.py`**: FFprobe metadata/packet PTS extraction and physical/logical video merging.
- **`backend/app/engines/video/frame_processor.py`**: Sequential OpenCV frame reader and timestamp-based sampling (`compute_sampled_indices_from_timestamps`, `iter_session_frames`).
- **`backend/app/engines/geolocation/pole_geolocation.py` & `backend/app/api/pipeline.py`**: Neighboring telemetry lookup (`_find_telemetry_index`, `_analyze_gps_window`, `GET /assets/{id}/geolocation-context`) and session/frame lookup endpoints.
- **`backend/app/services/pipeline_orchestrator.py`**: `master_srt_and_sync` and `detection_and_tracking` orchestration stages.

---

## 2. Actual Synchronization Problems Identified

1. **Cross-clip matching leakage risk**: `synchronizer.py` previously searched the entire session's `telemetry_records` list without filtering by `source_clip_index` or verifying `session_id`, allowing boundary frames from one clip to match telemetry entries from an adjacent clip within `sync_tolerance_ms`.
2. **`FrameCnt` ignored & unvalidated**: `synchronizer.py` ignored explicit `source_frame_count` (`FrameCnt`) entirely, instead matching solely by timestamps; conversely, if `FrameCnt` was present in an SRT, there was no validation of monotonicity, uniqueness, range, or timestamp consistency.
3. **Meaningless `0.0` sync error for interval matches**: Any frame falling inside `[global_start_ms, global_end_ms]` (even a wide 1,000 ms 1 Hz subtitle block) recorded `sync_error_ms = 0.0`, obscuring the actual difference between independent FFprobe packet PTS and SRT timestamps.
4. **Silent ambiguity & incomplete verification distinction**: Overlapping SRT intervals were resolved silently without flagging `ambiguous_match`, and `sync_report.json` could report `"status": "completed"` even when `rational_fps_fallback` was used (e.g., on VFR clips or `probe_packets=False`).
5. **Phase 2B 250 ms boundary clamping**: `master_srt.py` previously clamped boundary overflows `<= 250.0 ms` silently to `clip_end_ms` without classifying whether the overflow came from precision rounding, subtitle duration, or a timeline discrepancy, and without recording `unadjusted_global_end_ms`.
6. **Incomplete frame mapping provenance & sampling drift**:
   - `frame_mapping.jsonl` lacked `session_id`, `source_video_filename`, `source_srt_filename`, `raw_pts_ms`, `matching_method`, `ambiguous_match`, `matched_telemetry_index`, `same_clip_telemetry_range`, and extended camera metadata (`iso`, `shutter_speed`, `aperture`, `exposure_value`).
   - `fixed_fps` sampling in `frame_processor.py` accumulated floating-point addition (`nxt += step_ms`) rather than integer step multiplication (`base_pts_ms + k * period_ms`), and silently synthesized `{}` when a frame was absent from `frame_mapping.jsonl`.

---

## 3. Changes Implemented

1. **Boundary Overlap Classification (`backend/app/engines/telemetry/master_srt.py`)**:
   - Replaced automatic `<= 250.0 ms` clamping with `precision_tol_ms = max(50.0, 1.5 * frame_step_ms)` (~50 ms).
   - Overflows `<= precision_tol_ms` are classified as `"precision_or_frame_rounding"` and adjusted only for `master.srt` interval separation, while preserving `unadjusted_global_end_ms`, `boundary_adjustment_ms`, and emitting an explicit warning and `boundary_adjustments` entry.
   - Larger overflows (`> precision_tol_ms`, including 50–250 ms and `> 250 ms`) are classified as `"subtitle_duration_overflow"` or `"timeline_discrepancy"` and **preserved unadjusted** without silent clamping.

2. **Consistent Frame Mapping Contract & Synchronizer Hardening (`backend/app/engines/telemetry/synchronizer.py`)**:
   - Added `INDEX_CONVENTIONS`, `session_id`, `source_video_filename`, `source_srt_filename`, `raw_pts_ms`, `source_pts_ms`, `matched_telemetry_index`, `same_clip_telemetry_range`, `matching_method`, `timing_source`, `ambiguous_match`, `ambiguous_candidate_indices`, `timestamp_difference_ms`, `interval_edge_distance_ms`, and full camera metadata (`iso`, `shutter_speed`, `aperture`, `exposure_value`, `focal_length`, `camera_orientation`) to every `frame_mapping.jsonl` record.
   - Added `_build_frame_timeline_with_info()` recording `initial_pts_ms` / `non_zero_initial_pts`, fractional rational `Fraction(1000) / fps_frac` fallback, and explicit fallback/VFR limitations.
   - Restricted telemetry matching strictly to `source_clip_index == clip_info["clip_index"]` and `session_id == session["session_id"]`.
   - Added `_validate_clip_frame_cnt()` verifying positive, unique, monotonic, in-range `FrameCnt` and timestamp consistency (`<= max(150ms, 2 * tolerance_ms)`) before allowing `"exact_frame_reference"` matching; inconsistent `FrameCnt` falls back to timestamp matching and marks `verification_status = "requires_review"`.
   - Computed independent `timestamp_difference_ms` (`start_edge_delta_ms` for exact-frame/per-frame SRT, `midpoint_delta_ms` for multi-frame interval SRT, and `interval_edge_distance_ms` for tolerance matches) along with `mean`, `median`, `p95`, and `max` summary statistics (`sync_error_measurable` tracks whether independent packet PTS was used).
   - Added `per_clip_statistics`, `seam_boundary_checks`, `physical_vs_logical_verification`, `verification_status` (`"verified"`, `"estimated"`, `"requires_review"`, `"failed"`), `synchronization_verified`, `blocking_errors`, `warnings`, and `limitations`.

3. **Frame Extraction Integration (`backend/app/engines/video/frame_processor.py`)**:
   - Eliminated accumulated float drift in `fixed_fps` sampling in both `compute_sampled_indices_from_timestamps()` and `_should_select_frame()` using `base_pts_ms + step_k * period_ms`.
   - Logged warnings and marked `telemetry_missing_from_mapping=True` whenever a decoded frame is absent from `frame_mapping.jsonl` while preserving `global_frame_index`, `source_frame_index`, `source_clip_index`, and `global_pts_ms`.

4. **Pipeline Orchestration (`backend/app/services/pipeline_orchestrator.py`)**:
   - Propagated `sync_report` warnings, limitations, `ambiguous_matches`, and `verification_statuses` into stage outputs and `quality_issues`.

---

## 4. Frame Indexing Conventions

Documented explicitly in `sync_report.json["index_conventions"]`:
- `global_frame_index`: **0-based** continuous index across the session (`0 .. N-1`).
- `source_frame_index`: **0-based** frame index within its source video clip (resets to `0` at the start of each clip).
- `source_subtitle_index`: **1-based** subtitle entry number from the original clip `.SRT`.
- `global_subtitle_index`: **1-based** sequential subtitle entry number in `master.srt`.
- `source_frame_count`: **1-based** DJI `FrameCnt` tag when present in source SRT.
- `matched_telemetry_index`: **0-based** line index within `master_telemetry.jsonl` for O(1) neighboring telemetry retrieval.

---

## 5. Timestamp Matching Methods and Tolerances

1. **`exact_frame_reference`**: Used only when `_validate_clip_frame_cnt()` confirms `FrameCnt` is present on all entries in the clip, positive, strictly monotonic, unique, within frame bounds, and consistent with frame PTS within `max(150.0, 2 * sync_tolerance_ms)`.
2. **`timestamp_interval`**: Used when `FrameCnt` is absent, partial, or inconsistent; matches frames whose `global_pts_ms` falls inside `[global_start_ms, global_end_ms]` of an SRT entry from the same `source_clip_index` and `session_id` (flags `ambiguous_match=True` when multiple intervals overlap).
3. **`nearest_within_tolerance`**: Matches the nearest SRT entry edge within `sync_tolerance_ms` (default `50.0 ms`, configurable via `settings.sync_tolerance_ms` / request payload); flags `ambiguous_match=True` on equidistant ties.
4. **`unmatched`**: Frames outside `sync_tolerance_ms` are explicitly reported as `"unmatched"` (never fabricated). Missing/invalid GPS entries remain `None` (`"missing_coordinates"` / `"invalid_coordinates"`) with `sync_allow_interpolation=False` by default.

---

## 6. Files Modified

- `backend/app/engines/telemetry/master_srt.py`
- `backend/app/engines/telemetry/synchronizer.py`
- `backend/app/engines/video/frame_processor.py`
- `backend/app/services/pipeline_orchestrator.py`
- `tests/unit/test_phase2c_frame_synchronization.py` (added)
- `docs/final_development/phase_02c_frame_synchronization.md` (added)
- `docs/final_development/requirements_gap_analysis.md` (updated)

---

## 7. Tests Executed and Actual Results

1. **Phase 2C, Phase 2B, Phase 2A, Input/Metadata, and SRT/Merging Unit Tests**:
   ```
   .venv\Scripts\python.exe -m pytest tests\unit\test_phase2c_frame_synchronization.py tests\unit\test_phase2b_master_merging.py tests\unit\test_phase2a_input_and_sequence_validation.py tests\unit\test_input_and_metadata.py tests\unit\test_srt_and_merging.py -v
   ```
   - **Result:** `22 passed in 6.06s` (`5/5` Phase 2C tests, `3/3` Phase 2B tests, `6/6` Phase 2A tests, `6/6` input/metadata tests, `2/2` SRT/merging tests).

2. **API & Pipeline Integration Regression Tests**:
   ```
   .venv\Scripts\python.exe -m pytest tests\integration\test_pipeline_and_api.py tests\integration\test_new_endpoints_and_security.py -v
   ```
   - **Result:** `6 passed, 1 warning in 50.81s` (`4/4` `test_pipeline_and_api.py`, `2/2` `test_new_endpoints_and_security.py`).

---

## 8. Boundary Verification Results

- Verified in `test_real_ffmpeg_physical_vs_logical_equivalence_and_sampled_frame_integrity` and `test_different_fps_across_clips_under_reencode_mode`:
  - `seam_boundary_checks` confirmed `global_frame_index_contiguous == True` and `next_source_frame_reset_to_zero == True` across consecutive `60000/1001` clips and mixed `30000/1001` + `25/1` clips.
  - Physical stream-copy merge and logical timeline merge produced identical `frame_mapping.jsonl` associations (`global_frame_index`, `source_frame_index`, `source_clip_index`, `global_subtitle_index`, `latitude`).
  - Sampling at `target_sampling_fps=6.0` preserved original `global_frame_index`, `source_frame_index`, `source_clip_index`, and `session_id` without sample-counter corruption.
- Verified in `test_boundary_overlap_classification_and_no_silent_250ms_clamping` that an `180 ms` SRT overflow past clip 1's end is classified as `subtitle_duration_overflow`, preserved unadjusted (`clamped=False`), and flagged explicitly in `boundary_validations`.

---

## 9. Remaining Limitations

- **Packet PTS probing on multi-GB files**: `extract_frame_timestamps` reads all packet headers via FFprobe JSON output (`probe_packets=True`); memory/latency benchmarking on multi-GB 4K DJI footage remains to be measured during second-laptop field testing.
- **Re-encode frame count shift alignment**: When re-encoding changes output frame count (`reencode_mapping_affected=True`), `synchronizer.py` preserves source-clip timelines and flags `verification_status = "requires_review"` rather than remapping re-encoded frame indices.

---

## 10. Real-World Verification Still Required

- Execute full preparation + synchronization on real multi-clip DJI drone survey footage on the testing laptop (verifying `ffprobe_packet_pts` timing, real VFR/fractional FPS behavior, and `mean`/`p95`/`max` timestamp delta distributions).
- Verify `GET /assets/{id}/geolocation-context` and neighboring telemetry clustering on real multi-clip survey runs (already decoupled per-session via `master_telemetry.jsonl` and bounded by `same_clip_telemetry_range`).

---

## 11. Readiness for Phase 3

**Ready for Phase 3 (Detection, Tracking, View Quality Assessment, and Classification Improvements).**  
Phase 2 (2A input validation & chronology, 2B master video & SRT merging, and 2C frame-to-telemetry synchronization) is complete and verified across 22 unit tests and 6 integration tests.
