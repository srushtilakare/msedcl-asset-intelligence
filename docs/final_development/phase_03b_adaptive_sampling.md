# Phase 3B — Adaptive Frame Sampling and Missed-Detection Recovery

> **Date:** 2026-12-05  
> **Previous Phases:** Phase 3A (`docs/final_development/phase_03a_detection_baseline.md`)  
> **Scope:** Adaptive frame sampling configuration, multi-trigger deterministic recovery window selection, budgeted recovery inference, chronological tracking integration, live preview / annotated video handling, and coverage reporting.

---

## 1. Existing Sampling Limitations & Actual Problems Identified

1. **Detection-only boost in `AdaptiveSamplingController`**: `frame_processor.py`'s existing `AdaptiveSamplingController` only boosted sampling *after* a detection occurred (`observe(pts_ms, len(dets))`), meaning:
   - Earlier frames right before a pole first appeared (or fast-passing poles completely missed between regular samples) could never be recovered.
   - Empty detection intervals, low-confidence detections, small/edge boxes, clip boundaries, and failed frames had no recovery mechanism.
2. **No recovery inference budget or profile controls**: There were no experimental sampling profiles (`fast_testing`, `balanced`, `high_coverage`), no cap on additional inference frames, and no validation against source video FPS.
3. **Chronological tracking incompatibility with out-of-order recovery**: Feeding earlier recovery frames into an already-advanced `ByteTrackStyleTracker` would corrupt track state and frame ordering.
4. **Incomplete annotated video risk**: Finalizing `annotated_inference.mp4` during the primary pass while recovery inference was still pending would publish an incomplete primary-pass video as finalized.

---

## 2. Changes Implemented

1. **Adaptive Recovery Configuration & Profiles (`backend/app/core/config.py`, `backend/app/schemas/pipeline.py`, `backend/app/api/pipeline.py`)**:
   - Added backward-compatible configuration options (`adaptive_recovery_enabled=False` default so existing `fixed_fps` / `legacy_interval` / `all_frames` behavior is untouched when disabled):
     - `adaptive_sampling_profile`: `"fast_testing"` (`1.0 -> 3.0 FPS`, 20% budget), `"balanced"` (`2.0 -> 6.0 FPS`, 50% budget), `"high_coverage"` (`4.0 -> 10.0 FPS`, 100% budget) — explicitly marked experimental starting defaults.
     - `adaptive_primary_fps`, `adaptive_recovery_fps`, `adaptive_max_additional_budget_ratio`, `adaptive_max_recovery_window_seconds`, `adaptive_low_conf_threshold`, `adaptive_empty_interval_seconds`, `adaptive_boundary_recovery_enabled`, `adaptive_max_inference_retries`.

2. **Recovery Trigger & Selection Engine (`backend/app/engines/detection/adaptive_recovery.py`)**:
   - Implemented `resolve_adaptive_recovery_config()`, `detect_recovery_windows()`, and `select_recovery_frames()`.
   - Clamps recovery windows strictly inside each source clip and recording session (never crossing unrelated sessions), consolidates overlapping/adjacent windows while preserving all trigger reasons, and computes frame timestamps strictly from `frame_mapping.jsonl` `global_pts_ms` (respecting fractional/VFR FPS).

3. **Targeted Recovery Frame Extraction & Detection Tagging (`backend/app/engines/video/frame_processor.py`, `backend/app/engines/detection/pole_detector.py`)**:
   - Added `load_frame_mapping_records()` and `iter_selected_session_frames()` decoding only requested global frame indices sequentially per clip (`cap.grab()` for skipped frames, `cap.read()` for target frames) with immediate cancellation support and bounded memory.
   - Added `inference_pass` (`"primary"`, `"recovery"`, `"retry"`), `recovery_trigger_reason`, and `recovery_window_id` on `PoleDetectionRecord`.

4. **Two-Pass Orchestration & Chronological Tracking (`backend/app/services/pipeline_orchestrator.py`)**:
   - When adaptive recovery is enabled:
     - **Pass 1 (Primary)**: Runs RT-DETR (loaded once per job) on primary sampled frames and publishes live preview frames without advancing `ByteTrackStyleTracker` or finalizing `annotated_inference.mp4`.
     - **Pass 2 (Recovery)**: Plans prioritized recovery windows within budget, skips already-processed primary frames, retries failed primary frames up to `max_retries`, decodes only selected recovery frames, and updates live preview.
     - **Pass 3 (Chronological Tracking & Video Finalization)**: Merges primary + recovery frames strictly sorted by `global_frame_index` (deduplicated, zero duplicate inference), persists `{sid}_detections.jsonl` and `{sid}_sampled_frames.jsonl`, executes `ByteTrackStyleTracker` chronologically once, and reconstructs finalized `annotated_inference.mp4` via `reconstruct_annotated_video_from_artifacts()` containing both primary and recovery detections.

5. **Extended Coverage Report (`backend/app/engines/detection/coverage.py`)**:
   - Extended `detection_coverage_report.json` with `adaptive_recovery` metrics: `primary_sampled_frames`, `recovery_candidate_frames`, `additional_processed_frames`, `recovery_trigger_distribution`, `recovery_budget_limit`, `recovery_budget_utilization`, `additional_detections_discovered`, `recovery_frames_with_detections`, `recovery_frames_without_detections`, `previously_processed_frames_skipped`, `failed_and_retried_frames`, `primary_inference_duration_s`, `recovery_inference_duration_s`, and `total_processing_overhead_s`.

---

## 3. Recovery Trigger Logic & Inference Budget Enforcement

- **Deterministic triggers (prioritized high -> low)**:
  1. `failed_primary_inference` (priority `95`): Failed primary frame eligible for retry.
  2. `empty_detection_interval` (priority `90`): Contiguous empty primary intervals `>= empty_interval_seconds`.
  3. `low_confidence_detection` (priority `85`): Detections `< low_conf_threshold` (default `0.40`).
  4. `small_bounding_box` (priority `80`): Boxes with area `< 0.4%` of frame or `< 24px` wide / `< 48px` tall.
  5. `image_boundary_box` (priority `75`): Boxes within `3%` of image edges.
  6. `multiple_nearby_detections` (priority `70`): Frames with `>= 2` detections.
  7. `clip_boundary` (priority `65`): Start/end windows of clips within the session.
  8. `camera_motion_indicator` / `gps_motion_jump` (priority `60`): Explicit motion score or GPS displacement `>= 12.0 m` between consecutive primary samples.
  9. `bounded_unsampled_exploration` (priority `40`): Periodic bounded exploration windows across unsampled intervals even when no initial detection triggered.
- **Budget enforcement**: `budget_limit = floor(primary_sampled_count * max_additional_budget_ratio)`. `select_recovery_frames()` processes consolidated windows sorted by `(-priority, start_pts_ms, window_id)` and halts as soon as `budget_limit` frames are selected, skipping any already-processed primary frames.

---

## 4. Files Modified

- `backend/app/core/config.py`
- `backend/app/schemas/pipeline.py`
- `backend/app/api/pipeline.py`
- `backend/app/engines/detection/pole_detector.py`
- `backend/app/engines/detection/adaptive_recovery.py` (added)
- `backend/app/engines/detection/coverage.py`
- `backend/app/engines/video/frame_processor.py`
- `backend/app/services/pipeline_orchestrator.py`
- `tests/unit/test_phase3b_adaptive_sampling.py` (added)
- `docs/final_development/phase_03b_adaptive_sampling.md` (added)
- `docs/final_development/requirements_gap_analysis.md` (updated)

---

## 5. Tests Executed and Actual Results

1. **Phase 3B, Phase 3A, CV, and Model Unit Tests**:
   ```
   .venv\Scripts\python.exe -m pytest tests\unit\test_phase3b_adaptive_sampling.py tests\unit\test_phase3a_detection_baseline.py tests\unit\test_cv_and_geolocation.py tests\unit\test_models_and_exports.py -v
   ```
   - **Result:** `18 passed in 9.56s` (`4/4` Phase 3B, `4/4` Phase 3A, `7/7` CV/geolocation, `3/3` models/exports).
   - Includes a synthetic FFmpeg 24-fps end-to-end validation (explicitly labeled synthetic, not real model accuracy) where primary 2 FPS sampling yielded 0 detections (`recall = 0.0`) and recovery inference detected the synthetic pole (`recall = 1.0`), fed `ByteTrackStyleTracker` chronologically, and produced `detection_coverage_report.json`.

2. **API & Pipeline Integration Regression Tests**:
   ```
   .venv\Scripts\python.exe -m pytest tests\integration\test_pipeline_and_api.py tests\integration\test_new_endpoints_and_security.py -v
   ```
   - **Result:** `6 passed, 1 warning in 46.79s` (`4/4` `test_pipeline_and_api.py`, `2/2` `test_new_endpoints_and_security.py`).

---

## 6. Remaining Limitations & Real-World Validation Requirements

- **Real-world accuracy & runtime trade-off unmeasured**: Real drone survey recall and CPU/GPU wall-time overhead across `fast_testing`, `balanced`, and `high_coverage` profiles must be benchmarked against manually annotated field footage on the testing laptop.
- **No tiled / high-res secondary crop inference yet**: Small/distant pole recovery at full-frame `1280px` resolution cannot overcome fundamental pixel resolution limits for very distant poles; tiled / secondary high-res recovery is deferred to Phase 3C.
- **Recovery preview**: During Pass 1 and Pass 2 in adaptive recovery mode, live preview streams current frames with `partial_video_available=False` until final post-recovery annotated video reconstruction completes.

---

## 7. Readiness for Phase 3C

**Ready for Phase 3C (High-Resolution / Tiled Recovery and Classification Quality Gating).**  
Adaptive temporal sampling and budgeted recovery inference are integrated with chronological tracking, coverage diagnostics, and non-destructive defaults.
