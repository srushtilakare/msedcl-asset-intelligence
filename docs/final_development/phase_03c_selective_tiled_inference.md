# Phase 3C — Selective High-Resolution and Tiled Pole Detection

> **Date:** 2026-12-06  
> **Previous Phases:** Phase 3A (`docs/final_development/phase_03a_detection_baseline.md`), Phase 3B (`docs/final_development/phase_03b_adaptive_sampling.md`)  
> **Scope:** Backward-compatible high-resolution full-frame and SAHI-style overlapping tiled inference with RT-DETR, selective target planning with reserved exploration budget, conservative same-frame reconciliation, chronological tracking & artifact integration, and extended coverage diagnostics.

---

## 1. Existing Functionality Reviewed

- **`backend/app/engines/detection/pole_detector.py`**: Contained a basic `_detect_raw()` tiling fallback (`self.tile_size`) that unconditionally tiled every frame when configured and applied global `apply_nms()` across all tiles without tile-edge truncation tracking or selective budgeting.
- **`backend/app/engines/models/adapters.py`**: Confirmed Ultralytics `_BaseUltralyticsDetectorAdapter.detect()` returns `boxes.xyxy` already scaled to the input image's pixel coordinate space (`orig_w x orig_h` for full frames, `tile_w x tile_h` for crops). Passing untouched `original_image_bgr` means full-frame high-res and crop-local tile boxes must NOT be multiplied by any frame downsample scale factor.
- **`backend/app/engines/detection/adaptive_recovery.py` & `backend/app/engines/video/frame_processor.py`**: Two-pass temporal recovery (`detect_recovery_windows`, `select_recovery_frames`, `iter_selected_session_frames`) and chronological tracking replay.
- **`backend/app/engines/detection/coverage.py` & `evaluator.py`**: Frame-level coverage report and 1-to-1 IoU evaluator on explicitly annotated frames.
- **`requirements.txt` / `requirements-ml.txt`**: Confirmed no external `sahi` dependency is installed; implemented lightweight pure-Python/NumPy/OpenCV SAHI-style tiling without adding external packages.

---

## 2. Actual Problems Identified

1. **All-or-nothing naive tiling (`pole_detector.py:_detect_raw`)**: `self.tile_size` tiled every frame indiscriminately with global IoU NMS, lacking selective frame targeting, model-call caps, tile limits, cancellation checks between tiles, or internal tile-edge truncation awareness.
2. **Double-scaling hazard**: Scaling `detect_frame` boxes by `eff_scale_x`/`eff_scale_y` after slicing or inferencing directly on untouched `original_image_bgr` risks double-scaling if raw coordinates are already in original pixel space or tile-local original space.
3. **Aggressive global NMS risk**: Global `apply_nms()` across combined overlapping tiles cannot distinguish two closely spaced poles from an overlapping-tile duplicate or a half-pole truncated at an internal tile boundary.
4. **No independent frame-level vs model-call budget controls**: Tiling generates multiple forward passes per video frame; frame counts alone could allow runaway inference calls on high-resolution video, or allow detection triggers to starve zero-detection exploration.
5. **Tracking & annotated video sequencing**: Running higher-res or tiled re-inference after chronological tracking starts would insert out-of-order updates or omit consolidated detections from `annotated_inference.mp4`.

---

## 3. Changes Implemented

1. **Secondary Inference Configuration & Validation (`backend/app/core/config.py`, `backend/app/schemas/pipeline.py`, `backend/app/api/pipeline.py`, `backend/app/engines/detection/selective_inference.py`)**:
   - Added backward-compatible configuration options (both `high_res_recovery_enabled` and `tiled_inference_enabled` default `False` to preserve single-pass behavior).
   - Validated settings against active detector capabilities (`supports_imgsz`, optional `supported_imgsz_values`/`min_imgsz`/`max_imgsz`) and source frame dimensions, explicitly reporting unsupported dynamic resolutions instead of silently ignoring them.

2. **Selective Planning & SAHI-Style Tiling (`backend/app/engines/detection/selective_inference.py`, `backend/app/engines/detection/pole_detector.py`)**:
   - Implemented `generate_tile_grid()`, `select_tiles_for_frame()`, `map_tile_box_to_original_frame()`, `plan_secondary_inference_targets()`, `detect_high_res_raw()`, `detect_tiled_raw()`, and `materialize_reconciled_records()`.
   - Ensures 100% pixel coverage without border gaps, flush edge alignment without black padding or upscaling, single-tile handling when frame dims `<=` tile size, 1:1 original-frame box conversion without double scaling, strict clipping, internal tile-edge truncation tagging, cancellation checks between tile calls, and original-resolution crop extraction once per final consolidated detection.

3. **Same-Frame Candidate Reconciliation (`backend/app/engines/detection/selective_inference.py`)**:
   - Implemented `reconcile_same_frame_detections()` combining `standard_full_frame`, `high_res_full_frame`, and `tiled` predictions per frame with full debug decision export (`{sid}_reconciliation_debug.jsonl`) and baseline A/B preservation (`{sid}_baseline_detections.jsonl`).

4. **Multi-Pass Pipeline & Tracker Integration (`backend/app/services/pipeline_orchestrator.py`, `backend/app/engines/tracking/tracker.py`)**:
   - Integrated Pass 3 secondary inference before chronological Pass 4 `ByteTrackStyleTracker` execution and finalized `reconstruct_annotated_video_from_artifacts()` video generation; added `reconstruct_tracks_from_detections_jsonl()` so tracks replay deterministically from persisted `{sid}_detections.jsonl` without repeating inference.
   - Enforced multi-session global frame and model-call budgets without counting secondary model calls as extra processed video frames.

5. **Extended Coverage Diagnostics (`backend/app/engines/detection/coverage.py`)**:
   - Extended `detection_coverage_report.json` with a `secondary_inference` block tracking inference calls by type, selected frames, tile counts, raw discoveries, suppressed duplicates, ambiguous candidates, tile-boundary truncations, durations, budgets, and coverage risks.

---

## 4. Secondary Inference Configuration

| Option | Default | Notes / Validation |
|---|---|---|
| `high_res_recovery_enabled` | `False` | Disabled by default; requires adapter `supports_imgsz=True` |
| `secondary_high_res_imgsz` | `1280` | Validated `[128, 4096]` and adapter support (e.g. experimental 960/1280, not validated optimal) |
| `tiled_inference_enabled` | `False` | Disabled by default |
| `tile_width` / `tile_height` | `1280` / `1280` | Minimum `64`; clamps cleanly to source dimensions if frame is smaller |
| `tile_overlap_x` / `tile_overlap_y` | `0.20` / `0.20` | `[0.0, 1.0)` experimental 20% starting overlap |
| `secondary_max_frames` | `30` | Maximum unique video frames selected for secondary inference |
| `secondary_max_model_calls` | `120` | Maximum total additional model forward passes across high-res and tiles |
| `secondary_max_tiles_per_frame` | `12` | Caps tiles executed per frame; selects focal + spread tiles if grid exceeds cap |
| `tile_confidence_threshold` | `0.25` | Independent confidence threshold `[0.0, 1.0]` for tile predictions |
| `secondary_exploration_budget_ratio` | `0.25` | Fraction `[0.0, 1.0]` reserved for bounded exploration of zero-detection frames |
| `secondary_low_conf_threshold` / `secondary_small_bbox_area_ratio` / `secondary_empty_interval_seconds` | `0.40` / `0.004` / `4.0` | Selective trigger thresholds |

---

## 5. Tile Generation and Coordinate Mapping

- **Grid coverage**: `_axis_starts()` advances by `floor(tile_len * (1 - overlap))` and anchors the terminal tile at `total_len - tile_len`, guaranteeing every interior and border pixel lies within `[0, frame_w) x [0, frame_h)` with zero missing edge strips or padding.
- **No unnecessary upscaling**: When `frame_width <= tile_width` and `frame_height <= tile_height`, `generate_tile_grid()` emits one full-frame tile without resizing or padding.
- **Coordinate transform (no double scaling)**: `detect_tiled_raw()` slices directly from `original_image_bgr` (never pre-resized) so `map_tile_box_to_original_frame()` validates `[tx1, ty1, tx2, ty2]` inside `(tile_w, tile_h)`, detects internal tile-edge contact (`truncated_at_tile_edge`), adds `(tile_x1, tile_y1)`, and clips strictly to `(orig_w, orig_h)` with `1:1` pixel scale (`scale = 1.0`).

---

## 6. Same-Frame Candidate Reconciliation Strategy

- **Same-call preservation**: Multiple predictions returned from a single forward pass (`same inference_call_id`, e.g., two nearby poles separated by RT-DETR or within one tile) are never merged unless near-identical (`IoU >= 0.90` and `norm_dx <= 0.15, norm_dy <= 0.15`).
- **Complete-over-fragment preference**: Cross-call candidates sort by `(not truncated_at_tile_edge, confidence, area)` so full-pole observations outrank truncated internal-tile fragments regardless of slight fragment confidence variance.
- **Conservative merge vs separate vs ambiguous**:
  - Cross-call pairs with strong alignment (`IoU >= 0.55`, `norm_dx <= 0.45`, `norm_dy <= 0.55`), truncated fragments contained cleanly (`IoS >= 0.70`, `norm_dx <= 0.45`), or overlapping-tile seam alignment (`IoS >= 0.75`, `norm_dx <= 0.35`) suppress the redundant duplicate.
  - Horizontally separated nearby poles (`norm_dx >= 0.58`) or disjoint boxes (`IoU < 0.25`, `IoS < 0.45`) are kept distinct.
  - Mid-overlap ambiguous pairs (`0.25 <= IoU < 0.55` or `0.45 <= IoS < 0.70`) are **preserved** for downstream review (`reconciliation_status="ambiguous_candidate"`).

---

## 7. Inference Budget Enforcement

- `plan_secondary_inference_targets()` reserves `exploration_budget_ratio` of both `secondary_max_frames` and `secondary_max_model_calls` for `bounded_exploration_zero_det` candidates whenever zero-detection frames exist, preventing detection triggers (`small_or_distant_pole`, `low_confidence_detection`, `partial_pole_boundary`, `multiple_closely_spaced_poles`, `empty_detection_interval`, `adaptive_recovery_frame`) from consuming 100% of secondary budget.
- Multi-session pipelines compute remaining global frame and model-call budgets before planning each session, and both `detect_tiled_raw()` and `pipeline_orchestrator.py` check remaining call capacity and `cancel_check()` before every tile/model call.
- Secondary re-inference calls on already-sampled video frames increment `high_res_inference_calls` / `tiled_inference_calls` cleanly without inflating `total_sampled_frames`.

---

## 8. Files Modified

- `backend/app/core/config.py`
- `backend/app/schemas/pipeline.py`
- `backend/app/api/pipeline.py`
- `backend/app/engines/detection/selective_inference.py` (added)
- `backend/app/engines/detection/pole_detector.py`
- `backend/app/engines/detection/coverage.py`
- `backend/app/engines/tracking/tracker.py`
- `backend/app/services/pipeline_orchestrator.py`
- `tests/unit/test_phase3c_selective_tiled_inference.py` (added)
- `docs/final_development/phase_03c_selective_tiled_inference.md` (added)
- `docs/final_development/requirements_gap_analysis.md` (updated)

---

## 9. Tests Executed and Actual Results

1. **Phase 3C, 3B, 3A, CV, and Model Unit Tests**:
   ```
   .venv\Scripts\python.exe -m pytest tests\unit\test_phase3c_selective_tiled_inference.py tests\unit\test_phase3b_adaptive_sampling.py tests\unit\test_phase3a_detection_baseline.py tests\unit\test_cv_and_geolocation.py tests\unit\test_models_and_exports.py -v
   ```
   - **Result:** `24 passed in 22.28s` (`6/6` Phase 3C, `4/4` Phase 3B, `4/4` Phase 3A, `7/7` CV/geolocation, `3/3` models/exports).
   - Includes a synthetic FFmpeg test (synthetic small `14x90` pole with mocked selective detector, explicitly NOT real model accuracy) where standard full-frame inference missed the pole (`baseline recall = 0.0`) and SAHI-style tiled inference recovered it (`consolidated recall = 1.0`), verified exact frame count (`3` video frames vs `>3` tiled model calls), `detection_coverage_report.json`, `{sid}_reconciliation_debug.jsonl`, `{sid}_baseline_detections.jsonl`, chronological `reconstruct_tracks_from_detections_jsonl()`, and cancellation mid-tiling.

2. **API & Pipeline Integration Regression Tests**:
   ```
   .venv\Scripts\python.exe -m pytest tests\integration\test_pipeline_and_api.py tests\integration\test_new_endpoints_and_security.py -v
   ```
   - **Result:** `6 passed, 1 warning in 42.41s` (`4/4` `test_pipeline_and_api.py`, `2/2` `test_new_endpoints_and_security.py`; `StarletteDeprecationWarning` on `httpx` in `starlette.testclient`).

---

## 10. Remaining Limitations & Real-World Accuracy / Performance Validation Requirements

- **No real-world accuracy measurement yet**: Real precision/recall gains and duplicate rates using `secondary_high_res_imgsz` (`960`/`1280`) and `1280x1280 @ 20%` tiling on genuine 4K/2.7K DJI footage must be measured against manual annotations using `evaluate_frame_detections()` on the testing laptop (`ground_truth_metrics.real_accuracy_measured = False`).
- **Sequential CPU tile execution overhead**: Because Ultralytics inference runs sequentially (`batch_size=1`), executing `6–12` tiles per selected frame adds proportional wall-clock time on CPU; `secondary_max_frames`, `secondary_max_model_calls`, and `secondary_max_tiles_per_frame` should be tuned after timing real field clips.
- **Classification quality gating & crop enhancement**: Crop quality filtering and image enhancement evaluation belong to classification/quality phases rather than detection.

---

## 11. Readiness for Phase 4

**Ready for Phase 4 (Excel Schema Mapping / Deliverables) and Field Detection Benchmarking.**  
Phase 3A (RT-DETR audit & offline evaluation), Phase 3B (adaptive temporal recovery), and Phase 3C (selective high-res full-frame & SAHI-style tiled recovery with conservative same-frame reconciliation) are complete with backward-compatible disabled defaults, non-destructive raw/debug provenance, chronological tracking consistency, and verified unit + integration test coverage.
