# Phase 5B — Reliable Top-View Observation Identification and Geolocation Evidence Selection

> **Status:** Implemented & verified on Phase 5B focused tests (`7/7`), full unit suite (`97/97`), and full integration suite (`8/8`). Real field footage calibration and coordinate accuracy benchmarking remain deferred to Phase 5C / second-laptop validation.  
> **Prerequisites:** Phase 0 through Phase 5A completed and preserved.

## 1. Existing Top-View Selection Behavior & Problems Identified

Inspection of `view_selector.py`, `srt_parser.py`, `synchronizer.py`, `pole_geolocation.py`, and `pipeline_orchestrator.py` identified the following concrete issues:

1. **Missing telemetry & orientation separation:**  
   `select_best_top_view()` only inspected `camera_orientation.gimbal_pitch` minimally, ignored gimbal roll/angle convention checks and aircraft-vs-camera separation, and had no awareness of telemetry synchronization reliability (`matching_method`, `telemetry_match_status`, `ambiguous_match`, `timestamp_difference_ms`, `coordinate_valid`, or clip/session consistency).
2. **Naive relative sharpness & crop quality blindness:**  
   Sharpness was normalized only relative to `max(o.sharpness_score)` across an asset without inspecting crop imagery or checking blur thresholds, minimum resolution, exposure issues, or `truncated_at_tile_edge`.
3. **Lack of principal-point / tiled alignment provenance:**  
   Alignment always fell back to bounding box center vs image center without recording calibrated principal-point vs approximate center proxy status or confirming tile coordinates were resolved to original frame coordinates.
4. **Binary validity instead of graded viewpoint evidence & anti-compensation:**  
   Observations were only labeled binary `valid_top_view` (`aspect <= 1.65`) with no structured distinction between orientation-confirmed nadir candidates, unconfirmed image-only compact candidates, oblique views, and full/side views, and no fallback/alternative candidate provenance or `top_view_selection_report.json` / `top_view_candidates.jsonl` artifacts.

## 2. Available DJI Camera and Orientation Metadata

Inspection of `backend/app/engines/telemetry/srt_parser.py` (`ORIENTATION_KEYS`) and `synchronizer.py` confirmed:

- DJI SRT files **may or may not** include orientation tags. When present, `srt_parser.py` parses degrees into `camera_orientation` distinguishing camera gimbal keys (`gb_pitch` / `gimbal_pitch`, `gb_roll` / `gimbal_roll`, `gb_yaw` / `gimbal_yaw`) from aircraft body keys (`pitch` / `drone_pitch`, `roll` / `drone_roll`, `yaw` / `drone_yaw`).
- Standard DJI nadir convention uses `gimbal_pitch = -90.0` deg (downward) and `0.0` deg (horizontal forward). Aircraft pitch/roll (`drone_*`) does **not** prove downward camera pointing because stabilized gimbals operate independently.
- Camera intrinsic calibration (`principal_point_xy`) is not emitted by DJI SRT blocks unless explicitly supplied in runtime configuration.

## 3. Changes Implemented

### New Engine: `backend/app/engines/tracking/top_view_selector.py`
- **`resolve_top_view_selection_config()`**: Validates and normalizes experimental weights (defaults: `viewpoint=0.35`, `alignment=0.25`, `telemetry=0.15`, `structure=0.10`, `sharpness=0.10`, `confidence=0.05`) and eligibility thresholds (`min_suitability_score`, `nadir_pitch_tolerance_deg`, `max_sync_diff_ms`, `max_alternatives`, `min_crop_width`, `min_crop_height`, `min_sharpness`, `crop_padding`, optional `principal_point_xy`). Explicitly marks `calibration_status="experimental_initial_defaults"`.
- **Candidate Collection**: Collects deduplicated observations strictly within the resolved `PhysicalPoleAsset` across tracks/tracklets, multiple clips, primary/adaptive/tiled passes, and arbitrary chronological order (full-before-top or top-before-full), preserving provenance (`asset_id`, `internal_asset_id`, `session_id`, `source_video`, `source_srt`, `source_clip_index`, `source_frame_index`, `global_frame_index`, `original_recording_timestamp`, `playback_timestamp`, `bounding_box`, `detection_method`, `inference_pass`, `truncated_at_tile_edge`).
- **Viewpoint Evidence Assessment**:
  - `assess_camera_orientation()`: Uses actual `gimbal_pitch`/`gimbal_roll` when available (`tilt_from_nadir_deg = |gimbal_pitch + 90|`), flags ambiguous positive pitch, never infers nadir from `drone_*`, and never fabricates missing orientation.
  - `assess_image_viewpoint_evidence()`: Combines bounding box geometry (`aspect_ratio_hw`, `frame_area_ratio`, `bbox_compactness_heuristic`) with pixel-level gradient/crown vs elongated-shaft cues (`heuristic_pixel_viewpoint_cue`, explicitly labeled heuristic, not semantic recognition).
  - `classify_viewpoint_evidence_level()`: Assigns explicit Section 5 labels: `orientation_supported_overhead`, `likely_overhead`, `oblique_top_view`, `full_or_side_view`, or `unknown_viewpoint`. Never upgrades missing-orientation candidates to `orientation_supported_overhead`.
  - `assess_original_frame_alignment()`: Computes alignment against `calibrated_principal_point` if configured, or `original_image_center_proxy` in original source frame coordinates (never crop center or tile center), noting `tile_bounds` when present.
  - Reuses Phase 5A `BoundedFrameCache`, `load_unannotated_observation_crop()`, and `assess_crop_image_metrics()` for sharpness, resolution, exposure, and upper-structure cues (`0.0` pixel credit when imagery is unavailable).
  - `assess_telemetry_reliability()`: Scores synchronized `matching_method` (`exact_frame_reference` > `timestamp_interval` > `nearest_within_tolerance`), `telemetry_match_status` (`matched`/`verified` > `tolerance_matched`/`estimated` > `interpolated` > `requires_review`), timestamp delta, `ambiguous_match`, `same_clip_telemetry_range`, session consistency, and valid GPS coordinates.
- **Eligibility, Anti-Compensation & Fallback**:
  - Hard rejections for `unrelated_physical_asset`, `unrelated_session_observation`, `invalid_or_empty_crop`, `missing_source_image` (when required), `below_min_resolution`, `severe_motion_blur`, `internal_tile_edge_fragment`, `severe_boundary_truncation`, `poor_frame_alignment`, `full_or_side_view_unsuitable`, `oblique_view_unsuitable`, `unknown_viewpoint_unsuitable`, `missing_synchronized_telemetry` (when required), `ambiguous_telemetry_match`, `invalid_gps_coordinates`, and `telemetry_clip_mismatch`.
  - Unsuitable viewpoints and hard-rejected candidates are capped strictly below `min_suitability_score` so high detection confidence or sharpness cannot compensate for an oblique/side viewpoint.
  - Missing suitable overhead views preserve the physical asset and its Phase 5A full-pole image, retain fallback context internally with `is_valid_top_view=False` and `requires_top_view_review=True`, and emit bounded `alternative_candidates`.
- **Diagnostics**: `build_top_view_selection_report()` & `save_top_view_selection_artifacts()` write `top_view_selection_report.json` and `top_view_candidates.jsonl`.

### Existing Modules Updated
- `backend/app/engines/tracking/view_selector.py`: Added `select_best_top_view_with_report()`, updated `select_best_top_view()` preserving exact return compatibility (`visual_geometry_heuristic` / `gimbal_metadata_guided`, `is_valid_top_view`, `requires_review`), and added `top_view_selection` metadata to `evidence.json` in `materialize_asset_views()` while leaving `full_view.jpg` and `classification_view.jpg` completely untouched and keeping top-view imagery internal.
- `backend/app/engines/tracking/tracker.py`: Passively preserves `tile_bounds` in `TrackObservation.telemetry`.
- `backend/app/core/config.py`, `backend/app/schemas/pipeline.py`, `backend/app/api/pipeline.py`: Exposed configurable Phase 5B weights and thresholds (`top_view_nadir_pitch_tolerance_deg`, `top_view_max_sync_diff_ms`, `top_view_max_alternatives`, `top_view_weight_*`, etc.).
- `backend/app/services/pipeline_orchestrator.py`: Integrated Phase 5B selection sharing Phase 5A `BoundedFrameCache` in `asset_association_and_views`, saved `top_view_selection_report.json` + `top_view_candidates.jsonl`, propagated review warnings, and kept `pole_geolocation.py` and Phase 5A `full_view_selector.py` untouched.

## 4. Verification Results

- `tests/unit/test_phase5b_top_view_selection.py`: **7 passed in 2.00s** (camera vs drone orientation, missing orientation fallback, oblique/side anti-compensation rejection, original-frame vs tile/principal-point alignment, telemetry/sync/session/image/bbox rejections, cross-clip top-before-full preserving Phase 5A full-view & `estimate_pole_geolocation`, FFmpeg video crop extraction, report/JSONL persistence, and exact-frame-reference telemetry ranking).
- `tests/unit`: **97 passed in 101.09s**.
- `tests/integration`: **8 passed in 93.86s**.

## 5. Remaining Limitations & Readiness for Phase 5C

- Experimental initial scoring weights (`0.35 / 0.25 / 0.15 / 0.10 / 0.10 / 0.05`) and nadir pitch tolerance (`20 deg`) require empirical tuning against manually verified DJI viewpoint ground truth on real survey recordings.
- No viewpoint classification model is trained; missing camera orientation degrades cleanly to heuristic `likely_overhead` without claiming nadir proof.
- Top-view selection preserves exact `frame_index`, `timestamp_ms`, `source_video`, `source_srt`, `viewpoint_evidence_level`, `requires_top_view_review`, and `is_valid_top_view` for Phase 5C SRT coordinate selection hardening.
