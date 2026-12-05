# Phase 5C — Reliable SRT-Based Pole Coordinate Selection and Geolocation Validation

> **Status:** Implemented & verified on Phase 5C focused unit tests (`6/6`), full unit suite (`103/103`), and full integration suite (`8/8`). Physical pole coordinate accuracy benchmarking against DGPS ground truth remains deferred to testing-laptop / field validation.  
> **Prerequisites:** Phase 0 through Phase 5B completed and preserved.

## 1. Existing Geolocation Behavior & Problems Identified

Inspection of `pole_geolocation.py`, `geo_utils.py`, `pipeline_orchestrator.py`, `pipeline_repository.py`, and exporters identified the following limitations prior to Phase 5C:

1. **Timestamp-only telemetry lookup:** `_find_telemetry_index()` used `bisect` purely on `global_start_ms`, ignoring exact synchronized references attached to the selected `top_view` observation (`matched_telemetry_index`, `global_subtitle_index`, `source_subtitle_index`) and session identity.
2. **Unbounded cross-clip / cross-session window slicing:** `_analyze_gps_window()` sliced `[center - N : center + N + 1]` by raw array position without checking recording session boundaries or clip discontinuity gaps.
3. **Limited repetition & ambiguity discrimination:** It did not verify whether the dominant repeated coordinate pair matched or drifted from the selected observation entry, did not flag tied/competing clusters or abrupt jumps vs smooth drone movement, and could force fallback coordinate guesses even when `is_valid_top_view` was `False`.
4. **No cross-asset conflict checks, reports, or offline evaluator:** Distinct physical assets sharing identical GPS coordinates or overlapping telemetry windows were not flagged cleanly, and no `geolocation_selection_report.json`, `geolocation_candidates.jsonl`, `coordinate_conflicts.json`, or ground-truth coordinate evaluator existed.

## 2. Changes Implemented

### Strengthened Coordinate Engine (`backend/app/engines/geolocation/pole_geolocation.py`)
- **Top-View Eligibility & Provenance:** Consumes Phase 5B `top_view` eligibility (`is_valid_top_view`, `viewpoint_evidence_level`, alignment, camera orientation, sync match method/status/diff). When `is_valid_top_view` is `False` (or `full_or_side_view` / `unknown_viewpoint`) or telemetry is unmatched, preserves the physical asset, keeps `selected_telemetry_index` intact for manual review endpoints, withholds unverified coordinate assignment (`latitude=None`, `longitude=None`), and flags `missing_top_view` / `missing_telemetry`.
- **Primary Neighboring Window (`_extract_bounded_telemetry_window`):** Uses configurable default `gps_neighbourhood_frames=6` (up to `13` entries: 6 before + selected + 6 after) by walking true telemetry indices, stopping cleanly at recording session boundaries and unvalidated clip discontinuity gaps (`gps_allow_cross_clip_window`, `gps_cross_clip_max_gap_seconds`) without padding missing edge entries.
- **Paired Coordinate Validation & Repetition Analysis (`_analyze_gps_window`):** Validates `(latitude, longitude)` strictly as finite geographic pairs via `is_valid_coordinate()`, preserves full original precision (up to 8 decimal places), computes valid-entry and total-window support ratios with explicit denominators, compares the dominant repeated pair against the selected entry, and avoids combining independent latitude and longitude modes.
- **Spatial Consistency & Movement Analysis:** Computes consecutive step distances, path span, dispersion, distinct spatial clusters within `gps_cluster_radius_meters`, and classifies patterns (`exact_repeated_coordinate_support`, `spatially_close_coordinate_support`, `continuous_drone_movement`, `abrupt_coordinate_jump`, `multiple_competing_coordinate_clusters`, `insufficient_valid_telemetry`). Always selects an actual observed source telemetry entry (never averaging or interpolating).
- **Diagnostic Window Comparisons:** Evaluates `[5, 6, 15, 30, 60]` side windows alongside the primary 6-entry selection strictly for diagnostic reporting without overriding primary selection.
- **Uncertainty & Status Contract:** Exposes `coordinate_evidence_status` (`supported_drone_coordinate_estimate`, `estimated_requires_review`, `ambiguous_coordinate`, `missing_top_view`, `missing_telemetry`, `invalid_coordinate`) mapped safely to compatible `coordinate_status` (`estimated`, `requires_review`, `unavailable`), never auto-assigning `verified` / `manually_verified`.
- **Drone Altitude Safety:** Retains aircraft `relative_altitude`, `absolute_altitude`, and `focal_length` strictly inside `supporting_evidence["provenance"]["drone_telemetry_preserved"]` and never populates pole altitude or `location_code_x`/`location_code_y`.

### Cross-Asset Conflict Detection, Reporting & Offline Evaluator (`backend/app/engines/geolocation/geolocation_reports.py`)
- **`detect_coordinate_conflicts()` & `apply_coordinate_conflicts_to_results()`**: Flags distinct physical assets sharing identical/close coordinates (`gps_conflict_distance_meters`), shared selected entries, or overlapping telemetry windows for review without merging asset identities or fabricating coordinate offsets.
- **`build_geolocation_selection_report()` & `save_geolocation_artifacts()`**: Writes `geolocation_selection_report.json`, `geolocation_candidates.jsonl`, and `coordinate_conflicts.json` summarizing statuses, repeat/dispersion stats, selection methods, boundary restrictions, conflicts, and known limitations.
- **`evaluate_geolocation_against_ground_truth()`**: Offline reference evaluator matching strictly via explicit physical asset ID (`asset_id` / `internal_asset_id`, never nearest GPS), computing MAE, median, RMSE, P95, max error in meters, tolerance percentages, missing/unevaluable counts, and reporting reference verification status.

### Config & Pipeline Orchestrator Integration
- Added `gps_min_dominant_support_ratio`, `gps_competing_ambiguity_margin`, `gps_jump_threshold_meters`, `gps_conflict_distance_meters`, `gps_allow_cross_clip_window`, `gps_cross_clip_max_gap_seconds`, and `[5, 6, 15, 30, 60]` diagnostic windows in `backend/app/core/config.py`, `backend/app/schemas/pipeline.py`, and `backend/app/api/pipeline.py`.
- Updated `geolocation_and_classification` in `backend/app/services/pipeline_orchestrator.py` to pass validated clip continuity gaps, run cross-asset coordinate conflict detection before DB persistence, save all three Phase 5C JSON/JSONL artifacts, and keep Phase 5A full-view, Phase 5B top-view, classification, and review APIs untouched.

## 3. Verification Results

- `tests/unit/test_phase5c_pole_geolocation.py`: **6 passed in 1.45s**.
- `tests/unit`: **103 passed in 90.50s**.
- `tests/integration`: **8 passed in 74.34s**.

## 4. Known Limitations & Readiness for Phase 6

- Drone SRT coordinates remain aircraft GPS positions at the moment of the selected top-view frame; physical pole center offset due to camera tilt, pole height, lens distortion, terrain relief, and GPS jitter requires field DGPS verification on the testing laptop.
- Ground-survey elevation / pole altitude and `location_code_x`/`location_code_y` remain intentionally unassigned until verified computation methods exist.
- System preserves per-asset selected full-pole view, top-view, coordinate provenance, conflict flags, and classification evidence cleanly for Phase 6 / export phases.
