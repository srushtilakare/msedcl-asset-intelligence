# Phase 5A — Best Full-Pole Observation Selection and Image Quality Assessment

> **Status:** Implemented & verified on synthetic unit/CV/FFmpeg/API suites (real field footage quality calibration deferred to second-laptop benchmarking).  
> **Prerequisites:** Phase 0 through Phase 4D completed and preserved.

## 1. Objective & Scope

Phase 5A upgrades physical pole observation selection so each resolved `PhysicalPoleAsset` receives a reliably scored, unannotated, native-aspect-ratio **full-pole image** (`full_view.jpg` and synced `classification_view.jpg`) with explicit image-quality assessment, rejection/fallback provenance, and structured review flagging (`requires_full_view_review`), without altering top-view selection (Phase 5B), GPS selection (Phase 5C), classifiers, tracking/grouping logic, or finalized Excel schemas.

## 2. Key Problems Found & Resolved

1. **No hard eligibility gates or noise/blur/exposure checks (`view_selector.py`)**  
   Previously, `select_best_classification_view()` normalized `sharpness_score` relatively across an asset's observations (`sharpness / max_sharp`), which meant a completely blurred asset still awarded `sharpness_norm = 1.0`, while tiny crops, dark/overexposed crops, tile-edge fragments, or compact square top-view observations could win without structured review flags.
2. **Missing source imagery could fail silently without distinguishing measurement mode**  
   Evaluations now distinguish `image_and_metadata` (measured from actual crop/frame pixels) from `metadata_only_no_image`, awarding zero credit for unmeasured pixel properties and flagging missing source imagery honestly.
3. **Duplicate crop decode/re-encode & annotation safety guard**  
   `materialize_asset_views()` previously extracted/decoded `cls_obs` twice (once for `classification_view.jpg` and once for `full_view.jpg`). It now extracts one canonical unannotated crop into `full_view.jpg` using a `BoundedFrameCache` and copies it directly to `classification_view.jpg` while enforcing `_is_annotated_path` checks to prevent annotated images from ever entering crop evaluation or classification.
4. **No selection diagnostics artifacts**  
   Added run/session-level `full_view_selection_report.json` and candidate-level `full_view_candidates.jsonl` alongside per-asset `evidence.json`.

## 3. Architecture & Changes Implemented

- **New module:** `backend/app/engines/tracking/full_view_selector.py`
  - `BoundedFrameCache`: Bounded LRU cache (`max_entries=16` by default) preventing repeated `VideoCapture` opens across candidates on the same clip/frame.
  - `resolve_full_view_selection_config()`: Resolves thresholds and normalizes factor weights to sum `1.0`. Marks `calibration_status = "experimental_initial_defaults"`.
  - `load_unannotated_source_frame()` / `load_unannotated_observation_crop()`: Loads pre-extracted crops or crops native-resolution bounding boxes cleanly from unannotated `evidence_frame_path` / `source_video` via `crop_pole_region(..., pad_ratio=crop_padding)` without stretching aspect ratio.
  - `assess_crop_image_metrics()`:
    - Sharpness via Laplacian variance + Tenengrad Sobel gradient energy, protected by a median-filter noise-spike guard (`noise_spike_suspected`) and resolution-aware scaling.
    - Exposure & dynamic range via mean luminance, 5th–95th percentile contrast span, and dark/bright clipping ratios (`underexposed`, `overexposed`, `low_contrast`, `severe_exposure_issue`).
    - Heuristic upper-pole texture/gradient signal (`heuristic_upper_structure_pixel_score`) and interior contrast continuity (`heuristic_interior_visibility_score`), explicitly separated from measured pixel values.
  - `assess_observation_candidate()` & `select_best_full_pole_observation()`:
    - Hard rejection gates: `invalid_or_empty_crop`, `missing_source_image`, `below_min_resolution`, `severe_motion_blur`, `internal_tile_edge_fragment`, `likely_top_view_only`.
    - Soft warnings: border edge clipping (`border_top_clipped`, `border_bottom_clipped`, `border_side_clipped`, `severe_boundary_truncation`), exposure issues, `low_detection_confidence`, `ambiguous_asset_identity`.
    - Deterministic ranking, bounded `alternative_candidates` (`max_alternatives`), explicit `fallback_selected_needs_review` state when zero candidates pass hard gates, and `requires_full_view_review` propagation.
  - `build_full_view_selection_report()` & `save_full_view_selection_artifacts()`: Writes `full_view_selection_report.json` and `full_view_candidates.jsonl` including `metrics_scope_note` distinguishing quality scoring from true classification accuracy.
- **View selector integration:** `backend/app/engines/tracking/view_selector.py`
  - Added `select_best_classification_view_with_report()` and updated `select_best_classification_view()` cleanly preserving its `(SelectedView, TrackObservation)` return contract.
  - Updated `materialize_asset_views()` and `_materialize_crop()` to share cached unannotated native crops and populate `evidence.json["full_view_selection"]`.
- **Metadata provenance pass-through:** `backend/app/engines/tracking/tracker.py` (`_to_observation`)
  - Passively preserves `detection_method`, `inference_pass`, `reconciliation_status`, `tile_id`, and `truncated_at_tile_edge` inside `TrackObservation.telemetry` without altering tracking behavior.
- **Configuration, API schema, & orchestrator:**
  - `backend/app/core/config.py`: Added `full_view_min_quality_score`, `full_view_min_crop_width`, `full_view_min_crop_height`, `full_view_min_sharpness`, `full_view_crop_padding`, `full_view_max_alternatives`, and experimental initial weights `full_view_weight_*`.
  - `backend/app/schemas/pipeline.py` & `backend/app/api/pipeline.py`: Exposed optional `full_view_min_quality_score`, `full_view_max_alternatives`, `full_view_crop_padding`.
  - `backend/app/services/pipeline_orchestrator.py`: Wired Phase 5A selection, bounded frame caching, review warning propagation, and report/JSONL artifact generation into `asset_association_and_views`.

## 4. Verification Summary

- Added `tests/unit/test_phase5a_full_pole_selection.py` (`7` test functions covering weight normalization, candidate ranking vs blur/tiny/dark/edge-clipped/tile-fragmented/top-view crops, noise-spike guard, fallback review flagging, synthetic MP4 native-aspect extraction + annotated-path guard, missing-image metadata-only handling + `classify_physical_pole` downstream integration, and JSON/JSONL artifact output).
- Ran full `tests/unit` suite (`90 passed in 137.84s`).
- Ran full `tests/integration` suite (`8 passed in 149.96s`).

## 5. Remaining Work / Known Limitations

- Initial factor weights (`0.24 / 0.20 / 0.22 / 0.10 / 0.12 / 0.12`) and blur/exposure thresholds are experimental defaults requiring empirical calibration against manually verified DJI survey crops on the testing laptop.
- Upper-structure visibility and occlusion checks are image heuristics rather than instance-segmentation masks.
- Top-view identification upgrades (Phase 5B), GPS selection hardening (Phase 5C), image enhancement / multi-frame classification evaluation (Phase 5D), and 115-column operational Excel / image ZIP deliverables remain scoped to subsequent phases.
