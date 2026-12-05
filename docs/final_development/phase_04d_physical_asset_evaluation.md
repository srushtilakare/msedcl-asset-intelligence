# Phase 4D — Physical Asset Ground-Truth Evaluation and Tracking/Deduplication Benchmarking

> **Date:** 2026-12-06  
> **Previous Phases:** Phase 4A (`phase_04a_temporal_tracking.md`), Phase 4B (`phase_04b_tracklet_association.md`), Phase 4C (`phase_04c_physical_asset_grouping.md`)  
> **Scope:** Offline ground-truth schema & validation, observation-to-asset identity evaluation without double counting, lightweight tracking metrics, multi-configuration benchmarking, offline CLI tool `scripts/evaluate_physical_assets.py`, and non-technical ground-truth guide.

---

## 1. Existing Evaluation Capabilities Reviewed

- **`backend/app/engines/detection/evaluator.py`**: Phase 3A implemented frame-level YOLO TXT / JSONL evaluation (`evaluate_frame_detections`) using greedy 1-to-1 IoU matching strictly on explicitly annotated frames.
- **Persisted Pipeline Artifacts (`data/processed/{survey_id}/`)**: `assets/POLE-*/evidence.json` (`PhysicalPoleAsset`), `assets/physical_asset_grouping_report.json`, `tracks/*_tracks.json` (containing full observation timelines and `recovered_count`), `tracks/tracking_quality_report.json`, `tracks/tracklet_association_report.json`, and `detections/detection_coverage_report.json`.

---

## 2. Actual Evaluation Gaps Identified

1. **Frame-level only**: Phase 3A `evaluator.py` had no concept of persistent ground-truth physical pole identities (`gt_pole_id`), cross-clip continuity, incorrect splits, incorrect merges, or duplicate asset records.
2. **Incomplete annotation & empty frame separation**: No ground-truth schema or validator existed for segment completeness (`reviewed_clips`, `explicit_empty_frames`), conflicting physical identity detection, or separating `unevaluable` unannotated predictions from true false-positive assets on verified frames.
3. **No tracking identity or cross-configuration benchmarking utility**: No offline CLI tool could evaluate and benchmark multiple persisted configurations side-by-side without repeating inference or running the API server.

---

## 3. Changes Implemented

1. **Offline Physical Evaluation & Benchmarking Engine (`backend/app/engines/tracking/physical_evaluator.py`)**:
   - Implemented `load_ground_truth_file()` (JSON and CSV), `validate_ground_truth_dataset()`, `load_predicted_survey_artifacts()`, `evaluate_physical_assets()`, `_compute_tracking_quality_metrics()`, `compare_configurations()`, and `save_physical_evaluation_reports()`.
2. **Offline Evaluation CLI (`scripts/evaluate_physical_assets.py`)**:
   - Implemented Windows/Linux-portable standalone CLI supporting `--ground-truth` / `-g`, `--artifacts` / `-a`, `--output` / `-o`, `--iou-threshold`, `--baseline`, `--compare`, `--labels`, and `--help` without starting FastAPI or repeating inference.
3. **Ground-Truth Guide & Tests (`docs/final_development/physical_pole_ground_truth_guide.md`, `tests/unit/test_phase4d_physical_asset_evaluation.py`)**:
   - Authored non-technical ground-truth preparation instructions with a synthetic JSON example and comprehensive automated tests.

---

## 4. Ground-Truth Annotation Format & Validation

- **Formats supported**: Canonical JSON (structured `annotation_completeness` + `annotations`) and tabular CSV (`verification_status=verified_empty` for empty frames).
- **Fields**: `gt_pole_id`, `session_id`, `source_video`, `source_frame_index`, optional `global_frame_index`, `timestamp_ms`, `bounding_box` (`[x1, y1, x2, y2]`), `pole_class`, `observation_type` (`full_view`/`top_view`), `latitude`, `longitude`, `verification_status`, `notes`.
- **Strict Validation (`validate_ground_truth_dataset`)**: Rejects missing IDs, degenerate/NaN bboxes, invalid timestamps/coordinates, invalid frame indices, mismatched session refs, inconsistent `is_full_survey_complete=True` with non-exhaustive segments, conflicting empty-frame declarations, duplicate annotations of the same `gt_pole_id` in one frame, and conflicting `gt_pole_id`s on overlapping boxes (`IoU >= 0.85`), while preserving distinct nearby poles and never silently modifying identities.

---

## 5. Observation & Physical Identity Matching Strategy

- **Observation-Level Matching**: Matches predicted observations from persisted tracks/assets against ground-truth observations strictly within the same `(session_id, source_video_filename, source_frame_index)` frame using bipartite Hungarian 1-to-1 IoU matching (`>= iou_threshold`, default `0.50`). GPS proximity is never used to match across frames.
- **Unannotated vs Empty Frames**: Predicted assets with zero observations inside `annotated_frames` are classified separately as **`unevaluable`** (`unevaluable_assets.csv`) rather than false positives; assets on verified empty frames or unmatching GT boxes on reviewed frames are counted as **`false_positive_assets`**.
- **Physical Identity Graph & Primary 1-to-1 Matching**: Aggregates matched observation counts between each evaluable predicted asset and each `gt_pole_id`, then solves deterministic Hungarian 1-to-1 matching (`matched_obs + 0.01 * mean_iou`) so total errors partition disjointly without double counting:
  `total_predicted_assets = correct_one_to_one_matches + extra_duplicate_asset_records + false_positive_assets + unevaluable_assets`.

---

## 6. Metric Definitions & Tracking Evaluation Methodology

- **Physical Asset Metrics**:
  - `physical_pole_precision`: `correct_one_to_one_matches / evaluable_predicted_assets`.
  - `physical_pole_recall`: `correct_one_to_one_matches / total_annotated_gt_physical_poles` (explicitly scoped `"annotated_segments_only"` whenever `is_full_survey_complete=False`).
  - `extra_duplicate_asset_record_count`: Evaluable predicted assets matching GT pole(s) already claimed 1-to-1 by a primary predicted asset.
  - `false_positive_asset_count`: Evaluable predicted assets on annotated frames matching 0 GT poles.
  - `incorrect_merge_event_count` vs `gt_poles_affected_by_merges_count`: Number of merging predicted assets vs total GT poles affected (`>= 2` GT poles per asset).
  - `incorrect_split_event_count`: Count of GT poles whose matched observations span `>= 2` predicted assets.
  - `manual_identity_review_rate`, `absolute_physical_asset_count_error`, `relative_count_error`, `resolved` vs `unresolved` counts.
- **Lightweight Tracking Metrics (No Fake MOT Claims)**:
  - Explicitly notes IDF1/HOTA/MOTA are NOT reported; instead computes `ground_truth_identity_coverage`, `identity_switches` (within-clip predicted `track_id` transitions on the same `gt_pole_id`), `track_fragmentations` (extra track fragments/gaps per GT pole), `track_recoveries`, `incorrect_track_associations` (tracks matching `>= 2` distinct GT poles), and `cross_clip_identity_continuity`.

---

## 7. Comparative Benchmarking & Offline CLI Usage

- **Benchmarking (`compare_configurations`)**: Evaluates multiple artifact runs against the same ground truth, combining recall/precision/F1, missed poles, duplicates, merges/splits, review rate, model calls, and wall/adaptive/secondary overheads from persisted `detection_coverage_report.json`—and warns (`comparable_sources=False`) if different source video sets were processed.
- **CLI Examples**:
  ```powershell
  # Evaluate a single survey artifact directory
  .venv\Scripts\python.exe scripts\evaluate_physical_assets.py `
    -g ground_truth.json `
    -a data\processed\<survey_id> `
    -o data\outputs\<survey_id>\evaluation

  # Compare baseline vs adaptive/tiled/grouped configurations
  .venv\Scripts\python.exe scripts\evaluate_physical_assets.py `
    -g ground_truth.json `
    -a data\processed\<run_grouped> `
    --baseline data\processed\<run_baseline> `
    --compare data\processed\<run_tiled> `
    --labels baseline tiled grouped `
    -o data\outputs\benchmark_comparison
  ```

---

## 8. Generated Report Formats

Saved cleanly in `--output`:
- `physical_asset_evaluation.json`
- `physical_asset_evaluation_summary.csv`
- `physical_asset_identity_matches.csv`
- `missed_physical_poles.csv`
- `duplicate_asset_records.csv`
- `incorrect_asset_merges.csv`
- `incorrect_asset_splits.csv`
- `unevaluable_assets.csv`
- `benchmark_comparison.json` & `benchmark_comparison.csv` (when `--baseline` or `--compare` provided)

---

## 9. Files Modified

- `backend/app/engines/tracking/physical_evaluator.py` (added)
- `scripts/evaluate_physical_assets.py` (added)
- `docs/final_development/physical_pole_ground_truth_guide.md` (added)
- `tests/unit/test_phase4d_physical_asset_evaluation.py` (added)
- `docs/final_development/phase_04d_physical_asset_evaluation.md` (added)
- `docs/final_development/requirements_gap_analysis.md` (updated)

---

## 10. Tests Executed and Actual Results

1. **Phase 4D, 4C, 4B, 4A, CV, Phase 3C/3B/3A, and Model/Export Unit Tests**:
   ```
   .venv\Scripts\python.exe -m pytest tests\unit\test_phase4d_physical_asset_evaluation.py tests\unit\test_phase4c_physical_asset_grouping.py tests\unit\test_phase4b_tracklet_association.py tests\unit\test_phase4a_temporal_tracking.py tests\unit\test_cv_and_geolocation.py tests\unit\test_phase3c_selective_tiled_inference.py tests\unit\test_phase3b_adaptive_sampling.py tests\unit\test_phase3a_detection_baseline.py tests\unit\test_models_and_exports.py -v
   ```
   - **Result:** `42 passed in 70.03s` (`4/4` Phase 4D, `4/4` Phase 4C, `5/5` Phase 4B, `5/5` Phase 4A, `7/7` CV/geolocation, `6/6` Phase 3C, `4/4` Phase 3B, `4/4` Phase 3A, `3/3` models/exports; synthetic annotations and mocked persisted artifacts).

2. **API & Pipeline Integration Regression Tests**:
   ```
   .venv\Scripts\python.exe -m pytest tests\integration\test_pipeline_and_api.py tests\integration\test_new_endpoints_and_security.py -v
   ```
   - **Result:** `6 passed, 1 warning in 51.41s` (`4/4` `test_pipeline_and_api.py`, `2/2` `test_new_endpoints_and_security.py`; `StarletteDeprecationWarning` on `httpx` in `starlette.testclient`).

---

## 11. Remaining Limitations & Real-World Ground-Truth Requirements

- **Real-world survey accuracy remains unmeasured in this workspace**: All automated tests here use synthetic ground truth (`real_accuracy_measured=False` in test runs). Actual team-annotated segments from real DJI feeder surveys are needed on the testing laptop using `docs/final_development/physical_pole_ground_truth_guide.md` before choosing default adaptive/tiling/tracklet auto-merge profiles.
- **Frame-level alignment assumption**: Evaluation relies on matching original `(session_id, source_video, source_frame_index)`; ground truth must use exact source video filenames and 0-based source frame indices.

---

## 12. Readiness for Phase 5

**Ready for Phase 5 (Unified Excel Schema, Category-Wise Exports, and Finalized Image Deliverables).**  
Phase 4 (4A Temporal Tracking, 4B Tracklet Association, 4C Conflict-Safe Asset Grouping, and 4D Ground-Truth Physical Identity Evaluation & Benchmarking CLI) is complete and verified.
