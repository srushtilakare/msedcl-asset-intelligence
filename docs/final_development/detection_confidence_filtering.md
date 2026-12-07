# MSEDCL Asset Intelligence — Electrical Pole Detection Confidence Filtering & False-Positive Reduction

**Target Survey:** `Itwara` (`1c8adfaa-374d-4629-88a6-0341bb52cd9c`)  
**Substation / Feeder / Workspace:** Motibagh Substation / Dukhi Nagari / `LT`  
**Previous Completed Job Inspected:** `a62e6e28-f6e6-45ef-96f2-c654894b89a3` (`full`, `completed`, `2.0 FPS`, `1280px`)

---

## 1. Actual Previous Confidence Threshold & Root Cause of Propagation

Audit of `configs/models.yaml`, `backend/app/core/config.py`, `backend/app/engines/models/adapters.py`, `backend/app/engines/detection/pole_detector.py`, `backend/app/engines/tracking/tracker.py`, `backend/app/services/pipeline_orchestrator.py`, and Itwara's persisted `processing_report.json` / SQLite `data/msedcl.db` revealed:

1. **Configuration Default Override (`0.35` -> `0.25`)**:
   - `configs/models.yaml` (`pole_detector.confidence_threshold`) specified `0.35`, and `ProcessingConfigPanel.tsx` had a fallback of `0.35`.
   - However, `backend/app/core/config.py` (`Settings.detection_confidence_threshold`) defaulted to **`0.25`**, and `/api/v1/settings` sent `0.25` to `ProcessingConfigPanel.tsx` on page load.
   - As a result, Itwara executed with effective **`detection_confidence_threshold: 0.25`** (explicitly passed to Ultralytics `RTDETR.predict(conf=0.25, imgsz=1280, ...)`). Of `578` raw cached detections across `453` frames (`session_001` & `session_002`), `307` (`53.1%`) had detection confidence `< 0.60`.

2. **Tracker Promoted Low-Confidence Unmatched Detections into Standalone Assets**:
   - `ByteTrackStyleTracker.update()` previously initialized a new track (`new_low_conf_candidate`) for **every** unmatched detection down to `tracker_low_conf_threshold` (`0.15`), even without temporal support.
   - Consequently, `192` `PhysicalAsset` rows were created for Itwara, of which **`126` (`65.6%`) had selected `detection_confidence < 0.60`** (`55` in `0.25–0.35`, `36` in `0.35–0.45`, `35` in `0.45–0.60`) and **`100` were `single_observation` tracks**.

3. **Inconsistent Multi-Pass & Class Validation Guards**:
   - `settings.tile_confidence_threshold` was hardcoded to `0.25` independently of `detection_confidence_threshold`.
   - `reconcile_same_frame_detections()` had no confidence or class-mapping check.
   - Neither `detect_frame()`, `detect_high_res_raw()`, nor `detect_tiled_raw()` validated `class_id`/`class_name` against `pole_detector` supported electrical pole classes (`0: electrical_pole`).

4. **Closed-Set Classifier Forced Choice**:
   - ConvNeXt predicts across `{11kv_pole, 33kv_pole, dtc, lt_pole}` only and has no `non_pole` class.
   - Visually inspecting Itwara crops confirmed that non-pole structures filtered below `0.60`—including `POLE-0019` painted wall (`det=0.54`, `lt_pole=0.83`), `POLE-0022` rooftop parapet (`det=0.39`, `lt_pole=0.95`), `POLE-0079/0080` balcony railings (`det=0.39`), `POLE-0084` corrugated tin roof (`det=0.26`, `33kv_pole=0.62`), `POLE-0086` road/shadow (`det=0.36`), and `POLE-0087..0094` rooftop rebar (`det=0.28..0.53`)—received high forced pole classification scores.
   - `PhysicalAsset.detection_confidence` persists `cls_view.detection_confidence` (the selected full-pole observation confidence). High classifier confidence must **never** override failed detection acceptance.

---

## 2. Files Modified / Added

- `configs/models.yaml` — Updated `pole_detector.confidence_threshold` to `0.60`, added `candidate_collection_threshold: 0.25`, `acceptance_confidence_threshold: 0.60`, `supported_classes: ["electrical_pole"]`, and experimental `detection:` / `tracking:` policy sections.
- `backend/app/engines/models/config_loader.py` — Added `candidate_collection_threshold`, `acceptance_confidence_threshold`, and `supported_classes` validation fields on `ModelSpec` (default `0.60`).
- `backend/app/core/config.py` — Set experimental defaults: `detection_confidence_threshold=0.60`, `detection_candidate_collection_threshold=0.25`, `detection_filtering_mode="two_stage_collect"`, `tile_confidence_threshold=None` (tracks acceptance threshold unless explicitly overridden), `tracker_high_conf_threshold=0.60`, `tracker_low_conf_threshold=0.35`, `tracker_allow_low_confidence_new_tracks=False`.
- `backend/app/schemas/pipeline.py` — Validated `detection_confidence_threshold` in `[0.25, 0.95]` on `ProcessSurveyRequest` and `RuntimeSettingsUpdate`; added `detection_candidate_collection_threshold`, `detection_filtering_mode`, `tracker_allow_low_confidence_new_tracks`.
- `backend/app/engines/detection/pole_detector.py` — Added `resolve_supported_pole_classes`, `is_supported_pole_class`, `validate_raw_detection_candidate`; implemented two-stage collection (`0.25`) vs strict inference (`0.60`) without duplicate model calls; enforced finite confidence, supported pole class, and valid bbox checks consistently in `detect_frame()`, `detect_high_res_raw()`, `detect_tiled_raw()`, and `materialize_reconciled_records()`; skipped crop JPEG generation for unaccepted support-only candidates.
- `backend/app/engines/detection/selective_inference.py` — Synced default `tile_confidence_threshold` to `acceptance_confidence_threshold` and enforced optional `min_confidence` and `allowed_classes` validation inside `reconcile_same_frame_detections()`.
- `backend/app/engines/detection/coverage.py` — Added structured `filtering_summary` (`raw_detector_predictions`, `accepted_detections`, `filtered_low_confidence_detections`, `invalid_bounding_boxes`, `unsupported_detector_classes`, `low_confidence_observations_used_for_track_support`, `suspicious_high_confidence_candidates`, `final_physical_asset_candidates`).
- `backend/app/engines/tracking/tracker.py` — Implemented `allow_low_confidence_new_tracks` policy: prevents unmatched `< acceptance` detections from creating standalone tracks/assets when `False`, enforces stronger spatio-temporal Stage 2 support evidence (`iou >= iou_threshold` or `score >= 0.55`) on established `>= 0.60` tracks, and records exact support/rejection diagnostics.
- `backend/app/services/pipeline_orchestrator.py` — Propagated two-stage/strict filtering & tracker policies end-to-end, wired `verify_physical_pole_candidate` into `geolocation_and_classification`, persisted verification evidence onto `cls_view.evidence`, recorded Section 11 filtering counts in stage stats, `detection_coverage_report.json`, and `processing_report.json`.
- `backend/app/api/pipeline.py` — Exposed `detection_candidate_collection_threshold`, `detection_filtering_mode`, `tracker_existing_track_support_threshold`, and `tracker_allow_low_confidence_new_tracks` in `/api/v1/settings`.
- `backend/app/repositories/pipeline_repository.py` & `backend/app/engines/export/final_export_packager.py` — Preserved `candidate_verification_status` through `cls_obs.evidence_json` into export row generation and excluded `filtered_low_confidence` / `rejected_detection` rows from approved exports while keeping the 115-column unified Excel schema unchanged.
- `frontend/types/index.ts`, `frontend/components/processing/ProcessingConfigPanel.tsx`, `frontend/components/processing/ProcessingMonitorPanel.tsx`, `frontend/app/settings/page.tsx` — Updated **Detection Confidence Threshold** (`0.25–0.95`, step `0.05`, experimental default `0.60`, live `% / decimal` display, helper text, and Advanced filtering policy selector) plus Job Monitor filtering vs physical asset count breakdown.
- `scripts/replay_asset_association.py` — Fixed multi-session `(session_code, track_id)` mapping, added `G_conf_060_combined` preset, full multi-threshold sweep (`0.35–0.80`), `threshold_comparison_contact_sheet.html`, and approval-gated `--apply-corrections --approve` flow.
- `tests/unit/test_detection_confidence_filtering.py` & `frontend/tests/frontend.test.mjs` — Added comprehensive backend and frontend regression coverage.

---

## 3. New Confidence Acceptance & Two-Level Tracking Architecture

1. **Candidate Collection vs Acceptance (`two_stage_collect` default)**:
   - Model `predict()` runs once at `candidate_collection_threshold = 0.25` (no duplicate detector calls) or `acceptance_confidence_threshold` (`0.60`) in `strict_inference` mode.
   - Post-inference defensive validation rejects non-finite confidences, unsupported detector class IDs/labels (`is_supported_pole_class`), and invalid/out-of-bounds bounding boxes before downstream processing across primary, adaptive recovery, high-resolution, tiled, and reconciled paths.
2. **Two-Level Temporal Tracking (`allow_low_confidence_new_tracks: false`)**:
   - **New track creation**: Requires `confidence >= acceptance_confidence_threshold` (`0.60`).
   - **Existing track support**: Observations in `[0.35, 0.60)` may attach **only** in Stage 2 to an already-established `>= 0.60` track when spatio-temporal evidence meets `iou >= iou_threshold` or `score >= 0.55`.
   - **No standalone low-confidence assets**: Unmatched `< 0.60` detections are recorded in diagnostics (`unsupported_low_conf_no_existing_track`) and never create `PhysicalAsset` rows or classification crops.

---

## 4. Itwara Survey Replay & Threshold Sweep Results (`1c8adfaa-374d-4629-88a6-0341bb52cd9c`)

### Experiment Progression (Baseline vs Combined vs Confidence Filtered)
Cached replay across all `578` persisted detections (`session_001` & `session_002`; existing `data/msedcl.db` `192` records remain completely untouched):

| Experiment | Raw Dets | Accepted Dets | Suppressed Same-Frame Dups | Tracks (`1-Hit`) | Proposed Assets | Valid Coords |
|---|---:|---:|---:|---:|---:|---:|
| `A_baseline` (`0.25` floor) | 578 | 578 | 0 | 215 (`112`) | 179 | 179 |
| `F_combined` (`0.25` floor + dedup/verif) | 578 | 578 | 132 | 120 (`36`) | 108 | 108 |
| **`G_conf_060_combined` (`0.60` accept + `0.35` support)** | **578** | **271** | **78** | **57 (`7`)** | **54** | **54** |

### Full Acceptance Threshold Sweep (`0.35–0.80`, Two-Stage Support `min(0.35, T)`, `allow_low_confidence_new_tracks=false`)
Source: `data/processed/1c8adfaa-374d-4629-88a6-0341bb52cd9c/reports/replay_experiments/threshold_evaluation_sweep.json`

| Threshold | Orig Dets | Accepted (`>=T`) | Filtered (`<T`) | Track Support (`[0.35, T)`) | Tracks (`1-Hit`) | Proposed Assets | Potentially Missed Poles (Heuristic) | Remaining Suspicious High-Conf |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.35` | 578 | 458 | 120 | 0 | 91 (`22`) | 87 | 38 | 4 |
| `0.45` | 578 | 370 | 208 | 15 | 77 (`17`) | 74 | 52 | 0 |
| `0.50` | 578 | 339 | 239 | 21 | 73 (`16`) | 70 | 57 | 0 |
| `0.55` | 578 | 297 | 281 | 28 | 60 (`7`) | 57 | 72 | 0 |
| **`0.60`** | **578** | **271** | **307** | **32** | **57 (`7`)** | **54** | **74** | **0** |
| `0.65` | 578 | 240 | 338 | 37 | 53 (`8`) | 50 | 78 | 0 |
| `0.70` | 578 | 213 | 365 | 30 | 44 (`4`) | 42 | 84 | 0 |
| `0.75` | 578 | 190 | 388 | 35 | 40 (`1`) | 38 | 88 | 0 |
| `0.80` | 578 | 164 | 414 | 39 | 36 (`1`) | 35 | 94 | 0 |

> **Honest Limitations:**
> 1. Cached RT-DETR detections had collection floor `0.25`; predictions `< 0.25` were never saved.
> 2. Itwara has `0` manual review records (`manually_confirmed_false_positives_removed: null`, `manually_confirmed_genuine_poles_retained: null`). Lower asset counts alone do **not** prove precision/recall gains until `threshold_comparison_contact_sheet.html` is visually verified.

### Visual Inspection Findings on Itwara Crops (`0.60` Threshold)
- **Visual Comparison Report**:
  - `data/processed/1c8adfaa-374d-4629-88a6-0341bb52cd9c/reports/replay_experiments/threshold_comparison_contact_sheet.html`
  - `data/processed/1c8adfaa-374d-4629-88a6-0341bb52cd9c/reports/replay_experiments/before_after_comparison.html`
- **Cleanly Filtered False Positives (`< 0.60`)**: Visually confirmed removal of walls (`POLE-0019`), rooftop parapets (`POLE-0022`), balcony railings (`POLE-0079`, `POLE-0080`), tin roofs (`POLE-0084`), road shadows (`POLE-0086`), and six duplicate rooftop rebar detections (`POLE-0087..0094`). Weak redundant copies of poles/DTCs already retained cleanly at high confidence (e.g., `POLE-0003`/`0006` duplicating `POLE-0001` DTC) were also eliminated.
- **Remaining High-Confidence False Positives (`>= 0.60`)**:
  - Original `POLE-0025` (concrete drain/curb, `det=0.73`, `cls=0.57`) survived the `0.60` detection gate and entered proposed `POLE-0007` (`requires_pole_verification`, `suspicion_score=0.20`), demonstrating why closed-set `0.60` filtering still needs `requires_pole_verification` review (`20` `requires_pole_verification` + `34` `supported_pole_candidate` out of `54` proposed assets at `0.60`) and eventual detector retraining.
- **Potential Genuine Poles Affected by `0.60`**:
  - Visual crop inspection identified `POLE-0004` (`det=0.38`, `cls=0.89`, oblique `lt_pole` with distribution box) and `POLE-0081` (`det=0.30`, `cls=0.79`, top-down crossarm view) in the filtered `< 0.60` bucket. Meanwhile `POLE-0039` (`sel_det=0.57` in DB) was preserved cleanly because multi-view tracking linked it with `POLE-0038` (`det=0.95`) into proposed `POLE-0011`.

---

## 5. Verification Results (Post-Final-Edit)

- **Backend Unit & Integration Tests** (`.venv\Scripts\python.exe -m pytest tests\unit tests\integration -q`): **`140 passed in 144.71s`** (`0` failed, `0` skipped).
- **Frontend TypeScript Check** (`frontend\node_modules\.bin\tsc.cmd -p frontend\tsconfig.json --noEmit`): **exit `0`**.
- **Frontend ESLint** (`cd frontend ; .\node_modules\.bin\eslint.cmd .`): **`0` errors** (`10` pre-existing `@next/next/no-img-element` warnings).
- **Frontend Unit Tests** (`cd frontend ; node --test tests\frontend.test.mjs`): **`5` passed, `0` failed, `0` skipped**.
- **SQLite Integrity Check**: `data/msedcl.db` for Itwara (`1c8adfaa-374d-4629-88a6-0341bb52cd9c`) confirmed untouched (`192` `physical_assets`, `0` automatic mutations).

---

## 6. Recommended Experimental Threshold & Exact Operational Commands

- **Recommended Initial Experimental Threshold**: **`0.60` (`60%`)** with `two_stage_collect` (`candidate_collection_threshold=0.25`, `tracker_low_conf_threshold=0.35`, `allow_low_confidence_new_tracks=false`). If visual review of `threshold_comparison_contact_sheet.html` shows genuine distant/oblique poles (like `POLE-0004` / `POLE-0081`) are missing without high-confidence anchors, compare **`0.50`** (`70` assets) or **`0.55`** (`57` assets) in the same visual sheet before adjusting the slider.

### Exact Command — Dry-Run Cached Replay & Visual Threshold Comparison (No DB Edits)
```powershell
.venv\Scripts\python.exe scripts\replay_asset_association.py --survey-id 1c8adfaa-374d-4629-88a6-0341bb52cd9c --experiment all --acceptance-threshold 0.60 --threshold-sweep 0.35,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80
```

### Exact Command — Safely Apply Approved Corrections (Only After Visual Review)
Creates a timestamped backup of `data/msedcl.db` and records non-destructive `ReviewRecord` updates (`reject_non_pole` / `filtered_low_confidence`) without deleting audit history; refuses to modify SQLite unless `--approve` is explicitly passed:
```powershell
.venv\Scripts\python.exe scripts\replay_asset_association.py --survey-id 1c8adfaa-374d-4629-88a6-0341bb52cd9c --experiment G_conf_060_combined --acceptance-threshold 0.60 --apply-corrections --approve
```
