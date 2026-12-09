# DJI Multi-View Pole Image Workflow — Implementation & Production Readiness Report

**Mode:** `multi_view_dji_images` (`"DJI Multi-View Pole Images"`)  
**Parent Input Workflow:** `geotagged_images`  
**Baseline Compatibility:** Preserves `video_srt`, `individual_pole_images`, `original_scene_images`, RT-DETR weights/thresholds, ConvNeXt electrical & material classifiers, and the 115-column unified Excel schema.

---

## 1. Existing Architecture Findings

Inspection of the existing `geotagged_images` pipeline prior to this update showed:
- [image_scanner.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/input/image_scanner.py) and [image_metadata.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/input/image_metadata.py) already extracted EXIF GPS/DateTime/Orientation, decoded image hashes, and DJI XMP `GimbalPitchDegree`, `GimbalYawDegree`, `GimbalRollDegree`, `FlightYawDegree`, `RelativeAltitude`, and `AbsoluteAltitude`, without requiring ExifTool.
- Both existing image modes treated each file (or each still-image detection in `original_scene_images`) independently, creating separate assets rather than associating Front, Top, and Full views of the same physical pole.
- [final_export_packager.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/export/final_export_packager.py) previously renamed exported images to `{survey_short}_{asset_code}_{view}.jpg` instead of retaining original untouched DJI filenames.
- Existing `data/raw/Itwara_Images` spot-check (first 18 files read via `extract_image_metadata(..., use_exiftool=False)`) confirmed valid GPS coordinates in all 18 files, nadir top views (`GimbalPitchDegree` around `-88.4°` to `-90.0°`), oblique front/full views (`-40.6°` to `-60.7°`), and mixed DJI camera bodies (`L3D-100c` wide-angle and `FC9284` tele/zoom).

---

## 2. Files Created and Modified

### New Files
- [dji_multi_view.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/input/dji_multi_view.py) — Chronological sorting & recording-session partitioning, cached RT-DETR inspection, 3-view scoring, 6-factor interpretable association engine, conflict-free global session assignment, transitive conflict checks, top-view GPS extraction, and 12 diagnostic reports + HTML contact sheet.
- [test_dji_multi_view_images.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/tests/unit/test_dji_multi_view_images.py) — Synthetic multi-view unit & API/export tests (reversed orders, missing views, missing top GPS, multi-pole disambiguation, view overrides, export filename collision handling).
- [dji_multi_view_image_workflow.md](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/docs/production_readiness/dji_multi_view_image_workflow.md) — This implementation report.

### Modified Backend Files
- [image_metadata.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/input/image_metadata.py) — Added `parse_dji_filename_info()`, `exif_datetime_original`, `timestamp_source`, `timestamp_conflict` (>60s EXIF vs filename delta), and `has_dji_metadata`.
- [image_scanner.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/input/image_scanner.py) — Propagates `relative_file_path`, `exif_datetime_original`, `dji_sequence_number`, `timestamp_source`, `timestamp_conflict`, `has_dji_metadata`, `images_with_dji_metadata`, and `top_view_pitch_candidates`.
- [survey.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/schemas/survey.py) & [pipeline.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/schemas/pipeline.py) — Added `"multi_view_dji_images"`, configurable multi-view thresholds, and `reviewed_top_view_image_path` / `reviewed_full_view_image_path` / `reviewed_front_view_image_path`.
- [image_pipeline_orchestrator.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/services/image_pipeline_orchestrator.py) — Integrated Stages 1–9 for `multi_view_dji_images`, cached single-pass detection on non-top images, grouping-preview/prepare-only exit, top-view GPS assignment, internal classification crop extraction, and 12-report writing.
- [pipeline_repository.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/repositories/pipeline_repository.py) — Updated `save_image_physical_asset()`, `record_manual_review()`, and `build_asset_export_rows()` for 4-view storage, original filename preservation, and manual view reassignment with safe path validation.
- [final_export_packager.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/export/final_export_packager.py) — Exports untouched original full-view bytes with exact original filename and collision disambiguation (`{stem}_{asset_code}{ext}`).
- [pipeline.py (API)](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/api/pipeline.py) — Added `POST /api/v1/surveys/{survey_id}/multi-view-preview`, extended `_extract_job_config()`, added `front_view` and `original_full_view` to `/assets/{asset_id}/images/{view_type}` (also fixed `SelectedObservation` import), and wired view overrides in `POST /assets/{asset_id}/review`.
- [pipeline.py (CLI)](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/pipeline.py) — Added `multi_view_dji_images` to `--image-mode` and `--grouping-preview-only`.

### Modified Frontend Files
- [types/index.ts](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/types/index.ts), [survey-service.ts](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/services/survey-service.ts), [processing-service.ts](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/services/processing-service.ts), [asset-service.ts](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/services/asset-service.ts)
- [surveys/page.tsx](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/app/surveys/page.tsx), [InputValidationPanel.tsx](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/components/input/InputValidationPanel.tsx), [ProcessingConfigPanel.tsx](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/components/processing/ProcessingConfigPanel.tsx), [ProcessingMonitorPanel.tsx](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/components/processing/ProcessingMonitorPanel.tsx), [GeolocationReviewPanel.tsx](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/components/review/GeolocationReviewPanel.tsx), [assets/[assetId]/page.tsx](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/app/assets/%5BassetId%5D/page.tsx), and [frontend.test.mjs](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/tests/frontend.test.mjs).

---

## 3. Metadata Extraction & Chronological Sorting

- Uses Pillow EXIF tags + embedded XML XMP packet parsing (`extract_image_metadata`) as the primary zero-external-dependency extractor, with optional ExifTool fallback when available.
- Extracts EXIF `DateTimeOriginal`, signed decimal GPS coordinates (plus DMS/rational conversion and hemisphere refs), GPS/DJI relative/absolute altitudes, gimbal pitch/yaw/roll, flight yaw, camera model, orientation, decoded & raw SHA-256 hashes, and DJI filename timestamp + sequence integer (`parse_dji_filename_info`).
- Flags EXIF vs filename timestamp disagreements >60s via `timestamp_conflict`.
- `sort_and_partition_capture_sessions` sorts within `relative_directory` by `(epoch, dji_sequence_number, filename)` so sub-second bursts, missing sequence numbers, sequence resets across flights, and time gaps (`> session_gap_seconds`, default `300s`) split into separate `RecordingSession` groups (`SESSION-001`, etc.) rather than merging unrelated flights.

---

## 4. View Identification Logic

`identify_view_candidates()` evaluates every deduplicated image cleanly:
- **Top View Candidates:** Primary gimbal signal `-90.5° <= GimbalPitchDegree <= -85.0°` (`top_view_pitch_min` / `top_view_pitch_max`), scored using nadir pitch, valid GPS presence, and central pole-top structural evidence (`center_structure_score`). Images in `-85.0° < pitch <= -78.0°` are retained as `near_nadir_fallback` candidates rather than silently dropped.
- **Full View Candidates:** Non-top images run once through cached RT-DETR (when detector adapter is provided in full pipeline mode; skipped in metadata preview mode). `full_view_score` blends oblique pitch (`0.25`), best detection confidence & bounding-box completeness minus edge clipping (`0.42`), sharpness (`0.14`), resolution (`0.10`), exposure (`0.09`), plus a small wide-lens bonus (`L3D-100c`).
- **Front View Candidates:** Supporting oblique observations scored by pitch (`0.30`), detection confidence (`0.35`), sharpness (`0.20`), and exposure (`0.15`). Missing gimbal metadata is retained as `missing_gimbal_requires_review`.

---

## 5. Sequence-Aware Association Algorithm

`associate_multi_view_dji_poles()` executes:
1. Exact binary/decoded SHA-256 duplicate consolidation first (`supported_duplicate`), without merging distinct views.
2. Within each recording session independently, collects candidate edges between every non-top image and nearby top-view anchors (searching both **before** and **after** each top anchor).
3. Computes 6 separate interpretable components via `_score_candidate_association`:
   - `temporal_consistency` (`0.32`) — decays over `max_time_s * 1.15` and penalizes crossing intervening top anchors (`max(0.15, 1.0 - 0.55 * intervening_top_anchors)`).
   - `capture_sequence_consistency` (`0.16`) — decays with `|seq_non_top - seq_anchor|`.
   - `spatial_consistency` (`0.24`) — GPS haversine distance plus directional gimbal-yaw vs bearing alignment (accounting for oblique-before-top vs oblique-after-top geometry).
   - `camera_orientation_consistency` (`0.12`) — gimbal/flight yaw alignment.
   - `visual_similarity` (`0.06`) — `compute_crop_pair_similarity` between oblique and nadir views.
   - `pole_structural_consistency` (`0.10`) — relative altitude alignment (`0.55`) and pole detection presence (`0.45`).
4. **Global Conflict-Free Assignment:** Ranks edges globally within each session and assigns each non-top image to at most one top anchor, preventing greedy mis-assignment and flagging `ambiguous_association` when a candidate's runner-up anchor score is within `ambiguity_margin` (`0.12`).
5. Unmatched non-top images are paired opportunistically within tight proximity only if geometrically consistent, otherwise retained as `incomplete_group` (`no_top_view_anchor`) or logged in `unmatched_images.csv`.

---

## 6. Configurable Thresholds & Adaptive Windows

- `dji_top_view_pitch_min`: `-90.5`, `dji_top_view_pitch_max`: `-85.0` (matches observed DJI nadir pitch range `-88.4°` to `-90.0°`).
- `dji_session_gap_seconds`: `300.0` (separates distinct flight sessions while tolerating slow hovering between adjacent poles).
- `dji_min_group_association_score`: `0.45` (minimum composite score to join a top-anchored pole group).
- **Adaptive Windows (`_derive_adaptive_windows`):** When `dji_association_max_time_gap_seconds` or `dji_association_max_spatial_gap_meters` is `None`:
  - Time window derives from folder inter-capture cadence: `max(32.0, min(95.0, max(med_dt * 3.0, p75_dt * 2.4)))` (fallback `60.0s`).
  - Spatial window derives from oblique standoffs (`rel_alt / tan(|pitch|)`): `max(25.0, min(65.0, p75_standoff * 1.75 + 10.0))` (fallback `40.0m`).
- Every report explicitly records `time_window_source`, `spatial_window_source`, and effective thresholds.

---

## 7. Conflict Prevention Rules

- `_check_pairwise_conflict()` explicitly blocks transitive `A–B–C` merges whenever candidate `A` and existing group member `C` violate any hard bound:
  - Different `session_id` (`session_mismatch`),
  - Time delta `> max_time_s * 1.55` (`transitive_time_conflict`),
  - GPS separation `> max_spatial_m * 1.45` (`transitive_spatial_conflict`),
  - Gimbal yaw reversal `> 115°` paired with GPS distance `> 10.0m` (`transitive_yaw_reversal`).
- `_score_candidate_association()` applies `0.25x` hard-block dampening if `dt_s > max_time_s * 1.45`, `gps_dist_m > max_spatial_m * 1.35`, or `>= 2` intervening top anchors are crossed.
- Post-grouping duplicate detection (`image_duplicate_report.json`) never auto-merges distinct pole groups solely on GPS distance.

---

## 8. Detection, Cropping, and Classification Integration

- RT-DETR inference uses the survey's existing configured `detection_confidence_threshold` and collection policy, cached by `file_path` so each non-top image runs detection once (`_inspect_image_metrics_and_cached_detections`).
- `_select_intended_pole_bbox()` picks the foreground centered pole (`0.55 * completeness + 0.30 * confidence + 0.15 * center_proximity`) when multiple poles appear in `full_view`, and raises review flag `ambiguous_intended` when the top two candidates differ by `< 0.08`.
- `ImagePipelineOrchestrator` crops the orientation-corrected full-view image at the selected original-resolution bounding box (`crop_pole_region`) into `classification_view.jpg` (and optional `material_view.jpg`) for ConvNeXt electrical classification (`11kv_pole`, `33kv_pole`, `lt_pole`, `dtc`) + optional `RSJ`/`PSC` material inference.
- Front view is stored in `SelectedObservation` (`view_type="front_view"`) and rendered in the 4-view Asset Review UI without altering downstream classification unless overridden manually.

---

## 9. Top-View Geolocation Logic

- Coordinates (`latitude`, `longitude`) are sourced **strictly from the selected `top_view` image's EXIF/XMP GPS metadata** (`coordinate_source = "dji_top_view_exif_gps"` / `dji_top_view_xmp_gps`, formatted to 8 decimal places).
- Front-view and full-view GPS coordinates are never silently substituted when `top_view` or its GPS is absent; those groups persist `latitude = None`, `longitude = None`, `coordinate_status = "missing_telemetry"`, and `review_required = True`.

---

## 10. Original Image Preservation & Export Packaging

- Untouched original source bytes are preserved in `SelectedObservation` and copied without re-encoding into the category export image folders when `preserve_original_image_filename=True` (`multi_view_dji_images`).
- `FinalExportPackager` preserves the exact original full-view filename (e.g., `DJI_20261015122702_0351_D.JPG`) and matches `drone_image_reference` in Excel.
- If two distinct resolved assets collide on the same target filename inside an export folder, `FinalExportPackager` disambiguates the second filename as `{stem}_{asset_code}{ext}`, records the collision in `export_manifest.json` (`filename_collisions`), and updates the corresponding Excel `drone_image_reference` to match.

---

## 11. Unified 115-Column Excel Integration

- All 4 category workbooks (`HT_pole_import.xlsx`, `LT_pole_import.xlsx`, `DTC_import.xlsx`, `HT_LT_composite_pole_import.xlsx`) reuse `repo.build_asset_export_rows()` and `ExcelExporter` with zero schema changes (115 columns intact).
- Newly implemented business defaults (`Landmark` & `Address` = input folder basename, `Location Code X` = top-view longitude, `Location Code Y` = top-view latitude, numeric `Pole Height Updation` & `Clearance From Ground`, `RSJ`/`PSC` `Pole Type` or blank if unavailable, explicit blank cell handling) apply uniformly to `multi_view_dji_images`.

---

## 12. Verification & Test Results

After final backend and frontend fixes, the following checks ran and passed with zero failures:

| Check | Command | Result |
|---|---|---|
| Frontend Tests, TypeScript & ESLint | `Set-Location frontend; node --test tests\frontend.test.mjs; node .\node_modules\typescript\bin\tsc --noEmit; node .\node_modules\eslint.js ...` | **Passed:** `8 passed, 0 failed` (`frontend.test.mjs`); `0` TypeScript errors; `0` ESLint errors (`9` pre-existing `<img>` warnings) |
| Full Backend Unit & Integration Suite | `.venv\Scripts\python.exe -m pytest tests\unit tests\integration -q` | **Passed:** `159 passed in 107.68s (0:01:47)`, `0 failed`, `0 skipped` (includes all 4 multi-view tests in `test_dji_multi_view_images.py` and existing video/geotagged/Excel regression tests) |

*(Note: `next build` was not executed because the local sandbox environment blocks network access required for build-time font fetching; TypeScript strict check + ESLint + frontend integration tests verified frontend compilation and integration.)*

---

## 13. Known Limitations

- Heuristic 6-factor view association depends on flight metadata cadence (`DateTimeOriginal` / DJI sequence / XMP GPS & gimbal pitch). If drone hover transitions between adjacent poles happen in `< 10s` with nearly identical GPS coordinates and no gimbal yaw change, the system relies on manual review of `ambiguous_association` flags in `multi_view_contact_sheet.html` and the Asset Review dossier.
- RT-DETR and ConvNeXt models (`4` electrical classes only) do not have a trained non-pole background class; false detections in complex scenes still require operator confirmation.
- Live visual ground-truth validation of full multi-view pole grouping accuracy on `data\raw\Itwara_Images` (66 files) requires running the safe preview / processing workflow manually on the workstation.

---

## 14. Safe Real-Dataset Testing Instructions (`data\raw\Itwara_Images`)

### Step A — Zero-Inference Metadata & Grouping Preview (Recommended First)
Generate all sorting, candidate view, association, unmatched, and contact-sheet diagnostics on the untouched folder **without running RT-DETR or ConvNeXt inference** and **without mutating original DJI images**:

```powershell
.venv\Scripts\python.exe -m backend.app.pipeline `
  --input "data\raw\Itwara_Images" `
  --input-type geotagged_images `
  --image-mode multi_view_dji_images `
  --grouping-preview-only `
  --substation "Motibagh Substation" `
  --feeder "Dukhi Nagari" `
  --network-type HT `
  --survey-name "Itwara_MultiView_Preview"
```

Or via API / UI:
1. Create a survey selecting **Image Processing -> DJI Multi-View Pole Images (`multi_view_dji_images`)** pointing to `data\raw\Itwara_Images`.
2. Click **Scan & Validate Image Folder**, then **Preview Multi-View Pole Grouping** (`POST /api/v1/surveys/{survey_id}/multi-view-preview`).
3. Open `data\outputs\<survey_id>\multi_view_contact_sheet.html` and `proposed_pole_groups.csv` to verify proposed triplets, gimbal pitch anchors, and adaptive windows.

### Step B — End-to-End Multi-View Inference & Excel Export
Once grouping preview thresholds look right, launch full processing via UI or CLI (omitting `--grouping-preview-only`):

```powershell
.venv\Scripts\python.exe -m backend.app.pipeline `
  --input "data\raw\Itwara_Images" `
  --input-type geotagged_images `
  --image-mode multi_view_dji_images `
  --substation "Motibagh Substation" `
  --feeder "Dukhi Nagari" `
  --network-type HT `
  --survey-name "Itwara_MultiView_Run1"
```

Inspect outputs in `data\outputs\<survey_id>\`:
- 12 diagnostic artifacts (`image_metadata.csv`, `capture_sequence.csv`, `top_view_candidates.csv`, `full_view_candidates.csv`, `image_association_candidates.jsonl`, `proposed_pole_groups.csv`, `image_grouping_report.json`, `image_geolocation_report.json`, `image_duplicate_report.json`, `unmatched_images.csv`, `image_processing_summary.json`, `multi_view_contact_sheet.html`).
- Category folders containing untouched full-view `.JPG` files matching `drone_image_reference` in `HT_pole_import.xlsx`, `LT_pole_import.xlsx`, `DTC_import.xlsx`, and `HT_LT_composite_pole_import.xlsx`.
