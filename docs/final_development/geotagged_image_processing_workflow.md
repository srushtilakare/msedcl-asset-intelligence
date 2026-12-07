# Geotagged Pole Image Processing Workflow (`geotagged_images`)

## 1. Workflow Architecture Overview

The **Geotagged Pole Image Processing** workflow is an independent input pipeline implemented alongside the existing **Video + SRT (`video_srt`)** workflow in `msedcl-asset-intelligence`.

- `video_srt` remains completely unchanged and continues to serve drone MP4/MOV + DJI SRT surveys.
- `geotagged_images` routes surveys through a dedicated orchestrator ([`ImagePipelineOrchestrator`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/services/image_pipeline_orchestrator.py)) instead of multiplexing image logic through video frame extraction, SRT parsing, or temporal tracking stages.
- Both workflows converge on the same persistent asset model (`PhysicalAsset`), manual review UI, and 115-column unified Excel / GIS / ZIP export pipeline.

### Two Supported Image Processing Sub-Modes

1. **`individual_pole_images` (Default)**:
   - Assumes each image is an individual cropped or zoomed photograph centered on one electrical pole.
   - **Bypasses RT-DETR object detection** (`detection_confidence` stays `None` / null, `detection_model_version = "not_applicable_bypassed"`).
   - Preserves original image pixels (EXIF-orientation corrected cleanly in memory / canonical `full_view.jpg`) directly for classification, geolocation, deduplication, and review.
2. **`original_scene_images`**:
   - Intended for wide-angle photographs containing one or multiple poles in background scenes.
   - Runs RT-DETR detection (`det_collect_thresh = 0.25`, acceptance `det_accept_thresh = 0.60`), suppresses overlapping same-image duplicate detections (`suppress_same_frame_duplicate_detections` at `iou_threshold = 0.50`), crops accepted poles (`crop_pole_region`), and classifies each crop.
   - When multiple poles are detected in a single image, flags shared camera GPS ambiguity for manual coordinate review instead of fabricating sub-image pole triangulations.

---

## 2. End-to-End 9-Stage Processing Flow

[`IMAGE_PIPELINE_STAGES`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/services/image_pipeline_orchestrator.py#L66-L76) executes sequentially:

1. `image_input_scan` — Recursively or top-level scans the registered folder for supported images (`scan_image_folder`), records file size, image dimensions, file SHA-256, and decoded pixel SHA-256, and saves `image_input_validation_report.json`.
2. `image_validation` — Verifies non-empty valid images exist and persists image source records (`repo.save_source_files_from_image_scan`) without creating fake video/SRT rows.
3. `image_metadata_extraction` — Extracts GPS, altitude, orientation, camera make/model, capture timestamp, and gimbal/flight fields from EXIF + XMP + optional `exiftool`, saving `image_metadata_extraction_report.json`.
4. `image_quality_assessment` — Evaluates blur/brightness/contrast/resolution suitability metrics on each image.
5. `image_duplicate_check` — Runs exact-byte / exact-decoded-pixel auto-consolidation (`analyze_image_duplicates`) and visual + spatial + timestamp near-duplicate flagging (`possible_duplicate_requires_review`), saving `image_duplicate_report.json`. Stops here cleanly if `mode="prepare_only"`.
6. `image_detection_and_cropping` — In `individual_pole_images`, promotes each primary group image directly to an asset candidate; in `original_scene_images`, loads `pole_detector`, runs RT-DETR + same-image deduplication, crops detections, and checks `_inspect_crop_visual_cues`.
7. `image_classification` — Runs batched `pole_classifier` inference (`HierarchicalConvNeXtClassifierAdapter.classify_batch`), normalizes probabilities (`validate_and_normalize_prediction`), checks HT/LT network context mismatches, disables enhancement by default (`image_enhancement_enabled = False`), and saves `image_classification_report.json`.
8. `image_asset_creation` — Persists `PhysicalAsset`, `SelectedObservation`, `GeolocationEstimate`, `ClassificationResultRecord`, optional `AttributePredictionRecord`, and `ReviewRecord` entries (`repo.save_image_physical_asset`), saving `image_geolocation_report.json`.
9. `image_export_generation` — Generates `image_processing_summary.json` / `processing_report.json` and triggers `repo.regenerate_exports_from_db(...)` to build the 115-column Excel workbook, GIS KML/KMZ/GeoJSON files, annotated image folders, and ZIP bundle.

---

## 3. Reused Existing Modules vs. New Image Modules

### Reused Modules (Unchanged Pipeline Semantics)
- **Model Registry & Classification**: `ModelRegistry`, `HierarchicalConvNeXtClassifierAdapter` (`models/classification/pole_type/best.pt`), `validate_and_normalize_prediction`, `resolve_classification_config`, HT/LT contextual mismatch rules. Added non-breaking [`classify_batch`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/models/adapters.py) reusing single-image `preprocess_image_nchw` and calibration.
- **Scene Detection & Deduplication (Scene Mode Only)**: `pole_detector` (`BaseDetectorAdapter`), `PoleDetectionRecord`, `suppress_same_frame_duplicate_detections`, `crop_pole_region`.
- **Visual Similarity & Crop Verification**: `compute_crop_pair_similarity`, `_inspect_crop_visual_cues`, `evaluate_crop_candidate`.
- **Optional Image Enhancement (Disabled by Default)**: `plan_enhancement_operations`, `apply_enhancement_sequence`, `validate_enhanced_candidate`.
- **Execution & Live Telemetry**: `LocalPipelineWorker` and `LiveInferenceStore` (extended with `update_custom_state`).
- **Exports**: `unified_schema.py` (strictly keeping all 115 columns intact), `excel_exporter.py`, `gis_exporter.py`, and `final_export_packager.py`.

### New Modules Created
- [`backend/app/engines/input/image_metadata.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/input/image_metadata.py)
- [`backend/app/engines/input/image_scanner.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/input/image_scanner.py)
- [`backend/app/engines/input/image_deduplicator.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/input/image_deduplicator.py)
- [`backend/app/services/image_pipeline_orchestrator.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/services/image_pipeline_orchestrator.py)

### Modified Backend Files
- [`backend/app/database/models.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/database/models.py)
- [`backend/app/database/init_db.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/database/init_db.py)
- [`backend/app/schemas/survey.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/schemas/survey.py)
- [`backend/app/schemas/pipeline.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/schemas/pipeline.py)
- [`backend/app/services/survey_service.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/services/survey_service.py)
- [`backend/app/services/pipeline_orchestrator.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/services/pipeline_orchestrator.py)
- [`backend/app/repositories/pipeline_repository.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/repositories/pipeline_repository.py)
- [`backend/app/workers/pipeline_worker.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/workers/pipeline_worker.py)
- [`backend/app/workers/live_preview.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/workers/live_preview.py)
- [`backend/app/engines/models/adapters.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/models/adapters.py)
- [`backend/app/engines/export/unified_schema.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/export/unified_schema.py)
- [`backend/app/api/pipeline.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/api/pipeline.py)
- [`backend/app/pipeline.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/pipeline.py)

---

## 4. Database Schema Changes & Safe Compatibility

- **`survey_runs` (`SurveyRun`)**:
  - Added `input_type` (default `"video_srt"`), `image_processing_mode` (nullable; set to `"individual_pole_images"` when `input_type == "geotagged_images"` if unspecified), and `recursive_scan` (default `True`).
- **`physical_assets` (`PhysicalAsset`)**:
  - Added `source_type` (default `"video_srt"`), `source_image_path`, `source_image_filename`, `capture_timestamp`, `coordinate_source`, and `coordinate_provenance_json`.
- **`selected_observations` & `geolocation_estimates`**:
  - Video-specific columns (`frame_index`, `source_frame_index`, `timestamp_ms`, `playback_timestamp`, `source_video`, `detection_confidence` on `SelectedObservation`; `selected_frame_index`, `source_video`, `top_view_suitability` on `GeolocationEstimate`) were made nullable in ORM models.
- **SQLite Safe Migration Helper**:
  - `_ensure_missing_columns()` in [`backend/app/database/init_db.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/database/init_db.py) safely appends missing columns to existing `survey_runs` and `physical_assets` tables via `ALTER TABLE` without dropping or resetting live survey databases.
  - `repo._table_column_allows_null(...)` checks existing SQLite `NOT NULL` constraints on legacy tables at insert time so older DB files remain compatible without manual migrations.

---

## 5. Image, Metadata & GPS Extraction Logic

Implemented in [`backend/app/engines/input/image_metadata.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/input/image_metadata.py) and [`image_scanner.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/input/image_scanner.py):

- **Supported Formats**: `.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff`, `.bmp`, `.webp` (verified via Pillow `Image.open` + decoded pixel hash validation; empty, unreadable, or corrupt files are reported without crashing the scan).
- **EXIF GPS Extraction**: Reads `ExifTags.IFD.GPSInfo`, converts rational/float `(deg, min, sec)` tuples in `dms_to_decimal`, applies `N/S` and `E/W` hemispheres, and parses altitude (`GPSAltitude` + `GPSAltitudeRef`), camera make/model, EXIF Orientation (`apply_exif_orientation_bgr`), and `DateTimeOriginal` / `DateTime`.
- **XMP Extraction**: Parses embedded JPEG APP1 / Pillow `info["xmp"]` XML safely using `xml.etree.ElementTree` (after stripping `<!DOCTYPE` / `<!ENTITY` declarations) with regex fallback for DJI XMP attributes including `drone-dji:GpsLatitude`, `drone-dji:GpsLongitude`, and DJI's historical `GpsLongtitude` typo, plus `RelativeAltitude`, `AbsoluteAltitude`, gimbal pitch/roll/yaw, and flight telemetry.
- **Optional `exiftool` Support**: Uses `exiftool -j -n` only if `exiftool` is available on `PATH`; falls back seamlessly to Pillow EXIF + XMP when absent.
- **Conflict & Missing GPS Handling**:
  - Compares EXIF GPS vs. XMP GPS when both are present. If haversine separation exceeds `image_gps_conflict_threshold_meters` (default `5.0 m`), flags `gps_conflict=True`, preserves both candidate pairs in `coordinate_provenance_json`, and marks the asset `review_required=True`.
  - Rejects out-of-range coordinates (`|lat| > 90` or `|lon| > 180`) and marks missing/invalid coordinates (`Unavailable`) as `review_required=True` rather than inventing coordinates or dropping the classified pole.

---

## 6. Deduplication & Shared GPS Handling

Implemented in [`backend/app/engines/input/image_deduplicator.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/input/image_deduplicator.py):

- **Exact Duplicate Auto-Consolidation**:
  - Exact matching SHA-256 file hash or exact matching decoded-pixel SHA-256 hash automatically merges copies into one primary asset candidate when metadata does not conflict (`exact_duplicates`).
- **Near-Duplicate Flagging (Safe Review Over Blind Auto-Merge)**:
  - Pairwise checks use visual similarity (`compute_crop_pair_similarity`), spatial proximity (`image_duplicate_gps_radius_meters = 12.0 m`), and capture timestamp delta.
  - Only when visual similarity (`>= 0.78`), GPS proximity (`<= 12.0 m`), and temporal closeness align does it mark `possible_duplicate_requires_review` and surface duplicate candidate pairs for operator confirmation.
  - Deliberately refuses to merge distinct poles solely because they share nearby GPS coordinates, and refuses to merge visually similar poles located far apart.

---

## 7. Provenance & Unified 115-Column Export Integrity

- No fake `video_tracks`, `track_observations`, `detection_confidence` (in `individual_pole_images`), or SRT entries are created.
- In [`backend/app/engines/export/unified_schema.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/export/unified_schema.py), image-mode rows populate source provenance truthfully:
  - `coordinate_source = "image_metadata_exif_or_xmp"`
  - Coordinate quality note indicates `"image_gps_coordinate_pair_not_survey_dgps"` (camera GPS accuracy note rather than GNSS survey-grade DGPS)
  - All 115 unified Excel column headers remain completely identical to the video workflow.
- Report artifacts written to `data/processed/<survey_id>/reports/` and `data/outputs/<survey_id>/reports/`:
  - `image_input_validation_report.json`
  - `image_metadata_extraction_report.json`
  - `image_duplicate_report.json`
  - `image_classification_report.json`
  - `image_geolocation_report.json`
  - `image_processing_summary.json` (also mirrored to `data/outputs/<survey_id>/processing_report.json`)

---

## 8. Frontend Integration Changes

- [`frontend/types/index.ts`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/types/index.ts): Added `InputWorkflowType`, `ImageProcessingMode`, image scan/live summary fields, and asset source/provenance types.
- [`frontend/services/survey-service.ts`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/services/survey-service.ts) & [`processing-service.ts`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/services/processing-service.ts): Wired `input_type`, `image_processing_mode`, `recursive_scan`, image folder validation, and live image stats.
- [`frontend/app/surveys/page.tsx`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/app/surveys/page.tsx) & [`surveys/[surveyId]/page.tsx`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/app/surveys/[surveyId]/page.tsx): Survey creation allows choosing `Video + SRT Processing` vs. `Geotagged Pole Image Processing` (`individual_pole_images` / `original_scene_images`, recursive scan toggle) and displays workflow badges.
- [`frontend/components/input/InputValidationPanel.tsx`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/components/input/InputValidationPanel.tsx): Displays valid images, corrupted images, EXIF/XMP/missing GPS counts, conflicts, and exact/near duplicate counts for image surveys.
- [`frontend/components/processing/ProcessingConfigPanel.tsx`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/components/processing/ProcessingConfigPanel.tsx) & [`ProcessingMonitorPanel.tsx`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/components/processing/ProcessingMonitorPanel.tsx): Exposes image batch size, sub-mode, enhancement default (`false`), optional detection settings (only when `original_scene_images`), and live image counters.
- [`frontend/components/assets/AssetInventoryPanel.tsx`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/components/assets/AssetInventoryPanel.tsx), [`GeolocationReviewPanel.tsx`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/components/review/GeolocationReviewPanel.tsx), & [`frontend/app/assets/[assetId]/page.tsx`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/app/assets/[assetId]/page.tsx): Displays source image filename, capture timestamp, `coordinate_source`, N/A detection confidence badge for individual images, and raw/EXIF/XMP provenance without assuming video frames.

---

## 9. Example Folder Structure & CLI / API Usage

### Example Image Input Folder
```text
data/raw/sample_geotagged_poles/
  DJI_0101.JPG
  DJI_0102.JPG
  subfolder/
    POLE_CROP_01.jpg
```

### CLI Execution (`backend/app/pipeline.py`)
```powershell
# Individual pole images (default image sub-mode, recursive scan enabled)
.venv\Scripts\python.exe -m backend.app.pipeline --input data\raw\sample_geotagged_poles --input-type geotagged_images --image-mode individual_pole_images --substation "Demo Sub" --feeder "Demo Feeder" --network-type HT

# Original wide scene images with top-level only scan
.venv\Scripts\python.exe -m backend.app.pipeline --input data\raw\sample_scenes --input-type geotagged_images --image-mode original_scene_images --no-recursive
```

### API Flow
1. `POST /api/v1/workspaces/{workspace_id}/surveys` with `{"name": "...", "input_type": "geotagged_images", "image_processing_mode": "individual_pole_images", "recursive_scan": true}`
2. `POST /api/v1/surveys/{survey_id}/input-folder` with `{"folder_path": "..."}`
3. `POST /api/v1/surveys/{survey_id}/scan` -> returns image inventory, GPS & duplicate summary
4. `POST /api/v1/surveys/{survey_id}/process` -> executes background job via `LocalPipelineWorker`

---

## 10. Verified Test & Check Results

- **Backend Geotagged Image Unit & E2E Tests**:
  - Command: `.venv\Scripts\python.exe -m pytest tests\unit\test_geotagged_image_processing.py tests\integration\test_geotagged_images_e2e.py -q`
  - Result: **`4 passed in 19.82s`** (0 failed, 0 skipped):
    - `test_exif_dms_conversion_hemispheres_and_metadata_variants`
    - `test_image_folder_scanning_and_duplicate_distinction`
    - `test_individual_pole_images_e2e_worker_and_unified_exports` (executed against isolated SQLite DB, `LocalPipelineWorker`, FastAPI API endpoints, and local `models/classification/pole_type/best.pt`)
    - `test_original_scene_images_multi_pole_detection_and_shared_gps_ambiguity`
- **Full Backend Regression Suite**:
  - Command: `.venv\Scripts\python.exe -m pytest tests\unit tests\integration -q`
  - Result: **`146 passed in 116.12s (0:01:56)`** (0 failed, 0 skipped) across all `video_srt` and `geotagged_images` tests.
- **Frontend Verification**:
  - Commands (run in `frontend\`): `npx.cmd tsc --noEmit`, `npm.cmd run lint`, `node --test tests\frontend.test.mjs`
  - Result: `tsc` exited `0`, `eslint` exited `0` (0 errors, 10 pre-existing `<img>` warnings), `node --test tests\frontend.test.mjs` passed **`6/6`** tests.

---

## 11. Known Limitations & Honest Notes

- **`exiftool` and `defusedxml`**: Neither external `exiftool` nor `defusedxml` is installed in the current Windows environment (`exiftool` integration activates automatically if added to `PATH`; XMP XML falls back safely to stripped `xml.etree.ElementTree` + regex).
- **Camera GPS vs. Pole GPS**: Embedded EXIF/XMP GPS identifies the camera/drone position when the photo was captured, not a ground-surveyed DGPS pole point. In `original_scene_images`, multiple detected poles in the same photo receive the shared camera coordinate and are marked as ambiguous / `review_required`.
- **Sample Data**: No real field geotagged pole image folder was present in `data/raw/` at implementation time (`data/raw/` contained only video folders `Chandan Jira last06`, `Diamond`, `Itwara`). End-to-end validation used synthetic EXIF/XMP JPEG fixtures with the real local ConvNeXt checkpoint (`models/classification/pole_type/best.pt`).

---

## 12. Startup & Quick Small-Folder Test Instructions (Windows PowerShell)

1. **Start Backend API**:
   ```powershell
   .venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
   ```
2. **Start Frontend UI** (separate terminal):
   ```powershell
   Set-Location frontend
   npm.cmd run dev
   ```
3. **Quick Small-Folder Test via UI**:
   - Open `http://localhost:3000`, navigate to **Surveys**, create a new survey with **Input Type = Geotagged Pole Image Processing** and **Image Sub-Mode = Individual Pole Images**.
   - Register a small test folder of 3–5 geotagged `.jpg` pole photos, click **Scan Input**, review EXIF/XMP GPS & duplicate counts, click **Start Processing**, inspect classification + map coordinates, and download the exported `.xlsx` / `.zip` package.
