# Priority 01 — Unified Multi-Model Live and Final Annotated Inference Video

**Document Path:** `docs/production_readiness/phase_02_multimodel_inference_video.md`

## 1. Existing Implementation Audit Findings

Before changes, inspecting the pipeline revealed the following gaps across detection, classification, video generation, and frontend UI:

1. **Material model unconfigured (`configs/models.yaml`)**: Although `models/attributes/pole_material/best.pth` (785,837,645 bytes) existed on disk, `configs/models.yaml` still listed `pole_material` with `architecture: "classifier"`, `architecture_module: null`, and `model_version: "awaiting_weights"`. Checkpoint inspection confirmed `best.pth` is a bare `collections.OrderedDict` of 380 keys matching a 2-class ConvNeXt V2 Large backbone (`stem.0.weight` shape `(192, 3, 4, 4)`, stage depths `(3, 3, 27, 3)`, `mlp.grn`, `head.fc.weight` shape `(2, 1536)`), with **no embedded class names or preprocessing metadata**, while `timm` is absent from `.venv`.
2. **Stage 7 live preview & progressive video were detection-only**: `detection_and_tracking` in `backend/app/services/pipeline_orchestrator.py` only ran `pole_detector` (`RT-DETR`). `backend/app/workers/live_preview.py` (`_encode_annotated_preview`) drew fixed green boxes with `T{tid} {conf:.2f}` and never ran or displayed electrical category or material predictions.
3. **Inconsistent category colors and single-line labels (`backend/app/engines/video/annotated_video.py`)**: `CLASS_COLORS_BGR` previously mapped `11kv_pole` to orange/amber, `33kv_pole` to red, and `lt_pole` to emerald instead of the required 11kV=Green, 33kV=Yellow, LT=Blue, DTC=Purple, Pending/Unclassified=Grey scheme. Bounding-box labels rendered a single line mixing `asset_code`, `T{tid}`, uppercase class, and detection confidence only (no separate classification/material confidence or anti-overlap label placement).
4. **Incomplete Stage 10 enrichment & non-atomic segment cleanup**: `Stage 10` (`export_inventory`) in `pipeline_orchestrator.py` and `/annotated-video/reconstruct` in `backend/app/api/pipeline.py` populated `track_to_asset` with only `asset_code`, `predicted_class`, and `pole_material`—omitting `classification_confidence`, `material_confidence`, verification/review statuses, and finalized HUD indicators. `reconstruct_annotated_video_from_artifacts` also deleted `annotated_segments/` up front and removed `output_path` on FFprobe failure.

---

## 2. Updated Architecture

```text
Original Decoded Frame
   │
   ├─► Stage 7: RT-DETR Pole Detector + ByteTrackStyleTracker
   │       │
   │       ▼
   │   TrackPredictionCache (bounded LRU, scoped by survey_run_id/job_id/session_id)
   │       ├─ Reliable track + missing cache or Δquality >= threshold:
   │       │     crop original unannotated frame ─► batched ConvNeXt-Tiny + ConvNeXtV2-L
   │       ├─ Existing track within hysteresis: reuse cached prediction (0 extra calls)
   │       └─ Unreliable/budget-capped/unloaded: Pending or Unavailable
   │       │
   │       ├──► LiveInferenceStore (burn-in preview + raw unannotated preview + latest_detections JSON)
   │       └──► ProgressiveAnnotatedVideoWriter (is_finalized=False preliminary H.264 segments)
   │
   ├─► Stage 8 & 9: Tracklet/Asset Merging + Authoritative Multi-Observation Classification (Unchanged)
   │
   └─► Stage 10 (full mode): Safe Atomic Finalized Video Reconstruction (No Second RT-DETR Pass)
           ├─ Reuses cached detections.jsonl + frame_mapping.jsonl + original video/evidence frames
           ├─ Renders authoritative track_to_asset predictions via staged annotated_segments_staging/
           ├─ Validates staged MP4 with FFprobe before os.replace -> annotated_inference.mp4
           └─ Writes synchronized timestamp metadata -> annotated_inference_overlays.json
```

---

## 3. Modified & Created Files

### Backend & Configuration
- Created `backend/app/engines/models/convnextv2_material.py` (`ConvNeXtV2Large`, `build_model`, `load_model`, `inspect_material_checkpoint_metadata`).
- Updated `configs/models.yaml` (`pole_material` configured with `architecture: "convnextv2_large"`, `architecture_module: "backend.app.engines.models.convnextv2_material"`, `model_version: "convnextv2_large_rsj_psc"`, `class_mapping_verified: false`).
- Updated `backend/app/engines/models/config_loader.py` (`class_mapping_verified` on `ModelSpec`).
- Updated `backend/app/engines/models/base.py` (`mapping_verified` on `ModelAvailability` and `AttributePredictionResult`; default `predict_attribute_batch` on `BaseAttributeAdapter`).
- Updated `backend/app/engines/models/adapters.py` (`GenericAttributeAdapter` `load_model`, `weights_only=True`, logit checks, `predict_attribute_batch`).
- Updated `backend/app/engines/models/registry.py` (unverified-mapping readiness states, `mapping_verified` propagation, pickle-opcode guard avoiding redundant 786 MB `torch.load` during static inspection).
- Updated `backend/app/engines/classification/attribute_inference.py` (`mapping_verified` propagation and unverified details logging).
- Created `backend/app/engines/classification/track_cache.py` (`TrackPredictionCache`, `TrackPredictionEntry`, `evaluate_live_crop_quality`).
- Updated `backend/app/engines/video/annotated_video.py` (category color map & legend, `resolve_pole_annotation_fields`, `build_pole_annotation_lines`, `_choose_non_overlapping_label_rect`, `render_annotated_frame`, `annotated_inference_overlays.json` export, atomic staging reconstruction preserving prior valid outputs on cancellation/failure).
- Updated `backend/app/workers/live_preview.py` (unified `render_annotated_frame` preview, `?raw=true` unannotated preview buffer, `is_finalized`, `model_statuses`, `classification_metrics`).
- Updated `backend/app/core/config.py` & `backend/app/schemas/pipeline.py` (bounded live track classification settings).
- Updated `backend/app/services/pipeline_orchestrator.py` (Stage 7 track-cache classification & metrics; Stage 10 atomic finalized multi-model rendering & `processing_report.json` metrics).
- Updated `backend/app/api/pipeline.py` (`GET /surveys/{id}/annotated-video/overlays`, enriched `/annotated-video/status` & `/live-inference`, `?raw=true` on `/live-inference/frame`, full prediction fields on `/annotated-video/reconstruct`).

### Frontend
- Created `frontend/components/video/MultiModelAnnotationShared.tsx` (`CategoryColorLegend`, `ModelStatusesStrip`, `AnnotationLayerToggles`, unified label/color formatters).
- Updated `frontend/types/index.ts` and `frontend/services/processing-service.ts`.
- Updated `frontend/components/processing/LiveInferencePanel.tsx` (live/finalized badge, model statuses & cache metrics, color legend, interactive SVG vector overlay over raw preview + burned-in mode toggle, multi-model detections table).
- Updated `frontend/components/video/AnnotatedInferenceVideoCard.tsx` (live/finalized badge, model statuses, color legend, `onTimeUpdate`/`onSeeked` timestamp-synchronized overlay inspector table over `/annotated-video/overlays`).
- Updated `frontend/app/models/page.tsx` (`Unverified Mapping` badge when `mapping_verified === false`).

### Tests
- Created `tests/unit/test_multimodel_inference_video.py`.
- Updated `tests/integration/test_pipeline_and_api.py`, `tests/integration/test_real_models_and_modes.py`, `tests/unit/test_progressive_annotated_video.py`, and `frontend/tests/frontend.test.mjs`.

---

## 4. Live & Final Annotation Behavior

### Unified Visual Encoding
- **Colors (`CLASS_COLORS_BGR` & frontend `DEFAULT_CATEGORY_LEGEND`)**:
  - `11kV` (`11kv_pole`): Green `#22c55e` / BGR `(34, 197, 94)`
  - `33kV` (`33kv_pole`): Yellow `#f5cd08` / BGR `(8, 205, 245)`
  - `LT` (`lt_pole`): Blue `#3b82f6` / BGR `(246, 130, 59)`
  - `DTC` (`dtc`): Purple `#a855f7` / BGR `(247, 85, 168)`
  - `Pending / Unclassified`: Grey `#a0a0a0` / BGR `(160, 160, 160)`
- **Per-Pole Text Block**:
  - Line 1 (Live): `Pole #{tid:03d} | Det: {det_conf:.1%}`
  - Line 1 (Finalized): `{asset_code} (T{tid:03d}) | Det: {det_conf:.1%}`
  - Line 2: `Category: {11kV|33kV|LT|DTC} | {cls_conf:.1%}` (+ `(Needs Review)` when flagged), or `Category: Pending` / `Category: Unavailable`
  - Line 3: `Material: {RSJ|PSC} | {mat_conf:.1%}` (+ `(Unverified)` when `mapping_verified` is false), or `Material: Pending` / `Material: Unavailable`
- **Legibility & Multi-Pole Layout**: High-contrast dark slate card (`0.84` opacity) with category accent border; `_choose_non_overlapping_label_rect` tests above, below, inside, right, left, and stacked candidate positions clamped strictly within the frame safe bounds below the top HUD and above the bottom HUD. Detection confidence is never substituted for classification or material confidence.

### Live vs. Finalized Semantics
- **Live Stream & Progressive Segments (`is_finalized=False`)**: Top HUD shows `LIVE INFERENCE (PRELIMINARY)`. Unreliable tracks begin as `Pending` (Grey) until quality gating + reliable tracking criteria pass, then lock cached track-level electrical and material predictions without flickering. Classification exceptions isolate per track and mark `failed`/`unavailable` without interrupting detection.
- **Finalized Video (`is_finalized=True`)**: Generated in Stage 10 after Stage 8 track-to-asset association and Stage 9 authoritative multi-observation consensus. Top HUD shows `FINALIZED MULTI-MODEL VIDEO`. Merged fragmented tracks map onto their unified `asset_code` (`track_to_asset`) and display authoritative finalized predictions without executing any second detection pass. Atomic staging (`annotated_segments_staging/` + `.annotated_inference.staging.mp4`) ensures prior valid MP4 exports are untouched if rendering fails or is cancelled.

---

## 5. Track-Level Prediction Caching (`TrackPredictionCache`)

Implemented in `backend/app/engines/classification/track_cache.py`:
- **Strict Scoping**: Keyed by `(session_id, track_id)` per `(survey_run_id, job_id)` instance, preventing stale predictions from leaking across tracks, sessions, or survey runs.
- **Bounded Memory & GPU Budget**: LRU capacity `max_entries=512`; per-frame dispatch capped by `max_classifications_per_frame` (default `4`); per-track lifetime reclassifications capped by `max_classifications_per_track` (default `2`).
- **Quality & Anti-Flicker Gating**: Crops unannotated `orig_bgr` frames via `crop_pole_region`; checks minimum resolution/area/Laplacian sharpness/truncation (`evaluate_live_crop_quality`). Requires either confirmed track (`hits >= 2`) or strong detection confidence (`>= 0.70`). Reclassifies only when quality improves by `>= reclassify_quality_delta` (`0.15`) after `>= reclassify_min_frame_gap` (`3`) frames, preferring equal/higher confidence or substantial (`+0.25`) quality improvement before flipping labels.
- **Recorded Metrics (`get_stats()`)**: Tracks `cached_tracks`, `electrical_invocations`, `material_invocations`, `cache_hits`, `cache_misses`, `cache_reuse_ratio`, `reclassifications`, `electrical_failures`, `material_failures`, and `total_classification_duration_s`. Persisted in Stage 7 stats, `live_inference_store`, `annotated_inference_meta.json`, and `processing_report.json`.

---

## 6. Model Readiness & Validation Status

Verified locally on CPU (`ModelRegistry(device='cpu').check_availability()`):
1. **`pole_detector`** (`models/detection/RT-detr-best.pt`, `135.68 MB`): Ultralytics RT-DETR, `1280x1280`, class `0: electrical_pole` — **Ready / Available**.
2. **`pole_classifier`** (`models/classification/pole_type/best.pt`, `111.35 MB`): `HierarchicalConvNeXtFull`, embedded classes `['11kv_pole', '33kv_pole', 'dtc', 'lt_pole']` — **Ready / Available**.
3. **`pole_material`** (`models/attributes/pole_material/best.pth`, `785.84 MB`): Pure-PyTorch `ConvNeXtV2Large` (loads strictly against checkpoint keys with `torch.no_grad()` finite logits verified); class mapping configured as `0: rsj`, `1: psc` with `class_mapping_verified: false` because `best.pth` lacks embedded class metadata — **`Ready (Unverified Mapping)`**. UI, live preview cards, and finalized video labels explicitly mark material outputs `(Unverified)` until index order is validated against labeled test images.

---

## 7. Verification & Tests Executed

All commands ran locally after final edits using `.venv\Scripts\python.exe`, local TypeScript `tsc.cmd`, and Node.js test runner:

1. **Targeted Multi-Model & Progressive Video Unit Suites** (`81.73s`, exit code `0`):
   - Command: `.\.venv\Scripts\python.exe -m pytest tests\unit\test_multimodel_inference_video.py tests\unit\test_progressive_annotated_video.py -v`
   - Result: **12 passed, 0 failed**
     - Verified category colors, multi-line label separation (never conflating det/cls/mat confidence), 4 categories & RSJ/PSC formatting, single + multi-pole non-overlapping placement & boundary clamping, unavailable & unverified material handling, `TrackPredictionCache` pending -> live reuse -> better-view upgrade -> session isolation -> failure isolation, track fragmentation asset merging, CPU `ConvNeXtV2Large` forward pass, FFmpeg/FFprobe finalized MP4 + `annotated_inference_overlays.json` timestamp sync, cancellation preserving prior valid MP4, `/annotated-video/overlays`, `/live-inference/frame?raw=true`, and progressive segments/reconstruction regression tests.
2. **Classification, Exports, Integration & Real-Model Regression Suites** (`394.65s`, exit code `0`):
   - Command: `.\.venv\Scripts\python.exe -m pytest tests\unit\test_phase7_pole_classification.py tests\unit\test_models_and_exports.py tests\integration\test_real_models_and_modes.py tests\integration\test_pipeline_and_api.py -v`
   - Result: **15 passed, 0 failed**
     - Verified Stage 7, 9, 10 end-to-end orchestrator flows, Excel/GIS exports, real checkpoint inspection/loading (`pole_detector`, `pole_classifier`, `pole_material` `Ready (Unverified Mapping)`), detect-only pipeline + live preview JPEG API, asset manual review API, and CLI model checks.
3. **Frontend TypeScript Check & Unit Tests** (`50s`, exit code `0`):
   - Command: `Push-Location frontend; .\node_modules\.bin\tsc.cmd --noEmit; if ($LASTEXITCODE -eq 0) { node --test tests\frontend.test.mjs }; Pop-Location`
   - Result: **TypeScript clean (0 errors); 10/10 frontend unit tests passed**.

*(Note: Full-survey CPU inference across long drone videos was intentionally not executed on the laptop per task restrictions; ConvNeXtV2-Large material prediction was verified via strict weight loading, tensor shape/logit checks, and controlled unit fixtures.)*

---

## 8. Known Limitations

1. **Burned-In Downloadable MP4 vs. Interactive Layers**: HTML5 `<video>` streams pre-encoded H.264 MP4s (`annotated_inference.mp4`) with burned-in multi-model annotations so exported/downloaded videos remain self-contained in any external media player. Layer toggles on `AnnotatedInferenceVideoCard` genuinely filter the synchronized timestamp telemetry table (`annotated_inference_overlays.json`) rather than falsely claiming to erase burned-in video pixels. Full interactive per-layer vector toggling is supported in `LiveInferencePanel` via the `?raw=true` unannotated preview stream + SVG overlay.
2. **Unverified Material Index Order**: `models/attributes/pole_material/best.pth` has no embedded metadata verifying whether class `0` is `rsj` and `1` is `psc`. Predictions are surfaced cleanly with `(Unverified)` markers until validated on labeled RSJ/PSC samples.
3. **Mocked vs. Live Optional Attributes in Fast Integration Tests**: Because `best.pth` is 785.8 MB on disk, pre-existing mock-detector integration tests (`test_progressive_annotated_video.py`, `test_pipeline_and_api.py`) set `enable_optional_attributes: False` to avoid loading ConvNeXtV2-Large on CPU during unit runs.
4. **Full Repo ESLint Timeout on Laptop**: Whole-project `npm run lint` exceeded timeout under laptop CPU load; TypeScript (`tsc --noEmit`) and Node unit tests (`frontend.test.mjs`) verified all frontend changes.

---

## 9. Manual Testing & Future Linux GPU Server Deployment

### Manual Verification Steps (Local / Staging)
1. Start backend (`uvicorn backend.app.main:app --port 8000`) and frontend (`npm run dev` in `frontend/`).
2. Open **Models** (`/models`): confirm `pole_detector`, `pole_classifier`, and `pole_material` (`Ready (Unverified Mapping)`) report expected metadata and test-load cleanly.
3. Run a short video survey in **Complete Automation** mode on **Processing Monitor** (`/processing`):
   - Observe `LiveInferencePanel`: confirm **Live Preliminary Predictions** badge, model/cache metrics (`Elec Calls`, `Mat Calls`, `Cache Hits`), category color legend, `?raw=true` **Interactive Vector Overlays** toggles, and `Pending` -> live category + material (`*` unverified) table transitions.
   - Wait for Stage 10 completion and verify **AnnotatedInferenceVideoCard** (`/video-telemetry` or `/processing`): confirm badge transitions to **Finalized Multi-Model Video**, video seeks/plays at selected playback speed & fullscreen, synchronized telemetry table tracks `currentTime`, and downloaded `annotated_inference.mp4` shows `{asset_code} (T###) | Det: ...`, `Category: ...`, and `Material: ... (Unverified)`.

### Linux GPU Server Deployment Notes
1. Set `INFERENCE_DEVICE=cuda` (or configure `/settings` runtime device to `cuda`; respects `resolve_inference_device` without hardcoded physical GPU IDs).
2. Tune bounded cache limits via environment or `config.py` if batch concurrency increases (`LIVE_MAX_CLASSIFICATIONS_PER_FRAME`, `LIVE_MAX_CLASSIFICATIONS_PER_TRACK`).
3. Validate `pole_material` (`models/attributes/pole_material/best.pth`) against known RSJ and PSC crops via `POST /api/v1/models/pole_material/test-infer`; if indices match `{0: rsj, 1: psc}`, set `class_mapping_verified: true` in `configs/models.yaml` (or swap `0`/`1` and set `true` if inverted) to lift the `(Unverified)` marker.
4. Confirm FFmpeg (`libx264`) and `ffprobe` are present on PATH on the Linux host so Stage 7 progressive segments and Stage 10 atomic final reconstruction execute smoothly.
