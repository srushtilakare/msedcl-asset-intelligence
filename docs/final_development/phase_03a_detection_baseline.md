# Phase 3A — Pole Detection Audit, Configuration and Baseline Measurement

> **Date:** 2026-12-05  
> **Previous Phases:** Phase 0, Phase 1, Phase 2A/2B/2C (`22` unit tests + `6` integration tests passing)  
> **Scope:** RT-DETR detection pipeline audit, capability validation, bounding box diagnostics, `detection_coverage_report.json`, and lightweight offline baseline evaluator.

---

## 1. Existing Detection Behavior (Audit Summary)

- **RT-DETR architecture & model loading**: `configs/models.yaml` configures `pole_detector` as `architecture: "rtdetr"`, `format: "pt"`, `weights_path: "models/detection/RT-detr-best.pt"`, `model_version: "rtdetr_x_fresh_1280_v8.4.80"`, class `0: "electrical_pole"`. Loaded via `RTDETRDetectorAdapter` (`ultralytics.RTDETR(str(weights_path))`) or optional ONNX/OpenVINO sibling artifact (`find_compatible_runtime_artifact`), switched to `.eval()` once per `ModelRegistry` lifecycle.
- **Model loading frequency**: `ModelRegistry` caches the loaded adapter in `self._adapters` so the detector is loaded once per pipeline job (not per frame).
- **Input preprocessing & inference resolution**: For Ultralytics `rtdetr`/`yolo`, `pipeline_orchestrator.py` sets `frame_resize = None` and passes the decoded original-resolution BGR frame so Ultralytics performs internal letterboxing/resizing to `imgsz` (`1280` default in `models.yaml`, or `detection_image_size` override) while `PoleDetectorEngine` crops from the untouched original-resolution BGR frame.
- **Confidence threshold & max detection count**: `models.yaml` specifies `confidence_threshold: 0.35`, while `config.py` (`settings.detection_confidence_threshold`) defaults to `0.25` and overrides it in `pipeline_orchestrator.py`. `max_det` was previously unconfigured (Ultralytics default `300`).
- **Frame sampling configuration**: Default `default_sampling_mode: "fixed_fps"` at `default_target_sampling_fps: 2.0` (`all_frames`, `adaptive_fps`, and `legacy_interval` also supported).
- **CPU inference behavior**: `RTDETRDetectorAdapter.load()` configures CPU threads (`configure_cpu_threads(settings.cpu_inference_threads)`), runs `batch_size: 1` per sampled frame with `verbose=False`, and exposes `last_infer_timings`.
- **Bounding box conversion, duplicate suppression & low-confidence handling**: `PoleDetectorEngine.detect_frame()` scales boxes by `(scale_x, scale_y)`, clips via `validate_and_clip_bbox()`, keeps multiple detections per frame, and filters by `conf_threshold` (with `candidate_quality` distinguishing low-confidence candidates).

---

## 2. Actual Problems Identified

1. **YOLO-specific NMS (`iou_threshold`) blindly applied to RT-DETR**:
   - `_BaseUltralyticsDetectorAdapter.detect()` passed `iou=iou` (`0.45`) to `RTDETR.predict()`, and `PoleDetectorEngine.detect_frame()` unconditionally executed `apply_nms(filtered, self.iou_threshold)` on non-tiled RT-DETR outputs. Because RT-DETR is an end-to-end NMS-free set-prediction architecture, applying YOLO-style IoU NMS could suppress nearby or overlapping poles in the same frame.
2. **No adapter capability validation or unsupported-option reporting**:
   - Requesting `batch_size > 1` or `iou_threshold` for RT-DETR was silently ignored instead of being validated and reported. `max_det` (`detection_max_detections`) was not exposed or validated.
3. **Silent rejection of invalid bounding boxes & incomplete detection provenance**:
   - Invalid/non-finite/out-of-bounds boxes were silently skipped without recording rejection reasons, and `PoleDetectionRecord` lacked `source_video_filename`, `source_playback_timestamp`, `master_playback_timestamp`, `effective_inference_resolution`, `detection_method`, `inference_duration_ms`, `synchronization_status`, and `candidate_quality`.
   - When `image_bgr` was resized (`orig_w != img_w`) without explicit `scale_x`/`scale_y`, `detect_frame` defaulted to `1.0`.
4. **No frame-level detection coverage report or offline annotation evaluator**:
   - No structured summary existed for confidence histograms, bbox size buckets, multi-detection frames, long empty intervals, failed frames, throughput, or 1-to-1 frame-level precision/recall/F1 evaluation against manual annotations.
5. **Single-frame detection exception vulnerability**:
   - An exception inside `detect_frame()` on one frame aborted the entire `detection_and_tracking` stage instead of recording the failed frame unless all frames fail.

---

## 3. Changes Implemented

1. **RT-DETR Adapter Capabilities & `max_det` Support (`backend/app/engines/models/adapters.py`, `backend/app/core/config.py`, `backend/app/schemas/pipeline.py`)**:
   - Added `supports_iou_nms = False` on `RTDETRDetectorAdapter` (keeping `True` on `YOLODetectorAdapter`) and `get_capabilities()` on `_BaseUltralyticsDetectorAdapter`.
   - Updated `detect()` to omit `iou` when `supports_iou_nms` is `False`, support `max_det`, and record `last_effective_imgsz`.
   - Added `detection_max_detections` in `config.py` and `detection_max_detections` / `detection_batch_size` in `ProcessSurveyRequest`.

2. **Config Validation, Non-NMS RT-DETR Handling & BBox Diagnostics (`backend/app/engines/detection/pole_detector.py`)**:
   - Added `get_detector_capabilities()` and `validate_detection_configuration()` reporting `effective_config`, `supported_options`, `unsupported_options` (`iou_threshold` for RT-DETR, `batch_size > 1`, unsupported `imgsz`/`max_det`), and warnings.
   - Added `diagnose_and_clip_bbox()` and `last_rejected_candidates` tracking (`non_finite_coords`, `zero_or_negative_area`, `out_of_bounds`, `below_min_size`, `below_confidence_threshold`, `empty_crop`).
   - Updated `PoleDetectorEngine.detect_frame()` to bypass full-frame IoU NMS when `architecture == "rtdetr"` (preserving overlapping/nearby poles), auto-compute `(orig_w / img_w, orig_h / img_h)` when resized dimensions are passed without explicit scale factors, and populate extended `PoleDetectionRecord` fields (`source_video_filename`, `source_playback_timestamp`, `master_playback_timestamp`, `effective_inference_resolution`, `detection_method`, `inference_duration_ms`, `synchronization_status`, `candidate_quality`).

3. **Detection Coverage Diagnostics (`backend/app/engines/detection/coverage.py`)**:
   - Added `build_detection_coverage_report()` and `save_detection_coverage_report()` producing `detection_coverage_report.json` with `observed_measurements` (source/sampled/processed/failed frames, frames with/without detections, raw detections, rejected breakdown, confidence histogram, bbox width/height/area stats & buckets, multi-detection frames, `long_empty_intervals`, throughput), `potential_coverage_risks`, `ground_truth_metrics` (`real_accuracy_measured: False` when unannotated), and `unavailable_metrics` (explicitly separating raw detections from unique physical poles).

4. **Lightweight Offline Evaluation Utility (`backend/app/engines/detection/evaluator.py`)**:
   - Added `load_detections_jsonl()`, `parse_yolo_txt_annotations()`, `load_yolo_annotations_dir()`, and `evaluate_frame_detections()`.
   - Evaluates strictly on explicitly annotated frames (never treating unannotated frames as negatives; empty `.txt` = explicit 0-pole frame), performing 1-to-1 IoU matching so duplicate predictions count as `1 TP + (k - 1) FP`, and computes TP, FP, FN, Precision, Recall, F1, and per-frame breakdown.

5. **Orchestrator & API Wiring (`backend/app/services/pipeline_orchestrator.py`, `backend/app/api/pipeline.py`)**:
   - Stored `effective_detection_config` and `unsupported_detection_options` in `job.config_json`, handled per-frame detection exceptions safely, passed `source_playback_timestamp` / `master_playback_timestamp` / `synchronization_status` to `detect_frame()`, generated `detection_coverage_report.json`, included it in `processing_report.json` and `GET /surveys/{id}/detections`, and added `GET /surveys/{id}/detection-coverage`.

---

## 4. Effective RT-DETR Configuration

- **Model**: `pole_detector` (`architecture: "rtdetr"`, `RT-detr-best.pt`, `rtdetr_x_fresh_1280_v8.4.80`)
- **Inference resolution (`imgsz`)**: `1280` (configurable via `detection_image_size` >= 128)
- **Confidence threshold**: `0.25` runtime default (configurable `[0.0, 1.0]`; `0.35` in `models.yaml` spec)
- **IoU NMS (`iou_threshold`)**: **Disabled (`None`)** for full-frame RT-DETR (NMS-free transformer architecture); reported in `unsupported_detection_options` if requested
- **Max detections (`max_det`)**: Configurable `[1, 1000]` (adapter default `300` if unset)
- **Batch size**: `1` (requests `> 1` reported in `unsupported_detection_options` and clamped to `1`)
- **Sampling**: `fixed_fps` @ `2.0 FPS` default (`all_frames`, `adaptive_fps`, `legacy_interval` supported)

---

## 5. Detection Coverage Diagnostics & Evaluation Usage

- **Coverage report artifact**: Generated automatically in `data/processed/{survey_id}/detections/detection_coverage_report.json`, embedded in `processing_report.json`, and accessible via `GET /api/v1/surveys/{survey_id}/detections` (`coverage_report`) or `GET /api/v1/surveys/{survey_id}/detection-coverage`.
- **Offline evaluation utility usage**:
  ```python
  from backend.app.engines.detection.evaluator import (
      evaluate_frame_detections,
      load_detections_jsonl,
      load_yolo_annotations_dir,
  )

  preds = load_detections_jsonl("data/processed/<survey_id>/detections/session_001_detections.jsonl")
  gts = load_yolo_annotations_dir("path/to/yolo_labels", frame_dimensions=(3840, 2160))
  metrics = evaluate_frame_detections(preds, gts, iou_threshold=0.50, dataset_label="field_val_v1", real_accuracy_measured=True)
  ```

---

## 6. Files Modified

- `backend/app/core/config.py`
- `backend/app/schemas/pipeline.py`
- `backend/app/engines/models/adapters.py`
- `backend/app/engines/detection/pole_detector.py`
- `backend/app/engines/detection/coverage.py` (added)
- `backend/app/engines/detection/evaluator.py` (added)
- `backend/app/services/pipeline_orchestrator.py`
- `backend/app/api/pipeline.py`
- `tests/unit/test_phase3a_detection_baseline.py` (added)
- `docs/final_development/phase_03a_detection_baseline.md` (added)
- `docs/final_development/requirements_gap_analysis.md` (updated)

---

## 7. Tests Executed and Actual Results

1. **Phase 3A, CV, Model, and Phase 2 Unit Tests**:
   ```
   .venv\Scripts\python.exe -m pytest tests\unit\test_phase3a_detection_baseline.py tests\unit\test_cv_and_geolocation.py tests\unit\test_models_and_exports.py tests\unit\test_phase2a_input_and_sequence_validation.py tests\unit\test_phase2b_master_merging.py tests\unit\test_phase2c_frame_synchronization.py -v
   ```
   - **Result:** `28 passed in 5.34s` (`4/4` Phase 3A, `7/7` CV/geolocation, `3/3` models/exports, `14/14` Phase 2A/2B/2C).

2. **API & Pipeline Integration Regression Tests**:
   ```
   .venv\Scripts\python.exe -m pytest tests\integration\test_pipeline_and_api.py tests\integration\test_new_endpoints_and_security.py -v
   ```
   - **Result:** `6 passed, 1 warning in 52.52s` (`4/4` `test_pipeline_and_api.py`, `2/2` `test_new_endpoints_and_security.py`).

---

## 8. Remaining Limitations & Real-World Accuracy Validation Requirements

- **Real accuracy unmeasured**: No manually annotated real DJI survey validation dataset is present in this environment (`real_accuracy_measured: False`). Frame-level precision/recall/F1 and pole recall vs `target_sampling_fps` (e.g., 2 / 3 / 5 FPS) and `imgsz` (`960` / `1280`) must be benchmarked against real annotated survey footage on the testing laptop.
- **No adaptive sampling or tiled high-res recovery yet**: Adaptive sampling and tiled recovery for small/distant poles remain deferred to Phase 3B.
- **Batch inference = 1**: Ultralytics detection runs one frame at a time; batched GPU inference is not yet implemented.

---

## 9. Readiness for Phase 3B

**Ready for Phase 3B (Adaptive Sampling, High-Resolution Recovery, and Detection Recall Benchmarking).**  
RT-DETR no longer suffers from YOLO-style IoU NMS suppression on overlapping poles, effective configuration & unsupported options are persisted per job, bounding box rejection and provenance are audited, and baseline coverage + offline 1-to-1 evaluation utilities are in place.
