# Phase 6 — Intelligent Image Degradation Assessment, Adaptive Enhancement and Classification Benchmarking

> **Status:** Implemented & verified on Phase 6 unit suite (`7/7`), full unit suite (`110/110`), and full integration suite (`8/8`). Real labeled field-footage classification benchmarking (`11kv_pole` vs `33kv_pole`) remains pending on the testing laptop.  
> **Prerequisites:** Phase 0 through Phase 5C completed and verified.

## 1. Existing Classification Image Quality Problems

Drone-captured cropped electrical pole images fed into `HierarchicalConvNeXtFull` (`384x768`, `RGB`, ImageNet mean/std normalization) can exhibit motion blur, low crop resolution, underexposure/shadowing, overexposure/clipping, low contrast, sensor noise, or JPEG compression blockiness—potentially degrading fine-grained recognition (especially `11kv_pole` vs `33kv_pole`).

## 2. Actual Implementation Limitations Identified

1. `pole_classifier.py` passed `classification_view.image_path` directly to inference with no degradation diagnosis or pre-classification safety pipeline.
2. Phase 5A (`full_view_selector.py`) measured sharpness and basic exposure/contrast for frame selection, but lacked noise sigma estimation on smooth regions, compression blockiness estimation, explicit multi-label degradation taxonomy, classical adaptive enhancements, SSIM/MAD/halo structural safeguards, and paired Experiment A/B/C benchmarking.
3. Original crop API `get_asset_evidence_image` (`backend/app/api/pipeline.py`) did not yet expose `enhanced_view` for audit inspection.

## 3. Image Degradation Assessment Methodology (`image_quality.py`)

- Reuses Phase 5A `assess_crop_image_metrics()` cleanly without duplication (Laplacian variance, noise-spike guard, Tenengrad energy, luminance, P95-P5 contrast span, dark/bright clipping, heuristic upper-structure contrast/gradient scores).
- Adds smooth-region MAD noise estimation (`_estimate_smooth_region_noise_sigma`) excluding high-gradient hardware edges, 8x8 JPEG compression boundary blockiness ratio (`_estimate_compression_blockiness`), local patch contrast (`_estimate_local_contrast`), contrast-normalized blur assessment (preventing crisp dark images from being mislabeled blurry), median/std luminance, and explicit distinction of native source resolution vs classifier preprocessing resize.

## 4. Supported Quality Categories

Multi-label output across: `good_quality`, `low_contrast`, `underexposed`, `overexposed`, `noisy`, `mild_blur`, `severe_blur`, `low_resolution`, `compression_degraded`, `multiple_degradations`, and `invalid_image`. All thresholds carry `calibration_status = "experimental_initial_defaults"`.

## 5. Adaptive Enhancement Decision Logic & Techniques (`adaptive_enhancer.py`)

- **`good_quality`**: Bypassed (`enhancement_not_required`); original evidence untouched.
- **`severe_blur`**: Never runs aggressive sharpening or generative restoration; inspects eligible Phase 5A alternative full-view observations (`alternative_observation_preferred`) or retains original and sets `requires_image_quality_review`.
- **`noisy` / `compression_degraded`**: Conservative edge-preserving denoising (`bilateralFilter` in `balanced`; light NLM in `quality_priority`; skipped in `fast`).
- **`underexposed` / `overexposed`**: Bounded ratio-preserving adaptive gamma (`[0.65, 1.55]`), preserving color balance and noting clipped highlights cannot be synthesized.
- **`low_contrast`**: LAB luminance-channel CLAHE (`clip_limit=2.0`, `tile_grid_size=8`, blended at `0.70`).
- **`mild_blur`**: Noise-aware unsharp masking with flat-region damping and pixel overshoot clamp (`max_delta=36.0`).
- **`low_resolution`**: Preserves native resolution without adding synthetic upscaling.
- Operation sequence bounded cleanly by `max_operations` (`2` fast, `3` balanced, `4` quality_priority).

## 6. Processing Profiles & Experimental Configuration (`enhancement_config.py`)

Supports `disabled` (conservative default preserving prior behavior), `fast`, `balanced`, and `quality_priority` configured via `config.py`, `schemas/pipeline.py`, and `api/pipeline.py`.

## 7. Structural Preservation Safeguards & Original-vs-Enhanced Validation (`enhancement_validator.py`)

Every enhanced candidate passes through `validate_enhanced_candidate()`:
- Exact shape/aspect preservation (`enhanced.shape == original.shape`).
- Luminance SSIM (`>= 0.72`), mean-centered structural MAD (`<= 38.0`), luminance shift limits, cross-channel color drift (`<= 16.0`), noise delta guard (`<= +6.0`), clipping delta (`<= +0.08`), luminance-normalized gradient ratio (`0.65 .. 2.25`), and verified improvement in the targeted degradation.
- Explicit outcome tracking: `enhancement_not_required`, `enhancement_accepted`, `enhancement_rejected`, `alternative_observation_preferred`, `enhancement_failed`, `insufficient_image_quality`, `requires_image_quality_review`.

## 8. Alternative Observation Handling, Original Preservation & Policies

- Evaluates eligible full-view alternatives strictly from the same physical asset (excluding top-view-only compact candidates), recommending improvements without silently overwriting canonical `full_view.jpg`.
- Canonical `full_view.jpg` is NEVER overwritten. `enhanced_view.jpg` is omitted for `good_quality` crops and exposed internally via `GET /assets/{id}/images/enhanced_view`.
- Classification policies: `original_only` (default), `enhanced_if_accepted`, and `benchmark_original_and_enhanced`. Optional material classification (`pole_material`) strictly uses original unenhanced imagery by default.

## 9. Pipeline Integration & CPU Considerations

- Integrated cleanly between Phase 5A/5C preparation and `classify_physical_pole` in `pipeline_orchestrator.py` with per-asset exception isolation (`enhancement_failed` fallback without aborting surveys), cooperative cancellation checks, zero heavy new dependencies, and timed assessment/enhancement/validation overhead metrics.

## 10. Offline Benchmarking & Evaluation (`enhancement_evaluator.py`, `scripts/evaluate_image_enhancement.py`)

- Paired **Experiment A** (original), **Experiment B** (always enhanced when planned), and **Experiment C** (enhanced with validator fallback to original) using identical sample lists, class labels, and model checkpoints.
- Computes Accuracy, Macro P/R/F1, Weighted F1, per-class metrics, confusion matrix (`11kv_pole` vs `33kv_pole` focus), prediction transitions (`correct_to_incorrect`, `incorrect_to_correct`, `unchanged_*`), confidence delta, acceptance rate, and duration overhead; reports `classification_available: False` cleanly if weights or labels are unavailable.

## 11. Artifacts, Files Created & Modified

- **Created:**
  - `backend/app/engines/enhancement/__init__.py`
  - `backend/app/engines/enhancement/enhancement_config.py`
  - `backend/app/engines/enhancement/image_quality.py`
  - `backend/app/engines/enhancement/adaptive_enhancer.py`
  - `backend/app/engines/enhancement/enhancement_validator.py`
  - `backend/app/engines/enhancement/enhancement_evaluator.py`
  - `scripts/evaluate_image_enhancement.py`
  - `tests/unit/test_phase6_image_enhancement.py`
  - `docs/final_development/image_enhancement_guide.md`
  - `docs/final_development/phase_06_image_enhancement.md`
- **Modified:**
  - `backend/app/core/config.py`, `backend/app/schemas/pipeline.py`, `backend/app/api/pipeline.py`, `backend/app/services/pipeline_orchestrator.py`, `docs/final_development/requirements_gap_analysis.md`.
- **Run Artifacts Generated:** `image_enhancement_report.json`, `image_enhancement_decisions.jsonl`, `image_quality_summary.csv`, `enhanced_view.jpg`, `enhancement_metadata.json`, plus benchmark outputs (`enhancement_benchmark.json`, `enhancement_benchmark_summary.csv`, `classification_comparison.csv`, `per_class_comparison.csv`, `prediction_changes.csv`).

## 12. Tests Executed & Actual Results

- `tests/unit/test_phase6_image_enhancement.py`: **7 passed in 3.61s**.
- `tests/unit`: **110 passed in 96.57s**.
- `tests/integration`: **8 passed in 69.03s**.

## 13. Remaining Limitations, Real-World Validation & Readiness for Phase 7

- Synthetic tests and classical experimental thresholds (`mild_blur_laplacian=95`, `clahe_clip_limit=2.0`, etc.) do not verify classification accuracy improvement on field drone imagery.
- Before enabling `enhanced_if_accepted` in production, execute `scripts/evaluate_image_enhancement.py --evaluate-classification` against a labeled real DJI survey crop dataset to verify Experiment C improves `11kv_pole` / `33kv_pole` F1 without regressions.
- Enhancement artifacts, `classification_view.jpg`, and quality metadata are cleanly preserved and ready for Phase 7 classification refinements (multi-observation voting / HT-LT extensibility / calibration).
