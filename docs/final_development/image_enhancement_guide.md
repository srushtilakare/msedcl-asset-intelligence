# Image Enhancement & Benchmarking Guide

> **Scope:** Phase 6 adaptive degradation assessment, conservative classical image enhancement, structural preservation safeguards, and offline paired benchmarking (`Experiments A / B / C`).

## 1. Why Image Enhancement Is Needed

Electrical pole classification uses cropped full-pole images (`HierarchicalConvNeXtFull`, predicting `11kv_pole`, `33kv_pole`, `dtc`, `lt_pole`). Crops extracted from aerial drone videos can suffer from motion blur, low resolution, low contrast, shadows/underexposure, overexposure, sensor noise, or compression blocking, which can obscure insulators, crossarms, or conductor hardware critical to distinguishing 11 kV vs 33 kV poles.

## 2. Supported Degradation Categories

The assessment engine (`backend/app/engines/enhancement/image_quality.py`) assigns multi-label categories using **experimental initial thresholds**:

- `good_quality`: Passes experimental sharpness, exposure, contrast, noise, resolution, and blockiness checks; enhancement is skipped.
- `mild_blur` / `severe_blur`: Based on contrast-normalized Laplacian variance and Tenengrad gradient energy.
- `low_resolution`: Below minimum source crop dimensions (`32 x 64` default).
- `underexposed` / `overexposed`: Mean luminance or clipped shadow/highlight proportions outside thresholds.
- `low_contrast`: P95–P5 luminance spread or local patch contrast below threshold.
- `noisy`: Smooth-region high-frequency noise sigma (`noise_sigma_est`) estimated strictly over low-gradient pixels so real pole hardware edges are not mistaken for sensor noise.
- `compression_degraded`: Conservative 8x8 block-boundary gradient step ratio alongside weak interior detail.
- `multiple_degradations`: Two or more specific degradation categories present.
- `invalid_image`: Missing, empty, or corrupted crop.

> **Important:** Categories and quality scores are experimental technical indicators and **never** field-validated accuracy predictions.

## 3. Adaptive Enhancement Decision Logic & Techniques

`backend/app/engines/enhancement/adaptive_enhancer.py` uses classical CPU-compatible OpenCV/NumPy routines only (no GAN/diffusion models):

- **`good_quality`**: Skips enhancement (`enhancement_not_required`) and leaves classification untouched.
- **`severe_blur`**: Refuses forced restoration; evaluates eligible full-view alternative candidates from the same physical asset (`alternative_observation_preferred`) or retains original and sets `requires_image_quality_review`.
- **`noisy` / `compression_degraded`**: Applies conservative edge-preserving denoising (`bilateral` in `balanced`; light NLM in `quality_priority`; skipped in `fast`).
- **`underexposed` / `overexposed`**: Applies bounded ratio-preserving adaptive gamma (`0.65`–`1.55`), explicitly noting clipped highlights cannot be synthesized.
- **`low_contrast`**: Applies LAB luminance-channel CLAHE (`clip_limit=2.0`, `tile_grid_size=8`) blended smoothly with the original (`blend=0.70`).
- **`mild_blur`**: Applies noise-aware unsharp masking with flat-region damping and pixel overshoot clamping (`max_delta=36.0`).
- **`low_resolution`**: Preserves native resolution without adding synthetic upscaling; downstream classifier preprocessing handles final tensor resizing.
- **Operation cap**: Enforces `max_operations` (`2` in `fast`, `3` in `balanced`, `4` in `quality_priority`).

## 4. Processing Profiles & Classification Input Policies

| Profile | Behavior |
|---|---|
| `disabled` (default) | Preserves pre-Phase-6 classification behavior exactly; zero enhancement files created. |
| `fast` | Assessment + bounded gamma / CLAHE / sharpening (`max_operations <= 2`); skips denoising and alternatives. |
| `balanced` | Assessment + bilateral denoising + bounded gamma/CLAHE/sharpening + alternative evaluation. |
| `quality_priority` | Extended sequence (`max_operations <= 4`), light NLM denoising, and alternative evaluation. |

| Classification Input Policy | Production Prediction Input | Notes |
|---|---|---|
| `original_only` (default) | Original canonical `full_view.jpg` | Accepted `enhanced_view.jpg` stored internally only until field validation confirms accuracy gains. |
| `enhanced_if_accepted` | Accepted `enhanced_view.jpg` | `full_view.jpg` still preserved byte-intact; falls back to original on rejection. |
| `benchmark_original_and_enhanced` | Original `full_view.jpg` (primary) + enhanced probe | Records paired `original` vs `enhanced` predictions in `enhancement_metadata.json` without overriding predictions by confidence alone. |

## 5. Structural Preservation Safeguards & Original Image Preservation

Every enhanced candidate passes through `validate_enhanced_candidate()`:
- Exact image dimensions & aspect ratio match (`enhanced.shape == original.shape`).
- Luminance SSIM (`>= 0.72`), mean-centered structural MAD (`<= 38.0`), luminance shift (`<= 45.0` or `<= 80.0` when gamma ran), cross-channel color drift (`<= 16.0`), noise amplification guard (`<= +6.0`), clipping increase (`<= +0.08`), contrast-normalized gradient bounds (`0.65 .. 2.25`), and proof that targeted degradation improved.
- Canonical `full_view.jpg` is **never** modified. Optional `pole_material` inference always uses original unenhanced imagery by default.

## 6. Inspecting Enhancement Results

For runs with enhancement enabled (`assets/<asset_code>/` and `assets/` root):
- `assets/<asset_code>/enhancement_metadata.json`: Degradation diagnosis, operations applied, SSIM/MAD metrics, outcome, and review status.
- `assets/<asset_code>/enhanced_view.jpg`: Retained only when enhancement succeeded (inspectable via `GET /api/v1/assets/{asset_id}/images/enhanced_view`).
- `assets/image_enhancement_report.json`, `assets/image_enhancement_decisions.jsonl`, `assets/image_quality_summary.csv`: Survey-level distributions, acceptance rate, timing, and review summary.

## 7. Preparing a Labeled Evaluation Dataset & Running Offline Benchmarking

Organize cropped full-pole images under class folders matching the 4 classifier labels:

```text
labeled_poles/
  11kv_pole/
    pole_a.jpg
  33kv_pole/
    pole_b.jpg
  dtc/
    dtc_c.jpg
  lt_pole/
    lt_d.jpg
```

Run the CLI tool without starting the API server:

```powershell
# Quality & enhancement metrics across a class-wise labeled folder (no classifier weights required)
.\.venv\Scripts\python.exe scripts/evaluate_image_enhancement.py `
  --dataset-dir path\to\labeled_poles `
  --output-dir data\outputs\enh_bench `
  --profile balanced `
  --sample-limit 100

# Full Experiment A/B/C comparison using the existing electrical pole classifier checkpoint
.\.venv\Scripts\python.exe scripts/evaluate_image_enhancement.py `
  --dataset-dir path\to\labeled_poles `
  --output-dir data\outputs\enh_bench_cls `
  --profile balanced `
  --evaluate-classification `
  --models-config configs\models.yaml `
  --device cpu
```

> **Interpreting Results & Limitations:** Evaluate **Experiment C** (`enhanced with validator fallback to original`) alongside **Experiment A** (`original`), paying specific attention to `11kv_pole` vs `33kv_pole` confusion and `correct_to_incorrect` regressions. Never use higher softmax confidence or synthetic degradation performance as proof of real field classification improvement.
