# Phase 1 Report — Electrical Pole Detection Reliability and Confidence Optimization

> **Scope & Accuracy Note**: All threshold defaults implemented in this phase (`0.50` inference/acceptance, `0.70` strong tier, `0.25` recovery collection, `0.35` existing-track support) are **experimental starting defaults**, not validated production thresholds. No manual field ground-truth labels exist yet in the local dataset; therefore frame-level precision, recall, and F1-score are **not** fabricated. Cached Itwara replay cannot measure poles that were never detected (`< 0.25` in the original run).

---

## 1. Previous vs. Updated Runtime Settings

| Setting | Previous Default | Updated Experimental Default | Purpose |
|---|---|---|---|
| Normal inference / acceptance threshold (`detection_confidence_threshold`) | `0.60` | **`0.50`** | Supervisor-recommended normal inference/acceptance cutoff |
| Strong candidate threshold (`detection_strong_confidence_threshold`) | *(not separated)* | **`0.70`** | Separates strong `>= 0.70` candidates from moderate `[0.50, 0.70)` candidates |
| Raw collection / recovery floor (`detection_candidate_collection_threshold`) | `0.25` | **`0.25`** | Lower bound for `two_stage_collect` and targeted recovery |
| Existing track support minimum (`tracker_low_conf_threshold`) | `0.35` | **`0.35`** | Sub-`0.50` support for established tracks with spatial/IoU evidence |
| Low-confidence new tracks (`tracker_allow_low_confidence_new_tracks`) | `false` | **`false`** | Prevents unmatched sub-`0.50` candidates from creating independent assets |
| Verification normal confidence (`verification_min_det_confidence`) | `0.60` | **`0.50`** | Aligns temporal/geometric verification with normal `0.50` acceptance |
| Filtering strategy (`detection_filtering_mode`) | `two_stage_collect` | **`two_stage_collect`** *(Strategy B)* | Strategy A (`strict_inference`) also selectable cleanly |

Synchronized across:
- [`.env`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/.env) (`DETECTION_CONFIDENCE_THRESHOLD=0.50`, `DETECTION_STRONG_CONFIDENCE_THRESHOLD=0.70`, `TRACKER_HIGH_CONF_THRESHOLD=0.50`, `VERIFICATION_MIN_DET_CONFIDENCE=0.50`)
- [`configs/models.yaml`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/configs/models.yaml)
- [`backend/app/core/config.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/core/config.py)
- [`backend/app/schemas/pipeline.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/schemas/pipeline.py)
- [`backend/app/api/pipeline.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/api/pipeline.py) (`/api/v1/settings` & job submission)
- [`frontend/types/index.ts`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/types/index.ts) & [`frontend/components/processing/ProcessingConfigPanel.tsx`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/components/processing/ProcessingConfigPanel.tsx)

---

## 2. Actual Inference, Acceptance & Multi-Tier Logic

### Strategy A vs. Strategy B
- **Strategy A (`strict_inference`)**: `UltralyticsDetectorAdapter.detect(...)` executes RT-DETR with `conf=0.50` (`acceptance_threshold`). Sub-`0.50` boxes are dropped inside Ultralytics inference and are honestly reported as unavailable from primary inference (`sub_acceptance_candidates_available_from_primary = False`).
- **Strategy B (`two_stage_collect`, Default)**: RT-DETR executes with `conf=0.25` (`candidate_collection_threshold`), while downstream acceptance enforces `0.50` (`acceptance_confidence_threshold`) and `0.35` (`existing_track_support_threshold`). Both `model_inference_confidence_threshold` and `acceptance_confidence_threshold` are explicitly persisted in `job.config_json` and `detection_coverage_report.json`.

### Multi-Level Confidence Tiers (`classify_detection_confidence_tier`)
Implemented in [`pole_detector.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/detection/pole_detector.py), [`asset_associator.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/tracking/asset_associator.py), and [`candidate_verifier.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/tracking/candidate_verifier.py):

1. **Strong Candidates (`>= 0.70`)**: Eligible for normal tracking (`strong_candidate`); still evaluated by candidate verification and never auto-labeled `manually_confirmed_pole`.
2. **Moderate Candidates (`0.50 <= conf < 0.70`)**: Preserved for normal tracking (`moderate_candidate`) and never rejected solely for `< 0.70`. Multi-frame supported consistent poles qualify as `supported_pole_candidate`; uncertain single-observation moderate poles remain preserved as `requires_pole_verification`.
3. **Weak Candidates (`0.25 <= conf < 0.50`)**: Collected only in `two_stage_collect` / recovery passes; `[0.35, 0.50)` may attach to established tracks (`low_conf_recovery`) when IoU/spatial association gates pass, while `[0.25, 0.35)` stays in recovery/rejected diagnostics. Never initializes standalone normal assets when `tracker_allow_low_confidence_new_tracks=false`, and classification confidence cannot override failed detection acceptance.
4. **Below `0.25`**: Ignored by default.

### Temporal Verification Enhancements (`candidate_verifier.py`)
`verify_physical_pole_candidate` now deduplicates overlapping same-frame boxes when computing `independent_temporal_observations`, reports `max_det_confidence`, `median_det_confidence`, `mean_det_confidence`, `min_det_confidence`, `observations_ge_0_50`, `observations_ge_0_70`, inter-observation elapsed gaps (`max_inter_observation_gap_ms`, `median_inter_observation_gap_ms`), `mean_association_score`, and multi-frame crop `appearance_consistency` via `compute_crop_pair_similarity`.

---

## 3. Small, Distant & Partially Visible Pole Recovery Strategy

Updated [`adaptive_recovery.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/detection/adaptive_recovery.py) and [`selective_inference.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/detection/selective_inference.py) while keeping expensive full-frame tiling disabled by default:
- Retains existing triggers for `small_or_distant_pole` (`area_ratio < 0.004` or `< 32x64px`), `partial_pole_boundary`, `low_confidence_detection`, `failed_primary_inference`, and `empty_detection_interval` / `bounded_exploration_zero_det` (does not depend solely on initial detections).
- Added deterministic triggers for **`moderate_confidence_detection`** (`[0.50, 0.70)` — attaches `priority_boxes` for targeted tile selection) and **`fragmented_or_short_duration_detection` / `isolated_or_fragmented_pole`** (single detected frame surrounded by empty sampled frames).
- Secondary high-resolution (`640`, `960`, `1280`) and overlapping SAHI tile detections (`1280x1280`, `20%` overlap) map cleanly back to original coordinates (`map_tile_box_to_original_frame`) and apply identical reconciliation + acceptance policies (`reconcile_same_frame_detections`).

---

## 4. Cached Itwara Threshold Evaluation (`4b560ab0-1021-4b5a-b9d4-60ba6732e6dd`)

Executed non-destructively via [`replay_asset_association.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/scripts/replay_asset_association.py) across `0.35–0.75` (`raw=578` cached detections with original collection floor `0.25`; breakdown in cache: `213` strong `>=0.70`, `126` moderate `0.50..0.70`, `239` weak `0.25..0.50`). Outputs written to `data/processed/4b560ab0-1021-4b5a-b9d4-60ba6732e6dd/reports/replay_experiments/`.

| Threshold | Raw Dets | Accepted (`>=T`) | Filtered (`<T`) | Strong (`>=0.70`) | Accepted Moderate (`[max(T,0.50),0.70)`) | Track Support (`<T`) | Proposed Assets | Suspicious Non-Pole (`suspected_false_positive`) | Potentially Missed Poles (Heuristic) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.35` | 578 | 458 | 120 | 213 | 126 | 0 | 87 | 6 | 33 |
| `0.45` | 578 | 370 | 208 | 213 | 126 | 15 | 74 | 2 | 48 |
| **`0.50`** | **578** | **339** | **239** | **213** | **126** | **21** | **70** | **1** | **52** |
| `0.55` | 578 | 297 | 281 | 213 | 84 | 28 | 57 | 1 | 66 |
| `0.60` | 578 | 271 | 307 | 213 | 58 | 32 | 54 | 1 | 67 |
| `0.65` | 578 | 240 | 338 | 213 | 27 | 37 | 50 | 0 | 72 |
| `0.70` | 578 | 213 | 365 | 213 | 0 | 30 | 42 | 0 | 80 |
| `0.75` | 578 | 190 | 388 | 190 | 0 | 35 | 38 | 0 | 86 |

**Key Trade-Offs Observed**:
- Moving from `0.60` to **`0.50`** recovers **`+68` accepted detections** (`271 -> 339`, capturing all `126` cached moderate candidates) and **`+16` proposed physical assets** (`54 -> 70`), reducing heuristic potentially missed poles (`67 -> 52`) while keeping heuristic `suspected_false_positive` at `1` (`38` `supported_pole_candidate`, `31` `requires_pole_verification`, `1` `suspected_false_positive`).
- **`0.70`** cuts proposed assets down to `42` (`pot_missed=80`), confirming why `0.70` is suited as a *strong-tier confidence tag*, not the normal acceptance gate.
- **Limitation**: Exact physical recall, false-positive rate, and genuine-vs-noise ratio require manual labeling of [`ground_truth_annotation_template.csv`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/data/processed/4b560ab0-1021-4b5a-b9d4-60ba6732e6dd/reports/replay_experiments/ground_truth_annotation_template.csv) using [`threshold_comparison_contact_sheet.html`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/data/processed/4b560ab0-1021-4b5a-b9d4-60ba6732e6dd/reports/replay_experiments/threshold_comparison_contact_sheet.html) and re-running with `--gt-file`.

---

## 5. Controlled 6-Frame Real-Footage Benchmark & Processing Cost Comparison

Executed via [`run_phase1_controlled_benchmark.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/scripts/run_phase1_controlled_benchmark.py) using local `models/detection/RT-detr-best.pt` on CPU across 6 extracted 4K (`3840x2160`) frames from `data/raw/Itwara/` (without running the full survey). Results saved to [`benchmark_results.json`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/experiments/phase1_benchmark/benchmark_results.json) and editable template [`benchmark_labels_template.csv`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/experiments/phase1_benchmark/benchmark_labels_template.csv).

| Configuration | Resolution (`imgsz`) | Filtering Mode | Model `conf` | Total Wall Time | Mean Latency | Collected | Accepted (`>=0.50`) | Strong (`>=0.70`) | Moderate (`0.50..0.70`) | Weak Support (`0.25..0.50`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `strategyA_strict_640` | 640 | `strict_inference` | 0.50 | 17.46 s | 2,909.8 ms/f | 3 | 3 | 1 | 2 | 0 |
| `strategyA_strict_960` | 960 | `strict_inference` | 0.50 | 31.84 s | 5,306.0 ms/f | 5 | 5 | 2 | 3 | 0 |
| `strategyA_strict_1280` | 1280 | `strict_inference` | 0.50 | 76.87 s | 12,812.0 ms/f | 9 | 9 | 3 | 6 | 0 |
| `strategyB_twostage_1280` | 1280 | `two_stage_collect` | 0.25 | 66.70 s | 11,117.0 ms/f | 10 | 9 | 3 | 6 | 1 |
| `targeted_sahi_tiled` *(2 frames, 6 of 8 1280x1280 tiles/frame)* | 1280 tiles | `two_stage_collect` | 0.25 | 122.78 s | 61,389.5 ms/f | 8 reconciled | 5 | 1 | 4 | 3 |

**Measured Observations**:
- `1280px` detected **3x more `>= 0.50` candidates** than `640px` (`9` vs `3`) on 4K footage (`~11–12.8 s/frame` CPU vs `~2.9 s/frame`).
- Targeted SAHI tiling on `distant_small_pole` (`f621` of `0327_D.MP4`) recovered **`4` reconciled detections `>= 0.50`** (`0.8256, 0.6862, 0.6253, 0.5613`) with `1` overlapping seam duplicate suppressed, compared to `2` detections (`0.8010, 0.5313`) in full-frame `1280`.
- On `zero_det_coverage_frame` (`f31` of `0279_D.MP4`, `0` full-frame detections at `640/960/1280`), targeted tiling recovered **`1` candidate `>= 0.50` (`0.5469`)** and **`3` weak support candidates (`0.4396, 0.3914, 0.3886`)**. Because tiling takes **`~61.4 s/frame`** on CPU, keeping tiling targeted rather than running on every frame is essential.

---

## 6. High-Confidence Suspicious Candidates & Hard-Negative Readiness

- At `0.50` acceptance on `4b560ab0`, **`POLE-0069`** (original `POLE-0174`, `det=0.6469`, `cls=33kv_pole 0.3861`, `suspicion_score=0.83`, `possible_rooftop_pipe_or_cable_heuristic`) remains the single flagged high/moderate-confidence suspicious object (`false_positive_candidates.jsonl`).
- Staged safely via `scripts/prepare_hard_negative_dataset.py` into `experiments/hard_negative_mining/`: `candidate_negatives = 1`, `confirmed_negatives = 0`, `frames_preserved = 1`. Unreviewed heuristic suspicions remain separated from `confirmed_negatives/<category>/` until human confirmation.

---

## 7. Automated Test Results (Verified After Final Edit)

- **Full Backend Regression Suite** (`.venv\Scripts\python.exe -m pytest tests\unit tests\integration -q`):
  - **`151 passed in 127.39s (0:02:07)`** (`0 failed, 0 skipped`), including all new tests in [`test_phase1_detection_reliability.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/tests/unit/test_phase1_detection_reliability.py), updated defaults in [`test_runtime_detection_and_deduplication_e2e.py`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/tests/integration/test_runtime_detection_and_deduplication_e2e.py), existing `video_srt` tests, and `geotagged_images` tests.
- **Frontend Verification** (in `frontend/`):
  - `npx.cmd tsc --noEmit` -> exit `0`
  - `npm.cmd run lint` -> exit `0` (`0` errors, `10` pre-existing `<img>` warnings)
  - `node --test tests\frontend.test.mjs` -> **`6/6` passed**

---

## 8. Recommended Configuration for Next Controlled Real-Footage Test

- **Input Resolution**: `1280px` (`detection_image_size = 1280`) for 4K (`3840x2160`) drone surveys (or `960px` only if faster CPU turnaround is prioritized over distant-pole recall).
- **Filtering Strategy**:
  - Use **Strategy B (`two_stage_collect`)** with normal acceptance `0.50`, strong threshold `0.70`, track support `0.35`, collection floor `0.25`, `tracker_allow_low_confidence_new_tracks = false`, `accuracy_profile = "balanced"`.
  - Use **Strategy A (`strict_inference`)** with `conf=0.50` when validating strict single-threshold inference against labeled footage.
- **Targeted Recovery**: Enable `adaptive_recovery_enabled = true` and `tiled_inference_enabled = true` ONLY with bounded budgets (e.g., `secondary_max_frames = 10–15`, `secondary_max_tiles_per_frame = 6`, `tile_width = 1280`, `tile_height = 1280`) on a short 1–2 clip controlled test before full-survey execution.

---

## 9. Exact Startup & Testing Instructions (Windows PowerShell)

```powershell
# Terminal 1 — Start Backend API
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Start Frontend UI
Set-Location frontend
npm.cmd run dev
```

1. Open `http://localhost:3000`, hard-refresh (`Ctrl+Shift+R`), and verify **Processing Config** shows **Detection Confidence Threshold = `0.50`**, **Strong Tier Min = `0.70`**, **Filtering Mode = Strategy B (`two_stage_collect`)**, **Existing Track Support Min = `0.35`**.
2. Inspect [`threshold_comparison_contact_sheet.html`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/data/processed/4b560ab0-1021-4b5a-b9d4-60ba6732e6dd/reports/replay_experiments/threshold_comparison_contact_sheet.html) and annotate [`ground_truth_annotation_template.csv`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/data/processed/4b560ab0-1021-4b5a-b9d4-60ba6732e6dd/reports/replay_experiments/ground_truth_annotation_template.csv) or [`benchmark_labels_template.csv`](file:///C:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/experiments/phase1_benchmark/benchmark_labels_template.csv) to compute verified precision/recall/F1 without full-folder re-inference.
3. Wait for explicit approval before triggering full-survey re-processing on Itwara.
