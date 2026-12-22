# Priority 02 — Phase 3: Automatic Pole Endpoint Detection and Reliable Height Estimation

**Status**: Benchmark & Quality Upgrades Complete (`42/42` manual baseline benchmarked across `10` deduplicated physical poles)  
**Calibration & Ground Truth**: Camera calibration remains `approximate_from_35mm_equiv`; field ground truth remains `PENDING_FIELD_GROUND_TRUTH` (all height error metrics below are **proxy** errors relative to manual-endpoint geometry, **not** physical real-world accuracy).

---

## 1. Phase 3.1 — Detailed Audit of Completed Manual Annotations & Evaluation Leakage

Following completion of all **42/42 manual endpoint annotations** across the 14 selected M3T asset records (`ZP Quarter 2`, `zp`, `last6`), we performed a forensic audit across the updated Phase 2 CSV/HTML reports:

### 1.1 Baseline (`hough_v1`) vs Manual Endpoints Across 42 Observations
- **Top endpoint error (`hough_v1`)**: Mean **`32.98 px`**, Median **`20.94 px`**, Max **`175.05 px`** (`POLE-0036_obs1_gf2803`). Normalized error: Mean **`10.83%`** of manual shaft length.
- **Base endpoint error (`hough_v1`)**: Mean **`49.96 px`**, Median **`24.02 px`**, Max **`252.49 px`** (`POLE-0036_obs3_gf2818`). Normalized error: Mean **`17.62%`**.
- **Root cause of `hough_v1` errors**: `energy_thresh = max(18, percentile(row_core_energy, 35))` fired on textured grass/trees/sky in the padded ROI margins, causing the bounding run to stretch to `[y1 - 3%, y2 + 3%]` (`continuity ≈ 1.10`) on most observations and pick the empty center gap between dual legs on H-frame DTC poles (`last6/POLE-0002`: `174.4 px` base error).
- **Proxy height error (`hough_v1`)**: MAE **`1.066 m`**, RMSE **`1.641 m`**, Bias **`+0.910 m`** across `38/42` (`90.5%`) geometrically valid height solves (`4` failed in `last6`).

### 1.2 Manual Method B vs Method D & Large Ray Skew Findings
- Under manual annotations (`height_method_comparison.csv`), Method B measured **14/14** assets (`5.698 m – 10.031 m` vertical height); Method D (`>= 5 m` baseline, `>= 8°` convergence) measured **8/14** (`5.079 m – 8.635 m` vertical `dz`).
- Comparable manual B vs D differences:
  - Within `1.0 m` on **7/8** multi-view poles (`zp/POLE-0010`: `-0.019 m`, `ZP Q2/POLE-0033`: `-0.171 m`, `ZP Q2/POLE-0004`: `-0.066 m`, `ZP Q2/POLE-0001`: `-0.320 m`, `ZP Q2/POLE-0015`: `-0.636 m`, `ZP Q2/POLE-0006`: `-0.701 m`, `last6/POLE-0006`: `+0.919 m`).
  - Discrepancy on `zp/POLE-0002` (`diff = +1.197 m`, `std_B = 1.009 m`): manual frames mixed two nearby poles (`obs3_gf90` vs `obs1_gf123`/`obs2_gf228`).
- **Large skew residual root cause**: `ZP Quarter 2 / POLE-0004` showed `skew = 1.21–1.38 m` on all 3 manual views — visual inspection confirms it is a **physically tilted metal RSJ pole (`~13.0°` implied tilt from plumb)** (`vertical_height_m = 5.698 m` vs `estimated_shaft_length_m = 5.863 m`). Previously `max_ray_skew_m = 2.0 m` silently admitted large skews without distinction or review flags.

### 1.3 Cross-Survey Duplicate Physical Pole Discovery & Leakage Prevention
Ground-projected ENU coordinates of manual bases plus raw source video/frame matching proved that the 14 nominal asset rows collapse to **10 unique physical poles (`PHY-01`..`PHY-10`)**:
- **`PHY-05` (`0.02 m` apart in ENU)**: `zp/POLE-0010` and `ZP Quarter 2/POLE-0033` come from the **exact same video clip** (`DJI_20261020113449_0026_S.MP4`, frames `[171, 411, 462]` vs `[179, 404, 479]`).
- **`PHY-03` (`0.49–1.45 m` apart in ENU)**: `ZP Quarter 2/POLE-0015`, `zp/POLE-0002`, `zp/POLE-0003`, and `zp/POLE-0006` all come from `DJI_20261020113257_0018_S.MP4` (e.g., `POLE-0015/gf2143` sf=`374` vs `POLE-0003/gf372` sf=`372`, 2 frames apart!).
- **Strict Split**: To prevent train/eval leakage, observations are separated **by physical pole cluster AND capture site**:
  - **Development (`Site1_Dev_ZP`)**: `PHY-01..PHY-05` & `PHY-10` (`30` observations from the `2026-10-20` flight).
  - **Held-Out Evaluation (`Site2_Eval_AgrasenHT`)**: `PHY-06..PHY-09` (`12` observations from `last6`, `2026-10-09` site `~3.8 km` away, disjoint videos/structures).
  - Deduplicated metrics (`deduplicated_10_physical_poles`, `30` observations across 1 representative track per `PHY-01..PHY-10`) are also reported separately so repeated tracks cannot inflate scores.

---

## 2. Phase 3.2 — Automatic Endpoint Detection Upgrades & SAM Audit

- **Local SAM availability audit**: Inspected `models/`, `.venv` packages, `backend/`, and `configs/`. Only RT-DETR detection (`RT-detr-best.pt`) and pole classification (`best.pt`, `best.pth`) weights exist; **no SAM weights or local SAM segmentation service are available**. Per Phase 3 restrictions, zero weights were downloaded and zero external API calls were made.
- Implemented three reproducible local CPU methods inside [`backend/app/engines/geometry/endpoint_detector.py`](file:///c:/Users/Srushti%20Lakare/Desktop/msedcl-asset-intelligence/backend/app/engines/geometry/endpoint_detector.py):
  1. `hough_v1`: Original Phase 2 baseline.
  2. `contour_v2`: Hough segment clustering (picking one cohesive leg on dual-pole H-frames) + vectorized oriented symmetric opposite-polarity paired-edge sweep around predicted camera plumb angle (`project_plumb_direction_in_pixel_space` in [`camera_models.py`](file:///c:/Users/Srushti%20Lakare/Desktop/msedcl-asset-intelligence/backend/app/engines/geometry/camera_models.py)) + shadow-tolerant LAB chroma core coherence + green foliage (`ExG`) suppression + margin clamp.
  3. `mask_v3`: Seeded GrabCut (`cv2.grabCut`, downscaled to `max_side <= 180 px` for CPU speed) initialized from `contour_v2`'s coherent core trimap, followed by horizontal cross-arm/wire corridor trimming, largest elongated connected component filtering, Huber `fitLine` axis fitting, and border/foliage occlusion checks (`top_clipped_at_image_border`, `base_possibly_occluded_by_vegetation`, `top_near_dense_vegetation`).

---

## 3. Phase 3.3 — Benchmark Evaluation Results (`endpoint_method_comparison.csv`)

All height errors below compare automatic-endpoint Method B estimates against **manual-endpoint Method B estimates (`proxy_height_mae_m`, `proxy_height_rmse_m`)** under approximate intrinsics:

| Split Scope | Method | Valid H Cov | Top Err Mean / Med (px) | Base Err Mean / Med (px) | PCK@2% Both | PCK@5% (Top / Base / Both) | PCK@10% Both | Proxy Height MAE / RMSE (m) | Mean Time (ms) |
|---|---|---|---|---|---|---|---|---|---|
| `all_42_observations` | `hough_v1` | `38/42 (90.5%)` | `32.98 / 20.94` | `49.96 / 24.02` | `0.0%` | `21.4% / 19.0% / 9.5%` | `47.6%` | `1.066 / 1.641` | `28.12` |
| `all_42_observations` | `contour_v2` | `42/42 (100%)` | `27.52 / 19.32` | **`35.99 / 17.66`** | **`4.8%`** | `31.0% / 45.2% / 19.0%` | **`50.0%`** | `0.914 / 1.482` | `97.56` |
| `all_42_observations` | `mask_v3` | `42/42 (100%)` | **`26.13 / 19.29`** | `37.29 / 23.38` | `0.0%` | **`40.5%`** `/ 35.7% / 16.7%` | `42.9%` | **`0.838 / 1.333`** | `161.58` |
| `deduplicated_10_physical_poles` (`30` obs) | `hough_v1` | `26/30 (86.7%)` | `38.39 / 25.41` | `60.75 / 59.92` | `0.0%` | `13.3% / 20.0% / 6.7%` | `36.7%` | `1.157 / 1.778` | `34.76` |
| `deduplicated_10_physical_poles` (`30` obs) | `contour_v2` | `30/30 (100%)` | `30.36 / 21.06` | `41.06 / 20.73` | **`3.3%`** | `36.7% / 43.3% / 20.0%` | **`50.0%`** | `0.873 / 1.523` | `117.01` |
| `deduplicated_10_physical_poles` (`30` obs) | `mask_v3` | `30/30 (100%)` | **`27.42 / 18.95`** | **`40.99 / 24.30`** | `0.0%` | **`50.0%`** `/ 36.7% / 20.0%` | `46.7%` | **`0.723 / 1.287`** | `180.93` |
| `site1_dev_ZP_30obs` | `hough_v1` | `30/30 (100%)` | `27.86 / 17.80` | `34.65 / 19.24` | `0.0%` | `26.7% / 26.7% / 13.3%` | `56.7%` | `1.122 / 1.780` | `16.28` |
| `site1_dev_ZP_30obs` | `contour_v2` | `30/30 (100%)` | **`25.83 / 14.53`** | **`29.63 / 11.88`** | **`6.7%`** | `26.7% / 46.7% / 20.0%` | `50.0%` | `1.036 / 1.687` | `64.32` |
| `site1_dev_ZP_30obs` | `mask_v3` | `30/30 (100%)` | `27.46 / 20.86` | `31.14 / 17.45` | `0.0%` | `30.0% / 36.7% / 10.0%` | `40.0%` | **`0.973 / 1.498`** | `125.23` |
| `site2_unseen_eval_last6_12obs` | `hough_v1` | `8/12 (66.7%)` | `45.79 / 35.91` | `88.22 / 73.53` | `0.0%` | `8.3% / 0.0% / 0.0%` | `25.0%` | `0.855 / 0.953` | `57.73` |
| `site2_unseen_eval_last6_12obs` | `contour_v2` | `12/12 (100%)` | `31.74 / 27.59` | **`51.91 / 37.98`** | `0.0%` | `41.7% / 41.7% / 16.7%` | **`50.0%`** | `0.608 / 0.753` | `180.66` |
| `site2_unseen_eval_last6_12obs` | `mask_v3` | `12/12 (100%)` | **`22.82 / 18.95`** | `52.64 / 52.03` | `0.0%` | **`66.7% / 33.3% / 33.3%`** | **`50.0%`** | **`0.499 / 0.778`** | `252.47` |

### Key Failure & Generalization Notes
- On the **unseen held-out `last6` site (`12` obs)**, `mask_v3` cut top error in half (`45.79 -> 22.82 px`), jumped top `PCK@5%` from **`8.3% -> 66.7%`**, lifted height solve coverage from **`66.7% -> 100%`**, and cut proxy height MAE to **`0.499 m`**, notably snapping cleanly onto a single vertical leg of H-frame DTC gantries (`last6/POLE-0002`).
- **Remaining severe failures (`mask_v3`)**:
  - Overhead wires / trees expanding the upper RT-DETR box well above the pole top (`POLE-0036_obs1`: top error `~135 px`).
  - Dense green scrub burying the lower pole base (`POLE-0036_obs3`: base error `~222 px`, causing `mask_v3` asset estimate `11.874 m` after MAD rejected 1 observation vs manual `8.057 m`).
  - Signboard + multi-wire clutter crossing a thin pole (`last6/POLE-0008`).
- **Sample Size Warning**: `10` deduplicated physical poles (`42` frames) is too small to claim fleet-wide generalization; at least **100+ diverse multi-site annotated poles** (with matched physical ground truth) are recommended before automating height export.

---

## 4. Phase 3.4 & 3.5 — Geometry Quality Improvements & Result Schema

Implemented in [`pole_height_prototype.py`](file:///c:/Users/Srushti%20Lakare/Desktop/msedcl-asset-intelligence/backend/app/engines/geometry/pole_height_prototype.py), [`observation_selector.py`](file:///c:/Users/Srushti%20Lakare/Desktop/msedcl-asset-intelligence/backend/app/engines/geometry/observation_selector.py), and [`measurement_result.py`](file:///c:/Users/Srushti%20Lakare/Desktop/msedcl-asset-intelligence/backend/app/engines/geometry/measurement_result.py):

1. **Diverse observation selection (`select_diverse_height_observations`, `compute_observation_diversity_metrics`)**: Penalizes near-consecutive frame clusters (`frame_span <= 30`, `baseline < 2.5 m`, `yaw_span < 4°`) when wider baselines exist. In `observation_diversity_report.csv`, `zp/POLE-0006` (`frames 258;267;264`, `baseline 0.049 m`) and `last6/POLE-0001` (`frames 0;30;15`, `baseline 0.105 m`) were explicitly flagged `clustered_near_consecutive_frames`.
2. **Tightened skew residual gate & tilted-pole distinction**: Tightened `max_ray_skew_m` from `2.0 m` to `1.50 m` with `warn_ray_skew_m = 0.65 m` (`large_skew_review_required = True`), and separately outputs `vertical_height_m`, `estimated_shaft_length_m`, and `implied_tilt_deg` so tilted poles (`POLE-0004` at `13.04°` tilt) are flagged for review rather than silently misclassified.
3. **Structured Result Schema (`PoleHeightMeasurementResult` & `aggregate_pole_height_measurement`)**: Captures all 16+ required provenance/quality fields (`physical_asset_id`, `estimated_height_m`, `measurement_method`, `measurement_status`, `endpoint_source`, `calibration_status`, `uncertainty_m`, `observation_count`, `accepted_observation_count`, `method_b_height_m`, `method_d_height_m`, `method_agreement_m`, `method_agreement_status`, `geometric_quality_metrics`, `review_required`, `rejection_reasons`, `source_frame_references`) while keeping `nominal_category_height_m = None` and `clearance_from_ground_m = None`. Conflicting Method B vs Method D (`> max(1.0 m, 12%)`) trigger `requires_manual_review` and are **never averaged silently**.

---

## 5. Readiness Recommendation & Remaining Blockers

**Recommendation**: **Automatic endpoint detection (`mask_v3`) is NOT yet reliable enough for unattended production `pole_height` population, and is borderline even for unreviewed experimental integration without human review gates.**  
While `mask_v3` reaches `0.723 m` proxy MAE across deduplicated poles (`0.499 m` on unseen `last6`) and improves dual-leg H-frame extraction cleanly, **`PCK@5% both` remains `16.7%–33.3%`** due to foliage occlusion and wires inflating upper RT-DETR boxes, causing occasional `> 2–3 m` asset errors when not reviewed (`POLE-0036`: `11.87 m` vs `8.06 m`).

### Remaining Blockers
1. **Semantic Endpoint/Keypoint Localization**: Needs a lightweight trained **pole shaft segmentation + 2-keypoint (`top_cap`, `ground_base`) model** on RT-DETR crops (with `adapt_intrinsics_for_crop_and_resize`) or local SAM weights once approved.
2. **Verified Camera Intrinsics & Distortion**: Chessboard calibration `K` + `dist_coeffs` across M3T Wide/Tele and Mavic 4 Pro lenses.
3. **Physical Field Ground Truth**: Surveyed pole heights (`ground_truth_template.csv`) to measure true metric MAE/RMSE beyond takeoff-datum flat-ground assumptions.

---

## 6. Generated Reports & Verification Commands

### Deliverables under `reports/height_estimation/`
- `endpoint_detection_benchmark.csv` (`42 x 3 = 126` rows comparing `hough_v1`, `contour_v2`, `mask_v3`)
- `endpoint_method_comparison.csv` (`all_42`, `deduplicated_10_physical_poles`, `Site1_Dev_ZP`, `Site2_Eval_AgrasenHT`, and category splits)
- `height_quality_analysis.csv` (manual vs `mask_v3` `PoleHeightMeasurementResult` per asset)
- `observation_diversity_report.csv` (selected diversity vs greedy diverse selector on full track pool)
- `rejected_measurements.csv` (observation & asset rejection/review triggers)
- `endpoint_comparison_contact_sheet.html` + `phase3_overlays/*.jpg` (visual overlays with mask, RT-DETR box, manual green, `contour_v2` orange, `mask_v3` cyan)
- `phase_03_summary.json`

### Local Commands (Windows)
```powershell
# Run all 15 unit & regression tests (Phase 1/2 + Phase 3)
.venv\Scripts\python.exe -m pytest tests\unit\test_pole_height_geometry_prototype.py -v

# Re-run full Phase 3 benchmark & generate all reports/overlays
.venv\Scripts\python.exe scripts\run_pole_height_phase3_benchmark.py
```
