# Priority 02 — Phase 2: Real-World Pole Height Estimation and Validation

**Status**: Experimental Prototype Complete — Manual Endpoint Annotations (`0/42`) & Field Ground Truth (`0/14`) Pending  
**Scope**: Local experimental validation using existing DJI M3T & Mavic 4 Pro survey datasets without modifying production pipeline, database records, model weights, raw media, or approved Excel schemas.

---

## 1. Executive Summary & Answers to Phase 2 Outcomes

1. **Can we calculate pole height from actual DJI M3T drone footage?**  
   **Yes, experimentally.** DJI M3T SRT telemetry provides GPS, relative altitude (`relative_altitude`), barometric absolute altitude, 35mm-equivalent focal length (`focal_len`), digital zoom (`dzoom_ratio`), and 3-axis stabilized gimbal angles (`gimbal_yaw`, `gimbal_pitch`, `gimbal_roll`). Using our pose-aware single-view ground-plane intersection (Method B) and multi-view ray triangulation (Method D), all **14 selected physical poles** across `ZP Quarter 2`, `zp`, and `last6` yielded candidate height estimates (`6.223 m – 13.271 m`). However, real-world metric accuracy remains **unverified** until manual pole-shaft endpoint annotations (`0/42` completed) and physical field ground-truth measurements (`0/14` completed) are recorded.
2. **Can we recover the missing camera orientation for DJI Mavic 4 Pro?**  
   **Experimentally yes, but blocked for production.** Mavic 4 Pro `.SRT` files omit gimbal pitch/yaw/roll, while embedded MP4 `djmd` (`dvtm_Mavic4.proto`) packets (1:1 synced with video frames) carry an NED-referenced gimbal/camera unit quaternion `(w, x, y, z)` in submessage `3->4->4`, zoom ratio in `3->2->23`, and active sensor size `(17805, 10015)` µm in `3->2->38`. Decoded pitch/yaw/roll matched nadir (`-90.0°`), oblique (`-47.1°` to `-78.7°`), GPS flight track azimuth (`16.3°` vs `15.5°`), and solar shadow azimuth (`~305°` WNW) in visual verification frames. It remains **experimental / unsupported in production** because `dvtm_Mavic4.proto` is proprietary/undocumented, existing pipeline metadata parsers do not decode `djmd`, and lens distortion/intrinsics are uncalibrated across `28–70 mm`.
3. **Which mathematical technique is most reliable for our available inputs?**  
   - **Method B (Pose-Aware Single-View Ground-Plane Ray Intersection)** is currently the most practical and broadly applicable method (**14/14 measurable poles**, IQR `0.009 m – 0.938 m`), though it assumes takeoff-datum relative altitude equals local camera height above the pole base (flat-ground assumption).  
   - **Method D (Multi-View Triangulation)** is mathematically stronger when terrain slopes, because it does not rely on a flat ground plane at the pole base, but requires wide baseline (`>= 5.0 m`), sufficient convergence angle (`>= 8.0°`), and precise sub-pixel cross-view endpoint correspondence (**8/14 poles** satisfied strict `5 m / 8°` thresholds; 5 failed baseline requirements and 1 failed multi-view ray residual checks under automatic endpoints).  
   - **Method C (GPS-Assisted Geometry)** and **Method A (Basic Pinhole)** are too sensitive to horizontal GPS error (`+3.0 m` GPS error caused `+5.72% / +1.651 m` error; an asset with `~68.8 m` GPS mismatch inflated Method C to `37.157 m`).
4. **What actual experimental pole heights have been calculated?**  
   Across the 14 selected M3T poles using experimental automatic shaft endpoints (`endpoint_mode = automatic_experimental_unverified`), Method B per-asset medians span **`6.223 m` to `13.271 m`**, and Method D (`>= 5 m`, `>= 8°` where valid across 8 poles) spans **`5.479 m` to `10.285 m`**. Manual endpoint confirmation is required before treating any candidate number as physically verified.
5. **How sensitive are the measurements to camera and telemetry errors?**  
   Unfixed **digital zoom double-counting (`2.0x`)** causes **`-47.69%` (`-3.850 m`)** collapse—making zoom handling the highest-severity software bug. Next highest sensitivities are **relative altitude / ground terrain slope (`±1.5 m` -> `±4.43%` / `±0.358 m`)**, **35mm-equivalent focal convention / 5% focal error (`~4.14%–4.35%`)**, **gimbal pitch (`+2.0°` -> `-4.24%` / `-0.342 m`)**, and **endpoint pixel localization (`±5 px` -> `+3.06%` / `+0.247 m`)**.
6. **Can pole endpoints be identified automatically?**  
   Classical edge + near-vertical Hough line + width-profile heuristics (`detect_pole_endpoints_in_bbox`) returned coordinates on `42/42` test frames, but visual inspection (`last6/POLE-0001`, `last6/POLE-0002`, `ZP Quarter 2/POLE-0001`, `ZP Quarter 2/POLE-0006`) proves **lightweight heuristics cannot reliably handle tree-occluded pole tops, cross-arms/conductors, two-pole H-frame DTC structures, or adjacent poles inside a single detection box**. A dedicated **segmentation or keypoint model** (or human-in-the-loop review) is needed for production automation; manual validation against `pole_endpoint_annotations.csv` is still pending.
7. **What percentage of selected physical poles can be measured?**  
   - **Method B**: **100% (14/14 poles)** under approximate 35mm calibration and automatic endpoints (`manual_annotations_completed = 0/42`).  
   - **Method D (strict `>= 5 m` baseline & `>= 8°` convergence)**: **57.1% (8/14 poles)** valid; 5 failed baseline geometry and 1 failed multi-view ray residual checks due to automatic endpoint inaccuracy.
8. **What additional information is required to establish real-world accuracy?**  
   1. Completion of **manual pole top and ground-base pixel annotations** via `scripts/annotate_pole_endpoints.py` (`reports/height_estimation/pole_endpoint_annotations.csv`).  
   2. Independent **field ground-truth measurements** (laser rangefinder/total-station/stadia rod recorded in `reports/height_estimation/ground_truth_template.csv` — never nominal `8m`/`11m` defaults).  
   3. **Factory/chessboard camera calibration (`K` + distortion)** per M3T Wide/Tele and Mavic 4 lens/zoom state.
9. **Is the measurement engine ready for production pipeline integration?**  
   **No.** While camera math, zoom deduplication, crop/resize intrinsics adaptation, MAD outlier rejection, and 12/12 unit & regression tests pass, production integration is blocked by unverified intrinsics, pending field ground truth, terrain-elevation datum dependence (takeoff AGL vs pole base elevation), and lack of reliable automatic endpoint localization.
10. **What exact changes are required in the next implementation phase?**  
    - Collect chessboard calibration profiles per camera/lens/zoom state (`K`, `dist_coeffs`).  
    - Complete manual annotations + field ground-truth MAE/RMSE benchmarking.  
    - Train/evaluate a pole-shaft segmentation + base/top keypoint head (reusing existing RT-DETR ROI crops via `adapt_intrinsics_for_crop_and_resize`).  
    - Store `measured_pole_height_m` + provenance separately from nominal category heights and `clearance_from_ground`, leaving Excel `pole_height` blank when geometry checks fail.

---

## 2. Review of Existing Prototype Implementation

Inspected modules from Phase 1:
- `docs/production_readiness/priority_02_pole_height_feasibility_audit.md`
- `backend/app/engines/geometry/camera_models.py`
- `backend/app/engines/geometry/pole_height_prototype.py`
- `backend/app/engines/geometry/observation_selector.py`
- `tests/unit/test_pole_height_geometry_prototype.py` (5 initial synthetic tests preserved verbatim and passing)

Verified coordinate conventions in existing code:
- **Camera frame**: OpenCV convention (`+X` right, `+Y` down, `+Z` optical axis forward).
- **World frame**: Local WGS84 tangent ENU (`+X` East, `+Y` North, `+Z` Up).
- **Rotation convention**: `camera_to_world_enu_rotation(yaw, pitch, roll)` aligns DJI yaw `0°` -> North, `+90°` -> East, pitch `0°` -> horizon, `-90°` -> nadir (`-U`). Verified orthogonal (`det = +1`).

---

## 3. DJI M3T Calibration & Digital Zoom Audit Findings

Audited **5,620** unique `(srt, focal_len, dzoom_ratio)` rows across all 5 M3T survey folders (`33kv_Incoming`, `Agrasen HT`, `Gokul Nagari`, `zp`, `zp quarter 2`) -> `reports/height_estimation/zoom_metadata_audit.csv` and `reports/height_estimation/camera_profile_validation.json`.

| Finding Metric | Observed Value |
|---|---|
| Unique SRT focal/zoom pairs audited | `5,620` |
| Wide lens rows (`1920x1080`) | `4,305` rows; implied base `23.8596 – 24.1584 mm` |
| Max `|focal_len - 24 * dzoom_ratio|` (Wide) | `0.16 mm` (confirms zoom up to `3.06x` -> `73.5 mm`) |
| Tele lens rows (`33kv_Incoming`, `Gokul Nagari`) | `1,315` rows; implied base `157.5962 – 164.3689 mm` (zoomed up to `233.8 mm @ 1.45x`) |
| Conclusion | **DJI M3T SRT `focal_len` ALREADY includes `dzoom_ratio`.** |

### Fixes Implemented in `camera_models.py`
1. **Prevented double-counted zoom**: Added `focal_length_includes_zoom` flag to `CameraCalibrationProfile` and `build_camera_intrinsics(...)`, plus `build_intrinsics_from_dji_srt(...)` which sets `focal_length_includes_zoom=True` by default and detects Wide vs Tele optical stream from `implied_base_35mm = srt_focal_length_mm / dzoom_ratio`.
2. **35mm equivalent reference disambiguation**: Added `equiv_35mm_reference` (`diagonal_35mm` using `43.2666 mm` vs `width_36mm`). For M3T Wide (`24 mm`), `diagonal_35mm` gives `fx = 1221.953 px` at `1920x1080`, matching DJI's published `84° DFOV` (`~1223.3 px`) within `0.1%`, whereas `width_36mm` gives `1280.0 px` (`+4.75%`, introducing `-4.14%` height bias).
3. **Crop & resize adaptation**: Added `adapt_intrinsics_for_crop_and_resize(...)` for future ROI keypoint/segmentation crops without losing full-frame ray projection accuracy.
4. **Calibration honesty**: All M3T intrinsics without chessboard/factory `K` and `dist_coeffs` retain `calibration_status = "approximate_from_35mm_equiv"`.

---

## 4. DJI Mavic 4 Pro Missing Camera Orientation Audit

Inspected raw clips using read-only FFprobe + binary protobuf wire decoding -> `reports/height_estimation/mavic4_pose_metadata_audit.json`:
- `data/raw/Video/DJI_20261015103036_0002_D.MP4` (`10,079` `djmd` packets; 1:1 with video frames)
- `data/raw/Atharv Hotel/DJI_20261024105839_0919_D.MP4` (`381` `djmd` packets; 1:1 with video frames)

Key technical findings:
- **Proto identifier**: `dvtm_Mavic4.proto` (stream index 1, `djmd` / `CAM meta`).
- **Orientation quaternion**: Submessage `3->4->4` contains a unit float quaternion `(w, x, y, z)` in NED body convention (`djmd_quaternion_wxyz_to_dji_euler_deg`, `djmd_quaternion_wxyz_to_enu_rotation`).
- **Proof of world-stabilized camera orientation (not raw airframe)**: Across non-nadir oblique frames, decoded `gimbal_roll_deg` holds `0.00° ± 0.01°` (3-axis stabilized horizon). Visual check of extracted probe frames under `reports/height_estimation/mavic4_probe/` matches nadir (`pitch = -89.99°`), oblique angles (`-47.1°` to `-78.7°`), GPS ground track yaw (`16.3°` vs `15.5°`), and `~10:30–10:58 AM IST` solar shadow direction (`up_image_azimuth ≈ 305°` WNW).
- **Zoom & Sensor tags**: `3->2->23` carries zoom factor (`1.0` @ `28 mm`, `1.67` @ `47.4 mm`, `2.4524` @ `70 mm`); `3->2->38` carries `[17805, 10015]` µm (`16:9` active readout).
- **Production blockers**: Schema is proprietary/undocumented across firmware updates, pipeline sync code does not extract MP4 `djmd` streams, and intrinsics/distortion across `28–70 mm` remain uncalibrated.

---

## 5. Selected Physical Poles & Annotation Utility

Script [`scripts/select_height_measurement_poles.py`](file:///c:/Users/Srushti%20Lakare/Desktop/msedcl-asset-intelligence/scripts/select_height_measurement_poles.py) reused cached SQLite asset/track observations (no RT-DETR re-inference):
- **Selected poles**: **14 physical poles** (`6` from `ZP Quarter 2`, `4` from `zp`, `4` from `last6`) spanning `11kv_pole`, `33kv_pole`, `lt_pole`, `dtc`, and uncategorized `zp` poles.
- **Selected observations**: **42 unannotated original `1920x1080` frames** (up to 3 diverse views per pole covering zoom range `1.0x–2.15x` and oblique pitches) extracted into `reports/height_estimation/frames/` and cataloged in `reports/height_estimation/selected_measurement_observations.csv`.

### Lightweight Annotation Tool
Implemented with Python stdlib HTTP server + HTML5 Canvas in [`scripts/annotate_pole_endpoints.py`](file:///c:/Users/Srushti%20Lakare/Desktop/msedcl-asset-intelligence/scripts/annotate_pole_endpoints.py):
- Displays original unannotated frame with highlighted RT-DETR bounding box, mouse-wheel zoom, pan, `1`/`2` mode switch (Shaft Top / Ground Base), Undo, Skip reason dropdown, auto-save/resume in `reports/height_estimation/pole_endpoint_annotations.csv`.
- **Exact Windows launch command**:
  ```powershell
  .venv\Scripts\python.exe scripts\annotate_pole_endpoints.py
  ```
- **Re-run experimental height runner after annotations**:
  ```powershell
  .venv\Scripts\python.exe scripts\run_pole_height_experiment.py
  ```

---

## 6. Experimental Height Estimation & Method Comparison Results

Executed via `backend/app/engines/geometry/experimental_runner.py` (`height_estimation_summary.json`, `real_height_candidates.csv`, `height_method_comparison.csv`, `measurement_contact_sheet.html`). Because manual endpoint annotations are currently `0/42` (`pending`), **all current numbers below use experimental automatic endpoints and approximate 35mm intrinsics**:

| Survey | Asset Code | Category | Method B Median ± Std (m) | Accepted / Total Obs | Method D Strict `5m/8°` (m) | Baseline / Conv Angle | Method C GPS-Assisted (m) | Method A Pinhole (m) | Status |
|---|---|---|---|---|---|---|---|---|---|
| ZP Quarter 2 | `POLE-0006` | `11kv_pole` | `8.498 ± 0.444` | `3 / 3` | `8.542` | `32.101 m` / `32.488°` | `28.878` | `5.693` | `approximate_calibration` |
| ZP Quarter 2 | `POLE-0001` | `dtc` | `6.486 ± 0.329` | `3 / 3` | `7.641` | `11.598 m` / `15.222°` | `37.157` | `26.337` | `approximate_calibration` |
| ZP Quarter 2 | `POLE-0015` | `33kv_pole` | `6.856 ± 0.615` | `3 / 3` | `9.092` | `12.263 m` / `19.797°` | `21.652` | `8.091` | `approximate_calibration` |
| ZP Quarter 2 | `POLE-0004` | `11kv_pole` | `6.223 ± 0.178` | `3 / 3` | `6.802` | `13.619 m` / `27.239°` | `17.810` | `10.036` | `approximate_calibration` |
| ZP Quarter 2 | `POLE-0033` | `11kv_pole` | `9.172 ± 0.209` | `3 / 3` | `9.741` | `15.660 m` / `22.235°` | `3.171` | `4.470` | `approximate_calibration` |
| ZP Quarter 2 | `POLE-0036` | `11kv_pole` | `13.271 ± 0.067` | `2 / 3` (1 outlier rejected) | *Rejected* (`ray_residual`) | — | `5.141` | `12.085` | `approximate_calibration` |
| zp | `POLE-0010` | *(blank)* | `9.412 ± 0.291` | `3 / 3` | `10.285` | `15.251 m` / `21.232°` | `3.441` | `4.708` | `approximate_calibration` |
| zp | `POLE-0002` | *(blank)* | `9.137 ± 0.483` | `3 / 3` | `9.952` | `18.339 m` / `28.116°` | `4.554` | `2.107` | `approximate_calibration` |
| zp | `POLE-0003` | *(blank)* | `7.703 ± 0.129` | `3 / 3` | *Rejected* (`baseline`) | — | *(blank)* | `2.546` | `approximate_calibration` |
| zp | `POLE-0006` | *(blank)* | `7.315 ± 0.029` | `3 / 3` | *Rejected* (`baseline`) | — | *(blank)* | `2.511` | `approximate_calibration` |
| last6 | `POLE-0008` | `lt_pole` | `8.576 ± 0.937` | `2 / 3` (1 skew rejected) | *Rejected* (`baseline`) | — | `9.621` | `7.123` | `approximate_calibration` |
| last6 | `POLE-0002` | `dtc` | `9.317 ± 0.183` | `2 / 3` (1 skew rejected) | *Rejected* (`baseline`) | — | *(blank)* | `8.258` | `approximate_calibration` |
| last6 | `POLE-0001` | `11kv_pole` | `9.756 ± 0.009` | `3 / 3` | *Rejected* (`baseline`) | — | *(blank)* | `8.220` | `approximate_calibration` |
| last6 | `POLE-0006` | `lt_pole` | `6.227 ± 0.601` | `3 / 3` | `5.479` | `11.178 m` / `20.655°` | `2.258` | `4.893` | `approximate_calibration` |

---

## 7. Sensitivity & Error Analysis Summary

From `reports/height_estimation/measurement_sensitivity.csv` (baseline `POLE-0006_obs1_gf1199` = `8.073 m`, Method C GPS baseline = `28.878 m`):

| Parameter Perturbed | Perturbation | Height Delta | Relative Error |
|---|---|---|---|
| `digital_zoom_double_count` | Simulated `2.0x` bug | `-3.850 m` | **`-47.69%`** |
| `gps_accuracy_method_c` | `+3.0 m` horizontal GPS error | `+1.651 m` | **`+5.72%`** |
| `relative_altitude` | `+1.5 m` drone AGL / terrain drop | `+0.358 m` | **`+4.43%`** |
| `ground_elevation` | `+1.5 m` sloped pole base | `-0.357 m` | **`-4.42%`** |
| `focal_length_35mm_equiv` | `+5%` focal calibration error | `-0.351 m` | **`-4.35%`** |
| `gimbal_pitch` | `+2.0°` pitch error | `-0.342 m` | **`-4.24%`** |
| `focal_length_ref_convention` | `width_36mm` vs `diagonal_35mm` | `-0.334 m` | **`-4.14%`** |
| `endpoint_pixel_coordinates` | `±5 px` endpoint error | `+0.247 m` | **`+3.06%`** |
| `timestamp_sync` | `+100 ms` (`0.5°` + `0.05 m`) | `-0.080 m` | `-0.99%` |
| `gimbal_roll` | `+2.0°` roll error | `-0.008 m` | `-0.10%` |
| `lens_distortion` | `k1 = -0.12` uncompensated | `+0.005 m` | `+0.06%` |
| `gimbal_yaw` | `+3.0°` yaw (single view) | `0.000 m` | `0.00%` |

Impossible measurement conditions: near-nadir pitch (`> -12°`), upward/above-horizon base ray (`ray_z >= -0.05`), missing gimbal orientation, unestablished depth/altitude reference, occluded pole base or top, or multi-view baseline/angle below geometric thresholds (`< 5.0 m` / `< 8.0°` in uneven terrain).

---

## 8. Automatic Endpoint Detection Evaluation & Ground-Truth Status

- **Automatic detector evaluated**: [`backend/app/engines/geometry/endpoint_detector.py`](file:///c:/Users/Srushti%20Lakare/Desktop/msedcl-asset-intelligence/backend/app/engines/geometry/endpoint_detector.py) (`detect_pole_endpoints_in_bbox`). Returned `42/42` geometric candidates without crashing, but visual inspection of frames confirms classical Hough + width-profile heuristics struggle with:
  1. Foliage overlapping the upper pole top (`last6/POLE-0001`).
  2. Dual-pole H-frame DTC gantries and diagonal stay wires (`last6/POLE-0002`).
  3. Multiple adjacent poles or background structures inside one bounding box (`ZP Quarter 2/POLE-0001`).
- **Recommendation**: Do **not** deploy classical CV endpoints as ground-truth production endpoints; evaluate against completed manual annotations first (`reports/height_estimation/automatic_endpoint_validation.csv` — currently marked `PENDING_MANUAL_ANNOTATION`), and build a supervised segmentation / 2-keypoint model (`pole_top`, `pole_ground_base`) for future production automation.
- **Ground-Truth Validation**: `reports/height_estimation/ground_truth_template.csv` contains 14 empty `measured_height_m` rows (`PENDING_FIELD_GROUND_TRUTH`). Real-world MAE/RMSE cannot yet be computed and is explicitly **unverified**.

---

## 9. Proposed Future Production Pipeline Integration Architecture

*(Design only — not activated in production during Priority 02 Phase 2.)*

1. **Orchestrator Stage**: Add a CPU-only post-tracking measurement stage (`estimate_asset_heights`) running **after** `AssetAssociator`, `FullViewSelector`, and `TopViewSelector`, without re-running RT-DETR or modifying model weights.
2. **Observation & Telemetry Inputs**: Reuse `TrackObservation` pose/zoom/altitude records with M3T dual-lens zoom deduplication (`build_intrinsics_from_dji_srt`) and optional Mavic 4 `djmd` decoder once validated. Filter observations cleanly using `assess_observation_for_height`.
3. **Endpoint Localization**: Crop full-view RT-DETR boxes -> run trained shaft keypoint/segmentation extractor -> map pixels back cleanly (or transform intrinsics via `adapt_intrinsics_for_crop_and_resize`) -> aggregate valid multi-observation estimates via Method D (where wide baseline + convergence exist) or Method B with MAD outlier rejection (zero category-height shrinkage).
4. **Asset & DB Separation**: Persist `measured_pole_height_m`, `height_measurement_method`, `height_measurement_status`, `height_uncertainty_m`, `height_evidence_json`, and `height_manual_verified_m` separately from `nominal_category_height_m`.
5. **Review UI**: Expose side-by-side contact-sheet overlays where operators can accept, reject, or click corrected Top/Base endpoints (reusing the browser canvas interaction model).
6. **Excel Export Guardrails**:
   - Populate `pole_height` **only** from an accepted calibrated measurement or explicitly verified manual entry.
   - Leave `pole_height` **blank** when `height_measurement_status` indicates failure, missing orientation, or insufficient scale.
   - **Never** copy `pole_height` into `clearance_from_ground` (distinct ground-to-conductor clearance physics).

---

## 10. Deliverables & Verification Commands

### Generated Reports (`reports/height_estimation/`)
1. `zoom_metadata_audit.csv`
2. `camera_profile_validation.json`
3. `mavic4_pose_metadata_audit.json`
4. `selected_measurement_observations.csv`
5. `pole_endpoint_annotations.csv` *(42 `pending` rows awaiting manual clicks)*
6. `real_height_candidates.csv`
7. `height_method_comparison.csv`
8. `measurement_sensitivity.csv`
9. `automatic_endpoint_validation.csv` *(`PENDING_MANUAL_ANNOTATION` columns explicit)*
10. `ground_truth_template.csv` *(`PENDING_FIELD_GROUND_TRUTH`)*
11. `measurement_contact_sheet.html`
12. `height_estimation_summary.json`

### Local Verification Commands
```powershell
# Run all 12 geometry & regression unit tests
.venv\Scripts\python.exe -m pytest tests\unit\test_pole_height_geometry_prototype.py -v

# Launch local annotation utility for marking real pole top/base pixels
.venv\Scripts\python.exe scripts\annotate_pole_endpoints.py

# Recompute all experimental heights, sensitivity, method comparison & contact sheet after annotations
.venv\Scripts\python.exe scripts\run_pole_height_experiment.py
```
