# Priority 02 — Automatic Pole Height Estimation: Feasibility Audit and Geometry Prototype

**Document Path:** `docs/production_readiness/priority_02_pole_height_feasibility_audit.md`  
**Isolated Prototype Package:** `backend/app/engines/geometry/`  
**Unit Test Suite:** `tests/unit/test_pole_height_geometry_prototype.py`

---

## Phase 1 — Audit of Existing Application

An audit of the current codebase confirms that existing pipeline behavior was left untouched while identifying reusable components and gaps for geometry-based pole height estimation:

1. **Video Metadata Extraction (`backend/app/engines/video/metadata.py`)**:
   - `extract_video_metadata` probes containers via FFprobe (`format`, `streams`), extracting `width`, `height`, `resolution`, `r_frame_rate`, `avg_frame_rate`, `duration_seconds`, `frame_count`, `rotation`, `encoder`, and `dji_metadata_streams` (`djmd`, `dbgi`).
   - It detects DJI metadata streams (`djmd` / `dbgi`) by tag/handler name, **without decoding their binary payload**.
2. **SRT Parsing & Master SRT (`backend/app/engines/telemetry/srt_parser.py`, `master_srt.py`)**:
   - `iter_parse_srt` extracts `frame_count`, `recording_timestamp`, `latitude`, `longitude`, `relative_altitude`, `absolute_altitude`, `focal_length`, `iso`, `shutter_speed`, `aperture`, `exposure_value`, `camera_orientation` (`gimbal_yaw`, `gimbal_pitch`, `gimbal_roll`, `drone_yaw`, `drone_pitch`, `drone_roll`), and `extra_telemetry` (such as `dzoom_ratio`, `color_md`, `ct`, `tint`).
   - `generate_master_srt` writes `telemetry/master.srt` and `telemetry/master_telemetry.jsonl` preserving all parsed telemetry and orientation fields.
3. **Frame-to-Telemetry Synchronization (`backend/app/engines/telemetry/synchronizer.py`)**:
   - `synchronize_session` maps each video frame to its SRT record via `exact_frame_reference` (`FrameCnt`), `timestamp_interval`, or `nearest_within_tolerance`, writing `synchronization/frame_mapping.jsonl` with `latitude`, `longitude`, `relative_altitude`, `absolute_altitude`, `focal_length`, `camera_orientation`, `sync_error_ms`, and `telemetry_match_status`.
   - **Gap:** `extra_telemetry` (specifically `dzoom_ratio` from DJI M3T SRTs) is preserved in `master_telemetry.jsonl` and `master.srt`, but is **not copied** into `frame_mapping.jsonl` records (lines 632–683 of `synchronizer.py`).
4. **DJI EXIF & XMP Extraction (`backend/app/engines/input/image_metadata.py`)**:
   - `extract_image_metadata` extracts `width`, `height`, `exif_orientation`, `camera_make`, `camera_model`, `latitude`, `longitude`, `relative_altitude`, `absolute_altitude`, `exif_gps_altitude`, `gimbal_pitch_degree`, `gimbal_roll_degree`, `gimbal_yaw_degree`, `flight_pitch_degree`, `flight_roll_degree`, `flight_yaw_degree`, and raw `exif` / `xmp` dictionaries.
   - **Gap:** `FocalLength`, `FocalLengthIn35mmFilm`, `DigitalZoomRatio`, and DJI XMP `DewarpData` / `CalibratedFocalLength` are not normalized into top-level fields.
5. **Pole Detection & Tracking (`backend/app/engines/detection/pole_detector.py`, `backend/app/engines/tracking/tracker.py`)**:
   - `PoleDetectionRecord` and `TrackObservation` store `[x1, y1, x2, y2]` bounding boxes in original frame pixels, `image_width`, `image_height`, `sharpness_score`, `crop_path`, `evidence_frame_path`, and synchronized `telemetry`.
   - `PoleTrack` groups observations across frames within a clip, storing `observations_json` in `detected_asset_tracks`.
6. **Physical Asset Association (`backend/app/engines/tracking/asset_associator.py`)**:
   - `PhysicalPoleAsset` aggregates tracklets/tracks into deduplicated physical pole candidates while preserving individual `TrackObservation` histories and `session_id` boundaries.
7. **Full-View & Top-View Selection (`backend/app/engines/tracking/full_view_selector.py`, `top_view_selector.py`)**:
   - Reusable helpers already exist: `assess_crop_image_metrics` (Laplacian & Tenengrad sharpness, exposure, heuristic upper-structure), `_border_margins_and_clips`, `load_unannotated_observation_crop`, and `assess_camera_orientation` (explicitly enforcing DJI `-90°` nadir convention without fabricating gimbal angles from aircraft attitude).
8. **Existing Pole Geolocation (`backend/app/engines/geolocation/pole_geolocation.py`, `geo_utils.py`)**:
   - `GeolocationExtensionContext` and `BaseGeometricGeolocationExtension` already anticipate future `camera_intrinsics` and `terrain_elevation_m` extensions, and `pole_geolocation.py` explicitly notes: `"drone_altitude_is_aircraft_agl_or_msl_never_pole_height_or_pole_altitude"`.
   - `geo_utils.py` provides `is_valid_coordinate` and `haversine_meters`, but has no WGS84 ECEF / local ENU metric coordinate conversion.
9. **Asset Database & Review Schemas (`backend/app/database/models.py`, `backend/app/schemas/pipeline.py`)**:
   - `PhysicalAsset` currently has no `estimated_pole_height_m` or height-provenance columns (though `AttributePredictionRecord` and `manual_field_overrides` in export payloads exist). `ManualReviewRequest` has no `reviewed_pole_height` field yet.
10. **Excel `pole_height` & `clearance_from_ground` (`configs/unified_excel_schema.yaml`, `backend/app/engines/export/unified_schema.py`)**:
    - Currently `unified_schema.py` (lines 321–333, 502–510) sets `pole_height` from `manual_field_overrides["pole_height"]` if manually provided, or falls back to **hardcoded `category_defaults` in `configs/unified_excel_schema.yaml`**: `HT: 11`, `LT: 8`, `DTC: 11`, `HTLT: 11` (`provenance = "sheet1_business_default"`). `clearance_from_ground` directly mirrors `effective_pole_height` (`provenance = "derived_field"`).

---

## Phase 2 — Actual Input Metadata Analysis

### Sample Scope Inspected
Inspected representative raw video+SRT pairs across all 7 directories in `data/raw/` (plus `djmd` stream inspection via FFprobe/FFmpeg and image checks in `experiments/`):
- **DJI Mavic 4 Pro L3A (`*_D.MP4` / `*.SRT`)**: `data/raw/Video/` (1 pair), `data/raw/Atharv Hotel/` (19 pairs)
- **DJI M3T (`*_S.MP4` / `*.SRT`)**: `data/raw/33kv_Incoming/` (68 pairs), `data/raw/Agrasen HT/` (4 pairs), `data/raw/Gokul Nagari/` (100 pairs), `data/raw/zp/` (2 pairs), `data/raw/zp quarter 2/` (13 pairs)
- **DJI Still Images**: No raw DJI `.JPG`/`.DNG` files exist in `data/raw/` (all 12 `survey_runs` in `data/msedcl.db` are `video_srt`). Cropped JPEG/PNG files under `experiments/` have stripped metadata (`camera_make=None`, `has_dji_metadata=False`, `gps=False`).

### Observed Metadata Availability Matrix

| Metadata Field | `DJI M3T` (`*_S.MP4` + `.SRT`) | `DJI Mavic4 Pro L3A` (`*_D.MP4` + `.SRT`) | Provenance Classification |
|---|---|---|---|
| **Drone model** | `"DJI M3T"` (MP4 `format.tags.encoder`) | `"DJI Mavic4 Pro L3A"` (MP4 `format.tags.encoder` & `djmd`) | **Direct** (container) |
| **Camera model** | Not in MP4/SRT (inferred only if external spec mapped to M3T) | `"Hasselblad L3D-100c"` (inside `djmd` `dvtm_Mavic4.proto` stream; not in SRT) | **Undocumented binary stream** (Mavic4 `djmd`) / **Missing** (M3T) |
| **Video resolution** | `1920x1080` (`h264`, `yuv420p`, `30000/1001` fps) | `3840x2160` (`hevc`, `yuv420p10le`, `60000/1001` fps) | **Direct** (FFprobe) |
| **Focal length in SRT** | `24.0` to `73.5` (`focal_len` in SRT) | `28.0` to `70.0` (`focal_len` in SRT; varies per frame) | **Direct (35mm-equivalent, NOT physical mm)** |
| **Digital zoom** | `[dzoom_ratio: 1.00]` up to `3.06` (`24.0 * 3.06 = 73.5`) | Absent in SRT; `focal_len` varies continuously `28.0..70.0` | **Direct** (M3T SRT) / **Inferred** (Mavic4 zoom/crop) |
| **Physical focal length & sensor dimensions** | Absent from MP4/SRT | Absent from SRT; `djmd` packet #1 contains undocumented fields `(38: 17805, 10015)` (16:9 um-like ratio) | **Missing / Requires external spec or calibration** |
| **Latitude & Longitude** | Present per frame (`latitude`, `longitude`) | Present per frame (`latitude`, `longitude`) | **Direct** (SRT) |
| **Relative & Absolute Altitude** | Present per frame (`rel_alt`, `abs_alt` in m; e.g. `11.5–36.8m` rel) | Present per frame (`rel_alt`, `abs_alt` in m; e.g. `17.4–40.5m` rel) | **Direct** (SRT; barometric/GPS datum, no vertical accuracy tag) |
| **Altitude reference** | `rel_alt` (takeoff-point relative) & `abs_alt` (MSL/ellipsoid); no ground DEM | Same (`rel_alt` & `abs_alt`), no ground DEM | **Direct (implicit DJI convention)** |
| **Gimbal pitch, yaw, roll** | Present per frame (`gb_yaw`, `gb_pitch` `-90.0°` to `-5.2°`, `gb_roll` `0.0°`) | **Absent from SRT** (`orient_count = 0`); `djmd` contains an undocumented unit quaternion `(0.54407, 0.45175, -0.54401, 0.45163)` | **Direct** (M3T SRT) / **Missing in SRT** (Mavic4) |
| **Aircraft orientation** | Absent from all inspected SRTs | Absent from all inspected SRTs | **Missing** (not required if world-referenced gimbal orientation is valid) |
| **Capture timestamps** | Per-frame millisecond timestamp in SRT + container `creation_time` | Per-frame millisecond timestamp in SRT + container `creation_time` | **Direct** |
| **Camera calibration ($K$, distortion)** | Absent from MP4/SRT | Absent from MP4/SRT | **Missing / Requires external calibration** |

---

## Phase 3 — Measurement Feasibility Assessment

| Technique | Required Parameters | Available in Local Data | Missing / Approximate Parameters | Mathematical Assumptions | Primary Error Sources | Currently Feasible? |
|---|---|---|---|---|---|---|
| **1. Basic Pinhole (`H = Δy · Z / f_y`)** | Pixel height `Δy`, calibrated `f_y`, perpendicular camera-to-pole depth `Z` | `Δy` (needs true base/top endpoints, not raw bbox); 35mm-equiv `focal_len` | Physical `f_y` (calibration `K`), **actual camera-to-pole depth `Z`** (drone `rel_alt` is NOT `Z`!) | Optical axis horizontal & perpendicular to vertical pole; zero lens distortion | Using `rel_alt` as `Z` causes massive bias; oblique tilt foreshortens `Δy`; uncalibrated `f_y` | **No** (for raw video/SRT alone because `Z` is unknown) |
| **2. Pose-Aware Pinhole Projection** | `K`, distortion coeffs, gimbal `(yaw, pitch, roll)`, base/top pixels + scale reference | M3T: `(gb_yaw, gb_pitch, gb_roll)`, resolution; Mavic4: resolution only | Verified `K` & distortion; Mavic4 gimbal pose in SRT; absolute depth scale | Rigid pinhole camera; accurate world-referenced gimbal Euler angles | Uncalibrated `f_x/f_y` from 35mm-equiv; gimbal pitch bias (`±1–2°`); endpoint error | **Partially** (requires scale from Technique 3 or 5 + calibration) |
| **3. Ground-Plane Ray Intersection (Single-View)** | `K`, distortion, gimbal `(yaw, pitch, roll)`, `camera_height_above_ground`, base & top pixels | M3T oblique frames (`Agrasen HT`, `zp`, `33kv_Incoming` non-nadir clips) have `rel_alt` & `gb_pitch/yaw/roll` | Verified `K` & distortion; ground elevation at pole vs takeoff (`terrain slope`); Mavic4 SRT pose | Vertical pole on flat ground at takeoff elevation (`z_ground = 0`); valid oblique viewing angle | Ground slope between takeoff & pole (`Δz_terrain` directly adds error); barometric `rel_alt` drift (`±1–2m`); pitch error (`±1–2°`); 35mm-equiv `f` error (`~3–8%`) | **Yes (Most Defensible Single-View for M3T oblique clips once `K` calibrated; approximate prior to calibration)** |
| **4. GPS-Assisted Camera-to-Pole Geometry** | Pole `(lat, lon)`, drone `(lat, lon, rel_alt)`, `K`, gimbal pose | Drone `(lat, lon, rel_alt)` in SRT; asset GPS is *drone-position estimate*, not surveyed pole base | Independent surveyed pole base `(lat, lon)` without circularity | Known pole ground coordinate independent of drone frame | Standard DJI GPS horizontal drift (`±1.5–5 m`) creates huge relative depth error at 15–30 m range | **Low Reliability** (unless pole GPS is independently verified / RTK) |
| **5. Multi-View Triangulation (2+ Views)** | 2+ calibrated views with `K`, distortion, camera `(E, N, U)` baseline, gimbal pose, matched base/top pixels | M3T tracks with multiple oblique frames across drone motion (`last6`, `ZP Quarter 2`, `zp`) | Verified `K`; RTK-grade baseline precision; Mavic4 SRT pose; exact endpoint correspondence across views | Synchronous GPS+pose across frames; sufficient baseline (`≥1.5 m`) & convergence angle (`≥4°`); static pole | Non-RTK GPS noise (`±1.5–3 m`) over short 3–8 m baselines yields high relative baseline error (`20–50%`); sync latency during fast gimbal pan | **Conditionally Yes** (strong geometric check when baseline `≥5 m` & convergence `≥8°`, noisy on short non-RTK baselines) |

### Recommended Defensible Strategy & Explicit Scale Limitations
- **Most defensible technique currently supported:** **Pose-aware single-view ground-plane + vertical-pole intersection (Techniques 2 + 3)** on oblique `DJI M3T` frames, upgraded/cross-checked with **Multi-view triangulation (Technique 5)** when multi-frame baseline `>= 5 m` and ray convergence `>= 8°`.
- **Explicit Scale Limitations:**
  1. **No verified metric intrinsics exist in raw inputs yet.** Using SRT 35mm-equivalent `focal_len` produces an *approximate* scale only; factory or chessboard calibration (`fx, fy, cx, cy, k1..k3`) per camera/zoom setting is required for defensible meter-level accuracy.
  2. **Mavic 4 Pro (`L3A`) SRTs omit gimbal orientation**, so height cannot be derived from SRT alone until `djmd` (`dvtm_Mavic4.proto`) pose extraction is implemented or external pose is provided.
  3. **Absolute metric scale on single-view ground-plane intersection depends on `rel_alt` as camera height above pole base** (assuming flat terrain between takeoff point and pole base). Sloped terrain or barometric altitude drift produces proportional height error (`ΔH / H ≈ Δh_cam / h_cam`).
  4. **Axis-aligned detector bounding boxes must not be treated directly as pole height endpoints** unless validated as unclipped, upright, and tight to the pole base/top.

---

## Phase 4 — Isolated Camera Geometry Prototype

Implemented in `backend/app/engines/geometry/` (CPU-only NumPy + OpenCV, zero changes to existing pipeline behavior):
- **`camera_models.py`**:
  - `CameraCalibrationProfile` & `CameraIntrinsics` with explicit `calibration_status` (`verified_calibration`, `approximate_from_35mm_equiv`, `uncalibrated`).
  - `build_camera_intrinsics`: resolution-aware intrinsic scaling, `dzoom_ratio` handling, aspect-ratio validation, and strict rejection of unverified intrinsics unless `allow_approximate=True`.
  - `undistort_pixel_point` (`cv2.undistortPoints`) & `pixel_to_camera_ray`.
  - `geodetic_to_enu` / `enu_to_geodetic` (WGS84 ECEF ↔ local ENU meters).
  - `camera_to_world_enu_rotation` (DJI NED-referenced gimbal yaw/pitch/roll → ENU) & `pixel_to_world_ray`.
- **`pole_height_prototype.py`**:
  - `validate_bbox_as_pole_endpoints`: explicit guard rejecting unvalidated raw detector bounding boxes, clipped borders, non-vertical aspect ratios, and near-nadir views.
  - `intersect_ray_with_ground_plane`: rejects upward/horizontal, behind-camera, and excessive grazing-range rays.
  - `estimate_height_single_view_ground_plane`: supports manually supplied `(base_pixel, top_pixel)`, intersects base ray with ground plane and top ray with vertical pole axis, computes lateral skew residual and first-order uncertainty, and rejects near-nadir viewpoints, unverified calibration, excessive skew, or unphysical heights.
  - `triangulate_point_from_rays` & `estimate_height_multi_view_triangulation`: linear least-squares ray triangulation for 2+ calibrated views with baseline, convergence angle, positive-depth, ray-residual, and pole-tilt guards.
  - `estimate_height_basic_pinhole`: rejects `depth_source="drone_altitude"`.

---

## Phase 5 — Observation Selection & Local DB Audit

Implemented in `backend/app/engines/geometry/observation_selector.py`:
- Reuses `TrackObservation`, `PhysicalPoleAsset`, and `full_view_selector` (`assess_crop_image_metrics`, `_border_margins_and_clips`, `load_unannotated_observation_crop`).
- `assess_observation_for_height` filters and scores observations on: full pole visibility (top & bottom unclipped), vertical aspect ratio (`>= 1.35`), pole pixel size (`>= 60 px` tall), image sharpness, oblique camera viewing angle (rejecting near-nadir `|pitch + 90| < 12°` and missing pitch), and telemetry/sync completeness (`GPS`, `rel_alt`, `focal_len`, `sync_error_ms`).
- `select_multi_view_height_pairs` identifies baseline-diverse (`1.5–80 m`) and angle-diverse observation pairs for triangulation.

### Read-Only Audit Results on Local `data/msedcl.db` Tracks (187 tracks, 975 observations)
- **Mavic 4 Pro runs** (`Real DJI Complete Automation`: 11 tracks / 11 obs; `Atharv Hotel`: 59 tracks / 201 obs): **0 eligible** (`100%` rejected by `missing_camera_gimbal_pitch`).
- **DJI M3T runs**:
  - `ZP Quarter 2`: 244 / 296 observations eligible (`52` rejected: 20 top-clipped, 17 bottom-clipped, 18 non-vertical aspect, 11 near-nadir, 5 small pixel size).
  - `zp`: 208 / 243 eligible (`35` rejected: 23 near-nadir, 21 non-vertical aspect, 9 top-clipped, 8 bottom-clipped).
  - `last6` (`Agrasen HT`): 55 / 95 eligible (`40` rejected: 27 near-nadir, 19 non-vertical aspect, 8 top-clipped, 2 bottom-clipped).
  - `Test 01` (`Gokul Nagari`): 39 / 41 eligible.
  - `test2`: 39 / 45 eligible.
  - `zp test`: 39 / 44 eligible.
