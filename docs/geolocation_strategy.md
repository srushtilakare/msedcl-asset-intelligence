# Geolocation Strategy and Limitations

## 1. Detection-Guided Neighbouring GPS Consistency

Original DJI `.SRT` files record the **drone's GPS position**, not directly the physical base of an electrical pole. To produce a consistent initial estimate without fabricating unverified geometric parameters:

1. Select the best **top-view observation** (`select_best_top_view`) for each tracked physical pole (`PhysicalPoleAsset`).
2. Locate the synchronized telemetry entry (`selected_telemetry_index`) matching the top-view frame timestamp.
3. Inspect a configurable neighbourhood window of `±N` original telemetry entries (`gps_neighbourhood_frames = 6` by default; diagnostic windows `15`, `30`, `60` are also computed).
4. Count exact repeated `(latitude, longitude)` pairs (`gps_repeat_count`).
5. Cluster valid GPS points using Haversine distance in meters (`gps_cluster_radius_meters = 5.0` m).
6. Select the **cluster medoid** (an actual observed coordinate minimizing sum of distances within the largest local cluster).
7. Compute spatial dispersion in meters (`gps_dispersion_meters`) and an evidence quality score (`coordinate_quality_score` in `[0, 1]`).

## 2. Explicit Review & Safety Rules

- **GPS repetition is not proof of nadir alignment**: High repeat counts often occur because GPS updates slower than a 60 FPS video stream.
- **Multiple poles in one frame**: If `poles_in_selected_frame > 1`, the asset is flagged `coordinate_status = "requires_review"` (`review_required = True`) because drone GPS alone cannot separate distinct poles in the same frame.
- **Low top-view suitability or high dispersion**: Flags `coordinate_status = "requires_review"`.
- **Missing telemetry**: Sets `latitude = None`, `longitude = None`, `coordinate_status = "unavailable"` (never `0.0`).
- **Verified status**: `coordinate_status = "verified"` is assigned ONLY after authorized human review (`POST /api/v1/assets/{asset_id}/review`).

## 3. Limitations & Future Geometric Extension

The initial method estimates drone proximity at the selected top-view frame and does **not** claim meter-level physical pole accuracy without field verification.

`backend/app/engines/geolocation/pole_geolocation.py` defines `BaseGeometricGeolocationExtension` and `GeolocationExtensionContext` for future integration of:
- Camera intrinsics & calibration
- Gimbal pitch/roll/yaw and drone yaw
- Ray projection onto terrain elevation (DEM)
- Multi-view triangulation and orthomosaic alignment
