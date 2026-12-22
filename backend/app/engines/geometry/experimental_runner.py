"""Standalone experimental runner for Priority 02 real-world pole height estimation.

Reads extracted observation metadata + optional manual endpoint annotations,
runs automatic shaft endpoint detection, executes Methods A/B/C/D, aggregates
multi-observation estimates, performs parameter sensitivity perturbation analysis,
and generates all required reports under `reports/height_estimation/`.
"""

from __future__ import annotations

import csv
import html
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.engines.geolocation.geo_utils import haversine_meters, is_valid_coordinate
from backend.app.engines.geometry.camera_models import (
    CameraCalibrationProfile,
    build_camera_intrinsics,
    build_intrinsics_from_dji_srt,
    pixel_to_world_ray,
)
from backend.app.engines.geometry.endpoint_detector import detect_pole_endpoints_in_bbox
from backend.app.engines.geometry.pole_height_prototype import (
    MultiViewObservationInput,
    estimate_height_basic_pinhole,
    estimate_height_multi_view_triangulation,
    estimate_height_single_view_ground_plane,
)


def _sf(val: Any) -> float | None:
    if val is None or val == "" or isinstance(val, bool):
        return None
    try:
        out = float(val)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def _load_annotations(annotations_csv: Path) -> dict[str, dict[str, str]]:
    if not annotations_csv.is_file():
        return {}
    with annotations_csv.open("r", encoding="utf-8", newline="") as fh:
        return {row["observation_id"]: row for row in csv.DictReader(fh) if row.get("observation_id")}


def _estimate_gps_assisted_ray_height(
    *,
    intrinsics,
    camera_height_above_ground_m: float,
    drone_lat: float,
    drone_lon: float,
    asset_lat: float | None,
    asset_lon: float | None,
    asset_gps_dispersion_m: float | None,
    gimbal_yaw_deg: float,
    gimbal_pitch_deg: float,
    gimbal_roll_deg: float,
    base_pixel: tuple[float, float],
    top_pixel: tuple[float, float],
) -> dict[str, Any]:
    """Method C: Horizontal camera-to-pole range from top-view GPS + 3D viewing ray slopes."""
    if not (is_valid_coordinate(drone_lat, drone_lon) and is_valid_coordinate(asset_lat, asset_lon)):
        return {
            "valid": False,
            "height_m": None,
            "horizontal_distance_m": None,
            "uncertainty_m": None,
            "rejection_reason": "missing_gps_coordinate",
        }
    assert asset_lat is not None and asset_lon is not None
    d_horiz = haversine_meters(drone_lat, drone_lon, asset_lat, asset_lon)
    if d_horiz < 2.0:
        return {
            "valid": False,
            "height_m": None,
            "horizontal_distance_m": round(d_horiz, 3),
            "uncertainty_m": None,
            "rejection_reason": "gps_horizontal_distance_too_small_circular_overhead",
        }

    ray_base = pixel_to_world_ray(
        base_pixel[0],
        base_pixel[1],
        intrinsics,
        gimbal_yaw_deg=gimbal_yaw_deg,
        gimbal_pitch_deg=gimbal_pitch_deg,
        gimbal_roll_deg=gimbal_roll_deg,
    )
    ray_top = pixel_to_world_ray(
        top_pixel[0],
        top_pixel[1],
        intrinsics,
        gimbal_yaw_deg=gimbal_yaw_deg,
        gimbal_pitch_deg=gimbal_pitch_deg,
        gimbal_roll_deg=gimbal_roll_deg,
    )
    b_xy = math.hypot(float(ray_base[0]), float(ray_base[1]))
    t_xy = math.hypot(float(ray_top[0]), float(ray_top[1]))
    if b_xy < 0.08 or t_xy < 0.08:
        return {
            "valid": False,
            "height_m": None,
            "horizontal_distance_m": round(d_horiz, 3),
            "uncertainty_m": None,
            "rejection_reason": "near_vertical_ray_unusable_for_gps_horizontal_projection",
        }

    z_base = camera_height_above_ground_m + d_horiz * (float(ray_base[2]) / b_xy)
    z_top = camera_height_above_ground_m + d_horiz * (float(ray_top[2]) / t_xy)
    height_m = z_top - z_base
    if height_m < 1.5 or height_m > 45.0:
        return {
            "valid": False,
            "height_m": round(height_m, 3),
            "horizontal_distance_m": round(d_horiz, 3),
            "uncertainty_m": None,
            "rejection_reason": "physically_inconsistent_height",
        }

    gps_unc_m = max(3.0, float(asset_gps_dispersion_m or 0.0))
    unc_m = height_m * (gps_unc_m / d_horiz)
    return {
        "valid": True,
        "height_m": round(height_m, 3),
        "horizontal_distance_m": round(d_horiz, 3),
        "uncertainty_m": round(unc_m, 3),
        "z_base_at_gps_m": round(z_base, 3),
        "rejection_reason": None,
    }


def _mad_filter(values: list[float]) -> tuple[list[float], list[float]]:
    if len(values) < 3:
        return list(values), []
    med = statistics.median(values)
    abs_devs = [abs(v - med) for v in values]
    mad = statistics.median(abs_devs)
    thresh = max(2.5, 3.0 * 1.4826 * mad)
    accepted = [v for v in values if abs(v - med) <= thresh]
    rejected = [v for v in values if abs(v - med) > thresh]
    return accepted, rejected


def _compute_sensitivity_rows(
    sample_row: dict[str, Any],
    base_px: tuple[float, float],
    top_px: tuple[float, float],
) -> list[dict[str, Any]]:
    """Run controlled perturbation sensitivity analysis across all 10+ geometry parameters."""
    iw = int(sample_row["image_width"])
    ih = int(sample_row["image_height"])
    fl = float(sample_row["focal_length_35mm_equiv"])
    dz = float(sample_row["dzoom_ratio"])
    rel_alt = float(sample_row["relative_altitude_m"])
    yaw = float(sample_row["gimbal_yaw_deg"])
    pitch = float(sample_row["gimbal_pitch_deg"])
    roll = float(sample_row["gimbal_roll_deg"])

    k_base = build_intrinsics_from_dji_srt(
        srt_focal_length_mm=fl, dzoom_ratio=dz, image_width=iw, image_height=ih, allow_approximate=True
    )
    ref_res = estimate_height_single_view_ground_plane(
        intrinsics=k_base,
        camera_height_above_ground_m=rel_alt,
        gimbal_yaw_deg=yaw,
        gimbal_pitch_deg=pitch,
        gimbal_roll_deg=roll,
        base_pixel=base_px,
        top_pixel=top_px,
        require_verified_calibration=False,
    )
    if not ref_res.valid or ref_res.estimated_height_m is None:
        return []
    h0 = ref_res.estimated_height_m

    cases: list[tuple[str, str, Any]] = [
        ("focal_length_35mm_equiv", "+5% focal length (approx calibration error)", lambda: estimate_height_single_view_ground_plane(
            intrinsics=build_intrinsics_from_dji_srt(srt_focal_length_mm=fl * 1.05, dzoom_ratio=dz, image_width=iw, image_height=ih, allow_approximate=True),
            camera_height_above_ground_m=rel_alt, gimbal_yaw_deg=yaw, gimbal_pitch_deg=pitch, gimbal_roll_deg=roll,
            base_pixel=base_px, top_pixel=top_px, require_verified_calibration=False,
        )),
        ("focal_length_ref_convention", "width_36mm vs diagonal_35mm (+4.8% fx)", lambda: estimate_height_single_view_ground_plane(
            intrinsics=build_intrinsics_from_dji_srt(srt_focal_length_mm=fl, dzoom_ratio=dz, image_width=iw, image_height=ih, allow_approximate=True, equiv_35mm_reference="width_36mm"),
            camera_height_above_ground_m=rel_alt, gimbal_yaw_deg=yaw, gimbal_pitch_deg=pitch, gimbal_roll_deg=roll,
            base_pixel=base_px, top_pixel=top_px, require_verified_calibration=False,
        )),
        ("digital_zoom_double_count", "Simulated 2.0x double-counted zoom bug", lambda: estimate_height_single_view_ground_plane(
            intrinsics=build_camera_intrinsics(CameraCalibrationProfile(
                profile_id="sim_double_zoom", drone_model="DJI M3T", camera_model="Wide",
                reference_width=iw, reference_height=ih, equivalent_35mm_focal_length_mm=fl,
                focal_length_includes_zoom=False, calibration_status="approximate_from_35mm_equiv",
            ), iw, ih, dzoom_ratio=2.0, allow_approximate=True),
            camera_height_above_ground_m=rel_alt, gimbal_yaw_deg=yaw, gimbal_pitch_deg=pitch, gimbal_roll_deg=roll,
            base_pixel=base_px, top_pixel=top_px, require_verified_calibration=False,
        )),
        ("lens_distortion", "Radial distortion k1=-0.12 uncalibrated", lambda: estimate_height_single_view_ground_plane(
            intrinsics=build_camera_intrinsics(CameraCalibrationProfile(
                profile_id="sim_dist", drone_model="DJI M3T", camera_model="Wide",
                reference_width=iw, reference_height=ih, fx=k_base.fx, fy=k_base.fy, cx=k_base.cx, cy=k_base.cy,
                dist_coeffs=(-0.12, 0.04, 0.0, 0.0, 0.0), calibration_status="verified_calibration",
            ), iw, ih),
            camera_height_above_ground_m=rel_alt, gimbal_yaw_deg=yaw, gimbal_pitch_deg=pitch, gimbal_roll_deg=roll,
            base_pixel=base_px, top_pixel=top_px, require_verified_calibration=False,
        )),
        ("endpoint_pixel_coordinates", "+-5 px top/base endpoint shift", lambda: estimate_height_single_view_ground_plane(
            intrinsics=k_base, camera_height_above_ground_m=rel_alt, gimbal_yaw_deg=yaw, gimbal_pitch_deg=pitch, gimbal_roll_deg=roll,
            base_pixel=(base_px[0], base_px[1] + 5.0), top_pixel=(top_px[0], top_px[1] - 5.0), require_verified_calibration=False,
        )),
        ("gimbal_pitch", "+2.0 deg pitch perturbation", lambda: estimate_height_single_view_ground_plane(
            intrinsics=k_base, camera_height_above_ground_m=rel_alt, gimbal_yaw_deg=yaw, gimbal_pitch_deg=pitch + 2.0, gimbal_roll_deg=roll,
            base_pixel=base_px, top_pixel=top_px, require_verified_calibration=False,
        )),
        ("gimbal_yaw", "+3.0 deg yaw perturbation (single-view)", lambda: estimate_height_single_view_ground_plane(
            intrinsics=k_base, camera_height_above_ground_m=rel_alt, gimbal_yaw_deg=yaw + 3.0, gimbal_pitch_deg=pitch, gimbal_roll_deg=roll,
            base_pixel=base_px, top_pixel=top_px, require_verified_calibration=False,
        )),
        ("gimbal_roll", "+2.0 deg roll perturbation", lambda: estimate_height_single_view_ground_plane(
            intrinsics=k_base, camera_height_above_ground_m=rel_alt, gimbal_yaw_deg=yaw, gimbal_pitch_deg=pitch, gimbal_roll_deg=roll + 2.0,
            base_pixel=base_px, top_pixel=top_px, require_verified_calibration=False,
        )),
        ("relative_altitude", "+1.5 m barometric rel_alt drift", lambda: estimate_height_single_view_ground_plane(
            intrinsics=k_base, camera_height_above_ground_m=rel_alt + 1.5, gimbal_yaw_deg=yaw, gimbal_pitch_deg=pitch, gimbal_roll_deg=roll,
            base_pixel=base_px, top_pixel=top_px, require_verified_calibration=False,
        )),
        ("ground_elevation", "+1.5 m pole base ground higher than takeoff", lambda: estimate_height_single_view_ground_plane(
            intrinsics=k_base, camera_height_above_ground_m=max(2.0, rel_alt - 1.5), gimbal_yaw_deg=yaw, gimbal_pitch_deg=pitch, gimbal_roll_deg=roll,
            base_pixel=base_px, top_pixel=top_px, require_verified_calibration=False,
        )),
        ("timestamp_sync", "+100 ms sync lag (~0.5 deg pitch/pan drift)", lambda: estimate_height_single_view_ground_plane(
            intrinsics=k_base, camera_height_above_ground_m=rel_alt + 0.05, gimbal_yaw_deg=yaw + 0.5, gimbal_pitch_deg=pitch + 0.5, gimbal_roll_deg=roll,
            base_pixel=base_px, top_pixel=top_px, require_verified_calibration=False,
        )),
    ]

    rows: list[dict[str, Any]] = []
    for param, desc, fn in cases:
        res = fn()
        h_pert = res.estimated_height_m
        delta = round(h_pert - h0, 3) if (h_pert is not None) else None
        pct = round(100.0 * delta / h0, 2) if (delta is not None and h0 > 0) else None
        rows.append(
            {
                "observation_id": sample_row["observation_id"],
                "parameter": param,
                "perturbation": desc,
                "baseline_height_m": h0,
                "perturbed_height_m": h_pert,
                "delta_height_m": delta,
                "delta_percent": pct,
                "perturbed_valid": res.valid,
                "rejection_reasons": ";".join(res.rejection_reasons),
            }
        )

    # GPS accuracy sensitivity on Method C if asset coordinates exist
    d_lat = _sf(sample_row.get("drone_latitude"))
    d_lon = _sf(sample_row.get("drone_longitude"))
    a_lat = _sf(sample_row.get("asset_latitude"))
    a_lon = _sf(sample_row.get("asset_longitude"))
    if d_lat and d_lon and a_lat and a_lon:
        gps_base = _estimate_gps_assisted_ray_height(
            intrinsics=k_base, camera_height_above_ground_m=rel_alt,
            drone_lat=d_lat, drone_lon=d_lon, asset_lat=a_lat, asset_lon=a_lon,
            asset_gps_dispersion_m=None, gimbal_yaw_deg=yaw, gimbal_pitch_deg=pitch,
            gimbal_roll_deg=roll, base_pixel=base_px, top_pixel=top_px,
        )
        if gps_base["valid"]:
            h_gps0 = gps_base["height_m"]
            d_gps0 = gps_base["horizontal_distance_m"]
            # +3.0 m horizontal GPS error
            h_gps_pert = round(h_gps0 * ((d_gps0 + 3.0) / d_gps0), 3)
            rows.append(
                {
                    "observation_id": sample_row["observation_id"],
                    "parameter": "gps_accuracy_method_c",
                    "perturbation": "+3.0 m horizontal GPS error (Method C)",
                    "baseline_height_m": h_gps0,
                    "perturbed_height_m": h_gps_pert,
                    "delta_height_m": round(h_gps_pert - h_gps0, 3),
                    "delta_percent": round(100.0 * 3.0 / d_gps0, 2),
                    "perturbed_valid": True,
                    "rejection_reasons": "",
                }
            )
    return rows


def run_experiment(
    *,
    selection_csv: Path = Path("reports/height_estimation/selected_measurement_observations.csv"),
    annotations_csv: Path = Path("reports/height_estimation/pole_endpoint_annotations.csv"),
    out_dir: Path = Path("reports/height_estimation"),
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not selection_csv.is_file():
        raise FileNotFoundError(f"Selection CSV not found: {selection_csv}")

    with selection_csv.open("r", encoding="utf-8", newline="") as fh:
        selected_rows = list(csv.DictReader(fh))
    annotations = _load_annotations(annotations_csv)

    manual_annotated_count = sum(
        1 for a in annotations.values() if a.get("status") == "annotated"
    )
    manual_skipped_count = sum(
        1 for a in annotations.values() if a.get("status") == "skipped"
    )

    candidate_rows: list[dict[str, Any]] = []
    auto_val_rows: list[dict[str, Any]] = []
    obs_by_asset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    mv_inputs_by_asset: dict[str, list[MultiViewObservationInput]] = defaultdict(list)
    sensitivity_sample: tuple[dict[str, Any], tuple[float, float], tuple[float, float]] | None = None

    for row in selected_rows:
        oid = row["observation_id"]
        asset_key = f"{row['survey_name']}::{row['asset_code']}"
        ann = annotations.get(oid, {})
        ann_status = ann.get("status", "pending")
        skip_reason = ann.get("skip_reason", "")

        frame_path = Path(row["extracted_frame_path"])
        img_bgr = cv2.imread(str(frame_path)) if frame_path.is_file() else None
        bbox = [
            float(row["bbox_x1"]),
            float(row["bbox_y1"]),
            float(row["bbox_x2"]),
            float(row["bbox_y2"]),
        ]

        # Always run Section 8 automatic shaft endpoint detector for validation comparison
        auto_ep = detect_pole_endpoints_in_bbox(img_bgr, bbox) if img_bgr is not None else None

        has_manual = (
            ann_status == "annotated"
            and _sf(ann.get("top_u_px")) is not None
            and _sf(ann.get("top_v_px")) is not None
            and _sf(ann.get("base_u_px")) is not None
            and _sf(ann.get("base_v_px")) is not None
        )

        if has_manual:
            ep_source = "manual_annotation"
            top_px = (float(ann["top_u_px"]), float(ann["top_v_px"]))
            base_px = (float(ann["base_u_px"]), float(ann["base_v_px"]))
        elif ann_status == "skipped":
            ep_source = "skipped_manual"
            top_px = None
            base_px = None
        elif auto_ep is not None and auto_ep.success and auto_ep.top_pixel and auto_ep.base_pixel:
            ep_source = "automatic_hough_shaft"
            top_px = auto_ep.top_pixel
            base_px = auto_ep.base_pixel
        else:
            ep_source = "unavailable"
            top_px = None
            base_px = None

        iw = int(row["image_width"])
        ih = int(row["image_height"])
        fl = _sf(row["focal_length_35mm_equiv"])
        dz = _sf(row["dzoom_ratio"]) or 1.0
        rel_alt = _sf(row["relative_altitude_m"])
        yaw = _sf(row["gimbal_yaw_deg"])
        pitch = _sf(row["gimbal_pitch_deg"])
        roll = _sf(row["gimbal_roll_deg"]) or 0.0
        d_lat = _sf(row["drone_latitude"])
        d_lon = _sf(row["drone_longitude"])
        a_lat = _sf(row["asset_latitude"])
        a_lon = _sf(row["asset_longitude"])
        gps_disp = _sf(row["asset_gps_dispersion_m"])

        intrinsics = None
        if fl and fl > 0:
            intrinsics = build_intrinsics_from_dji_srt(
                srt_focal_length_mm=fl,
                dzoom_ratio=dz,
                image_width=iw,
                image_height=ih,
                drone_model="DJI M3T",
                allow_approximate=True,
            )

        # Method B: Pose-Aware Single-View Ground-Plane
        b_res = None
        c_res = None
        a_res = None

        if ann_status == "skipped":
            m_status = skip_reason if skip_reason in {"pole_top_not_visible", "pole_base_not_visible"} else "requires_manual_review"
            rej_list = [skip_reason or "skipped_by_annotator"]
        elif pitch is None or yaw is None:
            m_status = "missing_camera_orientation"
            rej_list = ["missing_camera_orientation"]
        elif rel_alt is None or rel_alt <= 1.0:
            m_status = "missing_ground_reference"
            rej_list = ["missing_relative_altitude"]
        elif intrinsics is None:
            m_status = "insufficient_metric_scale"
            rej_list = ["missing_intrinsics"]
        elif top_px is None or base_px is None:
            m_status = "geometric_calculation_failure"
            rej_list = [auto_ep.failure_reason if auto_ep else "endpoints_unavailable"]
        else:
            b_res = estimate_height_single_view_ground_plane(
                intrinsics=intrinsics,
                camera_height_above_ground_m=rel_alt,
                gimbal_yaw_deg=yaw,
                gimbal_pitch_deg=pitch,
                gimbal_roll_deg=roll,
                base_pixel=base_px,
                top_pixel=top_px,
                require_verified_calibration=False,
            )
            rej_list = list(b_res.rejection_reasons)
            if b_res.valid:
                m_status = "valid_experimental_estimate" if has_manual else "approximate_calibration"
            elif "near_nadir_viewing_angle_insufficient_vertical_parallax" in rej_list:
                m_status = "insufficient_metric_scale"
            else:
                m_status = "geometric_calculation_failure"

            if d_lat is not None and d_lon is not None:
                c_res = _estimate_gps_assisted_ray_height(
                    intrinsics=intrinsics,
                    camera_height_above_ground_m=rel_alt,
                    drone_lat=d_lat,
                    drone_lon=d_lon,
                    asset_lat=a_lat,
                    asset_lon=a_lon,
                    asset_gps_dispersion_m=gps_disp,
                    gimbal_yaw_deg=yaw,
                    gimbal_pitch_deg=pitch,
                    gimbal_roll_deg=roll,
                    base_pixel=base_px,
                    top_pixel=top_px,
                )

            # Method A: Basic Pinhole using independent horizontal depth (GPS depth if valid, else ground intersection range)
            depth_for_a = None
            depth_src_a = ""
            if c_res and c_res["valid"] and c_res["horizontal_distance_m"]:
                depth_for_a = float(c_res["horizontal_distance_m"])
                depth_src_a = "gps_horizontal_distance_method_c"
            elif b_res and b_res.valid and b_res.horizontal_distance_m:
                depth_for_a = float(b_res.horizontal_distance_m)
                depth_src_a = "ground_plane_horizontal_distance_method_b"

            if depth_for_a is not None:
                span_px = math.hypot(top_px[0] - base_px[0], top_px[1] - base_px[1])
                a_res = estimate_height_basic_pinhole(
                    pole_pixel_height=span_px,
                    focal_length_px=intrinsics.fy,
                    camera_to_pole_depth_m=depth_for_a,
                    calibration_status=intrinsics.calibration_status,
                    require_verified_calibration=False,
                    depth_source=depth_src_a,
                )

            if b_res.valid and (sensitivity_sample is None or has_manual):
                sensitivity_sample = (row, base_px, top_px)

            if b_res.valid and d_lat is not None and d_lon is not None:
                mv_inputs_by_asset[asset_key].append(
                    MultiViewObservationInput(
                        observation_id=oid,
                        intrinsics=intrinsics,
                        latitude=d_lat,
                        longitude=d_lon,
                        altitude_m=rel_alt,
                        gimbal_yaw_deg=yaw,
                        gimbal_pitch_deg=pitch,
                        gimbal_roll_deg=roll,
                        base_pixel=base_px,
                        top_pixel=top_px,
                    )
                )

        # Automatic endpoint validation row
        man_span = (
            round(math.hypot(float(ann["top_u_px"]) - float(ann["base_u_px"]), float(ann["top_v_px"]) - float(ann["base_v_px"])), 2)
            if has_manual
            else "PENDING_MANUAL_ANNOTATION"
        )
        auto_span = (
            round(math.hypot(auto_ep.top_pixel[0] - auto_ep.base_pixel[0], auto_ep.top_pixel[1] - auto_ep.base_pixel[1]), 2)
            if (auto_ep and auto_ep.success and auto_ep.top_pixel and auto_ep.base_pixel)
            else ""
        )
        top_err_px = (
            round(math.hypot(auto_ep.top_pixel[0] - float(ann["top_u_px"]), auto_ep.top_pixel[1] - float(ann["top_v_px"])), 2)
            if (has_manual and auto_ep and auto_ep.success and auto_ep.top_pixel)
            else ("PENDING_MANUAL_ANNOTATION" if not has_manual else "")
        )
        base_err_px = (
            round(math.hypot(auto_ep.base_pixel[0] - float(ann["base_u_px"]), auto_ep.base_pixel[1] - float(ann["base_v_px"])), 2)
            if (has_manual and auto_ep and auto_ep.success and auto_ep.base_pixel)
            else ("PENDING_MANUAL_ANNOTATION" if not has_manual else "")
        )

        # Compare auto vs manual height when manual exists
        auto_h_b = None
        if auto_ep and auto_ep.success and auto_ep.top_pixel and auto_ep.base_pixel and intrinsics and rel_alt and yaw is not None and pitch is not None:
            auto_b_tmp = estimate_height_single_view_ground_plane(
                intrinsics=intrinsics,
                camera_height_above_ground_m=rel_alt,
                gimbal_yaw_deg=yaw,
                gimbal_pitch_deg=pitch,
                gimbal_roll_deg=roll,
                base_pixel=auto_ep.base_pixel,
                top_pixel=auto_ep.top_pixel,
                require_verified_calibration=False,
            )
            auto_h_b = auto_b_tmp.estimated_height_m if auto_b_tmp.valid else None

        auto_val_rows.append(
            {
                "observation_id": oid,
                "survey_name": row["survey_name"],
                "asset_code": row["asset_code"],
                "manual_status": ann_status,
                "auto_success": auto_ep.success if auto_ep else False,
                "auto_failure_reason": auto_ep.failure_reason if auto_ep else "frame_missing",
                "auto_shaft_angle_deg": auto_ep.shaft_angle_deg if auto_ep else "",
                "auto_continuity_ratio": auto_ep.shaft_continuity_ratio if auto_ep else "",
                "auto_confidence": auto_ep.confidence if auto_ep else 0.0,
                "auto_top_px": f"{auto_ep.top_pixel}" if (auto_ep and auto_ep.top_pixel) else "",
                "auto_base_px": f"{auto_ep.base_pixel}" if (auto_ep and auto_ep.base_pixel) else "",
                "manual_top_px": f"({ann['top_u_px']}, {ann['top_v_px']})" if has_manual else "PENDING_MANUAL_ANNOTATION",
                "manual_base_px": f"({ann['base_u_px']}, {ann['base_v_px']})" if has_manual else "PENDING_MANUAL_ANNOTATION",
                "auto_span_px": auto_span,
                "manual_span_px": man_span,
                "top_error_px": top_err_px,
                "base_error_px": base_err_px,
                "auto_method_b_height_m": auto_h_b if auto_h_b is not None else "",
                "manual_method_b_height_m": (
                    b_res.estimated_height_m if (has_manual and b_res and b_res.valid) else "PENDING_MANUAL_ANNOTATION"
                ),
                "height_error_m": (
                    round(auto_h_b - b_res.estimated_height_m, 3)
                    if (has_manual and auto_h_b is not None and b_res and b_res.valid and b_res.estimated_height_m is not None)
                    else ("PENDING_MANUAL_ANNOTATION" if not has_manual else "")
                ),
            }
        )

        cand_rec = {
            "survey_id": row["survey_id"],
            "survey_name": row["survey_name"],
            "asset_id": row["asset_id"],
            "asset_code": row["asset_code"],
            "pole_category": row["pole_category"],
            "observation_id": oid,
            "frame_index": row["frame_index"],
            "extracted_frame_path": row["extracted_frame_path"],
            "endpoint_source": ep_source,
            "manual_annotation_status": ann_status,
            "top_u_px": round(top_px[0], 2) if top_px else "",
            "top_v_px": round(top_px[1], 2) if top_px else "",
            "base_u_px": round(base_px[0], 2) if base_px else "",
            "base_v_px": round(base_px[1], 2) if base_px else "",
            "focal_length_35mm_equiv": fl,
            "dzoom_ratio": dz,
            "fx_px_approx": round(intrinsics.fx, 2) if intrinsics else "",
            "gimbal_pitch_deg": pitch,
            "gimbal_yaw_deg": yaw,
            "relative_altitude_m": rel_alt,
            "method_a_basic_pinhole_m": a_res.estimated_height_m if (a_res and a_res.valid) else "",
            "method_b_single_view_m": b_res.estimated_height_m if (b_res and b_res.valid) else "",
            "method_b_uncertainty_m": b_res.uncertainty_m if (b_res and b_res.valid) else "",
            "method_b_horiz_dist_m": b_res.horizontal_distance_m if b_res else "",
            "method_b_skew_residual_m": b_res.ray_skew_residual_m if b_res else "",
            "method_c_gps_assisted_m": c_res["height_m"] if (c_res and c_res["valid"]) else "",
            "method_c_gps_horiz_dist_m": c_res["horizontal_distance_m"] if c_res else "",
            "method_c_uncertainty_m": c_res["uncertainty_m"] if (c_res and c_res["valid"]) else "",
            "measurement_status": m_status,
            "calibration_status": intrinsics.calibration_status if intrinsics else "uncalibrated",
            "rejection_reasons": ";".join(rej_list),
            "_raw_row": row,
            "_b_res": b_res,
            "_c_res": c_res,
            "_a_res": a_res,
            "_auto_ep": auto_ep,
        }
        candidate_rows.append(cand_rec)
        obs_by_asset[asset_key].append(cand_rec)

    # Aggregate per physical asset + Method D Multi-View Triangulation
    method_comp_rows: list[dict[str, Any]] = []
    for asset_key, items in obs_by_asset.items():
        first = items[0]
        b_vals = [float(it["method_b_single_view_m"]) for it in items if it["method_b_single_view_m"] != ""]
        c_vals = [float(it["method_c_gps_assisted_m"]) for it in items if it["method_c_gps_assisted_m"] != ""]
        a_vals = [float(it["method_a_basic_pinhole_m"]) for it in items if it["method_a_basic_pinhole_m"] != ""]

        b_acc, b_rej = _mad_filter(b_vals)
        b_med = round(statistics.median(b_acc), 3) if b_acc else None
        b_std = round(statistics.pstdev(b_acc), 3) if len(b_acc) > 1 else 0.0 if b_acc else None
        b_iqr = (
            round(float(np.percentile(b_acc, 75) - np.percentile(b_acc, 25)), 3)
            if len(b_acc) >= 2
            else 0.0
            if b_acc
            else None
        )

        # Method D: Strict 5m / 8deg thresholds + diagnostic relaxed (1.5m / 4deg)
        mv_list = mv_inputs_by_asset.get(asset_key, [])
        d_strict = (
            estimate_height_multi_view_triangulation(
                mv_list,
                require_verified_calibration=False,
                min_baseline_m=5.0,
                min_convergence_angle_deg=8.0,
            )
            if len(mv_list) >= 2
            else None
        )
        d_relaxed = (
            estimate_height_multi_view_triangulation(
                mv_list,
                require_verified_calibration=False,
                min_baseline_m=1.5,
                min_convergence_angle_deg=4.0,
            )
            if len(mv_list) >= 2
            else None
        )

        has_any_manual = any(it["endpoint_source"] == "manual_annotation" for it in items)
        if not b_acc:
            agg_status = first["measurement_status"]
        elif b_std is not None and b_std > 2.5:
            agg_status = "inconsistent_observations"
        elif has_any_manual:
            agg_status = "approximate_calibration"
        else:
            agg_status = "approximate_calibration"

        method_comp_rows.append(
            {
                "survey_id": first["survey_id"],
                "survey_name": first["survey_name"],
                "asset_id": first["asset_id"],
                "asset_code": first["asset_code"],
                "pole_category": first["pole_category"],
                "endpoint_mode": "manual_or_mixed" if has_any_manual else "automatic_experimental_unverified",
                "observations_total": len(items),
                "method_b_accepted_count": len(b_acc),
                "method_b_outlier_rejected_count": len(b_rej),
                "method_a_median_m": round(statistics.median(a_vals), 3) if a_vals else "",
                "method_b_median_m": b_med if b_med is not None else "",
                "method_b_std_m": b_std if b_std is not None else "",
                "method_b_iqr_m": b_iqr if b_iqr is not None else "",
                "method_c_median_m": round(statistics.median(c_vals), 3) if c_vals else "",
                "method_d_strict_5m_8deg_m": d_strict.estimated_height_m if (d_strict and d_strict.valid) else "",
                "method_d_strict_status": (
                    "valid"
                    if (d_strict and d_strict.valid)
                    else (";".join(d_strict.rejection_reasons) if d_strict else "fewer_than_two_views")
                ),
                "method_d_relaxed_diag_m": d_relaxed.estimated_height_m if (d_relaxed and d_relaxed.valid) else "",
                "method_d_baseline_m": (
                    d_strict.diagnostics.get("max_baseline_m")
                    if (d_strict and d_strict.diagnostics)
                    else (d_relaxed.diagnostics.get("max_baseline_m") if (d_relaxed and d_relaxed.diagnostics) else "")
                ),
                "method_d_conv_angle_deg": (
                    d_strict.diagnostics.get("base_convergence_angle_deg")
                    if (d_strict and d_strict.diagnostics)
                    else (d_relaxed.diagnostics.get("base_convergence_angle_deg") if (d_relaxed and d_relaxed.diagnostics) else "")
                ),
                "aggregation_status": agg_status,
                "ground_truth_height_m": "PENDING_FIELD_GROUND_TRUTH",
            }
        )

    # Write CSV reports
    cand_export_cols = [k for k in candidate_rows[0].keys() if not k.startswith("_")] if candidate_rows else []
    if candidate_rows:
        with (out_dir / "real_height_candidates.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cand_export_cols)
            w.writeheader()
            for r in candidate_rows:
                w.writerow({k: r[k] for k in cand_export_cols})

    if method_comp_rows:
        with (out_dir / "height_method_comparison.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(method_comp_rows[0].keys()))
            w.writeheader()
            w.writerows(method_comp_rows)

    if auto_val_rows:
        with (out_dir / "automatic_endpoint_validation.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(auto_val_rows[0].keys()))
            w.writeheader()
            w.writerows(auto_val_rows)

    sens_rows = _compute_sensitivity_rows(*sensitivity_sample) if sensitivity_sample else []
    if sens_rows:
        with (out_dir / "measurement_sensitivity.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(sens_rows[0].keys()))
            w.writeheader()
            w.writerows(sens_rows)

    # Generate HTML Contact Sheet (Section 13)
    contact_html = _render_contact_sheet_html(obs_by_asset, method_comp_rows, manual_annotated_count)
    (out_dir / "measurement_contact_sheet.html").write_text(contact_html, encoding="utf-8")

    # Summary JSON
    valid_b = [r["method_b_median_m"] for r in method_comp_rows if r["method_b_median_m"] != ""]
    summary = {
        "selected_physical_poles": len(obs_by_asset),
        "selected_observations": len(selected_rows),
        "manual_annotations_completed": manual_annotated_count,
        "manual_annotations_skipped": manual_skipped_count,
        "manual_annotations_pending": len(selected_rows) - manual_annotated_count - manual_skipped_count,
        "automatic_endpoint_detection": {
            "attempted": sum(1 for r in auto_val_rows),
            "succeeded": sum(1 for r in auto_val_rows if r["auto_success"]),
            "failed": sum(1 for r in auto_val_rows if not r["auto_success"]),
        },
        "measurable_poles_method_b_count": len(valid_b),
        "measurable_poles_rate": round(len(valid_b) / max(1, len(obs_by_asset)), 3),
        "multi_view_strict_5m_8deg_valid_poles": sum(
            1 for r in method_comp_rows if r["method_d_strict_5m_8deg_m"] != ""
        ),
        "ground_truth_status": "PENDING_FIELD_GROUND_TRUTH (real-world metric accuracy unverified)",
        "calibration_status": "approximate_from_35mm_equiv (no chessboard/factory calibration yet)",
        "method_b_height_range_m": [min(valid_b), max(valid_b)] if valid_b else None,
        "per_asset_summary": method_comp_rows,
    }
    (out_dir / "height_estimation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def _render_contact_sheet_html(
    obs_by_asset: dict[str, list[dict[str, Any]]],
    method_comp_rows: list[dict[str, Any]],
    manual_annotated_count: int,
) -> str:
    comp_by_key = {f"{r['survey_name']}::{r['asset_code']}": r for r in method_comp_rows}
    sections: list[str] = []

    for asset_key, items in obs_by_asset.items():
        comp = comp_by_key.get(asset_key, {})
        cards: list[str] = []
        for it in items:
            raw = it["_raw_row"]
            rel_img = "frames/" + Path(it["extracted_frame_path"]).name
            iw = int(raw["image_width"])
            ih = int(raw["image_height"])
            bx1, by1, bx2, by2 = float(raw["bbox_x1"]), float(raw["bbox_y1"]), float(raw["bbox_x2"]), float(raw["bbox_y2"])
            tu = it["top_u_px"]
            tv = it["top_v_px"]
            bu = it["base_u_px"]
            bv = it["base_v_px"]

            svg_overlays = [
                f'<rect x="{bx1}" y="{by1}" width="{bx2-bx1}" height="{by2-by1}" fill="none" stroke="#38bdf8" stroke-width="4" stroke-dasharray="10,6" />'
            ]
            if tu != "" and tv != "" and bu != "" and bv != "":
                svg_overlays.append(
                    f'<line x1="{tu}" y1="{tv}" x2="{bu}" y2="{bv}" stroke="#facc15" stroke-width="4" />'
                    f'<circle cx="{tu}" cy="{tv}" r="8" fill="#22c55e" stroke="#052e16" stroke-width="2" />'
                    f'<circle cx="{bu}" cy="{bv}" r="8" fill="#ef4444" stroke="#450a0a" stroke-width="2" />'
                )

            b_h = f"{it['method_b_single_view_m']} m (±{it['method_b_uncertainty_m']} m)" if it["method_b_single_view_m"] != "" else "—"
            c_h = f"{it['method_c_gps_assisted_m']} m (±{it['method_c_uncertainty_m']} m)" if it["method_c_gps_assisted_m"] != "" else "—"
            a_h = f"{it['method_a_basic_pinhole_m']} m" if it["method_a_basic_pinhole_m"] != "" else "—"

            cards.append(
                f"""
                <div class="obs-card">
                  <div class="img-box">
                    <img src="{html.escape(rel_img)}" alt="{html.escape(it['observation_id'])}" />
                    <svg viewBox="0 0 {iw} {ih}" preserveAspectRatio="xMidYMid meet">{''.join(svg_overlays)}</svg>
                  </div>
                  <div class="obs-meta">
                    <div><b>{html.escape(it['observation_id'])}</b> · <span class="tag">{html.escape(it['endpoint_source'])}</span></div>
                    <div>Timestamp: {html.escape(str(raw['recording_timestamp'] or raw['playback_timestamp']))} | Drone: DJI M3T</div>
                    <div>Orient: pitch {it['gimbal_pitch_deg']}°, yaw {it['gimbal_yaw_deg']}° | Alt: {it['relative_altitude_m']} m</div>
                    <div>Focal: {it['focal_length_35mm_equiv']}mm (dzoom {it['dzoom_ratio']}x) | Calibration: {html.escape(it['calibration_status'])}</div>
                    <div><b>Method B (Pose+Ground):</b> {b_h} | Skew: {it['method_b_skew_residual_m']} m</div>
                    <div><b>Method C (GPS-Assisted):</b> {c_h} | <b>Method A (Pinhole):</b> {a_h}</div>
                    <div>Status: <b>{html.escape(it['measurement_status'])}</b> {html.escape(it['rejection_reasons'])}</div>
                  </div>
                </div>
                """
            )

        sections.append(
            f"""
            <section class="asset-group">
              <h2>{html.escape(comp.get('survey_name', ''))} / {html.escape(comp.get('asset_code', ''))} ({html.escape(comp.get('pole_category') or 'uncategorized')})</h2>
              <div class="agg-bar">
                <span><b>Method B Median:</b> {comp.get('method_b_median_m') or '—'} m (std={comp.get('method_b_std_m') or '—'} m, accepted={comp.get('method_b_accepted_count')}/{comp.get('observations_total')})</span>
                <span><b>Method C Median:</b> {comp.get('method_c_median_m') or '—'} m</span>
                <span><b>Method D (Multi-View):</b> strict={comp.get('method_d_strict_5m_8deg_m') or 'rejected'} ({html.escape(str(comp.get('method_d_strict_status', '')))}), relaxed_diag={comp.get('method_d_relaxed_diag_m') or '—'} m (baseline={comp.get('method_d_baseline_m') or '—'} m, angle={comp.get('method_d_conv_angle_deg') or '—'}°)</span>
                <span><b>Status:</b> {html.escape(str(comp.get('aggregation_status', '')))}</span>
              </div>
              <div class="obs-grid">{''.join(cards)}</div>
            </section>
            """
        )

    notice = (
        f"Manual annotations completed: {manual_annotated_count}. Observations without manual annotations use experimental automatic shaft endpoints (unverified)."
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>MSEDCL Pole Height Measurement Contact Sheet (Priority 02)</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 20px; background: #0f172a; color: #e2e8f0; }}
  h1 {{ font-size: 20px; margin-bottom: 6px; }}
  .notice {{ background: #1e293b; border: 1px solid #38bdf8; border-radius: 6px; padding: 10px 14px; margin-bottom: 18px; font-size: 13px; }}
  .asset-group {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 14px; margin-bottom: 20px; }}
  .asset-group h2 {{ margin: 0 0 8px 0; font-size: 16px; color: #f8fafc; }}
  .agg-bar {{ display: flex; flex-wrap: wrap; gap: 14px; background: #0f172a; border: 1px solid #334155; border-radius: 6px; padding: 8px 12px; margin-bottom: 12px; font-size: 12px; }}
  .obs-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 12px; }}
  .obs-card {{ background: #0f172a; border: 1px solid #334155; border-radius: 6px; overflow: hidden; }}
  .img-box {{ position: relative; width: 100%; aspect-ratio: 16 / 9; background: #020617; }}
  .img-box img, .img-box svg {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; }}
  .obs-meta {{ padding: 10px; font-size: 11px; line-height: 1.5; font-family: ui-monospace, monospace; }}
  .tag {{ background: #334155; padding: 1px 6px; border-radius: 4px; color: #fcd34d; }}
</style>
</head>
<body>
  <h1>MSEDCL Priority 02 — Experimental Pole Height Contact Sheet</h1>
  <div class="notice">{html.escape(notice)} Ground truth status: <b>PENDING_FIELD_GROUND_TRUTH</b>. Calibration status: <b>approximate_from_35mm_equiv</b>.</div>
  {''.join(sections)}
</body>
</html>"""
