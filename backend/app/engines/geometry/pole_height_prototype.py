"""Isolated pinhole + pose + ground-plane + multi-view pole height estimation prototype."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np

from backend.app.engines.geometry.camera_models import (
    CameraIntrinsics,
    geodetic_to_enu,
    pixel_to_world_ray,
)


@dataclass(frozen=True)
class GroundIntersectionResult:
    """Result of intersecting a world viewing ray with a horizontal ground plane."""

    valid: bool
    point_enu: tuple[float, float, float] | None
    slant_range_m: float | None
    horizontal_distance_m: float | None
    rejection_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TriangulatedPointResult:
    """Result of linear midpoint ray triangulation across 2+ calibrated views."""

    valid: bool
    point_enu: tuple[float, float, float] | None
    mean_ray_distance_m: float | None
    max_ray_distance_m: float | None
    max_baseline_m: float
    max_convergence_angle_deg: float
    depths_m: list[float] = field(default_factory=list)
    rejection_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MultiViewObservationInput:
    """Single calibrated observation with manually or automatically localized pole endpoints."""

    observation_id: str
    intrinsics: CameraIntrinsics
    latitude: float
    longitude: float
    altitude_m: float
    gimbal_yaw_deg: float
    gimbal_pitch_deg: float
    gimbal_roll_deg: float
    base_pixel: tuple[float, float]
    top_pixel: tuple[float, float]
    altitude_reference: str = "relative_to_takeoff"


@dataclass(frozen=True)
class HeightEstimationResult:
    """Structured pole height measurement output with explicit provenance and rejection guards."""

    valid: bool
    method: str
    estimated_height_m: float | None
    uncertainty_m: float | None
    calibration_status: str
    scale_basis: str
    base_point_enu: tuple[float, float, float] | None = None
    top_point_enu: tuple[float, float, float] | None = None
    horizontal_distance_m: float | None = None
    ray_skew_residual_m: float | None = None
    pole_tilt_deg: float | None = None
    rejection_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_bbox_as_pole_endpoints(
    bbox: Sequence[float],
    image_width: int,
    image_height: int,
    *,
    gimbal_pitch_deg: float | None = None,
    border_margin_px: float = 4.0,
    min_aspect_ratio: float = 1.6,
    explicitly_validated_vertical_unclipped: bool = False,
) -> tuple[bool, list[str], tuple[float, float] | None, tuple[float, float] | None]:
    """
    Guard against blindly treating an axis-aligned detector bounding box as exact pole endpoints.

    Returns `(suitable, reasons, suggested_base_px, suggested_top_px)`.
    Unless `explicitly_validated_vertical_unclipped=True`, `suitable` is False because
    raw detector boxes can include crossarms, cables, shadows, or tilted poles.
    """
    reasons: list[str] = []
    if len(bbox) != 4:
        return False, ["invalid_bbox_length"], None, None
    x1, y1, x2, y2 = (float(v) for v in bbox)
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 1.0 or bh <= 1.0:
        return False, ["degenerate_bbox"], None, None

    if (
        x1 <= border_margin_px
        or y1 <= border_margin_px
        or (image_width - x2) <= border_margin_px
        or (image_height - y2) <= border_margin_px
    ):
        reasons.append("bbox_clipped_at_image_border")

    if (bh / max(bw, 1e-6)) < min_aspect_ratio:
        reasons.append("bbox_not_tall_vertical_pole")

    if gimbal_pitch_deg is not None and abs(gimbal_pitch_deg + 90.0) < 12.0:
        reasons.append("near_nadir_view_bbox_not_pole_height")

    if not explicitly_validated_vertical_unclipped:
        reasons.append("unvalidated_raw_bbox_endpoints")

    cx = 0.5 * (x1 + x2)
    base_px = (cx, y2)
    top_px = (cx, y1)
    return len(reasons) == 0, reasons, base_px, top_px


def intersect_ray_with_ground_plane(
    origin_enu: np.ndarray,
    ray_dir_enu: np.ndarray,
    *,
    ground_z_enu: float = 0.0,
    min_downward_cos: float = 0.05,
    max_ground_range_m: float = 400.0,
) -> GroundIntersectionResult:
    """Intersect a unit ENU ray `origin + t * dir` with horizontal ground plane `z = ground_z_enu`."""
    origin = np.asarray(origin_enu, dtype=np.float64)
    direction = np.asarray(ray_dir_enu, dtype=np.float64)
    dz = float(direction[2])

    if dz >= -min_downward_cos:
        return GroundIntersectionResult(
            valid=False,
            point_enu=None,
            slant_range_m=None,
            horizontal_distance_m=None,
            rejection_reason="ray_not_pointing_downward_to_ground",
        )

    t = (float(ground_z_enu) - float(origin[2])) / dz
    if t <= 0.0:
        return GroundIntersectionResult(
            valid=False,
            point_enu=None,
            slant_range_m=None,
            horizontal_distance_m=None,
            rejection_reason="ground_intersection_behind_camera",
        )

    pt = origin + t * direction
    horiz = float(math.hypot(float(pt[0] - origin[0]), float(pt[1] - origin[1])))
    if horiz > max_ground_range_m:
        return GroundIntersectionResult(
            valid=False,
            point_enu=None,
            slant_range_m=t,
            horizontal_distance_m=horiz,
            rejection_reason="grazing_ground_intersection_exceeds_max_range",
        )

    return GroundIntersectionResult(
        valid=True,
        point_enu=(float(pt[0]), float(pt[1]), float(pt[2])),
        slant_range_m=float(t),
        horizontal_distance_m=horiz,
    )


def estimate_height_basic_pinhole(
    *,
    pole_pixel_height: float,
    focal_length_px: float,
    camera_to_pole_depth_m: float,
    calibration_status: str = "verified_calibration",
    require_verified_calibration: bool = True,
    depth_source: str = "measured_horizontal_range",
    min_height_m: float = 1.5,
    max_height_m: float = 45.0,
) -> HeightEstimationResult:
    """
    Basic fronto-parallel pinhole height formula `H = (delta_y * Z) / f_y`.

    Explicitly rejects `depth_source='drone_altitude'` because drone AGL is NOT
    camera-to-pole depth unless the camera is horizontal and depth is separately known.
    """
    rejections: list[str] = []
    if require_verified_calibration and calibration_status != "verified_calibration":
        rejections.append(f"unverified_calibration:{calibration_status}")
    if depth_source == "drone_altitude":
        rejections.append("invalid_depth_source_drone_altitude_is_not_pole_depth")
    if pole_pixel_height <= 1.0:
        rejections.append("invalid_pole_pixel_height")
    if focal_length_px <= 1.0:
        rejections.append("invalid_focal_length_px")
    if camera_to_pole_depth_m <= 0.5:
        rejections.append("invalid_camera_to_pole_depth")

    if rejections:
        return HeightEstimationResult(
            valid=False,
            method="basic_pinhole_known_depth",
            estimated_height_m=None,
            uncertainty_m=None,
            calibration_status=calibration_status,
            scale_basis=depth_source,
            rejection_reasons=rejections,
        )

    h_m = (float(pole_pixel_height) * float(camera_to_pole_depth_m)) / float(focal_length_px)
    if h_m < min_height_m or h_m > max_height_m:
        return HeightEstimationResult(
            valid=False,
            method="basic_pinhole_known_depth",
            estimated_height_m=round(h_m, 3),
            uncertainty_m=None,
            calibration_status=calibration_status,
            scale_basis=depth_source,
            rejection_reasons=["physically_inconsistent_height"],
        )

    return HeightEstimationResult(
        valid=True,
        method="basic_pinhole_known_depth",
        estimated_height_m=round(h_m, 3),
        uncertainty_m=None,
        calibration_status=calibration_status,
        scale_basis=depth_source,
        horizontal_distance_m=round(float(camera_to_pole_depth_m), 3),
        warnings=["assumes_optical_axis_perpendicular_to_vertical_pole"],
    )


def estimate_height_single_view_ground_plane(
    *,
    intrinsics: CameraIntrinsics,
    camera_height_above_ground_m: float,
    gimbal_yaw_deg: float,
    gimbal_pitch_deg: float,
    gimbal_roll_deg: float = 0.0,
    base_pixel: tuple[float, float],
    top_pixel: tuple[float, float],
    require_verified_calibration: bool = True,
    min_nadir_offset_deg: float = 12.0,
    max_ray_skew_m: float = 1.50,
    warn_ray_skew_m: float = 0.65,
    max_ground_range_m: float = 250.0,
    min_height_m: float = 1.5,
    max_height_m: float = 45.0,
    altitude_uncertainty_m: float = 1.5,
    pitch_uncertainty_deg: float = 1.5,
    endpoint_uncertainty_px: float = 3.0,
    altitude_reference: str = "relative_to_takeoff",
    has_local_ground_elevation: bool = False,
) -> HeightEstimationResult:
    """
    Estimate vertical pole height from one pose-aware calibrated image + ground-plane intersection.

    1. Intersect pole base ray with horizontal ground plane (`z = 0`, camera at `z = camera_height_above_ground_m`).
    2. Compute closest intersection of pole top ray with the vertical pole axis `(E_base, N_base, z)`.
    3. Reject near-nadir viewpoints, invalid intersections, excessive ray-to-axis skew, and unphysical heights.
    """
    rejections: list[str] = []
    warnings: list[str] = []

    if require_verified_calibration and not intrinsics.is_verified:
        rejections.append(f"unverified_calibration:{intrinsics.calibration_status}")
    elif not intrinsics.is_verified:
        warnings.append(f"approximate_calibration:{intrinsics.calibration_status}")

    if not math.isfinite(camera_height_above_ground_m) or camera_height_above_ground_m <= 1.0:
        rejections.append("invalid_camera_height_above_ground")

    if altitude_reference in {"drone_altitude", "unknown", ""}:
        rejections.append("invalid_altitude_reference")
    elif not has_local_ground_elevation and altitude_reference == "relative_to_takeoff":
        warnings.append("assumes_flat_ground_at_takeoff_datum")

    nadir_offset = abs(gimbal_pitch_deg + 90.0)
    if nadir_offset < min_nadir_offset_deg:
        rejections.append("near_nadir_viewing_angle_insufficient_vertical_parallax")

    if math.hypot(top_pixel[0] - base_pixel[0], top_pixel[1] - base_pixel[1]) < 8.0:
        rejections.append("pole_pixel_span_too_small")

    if top_pixel[1] >= base_pixel[1]:
        rejections.append("top_pixel_not_above_base_pixel_in_image")

    if rejections:
        return HeightEstimationResult(
            valid=False,
            method="single_view_pose_ground_plane",
            estimated_height_m=None,
            uncertainty_m=None,
            calibration_status=intrinsics.calibration_status,
            scale_basis="camera_height_above_ground_m",
            rejection_reasons=rejections,
            warnings=warnings,
        )

    origin = np.array([0.0, 0.0, float(camera_height_above_ground_m)], dtype=np.float64)
    ray_base = pixel_to_world_ray(
        base_pixel[0],
        base_pixel[1],
        intrinsics,
        gimbal_yaw_deg=gimbal_yaw_deg,
        gimbal_pitch_deg=gimbal_pitch_deg,
        gimbal_roll_deg=gimbal_roll_deg,
    )
    g_res = intersect_ray_with_ground_plane(
        origin,
        ray_base,
        ground_z_enu=0.0,
        max_ground_range_m=max_ground_range_m,
    )
    if not g_res.valid or g_res.point_enu is None:
        return HeightEstimationResult(
            valid=False,
            method="single_view_pose_ground_plane",
            estimated_height_m=None,
            uncertainty_m=None,
            calibration_status=intrinsics.calibration_status,
            scale_basis="camera_height_above_ground_m",
            rejection_reasons=[g_res.rejection_reason or "ground_intersection_failed"],
            warnings=warnings,
        )

    base_pt = np.array(g_res.point_enu, dtype=np.float64)
    ray_top = pixel_to_world_ray(
        top_pixel[0],
        top_pixel[1],
        intrinsics,
        gimbal_yaw_deg=gimbal_yaw_deg,
        gimbal_pitch_deg=gimbal_pitch_deg,
        gimbal_roll_deg=gimbal_roll_deg,
    )

    d_xy = ray_top[:2]
    d_xy_norm2 = float(np.dot(d_xy, d_xy))
    if d_xy_norm2 <= 1e-8:
        return HeightEstimationResult(
            valid=False,
            method="single_view_pose_ground_plane",
            estimated_height_m=None,
            uncertainty_m=None,
            calibration_status=intrinsics.calibration_status,
            scale_basis="camera_height_above_ground_m",
            base_point_enu=g_res.point_enu,
            horizontal_distance_m=g_res.horizontal_distance_m,
            rejection_reasons=["top_ray_vertical_singular_intersection"],
            warnings=warnings,
        )

    delta_xy = base_pt[:2] - origin[:2]
    t_top = float(np.dot(delta_xy, d_xy) / d_xy_norm2)
    if t_top <= 0.0:
        return HeightEstimationResult(
            valid=False,
            method="single_view_pose_ground_plane",
            estimated_height_m=None,
            uncertainty_m=None,
            calibration_status=intrinsics.calibration_status,
            scale_basis="camera_height_above_ground_m",
            base_point_enu=g_res.point_enu,
            horizontal_distance_m=g_res.horizontal_distance_m,
            rejection_reasons=["top_ray_intersection_behind_camera"],
            warnings=warnings,
        )

    top_ray_pt = origin + t_top * ray_top
    skew_m = float(np.linalg.norm(top_ray_pt[:2] - base_pt[:2]))
    est_height = float(top_ray_pt[2])
    top_pt = (float(base_pt[0]), float(base_pt[1]), est_height)
    implied_tilt_deg = math.degrees(math.atan2(skew_m, max(est_height, 0.5)))
    shaft_len_3d_m = math.hypot(est_height, skew_m)
    large_skew_warn = (skew_m > warn_ray_skew_m) or (implied_tilt_deg > 5.0)

    if skew_m > max_ray_skew_m:
        rejections.append("excessive_top_base_ray_skew")
    elif large_skew_warn:
        warnings.append("significant_top_base_ray_skew_or_pole_tilt")
    if est_height < min_height_m or est_height > max_height_m:
        rejections.append("physically_inconsistent_height")

    # First-order sensitivity-based uncertainty estimate
    sens_terms: list[float] = []
    if len(rejections) == 0:
        for d_alt, d_pitch, d_px in (
            (altitude_uncertainty_m, 0.0, 0.0),
            (0.0, pitch_uncertainty_deg, 0.0),
            (0.0, 0.0, endpoint_uncertainty_px),
        ):
            alt_p = camera_height_above_ground_m + d_alt
            pitch_p = gimbal_pitch_deg + d_pitch
            top_p = (top_pixel[0], top_pixel[1] - d_px)
            r_b_p = pixel_to_world_ray(
                base_pixel[0],
                base_pixel[1] + d_px,
                intrinsics,
                gimbal_yaw_deg=gimbal_yaw_deg,
                gimbal_pitch_deg=pitch_p,
                gimbal_roll_deg=gimbal_roll_deg,
            )
            g_p = intersect_ray_with_ground_plane(
                np.array([0.0, 0.0, alt_p], dtype=np.float64),
                r_b_p,
                ground_z_enu=0.0,
                max_ground_range_m=max_ground_range_m * 1.5,
            )
            if g_p.valid and g_p.point_enu is not None:
                r_t_p = pixel_to_world_ray(
                    top_p[0],
                    top_p[1],
                    intrinsics,
                    gimbal_yaw_deg=gimbal_yaw_deg,
                    gimbal_pitch_deg=pitch_p,
                    gimbal_roll_deg=gimbal_roll_deg,
                )
                dxy_p = r_t_p[:2]
                if float(np.dot(dxy_p, dxy_p)) > 1e-8:
                    t_p = float(np.dot(np.array(g_p.point_enu[:2]), dxy_p) / np.dot(dxy_p, dxy_p))
                    if t_p > 0.0:
                        h_p = alt_p + t_p * float(r_t_p[2])
                        sens_terms.append(abs(h_p - est_height))
        uncertainty = float(math.sqrt(sum(s * s for s in sens_terms))) if sens_terms else None
    else:
        uncertainty = None

    return HeightEstimationResult(
        valid=len(rejections) == 0,
        method="single_view_pose_ground_plane",
        estimated_height_m=round(est_height, 3),
        uncertainty_m=round(uncertainty, 3) if uncertainty is not None else None,
        calibration_status=intrinsics.calibration_status,
        scale_basis="camera_height_above_ground_m",
        base_point_enu=g_res.point_enu,
        top_point_enu=top_pt,
        horizontal_distance_m=round(float(g_res.horizontal_distance_m or 0.0), 3),
        ray_skew_residual_m=round(skew_m, 4),
        pole_tilt_deg=round(implied_tilt_deg, 2),
        rejection_reasons=rejections,
        warnings=warnings,
        diagnostics={
            "nadir_offset_deg": round(nadir_offset, 2),
            "base_slant_range_m": round(float(g_res.slant_range_m or 0.0), 3),
            "top_ray_range_m": round(t_top, 3),
            "vertical_height_m": round(est_height, 3),
            "estimated_shaft_length_m": round(shaft_len_3d_m, 3),
            "implied_tilt_deg": round(implied_tilt_deg, 2),
            "large_skew_review_required": bool(large_skew_warn),
            "altitude_reference": altitude_reference,
            "ground_datum_assumption": "verified_local_dem" if has_local_ground_elevation else "flat_ground_plane_at_takeoff_datum",
            "assumes_flat_ground_plane_at_takeoff_datum": not has_local_ground_elevation,
        },
    )


def triangulate_point_from_rays(
    origins_enu: Sequence[np.ndarray],
    dirs_enu: Sequence[np.ndarray],
    *,
    min_baseline_m: float = 1.0,
    min_convergence_angle_deg: float = 3.0,
    max_mean_ray_distance_m: float = 1.5,
) -> TriangulatedPointResult:
    """Triangulate a 3D point in ENU via linear least-squares closest point to N rays."""
    n = len(origins_enu)
    if n < 2 or n != len(dirs_enu):
        return TriangulatedPointResult(
            valid=False,
            point_enu=None,
            mean_ray_distance_m=None,
            max_ray_distance_m=None,
            max_baseline_m=0.0,
            max_convergence_angle_deg=0.0,
            rejection_reason="insufficient_views_for_triangulation",
        )

    origins = [np.asarray(o, dtype=np.float64) for o in origins_enu]
    dirs = [np.asarray(d, dtype=np.float64) / max(float(np.linalg.norm(d)), 1e-12) for d in dirs_enu]

    max_baseline = 0.0
    max_angle = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            b = float(np.linalg.norm(origins[j] - origins[i]))
            max_baseline = max(max_baseline, b)
            cos_a = max(-1.0, min(1.0, float(np.dot(dirs[i], dirs[j]))))
            ang = math.degrees(math.acos(cos_a))
            max_angle = max(max_angle, ang)

    if max_baseline < min_baseline_m:
        return TriangulatedPointResult(
            valid=False,
            point_enu=None,
            mean_ray_distance_m=None,
            max_ray_distance_m=None,
            max_baseline_m=round(max_baseline, 3),
            max_convergence_angle_deg=round(max_angle, 3),
            rejection_reason="insufficient_camera_baseline",
        )
    if max_angle < min_convergence_angle_deg:
        return TriangulatedPointResult(
            valid=False,
            point_enu=None,
            mean_ray_distance_m=None,
            max_ray_distance_m=None,
            max_baseline_m=round(max_baseline, 3),
            max_convergence_angle_deg=round(max_angle, 3),
            rejection_reason="insufficient_ray_convergence_angle",
        )

    A = np.zeros((3, 3), dtype=np.float64)
    b_vec = np.zeros(3, dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    for o, d in zip(origins, dirs):
        P = eye3 - np.outer(d, d)
        A += P
        b_vec += P @ o

    if np.linalg.cond(A) > 1e6:
        return TriangulatedPointResult(
            valid=False,
            point_enu=None,
            mean_ray_distance_m=None,
            max_ray_distance_m=None,
            max_baseline_m=round(max_baseline, 3),
            max_convergence_angle_deg=round(max_angle, 3),
            rejection_reason="ill_conditioned_triangulation_geometry",
        )

    X = np.linalg.solve(A, b_vec)
    depths: list[float] = []
    ray_dists: list[float] = []
    for o, d in zip(origins, dirs):
        diff = X - o
        depth = float(np.dot(diff, d))
        depths.append(depth)
        perp = diff - depth * d
        ray_dists.append(float(np.linalg.norm(perp)))

    if any(depth <= 0.5 for depth in depths):
        return TriangulatedPointResult(
            valid=False,
            point_enu=None,
            mean_ray_distance_m=round(float(np.mean(ray_dists)), 4),
            max_ray_distance_m=round(float(np.max(ray_dists)), 4),
            max_baseline_m=round(max_baseline, 3),
            max_convergence_angle_deg=round(max_angle, 3),
            depths_m=[round(d, 3) for d in depths],
            rejection_reason="triangulated_point_behind_camera",
        )

    mean_d = float(np.mean(ray_dists))
    max_d = float(np.max(ray_dists))
    if mean_d > max_mean_ray_distance_m:
        return TriangulatedPointResult(
            valid=False,
            point_enu=(float(X[0]), float(X[1]), float(X[2])),
            mean_ray_distance_m=round(mean_d, 4),
            max_ray_distance_m=round(max_d, 4),
            max_baseline_m=round(max_baseline, 3),
            max_convergence_angle_deg=round(max_angle, 3),
            depths_m=[round(d, 3) for d in depths],
            rejection_reason="excessive_multi_view_ray_residual",
        )

    return TriangulatedPointResult(
        valid=True,
        point_enu=(float(X[0]), float(X[1]), float(X[2])),
        mean_ray_distance_m=round(mean_d, 4),
        max_ray_distance_m=round(max_d, 4),
        max_baseline_m=round(max_baseline, 3),
        max_convergence_angle_deg=round(max_angle, 3),
        depths_m=[round(d, 3) for d in depths],
    )


def estimate_height_multi_view_triangulation(
    observations: Sequence[MultiViewObservationInput],
    *,
    require_verified_calibration: bool = True,
    min_baseline_m: float = 1.5,
    min_convergence_angle_deg: float = 4.0,
    max_mean_ray_distance_m: float = 1.5,
    max_pole_tilt_deg: float = 15.0,
    min_height_m: float = 1.5,
    max_height_m: float = 45.0,
) -> HeightEstimationResult:
    """
    Estimate 3D pole base & top coordinates and pole height from 2+ calibrated views.

    Scale comes from camera GPS/altitude baselines converted into local WGS84 ENU meters.
    """
    if len(observations) < 2:
        return HeightEstimationResult(
            valid=False,
            method="multi_view_triangulation",
            estimated_height_m=None,
            uncertainty_m=None,
            calibration_status="uncalibrated",
            scale_basis="geodetic_enu_camera_baseline",
            rejection_reasons=["fewer_than_two_observations"],
        )

    rejections: list[str] = []
    warnings: list[str] = []
    cal_statuses = {obs.intrinsics.calibration_status for obs in observations}
    if require_verified_calibration and any(not obs.intrinsics.is_verified for obs in observations):
        rejections.append(f"unverified_calibration:{','.join(sorted(cal_statuses))}")
    elif any(not obs.intrinsics.is_verified for obs in observations):
        warnings.append(f"approximate_calibration:{','.join(sorted(cal_statuses))}")

    alt_refs = {obs.altitude_reference for obs in observations}
    if len(alt_refs) > 1:
        rejections.append("mixed_altitude_references_across_views")

    if rejections:
        return HeightEstimationResult(
            valid=False,
            method="multi_view_triangulation",
            estimated_height_m=None,
            uncertainty_m=None,
            calibration_status=",".join(sorted(cal_statuses)),
            scale_basis="geodetic_enu_camera_baseline",
            rejection_reasons=rejections,
            warnings=warnings,
        )

    ref = observations[0]
    origins: list[np.ndarray] = []
    base_rays: list[np.ndarray] = []
    top_rays: list[np.ndarray] = []

    for obs in observations:
        o_enu = geodetic_to_enu(
            obs.latitude,
            obs.longitude,
            obs.altitude_m,
            ref.latitude,
            ref.longitude,
            0.0,
        )
        origins.append(o_enu)
        base_rays.append(
            pixel_to_world_ray(
                obs.base_pixel[0],
                obs.base_pixel[1],
                obs.intrinsics,
                gimbal_yaw_deg=obs.gimbal_yaw_deg,
                gimbal_pitch_deg=obs.gimbal_pitch_deg,
                gimbal_roll_deg=obs.gimbal_roll_deg,
            )
        )
        top_rays.append(
            pixel_to_world_ray(
                obs.top_pixel[0],
                obs.top_pixel[1],
                obs.intrinsics,
                gimbal_yaw_deg=obs.gimbal_yaw_deg,
                gimbal_pitch_deg=obs.gimbal_pitch_deg,
                gimbal_roll_deg=obs.gimbal_roll_deg,
            )
        )

    tri_base = triangulate_point_from_rays(
        origins,
        base_rays,
        min_baseline_m=min_baseline_m,
        min_convergence_angle_deg=min_convergence_angle_deg,
        max_mean_ray_distance_m=max_mean_ray_distance_m,
    )
    tri_top = triangulate_point_from_rays(
        origins,
        top_rays,
        min_baseline_m=min_baseline_m,
        min_convergence_angle_deg=min_convergence_angle_deg,
        max_mean_ray_distance_m=max_mean_ray_distance_m,
    )

    if not tri_base.valid or tri_base.point_enu is None:
        rejections.append(f"base_{tri_base.rejection_reason}")
    if not tri_top.valid or tri_top.point_enu is None:
        rejections.append(f"top_{tri_top.rejection_reason}")

    if rejections or tri_base.point_enu is None or tri_top.point_enu is None:
        return HeightEstimationResult(
            valid=False,
            method="multi_view_triangulation",
            estimated_height_m=None,
            uncertainty_m=None,
            calibration_status=",".join(sorted(cal_statuses)),
            scale_basis="geodetic_enu_camera_baseline",
            base_point_enu=tri_base.point_enu,
            top_point_enu=tri_top.point_enu,
            rejection_reasons=rejections,
            warnings=warnings,
            diagnostics={"base_triangulation": tri_base.to_dict(), "top_triangulation": tri_top.to_dict()},
        )

    base_vec = np.array(tri_base.point_enu, dtype=np.float64)
    top_vec = np.array(tri_top.point_enu, dtype=np.float64)
    pole_vec = top_vec - base_vec
    length_m = float(np.linalg.norm(pole_vec))
    dz = float(pole_vec[2])
    horiz_offset = float(math.hypot(float(pole_vec[0]), float(pole_vec[1])))
    tilt_deg = math.degrees(math.atan2(horiz_offset, max(abs(dz), 1e-9)))

    if dz <= 0.0:
        rejections.append("top_triangulated_below_base")
    if tilt_deg > max_pole_tilt_deg:
        rejections.append("physically_inconsistent_pole_tilt")
    if length_m < min_height_m or length_m > max_height_m:
        rejections.append("physically_inconsistent_height")

    ray_residual = max(
        float(tri_base.mean_ray_distance_m or 0.0),
        float(tri_top.mean_ray_distance_m or 0.0),
    )

    return HeightEstimationResult(
        valid=len(rejections) == 0,
        method="multi_view_triangulation",
        estimated_height_m=round(length_m, 3),
        uncertainty_m=round(ray_residual * 2.0, 3),
        calibration_status=",".join(sorted(cal_statuses)),
        scale_basis="geodetic_enu_camera_baseline",
        base_point_enu=tri_base.point_enu,
        top_point_enu=tri_top.point_enu,
        ray_skew_residual_m=round(ray_residual, 4),
        pole_tilt_deg=round(tilt_deg, 2),
        rejection_reasons=rejections,
        warnings=warnings,
        diagnostics={
            "view_count": len(observations),
            "max_baseline_m": tri_base.max_baseline_m,
            "base_convergence_angle_deg": tri_base.max_convergence_angle_deg,
            "top_convergence_angle_deg": tri_top.max_convergence_angle_deg,
            "vertical_dz_m": round(dz, 3),
            "shaft_length_m": round(length_m, 3),
            "pole_tilt_deg": round(tilt_deg, 2),
            "base_triangulation": tri_base.to_dict(),
            "top_triangulation": tri_top.to_dict(),
        },
    )
