"""Unit tests for the isolated Priority 02 camera geometry prototype and observation selector."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.app.engines.geometry import (
    CameraCalibrationProfile,
    MultiViewObservationInput,
    PoleHeightMeasurementResult,
    adapt_intrinsics_for_crop_and_resize,
    aggregate_pole_height_measurement,
    assess_observation_for_height,
    build_camera_intrinsics,
    build_intrinsics_from_dji_srt,
    camera_to_world_enu_rotation,
    compute_observation_diversity_metrics,
    detect_pole_endpoints_in_bbox,
    djmd_quaternion_wxyz_to_dji_euler_deg,
    djmd_quaternion_wxyz_to_enu_rotation,
    enu_to_geodetic,
    estimate_height_basic_pinhole,
    estimate_height_multi_view_triangulation,
    estimate_height_single_view_ground_plane,
    extract_pole_endpoints_with_mask,
    geodetic_to_enu,
    intersect_ray_with_ground_plane,
    pixel_to_world_ray,
    project_plumb_direction_in_pixel_space,
    select_diverse_height_observations,
    select_height_measurement_observations,
    validate_bbox_as_pole_endpoints,
)
from backend.app.engines.geometry.experimental_runner import _mad_filter, run_experiment
from backend.app.engines.geometry.phase3_benchmark import run_phase3_benchmark
from backend.app.engines.tracking.tracker import TrackObservation
from scripts.annotate_pole_endpoints import AnnotationStore


def _verified_profile(dist_coeffs: tuple[float, ...] = ()) -> CameraCalibrationProfile:
    return CameraCalibrationProfile(
        profile_id="test_m3t_1080p",
        drone_model="DJI M3T",
        camera_model="M3T Wide",
        reference_width=1920,
        reference_height=1080,
        fx=1450.0,
        fy=1450.0,
        cx=960.0,
        cy=540.0,
        dist_coeffs=dist_coeffs,
        calibration_status="verified_calibration",
        source="unit_test_calibration",
    )


def _project_world_point_to_pixel(
    world_pt_enu: np.ndarray,
    cam_pos_enu: np.ndarray,
    intrinsics,
    *,
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float = 0.0,
) -> tuple[float, float]:
    R_enu_cam = camera_to_world_enu_rotation(
        gimbal_yaw_deg=yaw_deg,
        gimbal_pitch_deg=pitch_deg,
        gimbal_roll_deg=roll_deg,
    )
    R_cam_enu = R_enu_cam.T
    pt_cam = R_cam_enu @ (world_pt_enu - cam_pos_enu)
    assert pt_cam[2] > 0.0, "Point must be in front of camera"
    rvec, _ = cv2.Rodrigues(np.eye(3, dtype=np.float64))
    tvec = np.zeros((3, 1), dtype=np.float64)
    dist = np.array(intrinsics.dist_coeffs, dtype=np.float64) if intrinsics.dist_coeffs else None
    proj, _ = cv2.projectPoints(pt_cam.reshape(1, 1, 3), rvec, tvec, intrinsics.K, dist)
    return float(proj[0, 0, 0]), float(proj[0, 0, 1])


def test_intrinsics_scaling_and_calibration_guards():
    prof = _verified_profile(dist_coeffs=(-0.1, 0.05, 0.0, 0.0, 0.0))
    k_1080 = build_camera_intrinsics(prof, 1920, 1080)
    k_720 = build_camera_intrinsics(prof, 1280, 720)
    assert math.isclose(k_720.fx, k_1080.fx * (1280.0 / 1920.0), rel_tol=1e-6)
    assert math.isclose(k_720.cy, k_1080.cy * (720.0 / 1080.0), rel_tol=1e-6)

    with pytest.raises(ValueError, match="Aspect ratio mismatch"):
        build_camera_intrinsics(prof, 1600, 1200)

    approx_prof = CameraCalibrationProfile(
        profile_id="srt_35mm",
        drone_model="DJI Mavic4 Pro L3A",
        camera_model="Hasselblad L3D-100c",
        reference_width=3840,
        reference_height=2160,
        equivalent_35mm_focal_length_mm=47.4,
        calibration_status="approximate_from_35mm_equiv",
        source="srt_metadata",
    )
    with pytest.raises(ValueError, match="Missing camera calibration"):
        build_camera_intrinsics(approx_prof, 3840, 2160, allow_approximate=False)

    k_approx = build_camera_intrinsics(approx_prof, 3840, 2160, allow_approximate=True)
    assert not k_approx.is_verified
    assert k_approx.calibration_status == "approximate_from_35mm_equiv"


def test_geodetic_enu_roundtrip_and_camera_orientation_axes():
    lat0, lon0, alt0 = 19.837214, 75.869283, 450.0
    enu = geodetic_to_enu(19.837394, 75.869474, 470.0, lat0, lon0, alt0)
    assert 18.0 < enu[0] < 22.0  # ~20m East
    assert 18.0 < enu[1] < 22.0  # ~20m North
    assert math.isclose(enu[2], 20.0, abs_tol=0.1)

    lat_rt, lon_rt, alt_rt = enu_to_geodetic(enu, lat0, lon0, alt0)
    assert math.isclose(lat_rt, 19.837394, abs_tol=1e-7)
    assert math.isclose(lon_rt, 75.869474, abs_tol=1e-7)
    assert math.isclose(alt_rt, 470.0, abs_tol=1e-3)

    # Yaw=0, Pitch=0 -> optical axis (+Z cam) points North (+N)
    R0 = camera_to_world_enu_rotation(gimbal_yaw_deg=0.0, gimbal_pitch_deg=0.0)
    np.testing.assert_allclose(R0 @ np.array([0.0, 0.0, 1.0]), [0.0, 1.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(R0 @ np.array([1.0, 0.0, 0.0]), [1.0, 0.0, 0.0], atol=1e-9)

    # Yaw=+90 -> optical axis points East (+E)
    R90 = camera_to_world_enu_rotation(gimbal_yaw_deg=90.0, gimbal_pitch_deg=0.0)
    np.testing.assert_allclose(R90 @ np.array([0.0, 0.0, 1.0]), [1.0, 0.0, 0.0], atol=1e-9)

    # Pitch=-90 (nadir) -> optical axis points Straight Down (-U)
    Rnadir = camera_to_world_enu_rotation(gimbal_yaw_deg=0.0, gimbal_pitch_deg=-90.0)
    np.testing.assert_allclose(Rnadir @ np.array([0.0, 0.0, 1.0]), [0.0, 0.0, -1.0], atol=1e-9)


def test_single_view_ground_plane_pole_height_with_distortion_and_guards():
    intrinsics = build_camera_intrinsics(
        _verified_profile(dist_coeffs=(-0.12, 0.04, 0.001, -0.001, 0.0)),
        1920,
        1080,
    )
    cam_alt = 18.0
    cam_pos = np.array([0.0, 0.0, cam_alt], dtype=np.float64)
    pole_base = np.array([6.0, 18.0, 0.0], dtype=np.float64)
    true_height = 11.0
    pole_top = np.array([6.0, 18.0, true_height], dtype=np.float64)
    yaw_deg, pitch_deg, roll_deg = 22.0, -34.0, 2.5

    base_px = _project_world_point_to_pixel(
        pole_base, cam_pos, intrinsics, yaw_deg=yaw_deg, pitch_deg=pitch_deg, roll_deg=roll_deg
    )
    top_px = _project_world_point_to_pixel(
        pole_top, cam_pos, intrinsics, yaw_deg=yaw_deg, pitch_deg=pitch_deg, roll_deg=roll_deg
    )

    res = estimate_height_single_view_ground_plane(
        intrinsics=intrinsics,
        camera_height_above_ground_m=cam_alt,
        gimbal_yaw_deg=yaw_deg,
        gimbal_pitch_deg=pitch_deg,
        gimbal_roll_deg=roll_deg,
        base_pixel=base_px,
        top_pixel=top_px,
    )
    assert res.valid is True
    assert res.estimated_height_m == pytest.approx(true_height, abs=0.05)
    assert res.ray_skew_residual_m is not None and res.ray_skew_residual_m < 0.05
    assert res.uncertainty_m is not None and res.uncertainty_m > 0.0

    # Reject near-nadir view
    nadir_res = estimate_height_single_view_ground_plane(
        intrinsics=intrinsics,
        camera_height_above_ground_m=cam_alt,
        gimbal_yaw_deg=yaw_deg,
        gimbal_pitch_deg=-88.0,
        base_pixel=base_px,
        top_pixel=top_px,
    )
    assert nadir_res.valid is False
    assert "near_nadir_viewing_angle_insufficient_vertical_parallax" in nadir_res.rejection_reasons

    # Reject upward ray ground intersection
    up_ray = pixel_to_world_ray(960.0, 100.0, intrinsics, gimbal_yaw_deg=0.0, gimbal_pitch_deg=15.0)
    g_up = intersect_ray_with_ground_plane(cam_pos, up_ray)
    assert g_up.valid is False
    assert g_up.rejection_reason == "ray_not_pointing_downward_to_ground"

    # Reject raw bbox unless explicitly validated
    bbox_ok, bbox_reasons, _, _ = validate_bbox_as_pole_endpoints(
        [800.0, 200.0, 860.0, 700.0], 1920, 1080, gimbal_pitch_deg=-34.0
    )
    assert bbox_ok is False
    assert "unvalidated_raw_bbox_endpoints" in bbox_reasons

    # Reject drone altitude masquerading as pole depth in basic pinhole
    basic_bad = estimate_height_basic_pinhole(
        pole_pixel_height=500.0,
        focal_length_px=1450.0,
        camera_to_pole_depth_m=18.0,
        depth_source="drone_altitude",
    )
    assert basic_bad.valid is False
    assert "invalid_depth_source_drone_altitude_is_not_pole_depth" in basic_bad.rejection_reasons


def test_multi_view_triangulation_and_geometry_rejections():
    intrinsics = build_camera_intrinsics(_verified_profile(), 1920, 1080)
    origin_lat, origin_lon, origin_alt = 19.855, 75.905, 450.0

    pole_base = np.array([10.0, 22.0, 0.0], dtype=np.float64)
    pole_top = np.array([10.0, 22.0, 9.5], dtype=np.float64)

    cam_specs = [
        ("v1", np.array([0.0, 0.0, 16.0]), 25.0, -32.0, 0.0),
        ("v2", np.array([18.0, 2.0, 17.5]), -22.0, -35.0, 1.0),
    ]
    obs_inputs: list[MultiViewObservationInput] = []
    for oid, cam_enu, yaw, pitch, roll in cam_specs:
        lat, lon, alt = enu_to_geodetic(cam_enu, origin_lat, origin_lon, 0.0)
        b_px = _project_world_point_to_pixel(
            pole_base, cam_enu, intrinsics, yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll
        )
        t_px = _project_world_point_to_pixel(
            pole_top, cam_enu, intrinsics, yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll
        )
        obs_inputs.append(
            MultiViewObservationInput(
                observation_id=oid,
                intrinsics=intrinsics,
                latitude=lat,
                longitude=lon,
                altitude_m=alt,
                gimbal_yaw_deg=yaw,
                gimbal_pitch_deg=pitch,
                gimbal_roll_deg=roll,
                base_pixel=b_px,
                top_pixel=t_px,
            )
        )

    tri_res = estimate_height_multi_view_triangulation(obs_inputs)
    assert tri_res.valid is True
    assert tri_res.estimated_height_m == pytest.approx(9.5, abs=0.05)
    assert tri_res.pole_tilt_deg is not None and tri_res.pole_tilt_deg < 1.0

    # Reject zero-baseline views
    dup_res = estimate_height_multi_view_triangulation([obs_inputs[0], obs_inputs[0]])
    assert dup_res.valid is False
    assert "base_insufficient_camera_baseline" in dup_res.rejection_reasons


def test_phase5_observation_selection_filters_and_ranks():
    good_obs_a = TrackObservation(
        frame_index=10,
        source_frame_index=10,
        timestamp_ms=333.0,
        playback_timestamp="00:00:00.333",
        bounding_box=[880.0, 210.0, 960.0, 780.0],
        detection_confidence=0.91,
        detected_class="electrical_pole",
        source_video="clip1.mp4",
        source_clip_index=1,
        image_width=1920,
        image_height=1080,
        sharpness_score=210.0,
        telemetry={
            "latitude": 19.855345,
            "longitude": 75.905153,
            "relative_altitude": 14.5,
            "focal_length": 24.0,
            "camera_orientation": {"gimbal_pitch": -32.0, "gimbal_yaw": 48.0, "gimbal_roll": 0.0},
            "telemetry_match_status": "matched",
            "sync_error_ms": 4.0,
        },
    )
    good_obs_b = TrackObservation(
        frame_index=60,
        source_frame_index=60,
        timestamp_ms=2000.0,
        playback_timestamp="00:00:02.000",
        bounding_box=[720.0, 220.0, 800.0, 760.0],
        detection_confidence=0.89,
        detected_class="electrical_pole",
        source_video="clip1.mp4",
        source_clip_index=1,
        image_width=1920,
        image_height=1080,
        sharpness_score=190.0,
        telemetry={
            "latitude": 19.855415,
            "longitude": 75.905220,
            "relative_altitude": 15.0,
            "focal_length": 24.0,
            "camera_orientation": {"gimbal_pitch": -38.0, "gimbal_yaw": 22.0, "gimbal_roll": 0.0},
            "telemetry_match_status": "matched",
            "sync_error_ms": 5.0,
        },
    )
    clipped_obs = TrackObservation(
        frame_index=15,
        source_frame_index=15,
        timestamp_ms=500.0,
        playback_timestamp="00:00:00.500",
        bounding_box=[900.0, 2.0, 960.0, 500.0],
        detection_confidence=0.88,
        detected_class="electrical_pole",
        source_video="clip1.mp4",
        source_clip_index=1,
        image_width=1920,
        image_height=1080,
        sharpness_score=180.0,
        telemetry=dict(good_obs_a.telemetry),
    )
    nadir_obs = TrackObservation(
        frame_index=25,
        source_frame_index=25,
        timestamp_ms=833.0,
        playback_timestamp="00:00:00.833",
        bounding_box=[900.0, 400.0, 980.0, 560.0],
        detection_confidence=0.90,
        detected_class="electrical_pole",
        source_video="clip1.mp4",
        source_clip_index=1,
        image_width=1920,
        image_height=1080,
        sharpness_score=180.0,
        telemetry={
            **good_obs_a.telemetry,
            "camera_orientation": {"gimbal_pitch": -88.5, "gimbal_yaw": 48.0, "gimbal_roll": 0.0},
        },
    )
    no_pose_obs = TrackObservation(
        frame_index=35,
        source_frame_index=35,
        timestamp_ms=1166.0,
        playback_timestamp="00:00:01.166",
        bounding_box=[900.0, 220.0, 980.0, 760.0],
        detection_confidence=0.90,
        detected_class="electrical_pole",
        source_video="clip1.mp4",
        source_clip_index=1,
        image_width=1920,
        image_height=1080,
        sharpness_score=180.0,
        telemetry={
            **good_obs_a.telemetry,
            "camera_orientation": None,
        },
    )

    sel = select_height_measurement_observations(
        {"asset_id": "POLE-TEST-1"},
        [clipped_obs, nadir_obs, no_pose_obs, good_obs_a, good_obs_b],
    )
    assert sel.total_observations == 5
    assert sel.eligible_single_view_count == 2
    assert sel.eligible_multi_view_count == 2
    assert sel.best_single_view is not None
    assert sel.best_single_view.observation.frame_index == 10
    assert len(sel.recommended_multi_view_pairs) == 1
    assert sel.recommended_multi_view_pairs[0]["baseline_3d_m"] > 5.0
    assert sel.rejection_summary["pole_top_clipped_at_image_border"] == 1
    assert sel.rejection_summary["near_nadir_viewing_angle"] == 1
    assert sel.rejection_summary["missing_camera_gimbal_pitch"] == 1


# ---------------------------------------------------------------------------
# Priority 02 Phase 2 Regression Tests (Section 16)
# ---------------------------------------------------------------------------


def test_double_counted_digital_zoom_prevention_and_dual_lens():
    # M3T Wide at 1x zoom (24mm) vs 2x digital zoom (48mm reported in SRT)
    k_1x = build_intrinsics_from_dji_srt(
        srt_focal_length_mm=24.0,
        image_width=1920,
        image_height=1080,
        dzoom_ratio=1.0,
    )
    k_2x_srt = build_intrinsics_from_dji_srt(
        srt_focal_length_mm=48.0,
        image_width=1920,
        image_height=1080,
        dzoom_ratio=2.0,
    )
    # Must equal 2.0x base focal length, NOT 4.0x
    assert k_2x_srt.fx == pytest.approx(k_1x.fx * 2.0, rel=1e-6)
    assert k_2x_srt.fy == pytest.approx(k_1x.fy * 2.0, rel=1e-6)

    # Diagonal 35mm reference matches 84 deg DFOV -> ~1221.95 px at 1920x1080
    expected_diag_fx = 24.0 * math.hypot(1920.0, 1080.0) / math.hypot(36.0, 24.0)
    assert k_1x.fx == pytest.approx(expected_diag_fx, abs=0.05)

    # Explicit profile with focal_length_includes_zoom=True must match build_intrinsics_from_dji_srt
    prof_zoom_inc = CameraCalibrationProfile(
        profile_id="m3t_wide_zoom_inc",
        drone_model="DJI M3T",
        camera_model="Wide",
        reference_width=1920,
        reference_height=1080,
        equivalent_35mm_focal_length_mm=51.6,
        focal_length_includes_zoom=True,
        equiv_35mm_reference="diagonal_35mm",
        calibration_status="approximate_from_35mm_equiv",
    )
    k_prof = build_camera_intrinsics(prof_zoom_inc, 1920, 1080, dzoom_ratio=2.15, allow_approximate=True)
    k_helper = build_intrinsics_from_dji_srt(
        srt_focal_length_mm=51.6, image_width=1920, image_height=1080, dzoom_ratio=2.15
    )
    assert k_prof.fx == pytest.approx(k_helper.fx, rel=1e-6)

    # M3T Tele lens zoomed (233.8mm @ 1.45x) stays non-double-counted
    k_tele = build_intrinsics_from_dji_srt(
        srt_focal_length_mm=233.8, image_width=1920, image_height=1080, dzoom_ratio=1.45
    )
    assert k_tele.fx == pytest.approx(expected_diag_fx * (233.8 / 24.0), rel=1e-4)


def test_resolution_aware_intrinsic_scaling_and_crop_resize_invariance():
    prof = _verified_profile(dist_coeffs=())
    k_1080 = build_camera_intrinsics(prof, 1920, 1080)
    k_4k = build_camera_intrinsics(prof, 3840, 2160)
    k_720 = build_camera_intrinsics(prof, 1280, 720)

    assert k_4k.fx == pytest.approx(k_1080.fx * 2.0, rel=1e-6)
    assert k_4k.cx == pytest.approx(1920.0, rel=1e-6)
    assert k_720.cy == pytest.approx(360.0, rel=1e-6)

    with pytest.raises(ValueError, match="Aspect ratio mismatch"):
        build_camera_intrinsics(prof, 1280, 1024)

    # Crop + resize invariance on single-view pole height estimation
    cam_alt = 20.0
    cam_pos = np.array([0.0, 0.0, cam_alt], dtype=np.float64)
    pole_base = np.array([4.0, 20.0, 0.0], dtype=np.float64)
    pole_top = np.array([4.0, 20.0, 9.8], dtype=np.float64)
    yaw, pitch, roll = 12.0, -36.0, 1.5

    b_px = _project_world_point_to_pixel(pole_base, cam_pos, k_1080, yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll)
    t_px = _project_world_point_to_pixel(pole_top, cam_pos, k_1080, yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll)

    crop_box = (240.0, 90.0, 1440.0, 990.0)  # 1200x900 crop -> resize to 600x450
    out_w, out_h = 600, 450
    sx = out_w / (crop_box[2] - crop_box[0])
    sy = out_h / (crop_box[3] - crop_box[1])

    k_crop = adapt_intrinsics_for_crop_and_resize(k_1080, crop_box, output_width=out_w, output_height=out_h)
    b_crop = ((b_px[0] - crop_box[0]) * sx, (b_px[1] - crop_box[1]) * sy)
    t_crop = ((t_px[0] - crop_box[0]) * sx, (t_px[1] - crop_box[1]) * sy)

    res_full = estimate_height_single_view_ground_plane(
        intrinsics=k_1080,
        camera_height_above_ground_m=cam_alt,
        gimbal_yaw_deg=yaw,
        gimbal_pitch_deg=pitch,
        gimbal_roll_deg=roll,
        base_pixel=b_px,
        top_pixel=t_px,
    )
    res_crop = estimate_height_single_view_ground_plane(
        intrinsics=k_crop,
        camera_height_above_ground_m=cam_alt,
        gimbal_yaw_deg=yaw,
        gimbal_pitch_deg=pitch,
        gimbal_roll_deg=roll,
        base_pixel=b_crop,
        top_pixel=t_crop,
    )
    assert res_full.valid and res_crop.valid
    assert res_crop.estimated_height_m == pytest.approx(res_full.estimated_height_m, abs=1e-6)


def test_camera_rotation_conventions_and_djmd_quaternion():
    # Cardinal camera axes in ENU
    R_n = camera_to_world_enu_rotation(gimbal_yaw_deg=0.0, gimbal_pitch_deg=0.0, gimbal_roll_deg=0.0)
    R_e = camera_to_world_enu_rotation(gimbal_yaw_deg=90.0, gimbal_pitch_deg=0.0, gimbal_roll_deg=0.0)
    R_nadir = camera_to_world_enu_rotation(gimbal_yaw_deg=0.0, gimbal_pitch_deg=-90.0, gimbal_roll_deg=0.0)

    np.testing.assert_allclose(R_n.T @ R_n, np.eye(3), atol=1e-9)
    assert math.isclose(np.linalg.det(R_n), 1.0, abs_tol=1e-9)
    np.testing.assert_allclose(R_n[:, 2], [0.0, 1.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(R_e[:, 2], [1.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(R_nadir[:, 2], [0.0, 0.0, -1.0], atol=1e-9)

    # Pure nadir pitch=-90 in NED body frame: rotation around +Y_body by -90 deg
    c = math.cos(-math.pi / 4.0)
    s = math.sin(-math.pi / 4.0)
    euler_nadir = djmd_quaternion_wxyz_to_dji_euler_deg(c, 0.0, s, 0.0)
    assert euler_nadir["gimbal_pitch_deg"] == pytest.approx(-90.0, abs=0.01)

    R_q_nadir = djmd_quaternion_wxyz_to_enu_rotation(c, 0.0, s, 0.0)
    np.testing.assert_allclose(R_q_nadir[:, 2], [0.0, 0.0, -1.0], atol=1e-9)
    assert math.isclose(np.linalg.det(R_q_nadir), 1.0, abs_tol=1e-9)

    # Oblique rotation around Y then Z (yaw=+20 deg, pitch=-40 deg)
    cy, sy = math.cos(math.radians(10.0)), math.sin(math.radians(10.0))
    cp, sp = math.cos(math.radians(-20.0)), math.sin(math.radians(-20.0))
    # q = qz * qy
    qw = cy * cp
    qx = -sy * sp
    qy = cy * sp
    qz = sy * cp
    euler_obl = djmd_quaternion_wxyz_to_dji_euler_deg(qw, qx, qy, qz)
    assert euler_obl["gimbal_yaw_deg"] == pytest.approx(20.0, abs=0.05)
    assert euler_obl["gimbal_pitch_deg"] == pytest.approx(-40.0, abs=0.05)
    assert euler_obl["gimbal_roll_deg"] == pytest.approx(0.0, abs=0.05)

    R_q_obl = djmd_quaternion_wxyz_to_enu_rotation(qw, qx, qy, qz)
    R_eul_obl = camera_to_world_enu_rotation(
        gimbal_yaw_deg=euler_obl["gimbal_yaw_deg"],
        gimbal_pitch_deg=euler_obl["gimbal_pitch_deg"],
        gimbal_roll_deg=euler_obl["gimbal_roll_deg"],
    )
    np.testing.assert_allclose(R_q_obl, R_eul_obl, atol=2e-3)

    with pytest.raises(ValueError, match="Degenerate quaternion"):
        djmd_quaternion_wxyz_to_dji_euler_deg(0.0, 0.0, 0.0, 0.0)


def test_incorrect_altitude_reference_and_invalid_ground_plane_rejection():
    k = build_camera_intrinsics(_verified_profile(), 1920, 1080)

    # Zero/negative AGL height above pole ground is rejected
    bad_alt = estimate_height_single_view_ground_plane(
        intrinsics=k,
        camera_height_above_ground_m=0.2,
        gimbal_yaw_deg=0.0,
        gimbal_pitch_deg=-35.0,
        base_pixel=(960.0, 700.0),
        top_pixel=(960.0, 300.0),
    )
    assert bad_alt.valid is False
    assert "invalid_camera_height_above_ground" in bad_alt.rejection_reasons

    # Invalid upward or grazing ground-plane intersections
    cam_pos = np.array([0.0, 0.0, 15.0], dtype=np.float64)
    g_horiz = intersect_ray_with_ground_plane(cam_pos, np.array([0.0, 1.0, 0.0]))
    assert g_horiz.valid is False
    assert g_horiz.rejection_reason == "ray_not_pointing_downward_to_ground"

    g_grazing = intersect_ray_with_ground_plane(cam_pos, np.array([0.0, math.sqrt(1.0 - 0.06**2), -0.06]), max_ground_range_m=200.0)
    assert g_grazing.valid is False
    assert g_grazing.rejection_reason == "grazing_ground_intersection_exceeds_max_range"

    g_below = intersect_ray_with_ground_plane(np.array([0.0, 0.0, -2.0]), np.array([0.0, 0.5, -0.8]), ground_z_enu=0.0)
    assert g_below.valid is False
    assert g_below.rejection_reason == "ground_intersection_behind_camera"

    # Mixed altitude references across multi-view observations must fail
    obs1 = MultiViewObservationInput(
        observation_id="o1",
        intrinsics=k,
        latitude=19.855,
        longitude=75.905,
        altitude_m=470.0,
        altitude_reference="relative_to_takeoff",
        gimbal_yaw_deg=10.0,
        gimbal_pitch_deg=-35.0,
        gimbal_roll_deg=0.0,
        base_pixel=(960.0, 700.0),
        top_pixel=(960.0, 300.0),
    )
    obs2 = MultiViewObservationInput(
        observation_id="o2",
        intrinsics=k,
        latitude=19.8551,
        longitude=75.9051,
        altitude_m=470.0,
        altitude_reference="msl_egm96",
        gimbal_yaw_deg=-20.0,
        gimbal_pitch_deg=-35.0,
        gimbal_roll_deg=0.0,
        base_pixel=(960.0, 700.0),
        top_pixel=(960.0, 300.0),
    )
    mv_mixed = estimate_height_multi_view_triangulation([obs1, obs2])
    assert mv_mixed.valid is False
    assert "mixed_altitude_references_across_views" in mv_mixed.rejection_reasons


def test_missing_camera_orientation_and_endpoint_sensitivity():
    # Observation without camera orientation (e.g., Mavic 4 SRT without djmd parse)
    no_orient_obs = TrackObservation(
        frame_index=5,
        source_frame_index=5,
        timestamp_ms=166.0,
        playback_timestamp="00:00:00.166",
        bounding_box=[800.0, 200.0, 880.0, 800.0],
        detection_confidence=0.92,
        detected_class="electrical_pole",
        source_video="mavic4.mp4",
        source_clip_index=0,
        image_width=3840,
        image_height=2160,
        sharpness_score=200.0,
        telemetry={
            "latitude": 19.85,
            "longitude": 75.90,
            "relative_altitude": 25.0,
            "focal_length": 28.0,
            "camera_orientation": {},
            "telemetry_match_status": "matched",
        },
    )
    ass = assess_observation_for_height(no_orient_obs)
    assert not ass.eligible_single_view
    assert "missing_camera_gimbal_pitch" in ass.rejection_reasons

    # Endpoint pixel error sensitivity: +25px base shift measurably alters height
    k = build_camera_intrinsics(_verified_profile(), 1920, 1080)
    cam_alt = 18.0
    cam_pos = np.array([0.0, 0.0, cam_alt], dtype=np.float64)
    b_true = _project_world_point_to_pixel(np.array([2.0, 20.0, 0.0]), cam_pos, k, yaw_deg=5.0, pitch_deg=-30.0)
    t_true = _project_world_point_to_pixel(np.array([2.0, 20.0, 9.0]), cam_pos, k, yaw_deg=5.0, pitch_deg=-30.0)
    res_true = estimate_height_single_view_ground_plane(
        intrinsics=k,
        camera_height_above_ground_m=cam_alt,
        gimbal_yaw_deg=5.0,
        gimbal_pitch_deg=-30.0,
        base_pixel=b_true,
        top_pixel=t_true,
    )
    res_bbox_pad = estimate_height_single_view_ground_plane(
        intrinsics=k,
        camera_height_above_ground_m=cam_alt,
        gimbal_yaw_deg=5.0,
        gimbal_pitch_deg=-30.0,
        base_pixel=(b_true[0], b_true[1] + 25.0),
        top_pixel=(t_true[0], t_true[1] - 25.0),
    )
    assert res_true.valid and res_true.estimated_height_m == pytest.approx(9.0, abs=0.05)
    assert res_bbox_pad.estimated_height_m is not None
    assert abs(res_bbox_pad.estimated_height_m - 9.0) > 0.5


def test_poorly_conditioned_multi_view_geometry_and_outlier_rejection():
    k = build_camera_intrinsics(_verified_profile(), 1920, 1080)
    origin_lat, origin_lon = 19.855, 75.905
    pole_base = np.array([5.0, 25.0, 0.0], dtype=np.float64)
    pole_top = np.array([5.0, 25.0, 10.2], dtype=np.float64)

    def _mk(oid: str, enu_xyz: np.ndarray, yaw: float, pitch: float) -> MultiViewObservationInput:
        lat, lon, alt = enu_to_geodetic(enu_xyz, origin_lat, origin_lon, 0.0)
        return MultiViewObservationInput(
            observation_id=oid,
            intrinsics=k,
            latitude=lat,
            longitude=lon,
            altitude_m=alt,
            gimbal_yaw_deg=yaw,
            gimbal_pitch_deg=pitch,
            gimbal_roll_deg=0.0,
            base_pixel=_project_world_point_to_pixel(pole_base, enu_xyz, k, yaw_deg=yaw, pitch_deg=pitch),
            top_pixel=_project_world_point_to_pixel(pole_top, enu_xyz, k, yaw_deg=yaw, pitch_deg=pitch),
        )

    # Small baseline (2.5m < 5.0m experimental threshold)
    mv_small = estimate_height_multi_view_triangulation(
        [
            _mk("a", np.array([0.0, 0.0, 16.0]), 12.0, -30.0),
            _mk("b", np.array([2.5, 0.0, 16.0]), 6.0, -30.0),
        ],
        min_baseline_m=5.0,
        min_convergence_angle_deg=8.0,
    )
    assert mv_small.valid is False
    assert "base_insufficient_camera_baseline" in mv_small.rejection_reasons

    # Large baseline (>5m) moving nearly radially toward pole -> narrow convergence angle (<8 deg)
    mv_narrow = estimate_height_multi_view_triangulation(
        [
            _mk("c", np.array([5.0, -15.0, 16.0]), 0.0, -21.0),
            _mk("d", np.array([5.0, -5.0, 16.0]), 0.0, -27.5),
        ],
        min_baseline_m=5.0,
        min_convergence_angle_deg=8.0,
    )
    assert mv_narrow.valid is False
    assert any("insufficient_ray_convergence_angle" in r for r in mv_narrow.rejection_reasons)

    # Outlier rejection via MAD must reject spike without pulling valid non-nominal heights (e.g. 13.2m) toward 8/11m
    acc_spike, rej_spike = _mad_filter([6.4, 6.5, 6.3, 18.9])
    assert rej_spike == [18.9]
    assert len(acc_spike) == 3

    acc_tall, rej_tall = _mad_filter([13.2, 13.3, 13.1])
    assert rej_tall == []
    assert sum(acc_tall) / len(acc_tall) == pytest.approx(13.2, abs=0.01)


def test_experimental_runner_aggregation_missing_metadata_and_annotation_store(tmp_path: Path):
    # Create clean synthetic vertical pole image (1920x1080) with projected endpoints for a 9.4m pole
    img = np.full((1080, 1920, 3), 230, dtype=np.uint8)
    k = build_intrinsics_from_dji_srt(
        srt_focal_length_mm=24.0, image_width=1920, image_height=1080, dzoom_ratio=1.0
    )
    cam_alt = 18.0
    cam_pos = np.array([0.0, 0.0, cam_alt], dtype=np.float64)
    b_px = _project_world_point_to_pixel(np.array([0.0, 22.0, 0.0]), cam_pos, k, yaw_deg=0.0, pitch_deg=-29.0)
    t_px = _project_world_point_to_pixel(np.array([0.0, 22.0, 9.4]), cam_pos, k, yaw_deg=0.0, pitch_deg=-29.0)
    cv2.line(img, (int(round(t_px[0])), int(round(t_px[1]))), (int(round(b_px[0])), int(round(b_px[1]))), (40, 40, 40), 10)
    frame_path = tmp_path / "pole_synth.png"
    cv2.imwrite(str(frame_path), img)

    auto_res = detect_pole_endpoints_in_bbox(
        img,
        [t_px[0] - 40.0, t_px[1] - 20.0, b_px[0] + 40.0, b_px[1] + 20.0],
    )
    assert auto_res.success is True
    assert auto_res.top_pixel is not None and auto_res.base_pixel is not None

    sel_csv = tmp_path / "selected_measurement_observations.csv"
    ann_csv = tmp_path / "pole_endpoint_annotations.csv"
    out_dir = tmp_path / "out"

    fieldnames = [
        "survey_id", "survey_name", "session_id", "asset_id", "asset_code", "pole_category",
        "observation_id", "candidate_rank", "suitability_score", "frame_index", "source_frame_index",
        "source_clip_index", "playback_timestamp", "recording_timestamp", "source_video",
        "extracted_frame_path", "frame_extraction_source", "image_width", "image_height",
        "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "bbox_width_px", "bbox_height_px",
        "detection_confidence", "sharpness_score", "drone_latitude", "drone_longitude",
        "relative_altitude_m", "absolute_altitude_m", "focal_length_35mm_equiv", "dzoom_ratio",
        "gimbal_yaw_deg", "gimbal_pitch_deg", "gimbal_roll_deg", "telemetry_match_status",
        "sync_error_ms", "asset_latitude", "asset_longitude", "asset_coordinate_status",
        "asset_gps_dispersion_m",
    ]
    rows = [
        {
            "survey_id": "s1", "survey_name": "Synth", "session_id": "ses1",
            "asset_id": "a1", "asset_code": "POLE-0001", "pole_category": "11kv_pole",
            "observation_id": "POLE-0001_obs1", "candidate_rank": "1", "suitability_score": "0.95",
            "frame_index": "10", "source_frame_index": "10", "source_clip_index": "0",
            "playback_timestamp": "00:00:00.333", "recording_timestamp": "2026-10-20T10:00:00",
            "source_video": "synth.mp4", "extracted_frame_path": str(frame_path),
            "frame_extraction_source": "test", "image_width": "1920", "image_height": "1080",
            "bbox_x1": str(t_px[0] - 40.0), "bbox_y1": str(t_px[1] - 20.0),
            "bbox_x2": str(b_px[0] + 40.0), "bbox_y2": str(b_px[1] + 20.0),
            "bbox_width_px": "80", "bbox_height_px": "400", "detection_confidence": "0.9",
            "sharpness_score": "1.0", "drone_latitude": "19.837000", "drone_longitude": "75.866000",
            "relative_altitude_m": str(cam_alt), "absolute_altitude_m": "470.0",
            "focal_length_35mm_equiv": "24.0", "dzoom_ratio": "1.0",
            "gimbal_yaw_deg": "0.0", "gimbal_pitch_deg": "-29.0", "gimbal_roll_deg": "0.0",
            "telemetry_match_status": "matched", "sync_error_ms": "1.0",
            "asset_latitude": "19.837198", "asset_longitude": "75.866000",
            "asset_coordinate_status": "estimated", "asset_gps_dispersion_m": "0.5",
        },
        {
            "survey_id": "s1", "survey_name": "Synth", "session_id": "ses1",
            "asset_id": "a2", "asset_code": "POLE-0002", "pole_category": "lt_pole",
            "observation_id": "POLE-0002_obs1_nopose", "candidate_rank": "1", "suitability_score": "0.80",
            "frame_index": "20", "source_frame_index": "20", "source_clip_index": "0",
            "playback_timestamp": "00:00:00.666", "recording_timestamp": "2026-10-20T10:00:01",
            "source_video": "synth.mp4", "extracted_frame_path": str(frame_path),
            "frame_extraction_source": "test", "image_width": "1920", "image_height": "1080",
            "bbox_x1": "900", "bbox_y1": "200", "bbox_x2": "980", "bbox_y2": "700",
            "bbox_width_px": "80", "bbox_height_px": "500", "detection_confidence": "0.9",
            "sharpness_score": "1.0", "drone_latitude": "19.837000", "drone_longitude": "75.866000",
            "relative_altitude_m": "18.0", "absolute_altitude_m": "470.0",
            "focal_length_35mm_equiv": "28.0", "dzoom_ratio": "1.0",
            "gimbal_yaw_deg": "", "gimbal_pitch_deg": "", "gimbal_roll_deg": "",
            "telemetry_match_status": "missing", "sync_error_ms": "",
            "asset_latitude": "", "asset_longitude": "",
            "asset_coordinate_status": "missing", "asset_gps_dispersion_m": "",
        },
    ]
    with sel_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # Verify AnnotationStore save + resume persistence
    store = AnnotationStore(sel_csv, ann_csv)
    assert len(store.items) == 2
    store.save(
        {
            "observation_id": "POLE-0001_obs1",
            "status": "annotated",
            "top_u_px": round(t_px[0], 2),
            "top_v_px": round(t_px[1], 2),
            "base_u_px": round(b_px[0], 2),
            "base_v_px": round(b_px[1], 2),
            "notes": "synth_test",
        }
    )
    reloaded = AnnotationStore(sel_csv, ann_csv)
    assert reloaded.annotations["POLE-0001_obs1"]["status"] == "annotated"
    assert reloaded.annotations["POLE-0002_obs1_nopose"]["status"] == "pending"

    summary = run_experiment(selection_csv=sel_csv, annotations_csv=ann_csv, out_dir=out_dir)
    assert summary["manual_annotations_completed"] == 1
    assert summary["manual_annotations_pending"] == 1
    assert (out_dir / "measurement_contact_sheet.html").is_file()
    assert (out_dir / "height_estimation_summary.json").is_file()

    with (out_dir / "real_height_candidates.csv").open("r", encoding="utf-8", newline="") as fh:
        cand_by_id = {r["observation_id"]: r for r in csv.DictReader(fh)}
    assert cand_by_id["POLE-0001_obs1"]["measurement_status"] == "valid_experimental_estimate"
    assert float(cand_by_id["POLE-0001_obs1"]["method_b_single_view_m"]) == pytest.approx(9.4, abs=0.08)
    assert cand_by_id["POLE-0002_obs1_nopose"]["measurement_status"] == "missing_camera_orientation"
    assert cand_by_id["POLE-0002_obs1_nopose"]["method_b_single_view_m"] == ""


# ---------------------------------------------------------------------------
# Priority 02 Phase 3 Tests (Endpoint Detection, Diversity, Result Schema)
# ---------------------------------------------------------------------------


def test_plumb_direction_projection_and_dual_leg_hframe_endpoint_detector():
    k = build_intrinsics_from_dji_srt(
        srt_focal_length_mm=24.0, image_width=1920, image_height=1080, dzoom_ratio=1.0
    )
    plumb_center = project_plumb_direction_in_pixel_space(
        960.0, 540.0, k, gimbal_yaw_deg=0.0, gimbal_pitch_deg=-35.0, gimbal_roll_deg=0.0
    )
    plumb_right = project_plumb_direction_in_pixel_space(
        1750.0, 540.0, k, gimbal_yaw_deg=0.0, gimbal_pitch_deg=-35.0, gimbal_roll_deg=0.0
    )
    assert plumb_center is not None and plumb_right is not None
    # At center horizontal u=960, plumb vector points straight down (du ~= 0)
    assert abs(plumb_center[0]) < 1e-4 and plumb_center[1] > 0.99
    # Near right edge looking downward, vertical lines converge inward upward -> downward vector leans +u or -u
    assert abs(plumb_right[0]) > 0.10

    # Synthetic H-frame DTC image: two distinct vertical poles with horizontal crossarms
    img = np.full((600, 500, 3), 220, dtype=np.uint8)
    cv2.line(img, (190, 120), (190, 520), (45, 45, 45), 10)  # Left pole leg
    cv2.line(img, (310, 120), (310, 520), (45, 45, 45), 10)  # Right pole leg
    cv2.line(img, (175, 165), (325, 165), (50, 50, 50), 6)   # Crossarm 1
    cv2.line(img, (175, 215), (325, 215), (50, 50, 50), 6)   # Crossarm 2
    # Add green vegetation strip right below base
    img[525:580, :, :] = (40, 175, 40)

    bbox = [165.0, 110.0, 335.0, 535.0]
    res_c2, _, _ = extract_pole_endpoints_with_mask(img, bbox, method="contour_v2")
    res_m3, mask_u8, roi_xyxy = extract_pole_endpoints_with_mask(img, bbox, method="mask_v3")
    assert res_c2.success and res_m3.success
    assert res_m3.top_pixel is not None and res_m3.base_pixel is not None
    assert mask_u8 is not None and roi_xyxy is not None and int(np.sum(mask_u8 > 0)) > 50
    # Must snap onto ONE pole leg (around u=190 OR u=310), NOT the empty center x=250
    assert min(abs(res_m3.base_pixel[0] - 190.0), abs(res_m3.base_pixel[0] - 310.0)) <= 15.0
    assert abs(res_m3.top_pixel[1] - 120.0) <= 20.0
    assert abs(res_m3.base_pixel[1] - 520.0) <= 22.0
    assert "base_possibly_occluded_by_vegetation" in res_m3.occlusion_flags


def test_skew_tightening_tilted_shaft_distinction_and_diverse_selector():
    k = build_camera_intrinsics(_verified_profile(), 1920, 1080)
    cam_alt = 18.0
    cam_pos = np.array([0.0, 0.0, cam_alt], dtype=np.float64)
    # Tilted pole: base at (0, 20, 0), top shifted +1.1 m East -> (1.1, 20, 9.0) -> vertical 9.0m, shaft ~9.067m
    b_px = _project_world_point_to_pixel(np.array([0.0, 20.0, 0.0]), cam_pos, k, yaw_deg=0.0, pitch_deg=-35.0)
    t_px = _project_world_point_to_pixel(np.array([1.1, 20.0, 9.0]), cam_pos, k, yaw_deg=0.0, pitch_deg=-35.0)

    res_tilted = estimate_height_single_view_ground_plane(
        intrinsics=k, camera_height_above_ground_m=cam_alt,
        gimbal_yaw_deg=0.0, gimbal_pitch_deg=-35.0,
        base_pixel=b_px, top_pixel=t_px,
    )
    assert res_tilted.valid is True
    assert res_tilted.diagnostics["vertical_height_m"] == pytest.approx(9.0, abs=0.1)
    assert res_tilted.diagnostics["estimated_shaft_length_m"] > res_tilted.diagnostics["vertical_height_m"]
    assert res_tilted.diagnostics["large_skew_review_required"] is True
    assert "significant_top_base_ray_skew_or_pole_tilt" in res_tilted.warnings

    # Excessive skew (> 1.50m) must now be rejected under tightened gate
    t_huge = _project_world_point_to_pixel(np.array([2.4, 20.0, 9.0]), cam_pos, k, yaw_deg=0.0, pitch_deg=-35.0)
    res_bad_skew = estimate_height_single_view_ground_plane(
        intrinsics=k, camera_height_above_ground_m=cam_alt,
        gimbal_yaw_deg=0.0, gimbal_pitch_deg=-35.0,
        base_pixel=b_px, top_pixel=t_huge,
    )
    assert res_bad_skew.valid is False
    assert "excessive_top_base_ray_skew" in res_bad_skew.rejection_reasons

    # Diverse selector prefers spatially/temporally distant views over consecutive frames
    def _mk_obs(fidx: int, lat: float, yaw: float) -> TrackObservation:
        return TrackObservation(
            frame_index=fidx, source_frame_index=fidx, timestamp_ms=fidx * 33.0,
            playback_timestamp="00:00:00.000", bounding_box=[900.0, 220.0, 960.0, 720.0],
            detection_confidence=0.90, detected_class="electrical_pole",
            source_video="clip.mp4", source_clip_index=0, image_width=1920, image_height=1080,
            sharpness_score=200.0,
            telemetry={
                "latitude": lat, "longitude": 75.866, "relative_altitude": 20.0,
                "focal_length": 24.0,
                "camera_orientation": {"gimbal_pitch": -38.0, "gimbal_yaw": yaw, "gimbal_roll": 0.0},
                "telemetry_match_status": "matched", "sync_error_ms": 1.0,
            },
        )

    assessments = [
        assess_observation_for_height(_mk_obs(100, 19.837000, 10.0), candidate_index=0),
        assess_observation_for_height(_mk_obs(102, 19.837001, 10.2), candidate_index=1),  # near-consecutive duplicate
        assess_observation_for_height(_mk_obs(260, 19.837120, 35.0), candidate_index=2),  # ~13m baseline, +25 deg yaw
    ]
    chosen, div_m = select_diverse_height_observations(assessments, max_observations=2)
    frames_chosen = sorted(c.observation.source_frame_index for c in chosen)
    assert frames_chosen == [100, 260]
    assert div_m["diversity_status"] == "diverse_multi_view"
    assert div_m["is_nearly_consecutive_cluster"] is False


def test_phase35_measurement_result_schema_and_conflict_handling(tmp_path: Path):
    k = build_camera_intrinsics(_verified_profile(), 1920, 1080)
    cam_pos = np.array([0.0, 0.0, 18.0], dtype=np.float64)
    b_px = _project_world_point_to_pixel(np.array([0.0, 22.0, 0.0]), cam_pos, k, yaw_deg=0.0, pitch_deg=-32.0)
    t_px = _project_world_point_to_pixel(np.array([0.0, 22.0, 9.2]), cam_pos, k, yaw_deg=0.0, pitch_deg=-32.0)
    res_b = estimate_height_single_view_ground_plane(
        intrinsics=k, camera_height_above_ground_m=18.0,
        gimbal_yaw_deg=0.0, gimbal_pitch_deg=-32.0,
        base_pixel=b_px, top_pixel=t_px,
    )
    # Simulate a conflicting Method D height (11.8 m vs Method B 9.2 m -> diff = -2.6m)
    from backend.app.engines.geometry import HeightEstimationResult
    mv_conflict = HeightEstimationResult(
        valid=True, method="multi_view_triangulation", estimated_height_m=11.8,
        uncertainty_m=0.4, calibration_status="verified_calibration", scale_basis="geodetic_enu_camera_baseline",
        diagnostics={"max_baseline_m": 15.0, "base_convergence_angle_deg": 20.0, "vertical_dz_m": 11.8},
    )
    out: PoleHeightMeasurementResult = aggregate_pole_height_measurement(
        physical_asset_id="POLE-CONFLICT-1",
        observation_results=[res_b, res_b],
        method_d_result=mv_conflict,
        endpoint_source="manual_annotation",
        calibration_status="verified_calibration",
        source_frame_references=[{"observation_id": "o1"}],
    )
    assert out.estimated_height_m == pytest.approx(9.2, abs=0.08)  # NEVER silently averaged with 11.8
    assert out.method_agreement_status == "conflicting_methods"
    assert out.measurement_status == "requires_manual_review"
    assert out.review_required is True
    assert out.clearance_from_ground_m is None
    assert out.nominal_category_height_m is None

    # Smoke test run_phase3_benchmark on isolated tmp_path CSVs
    img = np.full((600, 500, 3), 220, dtype=np.uint8)
    cv2.line(img, (250, 120), (250, 480), (40, 40, 40), 10)
    fpath = tmp_path / "f1.png"
    cv2.imwrite(str(fpath), img)
    sel_csv = tmp_path / "sel.csv"
    ann_csv = tmp_path / "ann.csv"
    sel_fields = [
        "survey_id", "survey_name", "session_id", "asset_id", "asset_code", "pole_category",
        "observation_id", "candidate_rank", "suitability_score", "frame_index", "source_frame_index",
        "source_clip_index", "playback_timestamp", "recording_timestamp", "source_video",
        "extracted_frame_path", "frame_extraction_source", "image_width", "image_height",
        "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "bbox_width_px", "bbox_height_px",
        "detection_confidence", "sharpness_score", "drone_latitude", "drone_longitude",
        "relative_altitude_m", "absolute_altitude_m", "focal_length_35mm_equiv", "dzoom_ratio",
        "gimbal_yaw_deg", "gimbal_pitch_deg", "gimbal_roll_deg", "telemetry_match_status",
        "sync_error_ms", "asset_latitude", "asset_longitude", "asset_coordinate_status",
        "asset_gps_dispersion_m",
    ]
    with sel_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sel_fields)
        w.writeheader()
        w.writerow({
            "survey_id": "s1", "survey_name": "ZP Quarter 2", "session_id": "ses1",
            "asset_id": "a1", "asset_code": "POLE-1", "pole_category": "11kv_pole",
            "observation_id": "obs1", "candidate_rank": "1", "suitability_score": "0.9",
            "frame_index": "10", "source_frame_index": "10", "source_clip_index": "0",
            "playback_timestamp": "00:00:00.3", "recording_timestamp": "2026-10-20T10:00:00",
            "source_video": "v1.mp4", "extracted_frame_path": str(fpath),
            "frame_extraction_source": "test", "image_width": "500", "image_height": "600",
            "bbox_x1": "210", "bbox_y1": "110", "bbox_x2": "290", "bbox_y2": "490",
            "bbox_width_px": "80", "bbox_height_px": "380", "detection_confidence": "0.9",
            "sharpness_score": "1.0", "drone_latitude": "19.837", "drone_longitude": "75.866",
            "relative_altitude_m": "18.0", "absolute_altitude_m": "470.0",
            "focal_length_35mm_equiv": "24.0", "dzoom_ratio": "1.0",
            "gimbal_yaw_deg": "0.0", "gimbal_pitch_deg": "-35.0", "gimbal_roll_deg": "0.0",
            "telemetry_match_status": "matched", "sync_error_ms": "1.0",
            "asset_latitude": "19.8371", "asset_longitude": "75.866",
            "asset_coordinate_status": "estimated", "asset_gps_dispersion_m": "0.5",
        })
    with ann_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["observation_id", "status", "top_u_px", "top_v_px", "base_u_px", "base_v_px"])
        w.writeheader()
        w.writerow({"observation_id": "obs1", "status": "annotated", "top_u_px": "250", "top_v_px": "120", "base_u_px": "250", "base_v_px": "480"})
    out_dir = tmp_path / "rpts"
    res_p3 = run_phase3_benchmark(selection_csv=sel_csv, annotations_csv=ann_csv, out_dir=out_dir, db_path=None, render_overlays=True)
    assert res_p3["physical_pole_deduplication"]["unique_physical_clusters"] == 1
    for fn in (
        "endpoint_detection_benchmark.csv", "endpoint_method_comparison.csv",
        "height_quality_analysis.csv", "observation_diversity_report.csv",
        "rejected_measurements.csv", "endpoint_comparison_contact_sheet.html",
        "phase_03_summary.json",
    ):
        assert (out_dir / fn).is_file()
