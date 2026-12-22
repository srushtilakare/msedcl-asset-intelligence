"""Pinhole camera intrinsics, calibration scaling, distortion, ENU coordinates, and DJI pose math."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import cv2
import numpy as np

# WGS84 ellipsoid constants
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)

CalibrationStatus = Literal[
    "verified_calibration",
    "approximate_from_35mm_equiv",
    "uncalibrated",
]
Equiv35mmReference = Literal["diagonal_35mm", "width_36mm"]

FULL_FRAME_35MM_WIDTH_MM = 36.0
FULL_FRAME_35MM_DIAG_MM = math.hypot(36.0, 24.0)


@dataclass(frozen=True)
class CameraCalibrationProfile:
    """Explicit camera calibration or specification profile with provenance."""

    profile_id: str
    drone_model: str
    camera_model: str
    reference_width: int
    reference_height: int
    fx: float | None = None
    fy: float | None = None
    cx: float | None = None
    cy: float | None = None
    sensor_width_mm: float | None = None
    sensor_height_mm: float | None = None
    physical_focal_length_mm: float | None = None
    equivalent_35mm_focal_length_mm: float | None = None
    focal_length_includes_zoom: bool = False
    equiv_35mm_reference: Equiv35mmReference = "diagonal_35mm"
    dist_coeffs: tuple[float, ...] = ()
    calibration_status: CalibrationStatus = "uncalibrated"
    source: str = "unspecified"
    notes: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CameraIntrinsics:
    """Resolution-scaled pinhole intrinsic matrix and distortion model."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: tuple[float, ...]
    calibration_status: CalibrationStatus
    source: str
    scale_x: float
    scale_y: float
    dzoom_ratio: float = 1.0
    focal_length_includes_zoom: bool = False
    equiv_35mm_reference: Equiv35mmReference | None = None

    @property
    def K(self) -> np.ndarray:
        """3x3 camera intrinsic matrix."""
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @property
    def is_verified(self) -> bool:
        return self.calibration_status == "verified_calibration"

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "fx": round(self.fx, 4),
            "fy": round(self.fy, 4),
            "cx": round(self.cx, 4),
            "cy": round(self.cy, 4),
            "dist_coeffs": list(self.dist_coeffs),
            "calibration_status": self.calibration_status,
            "source": self.source,
            "scale_x": round(self.scale_x, 6),
            "scale_y": round(self.scale_y, 6),
            "dzoom_ratio": round(self.dzoom_ratio, 4),
            "focal_length_includes_zoom": self.focal_length_includes_zoom,
            "equiv_35mm_reference": self.equiv_35mm_reference,
        }


def build_camera_intrinsics(
    profile: CameraCalibrationProfile,
    image_width: int,
    image_height: int,
    *,
    dzoom_ratio: float = 1.0,
    allow_approximate: bool = False,
    aspect_ratio_tolerance: float = 0.02,
    focal_length_includes_zoom: bool | None = None,
    equiv_35mm_reference: Equiv35mmReference | None = None,
) -> CameraIntrinsics:
    """
    Construct resolution-scaled pinhole intrinsics from a calibration profile.

    Prevents double-counting digital zoom when `focal_length_includes_zoom=True`
    (as observed in DJI M3T and Mavic 4 Pro SRT `focal_len` fields).
    """
    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"Invalid target image dimensions: {image_width}x{image_height}.")
    if profile.reference_width <= 0 or profile.reference_height <= 0:
        raise ValueError(
            f"Invalid reference calibration dimensions: {profile.reference_width}x{profile.reference_height}."
        )
    if not math.isfinite(dzoom_ratio) or dzoom_ratio <= 0.0:
        raise ValueError(f"Invalid dzoom_ratio: {dzoom_ratio}.")

    ref_ar = profile.reference_width / float(profile.reference_height)
    tgt_ar = image_width / float(image_height)
    if abs(ref_ar - tgt_ar) / max(ref_ar, 1e-9) > aspect_ratio_tolerance:
        raise ValueError(
            f"Aspect ratio mismatch between calibration reference ({profile.reference_width}x{profile.reference_height}) "
            f"and image ({image_width}x{image_height}); cropped-sensor calibration is required."
        )

    sx = image_width / float(profile.reference_width)
    sy = image_height / float(profile.reference_height)
    zoom_included = (
        profile.focal_length_includes_zoom
        if focal_length_includes_zoom is None
        else bool(focal_length_includes_zoom)
    )
    eff_zoom_mult = 1.0 if zoom_included else float(dzoom_ratio)

    # 1. Explicit calibrated intrinsics (fx, fy, cx, cy)
    if (
        profile.fx is not None
        and profile.fy is not None
        and profile.fx > 0
        and profile.fy > 0
    ):
        cx_ref = profile.cx if profile.cx is not None else 0.5 * profile.reference_width
        cy_ref = profile.cy if profile.cy is not None else 0.5 * profile.reference_height
        status = profile.calibration_status
        if status == "uncalibrated":
            status = "verified_calibration"
        if status != "verified_calibration" and not allow_approximate:
            raise ValueError(
                f"Calibration profile '{profile.profile_id}' is '{status}'; enable allow_approximate to use it."
            )
        return CameraIntrinsics(
            width=int(image_width),
            height=int(image_height),
            fx=float(profile.fx) * sx * eff_zoom_mult,
            fy=float(profile.fy) * sy * eff_zoom_mult,
            cx=float(cx_ref) * sx,
            cy=float(cy_ref) * sy,
            dist_coeffs=tuple(float(d) for d in profile.dist_coeffs),
            calibration_status=status,
            source=profile.source,
            scale_x=sx,
            scale_y=sy,
            dzoom_ratio=float(dzoom_ratio),
            focal_length_includes_zoom=zoom_included,
        )

    # 2. Sensor dimensions + physical focal length
    if (
        profile.sensor_width_mm is not None
        and profile.sensor_height_mm is not None
        and profile.physical_focal_length_mm is not None
        and profile.sensor_width_mm > 0
        and profile.sensor_height_mm > 0
        and profile.physical_focal_length_mm > 0
    ):
        if profile.calibration_status != "verified_calibration" and not allow_approximate:
            raise ValueError(
                f"Profile '{profile.profile_id}' uses nominal sensor dimensions without verified calibration."
            )
        fx = (profile.physical_focal_length_mm * eff_zoom_mult / profile.sensor_width_mm) * image_width
        fy = (profile.physical_focal_length_mm * eff_zoom_mult / profile.sensor_height_mm) * image_height
        return CameraIntrinsics(
            width=int(image_width),
            height=int(image_height),
            fx=float(fx),
            fy=float(fy),
            cx=0.5 * image_width,
            cy=0.5 * image_height,
            dist_coeffs=tuple(float(d) for d in profile.dist_coeffs),
            calibration_status=profile.calibration_status,
            source=profile.source,
            scale_x=sx,
            scale_y=sy,
            dzoom_ratio=float(dzoom_ratio),
            focal_length_includes_zoom=zoom_included,
        )

    # 3. 35mm-equivalent focal length approximation (explicitly marked approximate)
    if (
        allow_approximate
        and profile.equivalent_35mm_focal_length_mm is not None
        and profile.equivalent_35mm_focal_length_mm > 0
    ):
        ref_mode = equiv_35mm_reference or profile.equiv_35mm_reference
        eff_35mm = float(profile.equivalent_35mm_focal_length_mm) * eff_zoom_mult
        if ref_mode == "diagonal_35mm":
            diag_px = math.hypot(float(image_width), float(image_height))
            fx_approx = (eff_35mm / FULL_FRAME_35MM_DIAG_MM) * diag_px
        else:
            fx_approx = (eff_35mm / FULL_FRAME_35MM_WIDTH_MM) * float(image_width)
        return CameraIntrinsics(
            width=int(image_width),
            height=int(image_height),
            fx=float(fx_approx),
            fy=float(fx_approx),
            cx=0.5 * image_width,
            cy=0.5 * image_height,
            dist_coeffs=(),
            calibration_status="approximate_from_35mm_equiv",
            source=f"{profile.source}:{ref_mode}",
            scale_x=sx,
            scale_y=sy,
            dzoom_ratio=float(dzoom_ratio),
            focal_length_includes_zoom=zoom_included,
            equiv_35mm_reference=ref_mode,
        )

    raise ValueError(
        f"Missing camera calibration intrinsics for profile '{profile.profile_id}' "
        f"(status={profile.calibration_status})."
    )


def build_intrinsics_from_dji_srt(
    *,
    srt_focal_length_mm: float,
    image_width: int,
    image_height: int,
    dzoom_ratio: float = 1.0,
    drone_model: str = "DJI M3T",
    camera_model: str = "Unknown",
    calibrated_profile: CameraCalibrationProfile | None = None,
    allow_approximate: bool = True,
    equiv_35mm_reference: Equiv35mmReference = "diagonal_35mm",
) -> CameraIntrinsics:
    """
    Build pinhole intrinsics from DJI SRT `focal_len` + `dzoom_ratio` without zoom double-counting.

    Empirically verified across 5,620 DJI M3T SRT entries: `focal_len` already equals
    `base_equivalent_focal_len * dzoom_ratio` (both 24mm wide and ~161mm tele lenses).
    """
    if not math.isfinite(srt_focal_length_mm) or srt_focal_length_mm <= 0:
        raise ValueError(f"Invalid srt_focal_length_mm: {srt_focal_length_mm}")
    if not math.isfinite(dzoom_ratio) or dzoom_ratio <= 0:
        raise ValueError(f"Invalid dzoom_ratio: {dzoom_ratio}")

    implied_base_35mm = float(srt_focal_length_mm) / float(dzoom_ratio)
    lens_role = "tele_lens" if implied_base_35mm > 45.0 else "wide_lens"

    if (
        calibrated_profile is not None
        and calibrated_profile.calibration_status == "verified_calibration"
        and calibrated_profile.fx is not None
    ):
        if (
            calibrated_profile.equivalent_35mm_focal_length_mm is not None
            and abs(implied_base_35mm - calibrated_profile.equivalent_35mm_focal_length_mm) > 8.0
        ):
            raise ValueError(
                f"Calibrated profile '{calibrated_profile.profile_id}' "
                f"(base ~{calibrated_profile.equivalent_35mm_focal_length_mm}mm) does not match "
                f"SRT lens role '{lens_role}' (implied base {implied_base_35mm:.1f}mm)."
            )
        return build_camera_intrinsics(
            calibrated_profile,
            image_width,
            image_height,
            dzoom_ratio=dzoom_ratio,
            focal_length_includes_zoom=calibrated_profile.focal_length_includes_zoom,
        )

    approx_profile = CameraCalibrationProfile(
        profile_id=f"dji_srt_{drone_model.lower().replace(' ', '_')}_{lens_role}",
        drone_model=drone_model,
        camera_model=camera_model,
        reference_width=image_width,
        reference_height=image_height,
        equivalent_35mm_focal_length_mm=float(srt_focal_length_mm),
        focal_length_includes_zoom=True,
        equiv_35mm_reference=equiv_35mm_reference,
        calibration_status="approximate_from_35mm_equiv",
        source=f"dji_srt_{lens_role}",
    )
    return build_camera_intrinsics(
        approx_profile,
        image_width,
        image_height,
        dzoom_ratio=dzoom_ratio,
        allow_approximate=allow_approximate,
        focal_length_includes_zoom=True,
        equiv_35mm_reference=equiv_35mm_reference,
    )


def adapt_intrinsics_for_crop_and_resize(
    intrinsics: CameraIntrinsics,
    crop_box_xyxy: tuple[float, float, float, float],
    output_width: int | None = None,
    output_height: int | None = None,
) -> CameraIntrinsics:
    """
    Update camera intrinsics when an image is cropped to `(x1, y1, x2, y2)`
    and optionally resized to `(output_width, output_height)`.

    Preserves exact normalized distorted coordinates `(u - cx) / fx` so
    `cv2.undistortPoints` remains valid on cropped and resized derivatives.
    """
    x1, y1, x2, y2 = (float(v) for v in crop_box_xyxy)
    cw = x2 - x1
    ch = y2 - y1
    if cw <= 1.0 or ch <= 1.0:
        raise ValueError(f"Invalid crop box dimensions: {crop_box_xyxy}.")

    tgt_w = int(round(cw)) if output_width is None else int(output_width)
    tgt_h = int(round(ch)) if output_height is None else int(output_height)
    if tgt_w <= 0 or tgt_h <= 0:
        raise ValueError(f"Invalid output dimensions: {tgt_w}x{tgt_h}.")

    rsx = tgt_w / cw
    rsy = tgt_h / ch
    return CameraIntrinsics(
        width=tgt_w,
        height=tgt_h,
        fx=intrinsics.fx * rsx,
        fy=intrinsics.fy * rsy,
        cx=(intrinsics.cx - x1) * rsx,
        cy=(intrinsics.cy - y1) * rsy,
        dist_coeffs=intrinsics.dist_coeffs,
        calibration_status=intrinsics.calibration_status,
        source=f"{intrinsics.source}:crop_resize",
        scale_x=intrinsics.scale_x * rsx,
        scale_y=intrinsics.scale_y * rsy,
        dzoom_ratio=intrinsics.dzoom_ratio,
        focal_length_includes_zoom=intrinsics.focal_length_includes_zoom,
        equiv_35mm_reference=intrinsics.equiv_35mm_reference,
    )


def undistort_pixel_point(
    u: float,
    v: float,
    intrinsics: CameraIntrinsics,
) -> tuple[float, float]:
    """
    Convert raw pixel coordinates `(u, v)` into normalized undistorted image plane
    coordinates `(x_n, y_n)` where camera ray is `[x_n, y_n, 1.0]`.
    """
    if not (math.isfinite(u) and math.isfinite(v)):
        raise ValueError(f"Non-finite pixel coordinates: ({u}, {v}).")

    K = intrinsics.K
    if intrinsics.dist_coeffs and any(abs(c) > 1e-12 for c in intrinsics.dist_coeffs):
        pts = np.array([[[float(u), float(v)]]], dtype=np.float64)
        dist = np.array(intrinsics.dist_coeffs, dtype=np.float64)
        undist = cv2.undistortPoints(pts, K, dist)
        x_n, y_n = float(undist[0, 0, 0]), float(undist[0, 0, 1])
        return x_n, y_n

    x_n = (float(u) - intrinsics.cx) / intrinsics.fx
    y_n = (float(v) - intrinsics.cy) / intrinsics.fy
    return x_n, y_n


def pixel_to_camera_ray(
    u: float,
    v: float,
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    """Return unit viewing ray in OpenCV camera frame (+X right, +Y down, +Z forward)."""
    x_n, y_n = undistort_pixel_point(u, v, intrinsics)
    ray = np.array([x_n, y_n, 1.0], dtype=np.float64)
    norm = float(np.linalg.norm(ray))
    if norm <= 1e-12:
        raise ValueError("Degenerate camera ray norm.")
    return ray / norm


def _geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_m: float) -> np.ndarray:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    sin_lon = math.sin(lon)
    cos_lon = math.cos(lon)
    N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    x = (N + alt_m) * cos_lat * cos_lon
    y = (N + alt_m) * cos_lat * sin_lon
    z = (N * (1.0 - WGS84_E2) + alt_m) * sin_lat
    return np.array([x, y, z], dtype=np.float64)


def geodetic_to_enu(
    lat_deg: float,
    lon_deg: float,
    alt_m: float,
    origin_lat_deg: float,
    origin_lon_deg: float,
    origin_alt_m: float,
) -> np.ndarray:
    """Convert WGS84 `(lat, lon, alt)` into local tangent-plane ENU `(East, North, Up)` meters."""
    ecef = _geodetic_to_ecef(lat_deg, lon_deg, alt_m)
    ecef0 = _geodetic_to_ecef(origin_lat_deg, origin_lon_deg, origin_alt_m)
    d = ecef - ecef0

    lat0 = math.radians(origin_lat_deg)
    lon0 = math.radians(origin_lon_deg)
    sin_lat, cos_lat = math.sin(lat0), math.cos(lat0)
    sin_lon, cos_lon = math.sin(lon0), math.cos(lon0)

    R = np.array(
        [
            [-sin_lon, cos_lon, 0.0],
            [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
            [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
        ],
        dtype=np.float64,
    )
    return R @ d


def enu_to_geodetic(
    enu_m: np.ndarray,
    origin_lat_deg: float,
    origin_lon_deg: float,
    origin_alt_m: float,
) -> tuple[float, float, float]:
    """Convert local ENU `(East, North, Up)` meters back to WGS84 `(lat, lon, alt)`."""
    lat0 = math.radians(origin_lat_deg)
    lon0 = math.radians(origin_lon_deg)
    sin_lat, cos_lat = math.sin(lat0), math.cos(lat0)
    sin_lon, cos_lon = math.sin(lon0), math.cos(lon0)

    R_inv = np.array(
        [
            [-sin_lon, -sin_lat * cos_lon, cos_lat * cos_lon],
            [cos_lon, -sin_lat * sin_lon, cos_lat * sin_lon],
            [0.0, cos_lat, sin_lat],
        ],
        dtype=np.float64,
    )
    ecef0 = _geodetic_to_ecef(origin_lat_deg, origin_lon_deg, origin_alt_m)
    x, y, z = ecef0 + (R_inv @ np.asarray(enu_m, dtype=np.float64))

    p = math.hypot(x, y)
    lon = math.atan2(y, x)
    lat = math.atan2(z, p * (1.0 - WGS84_E2))
    for _ in range(6):
        sin_lat_i = math.sin(lat)
        N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat_i * sin_lat_i)
        alt = (p / max(math.cos(lat), 1e-12)) - N
        lat = math.atan2(z, p * (1.0 - WGS84_E2 * (N / max(N + alt, 1e-12))))
    sin_lat_i = math.sin(lat)
    N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat_i * sin_lat_i)
    alt = (p / max(math.cos(lat), 1e-12)) - N
    return math.degrees(lat), math.degrees(lon), float(alt)


def camera_to_world_enu_rotation(
    *,
    gimbal_yaw_deg: float,
    gimbal_pitch_deg: float,
    gimbal_roll_deg: float = 0.0,
) -> np.ndarray:
    """
    Build 3x3 rotation matrix `R_enu_cam` mapping OpenCV camera coordinates
    `(+X right, +Y down, +Z forward)` into local ENU world coordinates `(+E, +N, +U)`.

    DJI Gimbal Convention (NED-referenced):
    - `gimbal_yaw_deg`: 0 deg = North, +90 deg = East, +-180 deg = South, -90 deg = West.
    - `gimbal_pitch_deg`: 0 deg = horizontal, -90 deg = straight down (nadir), +30 deg = upward.
    - `gimbal_roll_deg`: clockwise roll around the optical forward axis.
    """
    for val, name in (
        (gimbal_yaw_deg, "gimbal_yaw_deg"),
        (gimbal_pitch_deg, "gimbal_pitch_deg"),
        (gimbal_roll_deg, "gimbal_roll_deg"),
    ):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite orientation angle {name}={val}.")

    psi = math.radians(gimbal_yaw_deg)
    theta = math.radians(gimbal_pitch_deg)
    phi = math.radians(gimbal_roll_deg)

    # At zero Euler angles in NED (+N, +E, +D): cam +Z -> +N, cam +X -> +E, cam +Y -> +D
    R_ned_cam0 = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )

    cz, sz = math.cos(psi), math.sin(psi)
    Rz = np.array(
        [
            [cz, -sz, 0.0],
            [sz, cz, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    cy, sy = math.cos(theta), math.sin(theta)
    Ry = np.array(
        [
            [cy, 0.0, sy],
            [0.0, 1.0, 0.0],
            [-sy, 0.0, cy],
        ],
        dtype=np.float64,
    )

    cx, sx = math.cos(phi), math.sin(phi)
    Rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cx, -sx],
            [0.0, sx, cx],
        ],
        dtype=np.float64,
    )

    R_ned_cam = Rz @ Ry @ Rx @ R_ned_cam0

    # NED (+N, +E, +D) -> ENU (+E, +N, +U)
    R_enu_ned = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    return R_enu_ned @ R_ned_cam


def djmd_quaternion_wxyz_to_dji_euler_deg(
    w: float,
    x: float,
    y: float,
    z: float,
) -> dict[str, float]:
    """
    Experimental converter for undocumented Mavic 4 Pro `djmd` (`dvtm_Mavic4.proto`)
    unit quaternions `(w, x, y, z)` into DJI NED gimbal `(yaw, pitch, roll)` degrees
    and gimbal-lock-free `up_image_azimuth_deg`.
    """
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError("Degenerate quaternion norm.")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    R_ned_body = np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    fwd_ned = R_ned_body[:, 0]
    down_img_ned = R_ned_body[:, 2]
    up_img_ned = -down_img_ned

    pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, -float(fwd_ned[2])))))
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll_deg = math.degrees(math.atan2(sinr_cosp, cosr_cosp))
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw_deg = math.degrees(math.atan2(siny_cosp, cosy_cosp))
    up_img_az = math.degrees(math.atan2(float(up_img_ned[1]), float(up_img_ned[0]))) % 360.0

    return {
        "gimbal_yaw_deg": round(yaw_deg, 3),
        "gimbal_pitch_deg": round(pitch_deg, 3),
        "gimbal_roll_deg": round(roll_deg, 3),
        "up_image_azimuth_deg": round(up_img_az, 3),
    }


def djmd_quaternion_wxyz_to_enu_rotation(
    w: float,
    x: float,
    y: float,
    z: float,
) -> np.ndarray:
    """
    Experimental `dvtm_Mavic4.proto` quaternion `(w, x, y, z)` -> `R_enu_cam` (3x3)
    without Euler gimbal-lock singularities at nadir (`-90 deg`).
    """
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError("Degenerate quaternion norm.")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    R_ned_body = np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    # OpenCV camera (+X right, +Y down, +Z forward) -> body (+X forward, +Y right, +Z down)
    R_body_cam = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    R_enu_ned = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    return R_enu_ned @ R_ned_body @ R_body_cam


def pixel_to_world_ray(
    u: float,
    v: float,
    intrinsics: CameraIntrinsics,
    *,
    gimbal_yaw_deg: float,
    gimbal_pitch_deg: float,
    gimbal_roll_deg: float = 0.0,
) -> np.ndarray:
    """Transform pixel `(u, v)` into a unit viewing ray in local ENU world coordinates."""
    ray_cam = pixel_to_camera_ray(u, v, intrinsics)
    R_enu_cam = camera_to_world_enu_rotation(
        gimbal_yaw_deg=gimbal_yaw_deg,
        gimbal_pitch_deg=gimbal_pitch_deg,
        gimbal_roll_deg=gimbal_roll_deg,
    )
    ray_enu = R_enu_cam @ ray_cam
    return ray_enu / max(float(np.linalg.norm(ray_enu)), 1e-12)


def project_plumb_direction_in_pixel_space(
    u: float,
    v: float,
    intrinsics: CameraIntrinsics,
    *,
    gimbal_yaw_deg: float,
    gimbal_pitch_deg: float,
    gimbal_roll_deg: float = 0.0,
    nominal_distance_m: float = 20.0,
) -> tuple[float, float] | None:
    """
    Compute the expected downward (top -> base) unit pixel vector `(du, dv)` of a
    world-vertical plumb line centered near `(u, v)`, accounting for camera pose,
    perspective vanishing-point convergence, and lens roll.
    """
    ray_cam = pixel_to_camera_ray(u, v, intrinsics)
    R_enu_cam = camera_to_world_enu_rotation(
        gimbal_yaw_deg=gimbal_yaw_deg,
        gimbal_pitch_deg=gimbal_pitch_deg,
        gimbal_roll_deg=gimbal_roll_deg,
    )
    R_cam_enu = R_enu_cam.T
    pt_cam = ray_cam * float(max(nominal_distance_m, 2.0))
    # Step 1.0m downward (-Z_up) in ENU world coordinates
    pt_down_cam = pt_cam + R_cam_enu @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    if pt_cam[2] <= 0.1 or pt_down_cam[2] <= 0.1:
        return None
    u0 = float(intrinsics.fx * (pt_cam[0] / pt_cam[2]) + intrinsics.cx)
    v0 = float(intrinsics.fy * (pt_cam[1] / pt_cam[2]) + intrinsics.cy)
    u1 = float(intrinsics.fx * (pt_down_cam[0] / pt_down_cam[2]) + intrinsics.cx)
    v1 = float(intrinsics.fy * (pt_down_cam[1] / pt_down_cam[2]) + intrinsics.cy)
    du, dv = u1 - u0, v1 - v0
    norm = math.hypot(du, dv)
    if not math.isfinite(norm) or norm < 1e-6:
        return None
    if dv < 0.0:
        du, dv = -du, -dv
    return (du / norm, dv / norm)
