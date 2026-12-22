"""Isolated camera geometry and pole height estimation prototype (Priority 02).

This package is intentionally isolated from the production pipeline so camera
intrinsics, coordinate transforms, ray geometry, multi-view triangulation, and
height-measurement observation selection can be audited and validated without
modifying existing pipeline outputs or schemas.
"""

from backend.app.engines.geometry.camera_models import (
    CameraCalibrationProfile,
    CameraIntrinsics,
    adapt_intrinsics_for_crop_and_resize,
    build_camera_intrinsics,
    build_intrinsics_from_dji_srt,
    camera_to_world_enu_rotation,
    djmd_quaternion_wxyz_to_dji_euler_deg,
    djmd_quaternion_wxyz_to_enu_rotation,
    enu_to_geodetic,
    geodetic_to_enu,
    pixel_to_camera_ray,
    pixel_to_world_ray,
    project_plumb_direction_in_pixel_space,
    undistort_pixel_point,
)
from backend.app.engines.geometry.endpoint_detector import (
    AutoEndpointResult,
    detect_pole_endpoints_in_bbox,
    extract_pole_endpoints_with_mask,
)
from backend.app.engines.geometry.measurement_result import (
    PoleHeightMeasurementResult,
    aggregate_pole_height_measurement,
)
from backend.app.engines.geometry.observation_selector import (
    HeightObservationAssessment,
    HeightObservationSelectionResult,
    assess_observation_for_height,
    compute_observation_diversity_metrics,
    select_diverse_height_observations,
    select_height_measurement_observations,
    select_multi_view_height_pairs,
)
from backend.app.engines.geometry.pole_height_prototype import (
    GroundIntersectionResult,
    HeightEstimationResult,
    MultiViewObservationInput,
    TriangulatedPointResult,
    estimate_height_basic_pinhole,
    estimate_height_multi_view_triangulation,
    estimate_height_single_view_ground_plane,
    intersect_ray_with_ground_plane,
    triangulate_point_from_rays,
    validate_bbox_as_pole_endpoints,
)

__all__ = [
    "AutoEndpointResult",
    "CameraCalibrationProfile",
    "CameraIntrinsics",
    "GroundIntersectionResult",
    "HeightEstimationResult",
    "HeightObservationAssessment",
    "HeightObservationSelectionResult",
    "MultiViewObservationInput",
    "PoleHeightMeasurementResult",
    "TriangulatedPointResult",
    "adapt_intrinsics_for_crop_and_resize",
    "aggregate_pole_height_measurement",
    "assess_observation_for_height",
    "build_camera_intrinsics",
    "build_intrinsics_from_dji_srt",
    "camera_to_world_enu_rotation",
    "compute_observation_diversity_metrics",
    "detect_pole_endpoints_in_bbox",
    "djmd_quaternion_wxyz_to_dji_euler_deg",
    "djmd_quaternion_wxyz_to_enu_rotation",
    "enu_to_geodetic",
    "estimate_height_basic_pinhole",
    "estimate_height_multi_view_triangulation",
    "estimate_height_single_view_ground_plane",
    "extract_pole_endpoints_with_mask",
    "geodetic_to_enu",
    "intersect_ray_with_ground_plane",
    "pixel_to_camera_ray",
    "pixel_to_world_ray",
    "project_plumb_direction_in_pixel_space",
    "select_diverse_height_observations",
    "select_height_measurement_observations",
    "select_multi_view_height_pairs",
    "triangulate_point_from_rays",
    "undistort_pixel_point",
    "validate_bbox_as_pole_endpoints",
]
