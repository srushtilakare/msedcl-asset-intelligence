"""Phase 5B: Top-view observation identification and geolocation evidence selection."""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.core.config import settings
from backend.app.engines.geolocation.geo_utils import is_valid_coordinate
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.full_view_selector import (
    BoundedFrameCache,
    assess_crop_image_metrics,
    load_unannotated_observation_crop,
)
from backend.app.engines.tracking.tracker import TrackObservation


VIEWPOINT_EVIDENCE_LEVELS = (
    "orientation_supported_overhead",
    "likely_overhead",
    "oblique_top_view",
    "full_or_side_view",
    "unknown_viewpoint",
)

_DEFAULT_TOP_VIEW_WEIGHTS: dict[str, float] = {
    "viewpoint": 0.35,
    "alignment": 0.25,
    "telemetry": 0.15,
    "structure": 0.10,
    "sharpness": 0.10,
    "confidence": 0.05,
}


def resolve_top_view_selection_config(
    config: dict[str, Any] | None = None,
    *,
    min_suitability_score: float | None = None,
    center_weight: float | None = None,
) -> dict[str, Any]:
    """
    Resolve and validate Phase 5B top-view scoring weights and eligibility thresholds.

    All initial weights and thresholds are experimental starting defaults requiring
    empirical calibration on manually annotated DJI field survey imagery.
    """
    cfg = dict(config or {})

    raw_weights = {
        "viewpoint": float(
            cfg.get("top_view_weight_viewpoint")
            if cfg.get("top_view_weight_viewpoint") is not None
            else settings.top_view_weight_viewpoint
        ),
        "alignment": float(
            center_weight
            if center_weight is not None
            else (
                cfg.get("top_view_weight_alignment")
                if cfg.get("top_view_weight_alignment") is not None
                else settings.top_view_weight_alignment
            )
        ),
        "telemetry": float(
            cfg.get("top_view_weight_telemetry")
            if cfg.get("top_view_weight_telemetry") is not None
            else settings.top_view_weight_telemetry
        ),
        "structure": float(
            cfg.get("top_view_weight_structure")
            if cfg.get("top_view_weight_structure") is not None
            else settings.top_view_weight_structure
        ),
        "sharpness": float(
            cfg.get("top_view_weight_sharpness")
            if cfg.get("top_view_weight_sharpness") is not None
            else settings.top_view_weight_sharpness
        ),
        "confidence": float(
            cfg.get("top_view_weight_confidence")
            if cfg.get("top_view_weight_confidence") is not None
            else settings.top_view_weight_confidence
        ),
    }

    clamped = {k: max(0.0, float(v)) for k, v in raw_weights.items()}
    total_w = sum(clamped.values())
    if total_w <= 1e-9:
        normalized_weights = dict(_DEFAULT_TOP_VIEW_WEIGHTS)
    else:
        normalized_weights = {k: round(v / total_w, 6) for k, v in clamped.items()}

    min_score = (
        min_suitability_score
        if min_suitability_score is not None
        else (
            cfg.get("top_view_min_suitability_score")
            if cfg.get("top_view_min_suitability_score") is not None
            else settings.top_view_min_suitability_score
        )
    )

    return {
        "min_suitability_score": max(0.0, min(1.0, float(min_score))),
        "nadir_pitch_tolerance_deg": max(
            1.0,
            min(
                45.0,
                float(
                    cfg.get("top_view_nadir_pitch_tolerance_deg")
                    if cfg.get("top_view_nadir_pitch_tolerance_deg") is not None
                    else settings.top_view_nadir_pitch_tolerance_deg
                ),
            ),
        ),
        "max_sync_diff_ms": max(
            1.0,
            float(
                cfg.get("top_view_max_sync_diff_ms")
                if cfg.get("top_view_max_sync_diff_ms") is not None
                else settings.top_view_max_sync_diff_ms
            ),
        ),
        "max_alternatives": max(
            0,
            min(
                10,
                int(
                    cfg.get("top_view_max_alternatives")
                    if cfg.get("top_view_max_alternatives") is not None
                    else settings.top_view_max_alternatives
                ),
            ),
        ),
        "min_crop_width": max(
            4,
            int(
                cfg.get("top_view_min_crop_width")
                if cfg.get("top_view_min_crop_width") is not None
                else settings.top_view_min_crop_width
            ),
        ),
        "min_crop_height": max(
            4,
            int(
                cfg.get("top_view_min_crop_height")
                if cfg.get("top_view_min_crop_height") is not None
                else settings.top_view_min_crop_height
            ),
        ),
        "min_sharpness": max(
            0.0,
            float(
                cfg.get("top_view_min_sharpness")
                if cfg.get("top_view_min_sharpness") is not None
                else settings.top_view_min_sharpness
            ),
        ),
        "crop_padding": max(
            0.0,
            min(
                0.5,
                float(
                    cfg.get("top_view_crop_padding")
                    if cfg.get("top_view_crop_padding") is not None
                    else settings.top_view_crop_padding
                ),
            ),
        ),
        "principal_point_xy": cfg.get("principal_point_xy"),
        "weights": normalized_weights,
        "calibration_status": "experimental_initial_defaults",
    }


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def assess_camera_orientation(obs: TrackObservation, *, nadir_tolerance_deg: float = 20.0) -> dict[str, Any]:
    """
    Interpret available camera gimbal orientation vs aircraft body orientation.

    Conventions:
    - Angles are in degrees from DJI SRT streams (`gb_pitch` / `gimbal_pitch`, etc.).
    - Standard DJI nadir convention: `gimbal_pitch = -90.0` deg points straight down;
      `0.0` deg points horizontally forward.
    - Drone body attitude (`drone_pitch`, `drone_roll`, `drone_yaw`) is reported separately
      and NEVER used to infer camera overhead angle because a stabilized gimbal may
      point either nadir or horizontal independently of airframe pitch/roll.
    """
    telemetry = obs.telemetry if isinstance(obs.telemetry, dict) else {}
    orient = telemetry.get("camera_orientation")
    orient_dict = orient if isinstance(orient, dict) else {}

    gimbal_pitch = _safe_float(orient_dict.get("gimbal_pitch"))
    gimbal_roll = _safe_float(orient_dict.get("gimbal_roll"))
    gimbal_yaw = _safe_float(orient_dict.get("gimbal_yaw"))

    drone_pitch = _safe_float(orient_dict.get("drone_pitch"))
    drone_roll = _safe_float(orient_dict.get("drone_roll"))
    drone_yaw = _safe_float(orient_dict.get("drone_yaw"))

    has_gimbal = any(v is not None for v in (gimbal_pitch, gimbal_roll, gimbal_yaw))
    has_drone_only = (gimbal_pitch is None) and any(
        v is not None for v in (drone_pitch, drone_roll, drone_yaw)
    )

    if gimbal_pitch is None:
        return {
            "camera_orientation_available": False,
            "gimbal_metadata_present": has_gimbal,
            "drone_orientation_present_only": has_drone_only,
            "gimbal_pitch_deg": gimbal_pitch,
            "gimbal_roll_deg": gimbal_roll,
            "gimbal_yaw_deg": gimbal_yaw,
            "drone_pitch_deg": drone_pitch,
            "drone_roll_deg": drone_roll,
            "drone_yaw_deg": drone_yaw,
            "tilt_from_nadir_deg": None,
            "gimbal_nadir_score": None,
            "pitch_convention_note": "missing_gimbal_pitch_not_inferred_from_drone_body",
        }

    # Standard DJI pitch has nadir at -90 deg (tilt = |pitch + 90|).
    # Positive +90 rarely occurs; mark convention ambiguity explicitly if pitch > 5 deg.
    positive_pitch_ambiguous = gimbal_pitch > 5.0
    if positive_pitch_ambiguous:
        tilt_deg = abs(abs(gimbal_pitch) - 90.0)
        note = "ambiguous_positive_gimbal_pitch_magnitude_checked"
    else:
        tilt_deg = abs(gimbal_pitch + 90.0)
        note = "dji_degrees_nadir_negative_90"

    gimbal_score = max(0.0, 1.0 - (tilt_deg / 90.0))
    if gimbal_roll is not None and abs(gimbal_roll) > 25.0:
        gimbal_score *= max(0.5, 1.0 - (abs(gimbal_roll) - 25.0) / 90.0)

    is_nadir = (tilt_deg <= nadir_tolerance_deg) and (not positive_pitch_ambiguous)
    is_oblique_angle = (not is_nadir) and (tilt_deg <= 45.0)

    return {
        "camera_orientation_available": True,
        "gimbal_metadata_present": True,
        "drone_orientation_present_only": False,
        "gimbal_pitch_deg": round(gimbal_pitch, 3),
        "gimbal_roll_deg": round(gimbal_roll, 3) if gimbal_roll is not None else None,
        "gimbal_yaw_deg": round(gimbal_yaw, 3) if gimbal_yaw is not None else None,
        "drone_pitch_deg": round(drone_pitch, 3) if drone_pitch is not None else None,
        "drone_roll_deg": round(drone_roll, 3) if drone_roll is not None else None,
        "drone_yaw_deg": round(drone_yaw, 3) if drone_yaw is not None else None,
        "tilt_from_nadir_deg": round(tilt_deg, 3),
        "gimbal_nadir_score": round(gimbal_score, 4),
        "is_nadir_range": is_nadir,
        "is_oblique_angle": is_oblique_angle,
        "positive_pitch_ambiguous": positive_pitch_ambiguous,
        "pitch_convention_note": note,
    }


def assess_original_frame_alignment(
    obs: TrackObservation,
    *,
    principal_point_xy: tuple[float, float] | list[float] | None = None,
) -> dict[str, Any]:
    """
    Measure candidate pole center alignment in ORIGINAL source frame coordinates.

    Uses calibrated camera principal point if supplied; otherwise uses original image center
    `(iw/2, ih/2)` as an approximate proxy. Never uses crop center or tile center.
    """
    iw = max(1.0, float(obs.image_width or 1.0))
    ih = max(1.0, float(obs.image_height or 1.0))
    x1, y1, x2, y2 = [float(v) for v in obs.bounding_box]
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    telemetry = obs.telemetry if isinstance(obs.telemetry, dict) else {}
    tile_bounds = telemetry.get("tile_bounds")

    ref_kind = "original_image_center_proxy"
    ref_x = 0.5 * iw
    ref_y = 0.5 * ih
    if principal_point_xy is not None and len(principal_point_xy) == 2:
        px, py = float(principal_point_xy[0]), float(principal_point_xy[1])
        if 0.0 <= px <= 1.0 and 0.0 <= py <= 1.0:
            ref_x = px * iw
            ref_y = py * ih
        else:
            ref_x = px
            ref_y = py
        ref_kind = "calibrated_principal_point"

    dx_norm = (cx - ref_x) / iw
    dy_norm = (cy - ref_y) / ih
    norm_dist = math.hypot(dx_norm, dy_norm)
    max_norm_dist = math.hypot(max(ref_x, iw - ref_x) / iw, max(ref_y, ih - ref_y) / ih)
    alignment_score = max(0.0, min(1.0, 1.0 - (norm_dist / max(1e-6, max_norm_dist))))

    # Also compute border margins in original frame
    left_m = max(0.0, x1)
    top_m = max(0.0, y1)
    right_m = max(0.0, iw - x2)
    bottom_m = max(0.0, ih - y2)
    edge_px = 4.0
    clips = {
        "top_clipped": top_m <= edge_px,
        "bottom_clipped": bottom_m <= edge_px,
        "left_clipped": left_m <= edge_px,
        "right_clipped": right_m <= edge_px,
    }
    clip_count = sum(1 for v in clips.values() if v)
    min_rel_margin = min(left_m / iw, right_m / iw, top_m / ih, bottom_m / ih)
    clearance_score = min(1.0, min_rel_margin / 0.04) if min_rel_margin > 0.0 else 0.0
    if clip_count > 0:
        clearance_score *= max(0.25, 1.0 - 0.30 * clip_count)

    return {
        "frame_width_px": int(iw),
        "frame_height_px": int(ih),
        "bbox_center_original_px": [round(cx, 2), round(cy, 2)],
        "reference_point_original_px": [round(ref_x, 2), round(ref_y, 2)],
        "reference_type": ref_kind,
        "normalized_offset_xy": [round(dx_norm, 4), round(dy_norm, 4)],
        "normalized_radial_distance": round(norm_dist, 4),
        "alignment_score": round(alignment_score, 4),
        "border_clearance_score": round(max(0.0, min(1.0, clearance_score)), 4),
        "edge_clips": clips,
        "edge_clip_count": clip_count,
        "tiled_detection": tile_bounds is not None,
        "tile_bounds": list(tile_bounds) if tile_bounds is not None else None,
        "alignment_caveat": "centered_alignment_reduces_foreshortening_not_proof_of_vertical_nadir",
    }


def assess_image_viewpoint_evidence(
    obs: TrackObservation,
    crop_bgr: np.ndarray | None,
) -> dict[str, Any]:
    """
    Estimate geometric & structural image cues for viewpoint likelihood.

    Explicitly heuristic: a square bounding box does NOT prove overhead geometry,
    and vertical edge density does NOT represent semantic viewpoint classification.
    """
    iw = max(1.0, float(obs.image_width or 1.0))
    ih = max(1.0, float(obs.image_height or 1.0))
    x1, y1, x2, y2 = [float(v) for v in obs.bounding_box]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    aspect_ratio = bh / bw
    area_ratio = (bw * bh) / (iw * ih)

    # Geometry compactness score: compact (<= 1.55) scores higher; very tall side view (> 2.2) low
    compactness = 1.0 / (1.0 + max(0.0, aspect_ratio - 1.45) * 0.65)
    if aspect_ratio > 2.25:
        compactness *= 0.25

    pixel_cue: float | None = None
    shaft_elongation_detected = False
    if crop_bgr is not None and crop_bgr.size > 0 and crop_bgr.shape[0] >= 8 and crop_bgr.shape[1] >= 8:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
        ch, cw = gray.shape[:2]
        # Compare gradient concentration in upper/center crown vs extended vertical bottom column
        gx = np.abs(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3))
        upper = gray[: max(4, ch // 3), :]
        lower = gray[min(ch - 4, (2 * ch) // 3) :, :]
        upper_var = float(np.var(upper))
        lower_var = float(np.var(lower))
        grad_ratio = float(np.mean(gy) + 1e-3) / float(np.mean(gx) + 1e-3)
        # Tall vertical side view tends to have strong horizontal-axis gradient across full vertical height (|dx| >> |dy|)
        shaft_elongation_detected = (aspect_ratio >= 1.75) and (lower_var > 25.0) and (grad_ratio < 0.75)
        crown_balance = min(1.0, (upper_var + 10.0) / (upper_var + lower_var + 20.0))
        pixel_cue = round(max(0.0, min(1.0, 0.55 * crown_balance + 0.45 * min(1.0, grad_ratio))), 4)

    return {
        "aspect_ratio_hw": round(aspect_ratio, 3),
        "frame_area_ratio": round(area_ratio, 4),
        "bbox_compactness_heuristic": round(compactness, 4),
        "heuristic_pixel_viewpoint_cue": pixel_cue,
        "shaft_elongation_detected": shaft_elongation_detected,
        "measurement_type": "heuristic_image_and_bbox_estimate" if pixel_cue is not None else "heuristic_bbox_only",
    }


def classify_viewpoint_evidence_level(
    orientation_info: dict[str, Any],
    geom_info: dict[str, Any],
    *,
    bbox_valid: bool,
) -> tuple[str, float, list[str]]:
    """
    Assign explicit Section 5 viewpoint evidence level without overclaiming.

    Returns (viewpoint_evidence_level, viewpoint_component_score, notes).
    """
    notes: list[str] = []
    if not bbox_valid:
        return "unknown_viewpoint", 0.0, ["invalid_bbox_dimensions"]

    aspect = float(geom_info["aspect_ratio_hw"])
    area_ratio = float(geom_info["frame_area_ratio"])
    compactness = float(geom_info["bbox_compactness_heuristic"])
    shaft_elongated = bool(geom_info["shaft_elongation_detected"])

    has_cam_orient = bool(orientation_info["camera_orientation_available"])
    tilt = orientation_info.get("tilt_from_nadir_deg")

    # Strongly elongated tall full/side profile overrides overhead assumptions
    if aspect > 2.25 or area_ratio > 0.48 or (has_cam_orient and tilt is not None and tilt > 45.0):
        notes.append("elongated_or_near_horizontal_viewpoint")
        score = min(0.15, 0.15 * compactness)
        return "full_or_side_view", round(score, 4), notes

    if has_cam_orient and tilt is not None:
        if orientation_info.get("is_nadir_range") and aspect <= 2.1:
            # True gimbal nadir orientation evidence supported (does NOT confirm exact GPS accuracy!)
            tilt_quality = max(0.0, 1.0 - float(tilt) / 25.0)
            score = min(1.0, 0.72 + 0.18 * tilt_quality + 0.10 * compactness)
            notes.append("gimbal_pitch_within_nadir_tolerance")
            return "orientation_supported_overhead", round(score, 4), notes
        else:
            # Camera metadata exists and indicates oblique tilt (20..45 deg) or ambiguous +90 pitch
            tilt_quality = max(0.0, 1.0 - float(tilt) / 45.0)
            score = min(0.35, 0.15 + 0.20 * tilt_quality)
            notes.append("gimbal_pitch_oblique_angle")
            return "oblique_top_view", round(score, 4), notes

    # No camera orientation metadata: image/geometry ONLY -> NEVER orientation_supported_overhead
    notes.append("camera_orientation_unavailable")
    if aspect > 1.65 or shaft_elongated:
        notes.append("moderately_elongated_without_orientation_metadata")
        return "oblique_top_view", round(min(0.35, 0.28 * compactness), 4), notes

    # Compact square/overhead candidate without gimbal metadata -> likely_overhead capped <= 0.72
    pixel_cue = geom_info.get("heuristic_pixel_viewpoint_cue")
    img_bonus = 0.08 * float(pixel_cue) if pixel_cue is not None else 0.0
    score = min(0.72, 0.44 + 0.22 * compactness + img_bonus)
    return "likely_overhead", round(score, 4), notes


def assess_telemetry_reliability(
    obs: TrackObservation,
    asset: PhysicalPoleAsset,
    *,
    max_sync_diff_ms: float = 250.0,
) -> dict[str, Any]:
    """
    Evaluate telemetry synchronization reliability & session/clip consistency.

    Does NOT invent telemetry credit when missing; distinguishes empty legacy dicts
    from explicitly unmatched, ambiguous, or coordinate-invalid telemetry.
    """
    telemetry = obs.telemetry if isinstance(obs.telemetry, dict) else {}
    missing_fields: list[str] = []
    issues: list[str] = []

    obs_sess = obs.session_id or telemetry.get("session_id")
    if asset.session_id and obs_sess and str(asset.session_id) != str(obs_sess):
        issues.append("unrelated_session_observation")

    has_payload = len(telemetry) > 0
    if not has_payload:
        missing_fields.extend(
            ["telemetry_payload", "gps_coordinates", "matching_method", "telemetry_match_status"]
        )
        return {
            "telemetry_payload_present": False,
            "telemetry_available_for_scoring": False,
            "telemetry_reliability_score": 0.0,
            "matching_method": None,
            "telemetry_match_status": None,
            "ambiguous_match": False,
            "coordinate_valid": False,
            "timestamp_difference_ms": None,
            "issues": issues,
            "missing_fields": missing_fields,
        }

    match_method = telemetry.get("matching_method")
    match_status = telemetry.get("telemetry_match_status")
    ambiguous = bool(telemetry.get("ambiguous_match", False))
    same_clip = telemetry.get("same_clip_telemetry_range")
    diff_ms = _safe_float(telemetry.get("timestamp_difference_ms"))
    if diff_ms is None:
        diff_ms = _safe_float(telemetry.get("sync_error_ms"))

    lat = telemetry.get("latitude")
    lon = telemetry.get("longitude")
    coord_flag = telemetry.get("coordinate_valid")
    coord_ok = is_valid_coordinate(lat, lon) if (lat is not None and lon is not None) else False
    if coord_flag is False:
        coord_ok = False

    if match_status == "unmatched" or match_method == "unmatched":
        issues.append("missing_synchronized_telemetry")
    if ambiguous:
        issues.append("ambiguous_telemetry_match")
    if same_clip is False:
        issues.append("telemetry_clip_mismatch")
    if not coord_ok:
        # Distinguish completely unannotated test fixture with partial fields vs invalid/missing GPS
        if "latitude" in telemetry or "longitude" in telemetry or "coordinate_valid" in telemetry or match_status is not None:
            issues.append("invalid_gps_coordinates")
        else:
            missing_fields.append("gps_coordinates")

    if match_method is None:
        missing_fields.append("matching_method")
    if match_status is None:
        missing_fields.append("telemetry_match_status")

    if issues:
        # Unmatched, ambiguous, invalid GPS, or cross-clip mismatch gets near-zero sync score
        score = 0.05 if coord_ok and not ambiguous else 0.0
        return {
            "telemetry_payload_present": True,
            "telemetry_available_for_scoring": True,
            "telemetry_reliability_score": score,
            "matching_method": match_method,
            "telemetry_match_status": match_status,
            "ambiguous_match": ambiguous,
            "coordinate_valid": coord_ok,
            "timestamp_difference_ms": round(diff_ms, 3) if diff_ms is not None else None,
            "issues": issues,
            "missing_fields": missing_fields,
        }

    method_weight = {
        "exact_frame_reference": 1.0,
        "frame_cnt_exact": 1.0,
        "timestamp_interval": 0.88,
        "nearest_within_tolerance": 0.70,
    }.get(str(match_method or "").lower(), 0.70 if coord_ok else 0.0)

    status_weight = {
        "matched": 1.0,
        "verified": 1.0,
        "tolerance_matched": 0.82,
        "estimated": 0.82,
        "interpolated": 0.60,
        "requires_review": 0.45,
    }.get(str(match_status or "").lower(), 0.75 if coord_ok else 0.0)

    if diff_ms is not None:
        dt_weight = max(0.25, 1.0 - min(1.0, abs(diff_ms) / max(1.0, max_sync_diff_ms)))
    else:
        dt_weight = 0.75 if coord_ok else 0.0
        missing_fields.append("timestamp_difference_ms")

    score = max(0.0, min(1.0, (0.40 * method_weight + 0.35 * status_weight + 0.25 * dt_weight)))
    return {
        "telemetry_payload_present": True,
        "telemetry_available_for_scoring": True,
        "telemetry_reliability_score": round(score, 4),
        "matching_method": match_method,
        "telemetry_match_status": match_status,
        "ambiguous_match": ambiguous,
        "coordinate_valid": coord_ok,
        "timestamp_difference_ms": round(diff_ms, 3) if diff_ms is not None else None,
        "issues": issues,
        "missing_fields": missing_fields,
    }


@dataclass
class TopViewCandidateAssessment:
    """Complete evidence and rejection breakdown for one top-view candidate observation."""

    observation: TrackObservation
    candidate_index: int
    quality_score: float
    eligible: bool
    is_valid_top_view: bool
    viewpoint_evidence_level: str
    hard_rejection_reasons: list[str] = field(default_factory=list)
    soft_warning_reasons: list[str] = field(default_factory=list)
    available_evidence: list[str] = field(default_factory=list)
    missing_evidence: list[str] = field(default_factory=list)
    image_available: bool = False
    image_source_kind: str = "unavailable"
    measurement_mode: str = "metadata_only_no_image"
    factor_scores: dict[str, float] = field(default_factory=dict)
    orientation_assessment: dict[str, Any] = field(default_factory=dict)
    alignment_assessment: dict[str, Any] = field(default_factory=dict)
    viewpoint_geometry: dict[str, Any] = field(default_factory=dict)
    image_quality_metrics: dict[str, Any] = field(default_factory=dict)
    telemetry_reliability: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "candidate_index": self.candidate_index,
            "quality_score": round(self.quality_score, 4),
            "eligible": self.eligible,
            "is_valid_top_view": self.is_valid_top_view,
            "viewpoint_evidence_level": self.viewpoint_evidence_level,
            "hard_rejection_reasons": list(self.hard_rejection_reasons),
            "soft_warning_reasons": list(self.soft_warning_reasons),
            "available_evidence": list(self.available_evidence),
            "missing_evidence": list(self.missing_evidence),
            "image_available": self.image_available,
            "image_source_kind": self.image_source_kind,
            "measurement_mode": self.measurement_mode,
            "factor_scores": {k: round(float(v), 4) for k, v in self.factor_scores.items()},
            "orientation_assessment": dict(self.orientation_assessment),
            "alignment_assessment": dict(self.alignment_assessment),
            "viewpoint_geometry": dict(self.viewpoint_geometry),
            "image_quality_metrics": dict(self.image_quality_metrics),
            "telemetry_reliability": dict(self.telemetry_reliability),
            "provenance": dict(self.provenance),
        }


def assess_top_view_candidate(
    obs: TrackObservation,
    asset: PhysicalPoleAsset,
    cfg: dict[str, Any],
    *,
    candidate_index: int,
    frame_cache: BoundedFrameCache | None = None,
    require_synchronized_telemetry: bool = True,
    require_source_image: bool = True,
) -> TopViewCandidateAssessment:
    """Assess one observation as a top-view candidate for Phase 5C geolocation."""
    x1, y1, x2, y2 = [float(v) for v in obs.bounding_box]
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    bbox_valid = (bw >= 2.0) and (bh >= 2.0)

    telemetry = obs.telemetry if isinstance(obs.telemetry, dict) else {}
    truncated_at_tile = bool(telemetry.get("truncated_at_tile_edge", False))

    provenance = {
        "asset_id": asset.asset_id,
        "internal_asset_id": asset.internal_asset_id,
        "session_id": obs.session_id or asset.session_id,
        "source_video": obs.source_video,
        "source_srt": telemetry.get("source_srt") or telemetry.get("source_srt_filename"),
        "source_clip_index": obs.source_clip_index,
        "source_frame_index": obs.source_frame_index,
        "global_frame_index": obs.frame_index,
        "playback_timestamp": obs.playback_timestamp,
        "timestamp_ms": round(float(obs.timestamp_ms), 3),
        "original_recording_timestamp": telemetry.get("original_recording_timestamp"),
        "bounding_box": [round(float(v), 2) for v in obs.bounding_box],
        "detection_confidence": round(float(obs.detection_confidence), 4),
        "detection_method": telemetry.get("detection_method"),
        "inference_pass": telemetry.get("inference_pass"),
        "truncated_at_tile_edge": truncated_at_tile,
        "crop_path": obs.crop_path,
        "evidence_frame_path": obs.evidence_frame_path,
    }

    hard_rejections: list[str] = []
    soft_warnings: list[str] = []
    available_ev: list[str] = ["bounding_box", "original_frame_dimensions"]
    missing_ev: list[str] = []

    if not bbox_valid:
        hard_rejections.append("invalid_or_empty_crop")

    # Asset / session ownership guard
    telemetry_asset = telemetry.get("asset_id") or telemetry.get("internal_asset_id")
    if telemetry_asset and telemetry_asset not in {asset.asset_id, asset.internal_asset_id}:
        hard_rejections.append("unrelated_physical_asset")

    # Load unannotated native crop if available
    crop_bgr, img_kind = (
        load_unannotated_observation_crop(
            obs,
            crop_padding=float(cfg["crop_padding"]),
            frame_cache=frame_cache,
        )
        if bbox_valid
        else (None, "invalid_bbox")
    )
    image_available = crop_bgr is not None
    measurement_mode = "image_and_metadata" if image_available else "metadata_only_no_image"
    if image_available:
        available_ev.append("unannotated_crop_pixels")
    elif bbox_valid:
        missing_ev.append("source_image")
        if require_source_image:
            hard_rejections.append("missing_source_image")

    # A. Camera orientation
    orient_info = assess_camera_orientation(
        obs,
        nadir_tolerance_deg=float(cfg["nadir_pitch_tolerance_deg"]),
    )
    if orient_info["camera_orientation_available"]:
        available_ev.append("camera_gimbal_orientation")
    else:
        missing_ev.append("camera_gimbal_orientation")
        if orient_info["drone_orientation_present_only"]:
            available_ev.append("drone_body_attitude_only")
            soft_warnings.append("drone_orientation_not_used_for_nadir")

    # B. Original-frame alignment
    align_info = assess_original_frame_alignment(
        obs,
        principal_point_xy=cfg.get("principal_point_xy"),
    )
    alignment_factor = float(align_info["alignment_score"])
    if align_info["edge_clip_count"] >= 2 or (align_info["border_clearance_score"] < 0.25):
        hard_rejections.append("severe_boundary_truncation")
    elif align_info["edge_clip_count"] == 1:
        soft_warnings.append("partial_border_clipping")
    if alignment_factor < 0.25:
        hard_rejections.append("poor_frame_alignment")

    if truncated_at_tile:
        hard_rejections.append("internal_tile_edge_fragment")

    # C. Image-based viewpoint evidence & evidence level
    geom_info = assess_image_viewpoint_evidence(obs, crop_bgr)
    viewpoint_level, viewpoint_factor, vp_notes = classify_viewpoint_evidence_level(
        orient_info,
        geom_info,
        bbox_valid=bbox_valid,
    )
    soft_warnings.extend([n for n in vp_notes if n not in soft_warnings])

    if viewpoint_level == "full_or_side_view":
        hard_rejections.append("full_or_side_view_unsuitable")
    elif viewpoint_level == "oblique_top_view":
        hard_rejections.append("oblique_view_unsuitable")
    elif viewpoint_level == "unknown_viewpoint":
        hard_rejections.append("unknown_viewpoint_unsuitable")

    # D & E. Image quality & upper-structure visibility (reusing Phase 5A metrics)
    if image_available and crop_bgr is not None:
        img_metrics = assess_crop_image_metrics(crop_bgr)
        sharpness_factor = float(img_metrics["sharpness_score"])
        eff_lap = float(img_metrics["effective_laplacian_variance"])
        structure_factor = float(img_metrics["heuristic_upper_structure_pixel_score"])
        for ef in img_metrics["exposure_flags"]:
            if ef not in soft_warnings:
                soft_warnings.append(ef)
        if eff_lap < float(cfg["min_sharpness"]):
            hard_rejections.append("severe_motion_blur")
    else:
        pre_sharp = _safe_float(obs.sharpness_score)
        sharpness_factor = min(0.65, 1.0 - math.exp(-pre_sharp / 140.0)) if pre_sharp is not None else 0.0
        structure_factor = round(0.30 * float(geom_info["bbox_compactness_heuristic"]), 4) if bbox_valid else 0.0
        img_metrics = {
            "crop_width_px": int(round(bw)),
            "crop_height_px": int(round(bh)),
            "effective_laplacian_variance": round(pre_sharp, 3) if pre_sharp is not None else None,
            "sharpness_score": round(sharpness_factor, 4),
            "precomputed_sharpness_only": pre_sharp is not None,
            "exposure_flags": ["unmeasured_no_image"],
        }
        if pre_sharp is not None and pre_sharp < float(cfg["min_sharpness"]):
            hard_rejections.append("severe_motion_blur")

    if bw < float(cfg["min_crop_width"]) or bh < float(cfg["min_crop_height"]):
        hard_rejections.append("below_min_resolution")

    # F. Telemetry synchronization reliability
    tel_info = assess_telemetry_reliability(
        obs,
        asset,
        max_sync_diff_ms=float(cfg["max_sync_diff_ms"]),
    )
    telemetry_factor = float(tel_info["telemetry_reliability_score"])
    if tel_info["telemetry_payload_present"]:
        available_ev.append("synchronized_telemetry")
    for mf in tel_info["missing_fields"]:
        if mf not in missing_ev:
            missing_ev.append(mf)
    for ti in tel_info["issues"]:
        if ti not in hard_rejections:
            hard_rejections.append(ti)
    if (not tel_info["telemetry_payload_present"]) and require_synchronized_telemetry:
        hard_rejections.append("missing_synchronized_telemetry")

    conf_factor = max(0.0, min(1.0, float(obs.detection_confidence)))
    if conf_factor < 0.40:
        soft_warnings.append("low_detection_confidence")

    weights = cfg["weights"]
    raw_score = (
        weights["viewpoint"] * viewpoint_factor
        + weights["alignment"] * alignment_factor
        + weights["telemetry"] * telemetry_factor
        + weights["structure"] * structure_factor
        + weights["sharpness"] * sharpness_factor
        + weights["confidence"] * conf_factor
    )

    # Soft penalties
    if "partial_border_clipping" in soft_warnings:
        raw_score *= 0.85
    if "severe_exposure_issue" in soft_warnings:
        raw_score *= 0.85

    if getattr(asset, "identity_resolution_status", "resolved") != "resolved" or getattr(asset, "review_required", False):
        soft_warnings.append("asset_identity_review_pending")

    eligible = len(hard_rejections) == 0

    # Strict anti-compensation cap: unsuitable viewpoints or hard-rejected candidates NEVER
    # reach min_suitability_score through high detection confidence or sharpness alone.
    unsuitable_viewpoint = viewpoint_level in {"full_or_side_view", "oblique_top_view", "unknown_viewpoint"}
    if unsuitable_viewpoint or not eligible:
        cap = max(0.05, float(cfg["min_suitability_score"]) * 0.88)
        quality_score = min(raw_score * 0.45, cap)
    else:
        quality_score = raw_score

    is_valid_top = bool(eligible and quality_score >= float(cfg["min_suitability_score"]))

    return TopViewCandidateAssessment(
        observation=obs,
        candidate_index=candidate_index,
        quality_score=max(0.0, min(1.0, quality_score)),
        eligible=eligible,
        is_valid_top_view=is_valid_top,
        viewpoint_evidence_level=viewpoint_level,
        hard_rejection_reasons=hard_rejections,
        soft_warning_reasons=soft_warnings,
        available_evidence=available_ev,
        missing_evidence=missing_ev,
        image_available=image_available,
        image_source_kind=img_kind,
        measurement_mode=measurement_mode,
        factor_scores={
            "viewpoint": viewpoint_factor,
            "alignment": alignment_factor,
            "telemetry": telemetry_factor,
            "structure": structure_factor,
            "sharpness": sharpness_factor,
            "confidence": conf_factor,
        },
        orientation_assessment=orient_info,
        alignment_assessment=align_info,
        viewpoint_geometry=geom_info,
        image_quality_metrics=img_metrics,
        telemetry_reliability=tel_info,
        provenance=provenance,
    )


def _rank_top_view_key(c: TopViewCandidateAssessment) -> tuple:
    vp_priority = {
        "orientation_supported_overhead": 4,
        "likely_overhead": 3,
        "oblique_top_view": 2,
        "full_or_side_view": 1,
        "unknown_viewpoint": 0,
    }.get(c.viewpoint_evidence_level, 0)
    align_s = float(c.factor_scores.get("alignment") or 0.0)
    tel_s = float(c.factor_scores.get("telemetry") or 0.0)
    return (
        1 if c.is_valid_top_view else 0,
        1 if c.eligible else 0,
        vp_priority,
        round(c.quality_score, 6),
        1 if c.image_available else 0,
        round(align_s, 4),
        round(tel_s, 4),
        -int(c.observation.frame_index),
        -int(c.candidate_index),
    )


def _deduplicate_candidates(observations: list[TrackObservation]) -> list[TrackObservation]:
    seen: set[tuple] = set()
    out: list[TrackObservation] = []
    for obs in observations:
        key = (
            str(obs.source_video),
            int(obs.source_clip_index),
            int(obs.source_frame_index),
            int(obs.frame_index),
            tuple(round(float(v), 1) for v in obs.bounding_box),
        )
        if key not in seen:
            seen.add(key)
            out.append(obs)
    return out


def select_best_top_view_observation(
    asset: PhysicalPoleAsset,
    *,
    config: dict[str, Any] | None = None,
    min_suitability_score: float | None = None,
    center_weight: float | None = None,
    frame_cache: BoundedFrameCache | None = None,
    require_synchronized_telemetry: bool = True,
    require_source_image: bool = True,
) -> dict[str, Any]:
    """
    Collect all candidate observations for a PhysicalPoleAsset, evaluate overhead
    evidence, original-frame alignment, telemetry sync, and quality, and select
    one deterministic top-view observation (or fallback needing review).
    """
    cfg = resolve_top_view_selection_config(
        config,
        min_suitability_score=min_suitability_score,
        center_weight=center_weight,
    )
    cache = frame_cache if frame_cache is not None else BoundedFrameCache(max_entries=16)

    candidates_raw = _deduplicate_candidates(list(asset.observations))
    if not candidates_raw:
        raise ValueError(f"PhysicalPoleAsset {asset.asset_id} has zero observations for top-view selection.")

    assessments = [
        assess_top_view_candidate(
            obs,
            asset,
            cfg,
            candidate_index=idx,
            frame_cache=cache,
            require_synchronized_telemetry=require_synchronized_telemetry,
            require_source_image=require_source_image,
        )
        for idx, obs in enumerate(candidates_raw)
    ]

    valid_pool = [a for a in assessments if a.is_valid_top_view]
    eligible_low_score = [a for a in assessments if a.eligible and not a.is_valid_top_view]
    rejected_pool = [a for a in assessments if not a.eligible]

    ordered = sorted(assessments, key=_rank_top_view_key, reverse=True)
    selected = ordered[0]

    is_fallback = not selected.is_valid_top_view
    requires_top_view_review = bool(
        is_fallback
        or selected.quality_score < float(cfg["min_suitability_score"])
        or any(
            w in selected.soft_warning_reasons
            for w in ("severe_exposure_issue", "positive_pitch_ambiguous")
        )
    )

    if selected.viewpoint_evidence_level == "orientation_supported_overhead":
        selection_method = "gimbal_metadata_guided"
    elif selected.orientation_assessment.get("camera_orientation_available"):
        selection_method = "gimbal_metadata_guided"
    else:
        selection_method = "visual_geometry_heuristic"

    if not is_fallback:
        if selected.viewpoint_evidence_level == "orientation_supported_overhead":
            selection_status = "selected_orientation_supported"
        else:
            selection_status = "selected_likely_overhead"
        selection_reason = (
            f"Selected {selected.viewpoint_evidence_level} candidate at frame {selected.observation.frame_index} "
            f"(quality={selected.quality_score:.3f}, align={selected.factor_scores['alignment']:.3f})."
        )
        review_reason = None
        if requires_top_view_review:
            review_reason = (
                f"Top-view quality score {selected.quality_score:.3f} or warnings "
                f"({', '.join(selected.soft_warning_reasons)}) require verification."
            )
    else:
        non_corrupt_exists = any("invalid_or_empty_crop" not in a.hard_rejection_reasons for a in assessments)
        selection_status = "fallback_selected_needs_review" if non_corrupt_exists else "no_suitable_top_view_needs_review"
        rejection_union = sorted({r for a in assessments for r in a.hard_rejection_reasons})
        selection_reason = (
            f"Retained fallback {selected.viewpoint_evidence_level} observation (frame {selected.observation.frame_index}) "
            f"as unverified internal evidence; unsuitable for direct coordinate confirmation."
        )
        review_reason = (
            f"No verified overhead top-view observation selected "
            f"(reasons: {', '.join(rejection_union) or 'suitability_below_threshold'}; "
            f"best_level={selected.viewpoint_evidence_level}, score={selected.quality_score:.3f})."
        )

    max_alts = int(cfg["max_alternatives"])
    alternatives = [
        {
            "rank": idx,
            "quality_score": round(a.quality_score, 4),
            "is_valid_top_view": a.is_valid_top_view,
            "eligible": a.eligible,
            "viewpoint_evidence_level": a.viewpoint_evidence_level,
            "alignment_score": round(float(a.factor_scores.get("alignment") or 0.0), 4),
            "telemetry_score": round(float(a.factor_scores.get("telemetry") or 0.0), 4),
            "hard_rejection_reasons": list(a.hard_rejection_reasons),
            "soft_warning_reasons": list(a.soft_warning_reasons),
            "frame_index": a.observation.frame_index,
            "source_frame_index": a.observation.source_frame_index,
            "source_video": a.observation.source_video,
            "source_clip_index": a.observation.source_clip_index,
            "playback_timestamp": a.observation.playback_timestamp,
            "bounding_box": [round(float(v), 2) for v in a.observation.bounding_box],
        }
        for idx, a in enumerate(ordered[1 : 1 + max_alts], start=2)
    ]

    rejection_counts: dict[str, int] = {}
    for a in assessments:
        for r in a.hard_rejection_reasons:
            rejection_counts[r] = rejection_counts.get(r, 0) + 1

    vp_dist: dict[str, int] = {}
    for a in assessments:
        vp_dist[a.viewpoint_evidence_level] = vp_dist.get(a.viewpoint_evidence_level, 0) + 1

    return {
        "asset_id": asset.asset_id,
        "internal_asset_id": asset.internal_asset_id,
        "selected_observation": selected.observation,
        "selected_assessment": selected,
        "quality_score": round(selected.quality_score, 4),
        "is_valid_top_view": selected.is_valid_top_view,
        "is_fallback": is_fallback,
        "requires_top_view_review": requires_top_view_review,
        "selection_status": selection_status,
        "selection_method": selection_method,
        "selection_reason": selection_reason,
        "review_reason": review_reason,
        "viewpoint_evidence_level": selected.viewpoint_evidence_level,
        "total_candidates_evaluated": len(assessments),
        "valid_candidates_count": len(valid_pool),
        "eligible_candidates_count": len(valid_pool) + len(eligible_low_score),
        "rejected_candidates_count": len(rejected_pool),
        "rejection_reason_counts": rejection_counts,
        "viewpoint_distribution": vp_dist,
        "alternative_candidates": alternatives,
        "all_candidates": [a.to_summary_dict() for a in assessments],
        "config_used": cfg,
    }


def build_top_view_selection_report(
    outcomes: list[dict[str, Any]],
    *,
    config: dict[str, Any] | None = None,
    processing_duration_s: float = 0.0,
) -> dict[str, Any]:
    """Build session/run-level Phase 5B top-view identification diagnostics report."""
    cfg = resolve_top_view_selection_config(config)
    scores = [float(o.get("quality_score") or 0.0) for o in outcomes]
    alignments = [
        float(o["selected_assessment"].factor_scores["alignment"])
        for o in outcomes
        if o.get("selected_assessment") is not None
    ]

    agg_rejections: dict[str, int] = {}
    vp_dist_cands: dict[str, int] = {}
    missing_orient_cands = 0
    missing_or_ambig_tel_cands = 0
    orient_supported_cands = 0
    likely_overhead_cands = 0
    oblique_cands = 0

    for o in outcomes:
        for r, cnt in (o.get("rejection_reason_counts") or {}).items():
            agg_rejections[r] = agg_rejections.get(r, 0) + int(cnt)
        for vp, cnt in (o.get("viewpoint_distribution") or {}).items():
            vp_dist_cands[vp] = vp_dist_cands.get(vp, 0) + int(cnt)
        for c in o.get("all_candidates") or []:
            orient = c.get("orientation_assessment") or {}
            if not orient.get("camera_orientation_available"):
                missing_orient_cands += 1
            tel = c.get("telemetry_reliability") or {}
            if tel.get("issues") or not tel.get("telemetry_payload_present"):
                missing_or_ambig_tel_cands += 1
            vpl = c.get("viewpoint_evidence_level")
            if vpl == "orientation_supported_overhead":
                orient_supported_cands += 1
            elif vpl == "likely_overhead":
                likely_overhead_cands += 1
            elif vpl == "oblique_top_view":
                oblique_cands += 1

    total_assets = len(outcomes)
    with_valid_top = sum(1 for o in outcomes if o.get("is_valid_top_view"))
    fallback_only = sum(1 for o in outcomes if o.get("selection_status") == "fallback_selected_needs_review")
    no_suitable = sum(1 for o in outcomes if o.get("selection_status") == "no_suitable_top_view_needs_review")
    review_flagged = sum(1 for o in outcomes if o.get("requires_top_view_review"))

    return {
        "phase": "phase_5b_top_view_selection",
        "config": cfg,
        "summary": {
            "total_physical_assets": total_assets,
            "total_candidates_evaluated": sum(int(o.get("total_candidates_evaluated") or 0) for o in outcomes),
            "eligible_top_view_candidates": sum(int(o.get("eligible_candidates_count") or 0) for o in outcomes),
            "orientation_supported_candidates": orient_supported_cands,
            "image_based_likely_overhead_candidates": likely_overhead_cands,
            "oblique_candidates": oblique_cands,
            "rejected_candidates": sum(int(o.get("rejected_candidates_count") or 0) for o in outcomes),
            "assets_with_selected_top_view": with_valid_top,
            "assets_requiring_top_view_review": review_flagged,
            "assets_with_fallback_evidence_only": fallback_only,
            "assets_without_suitable_top_view": no_suitable,
            "missing_camera_orientation_candidates": missing_orient_cands,
            "missing_or_ambiguous_telemetry_candidates": missing_or_ambig_tel_cands,
            "viewpoint_evidence_distribution": vp_dist_cands,
            "candidate_rejection_counts": agg_rejections,
            "quality_score_stats": {
                "min": round(min(scores), 4) if scores else None,
                "mean": round(statistics.mean(scores), 4) if scores else None,
                "median": round(statistics.median(scores), 4) if scores else None,
                "max": round(max(scores), 4) if scores else None,
            },
            "original_frame_alignment_stats": {
                "min": round(min(alignments), 4) if alignments else None,
                "mean": round(statistics.mean(alignments), 4) if alignments else None,
                "median": round(statistics.median(alignments), 4) if alignments else None,
                "max": round(max(alignments), 4) if alignments else None,
            },
            "processing_duration_s": round(max(0.0, float(processing_duration_s)), 4),
        },
        "assets": [
            {
                "asset_id": o.get("asset_id"),
                "internal_asset_id": o.get("internal_asset_id"),
                "selection_status": o.get("selection_status"),
                "selection_method": o.get("selection_method"),
                "viewpoint_evidence_level": o.get("viewpoint_evidence_level"),
                "is_valid_top_view": bool(o.get("is_valid_top_view")),
                "is_fallback": bool(o.get("is_fallback")),
                "requires_top_view_review": bool(o.get("requires_top_view_review")),
                "quality_score": o.get("quality_score"),
                "selection_reason": o.get("selection_reason"),
                "review_reason": o.get("review_reason"),
                "selected_provenance": (
                    o["selected_assessment"].provenance
                    if o.get("selected_assessment") is not None
                    else None
                ),
                "available_evidence": (
                    o["selected_assessment"].available_evidence
                    if o.get("selected_assessment") is not None
                    else []
                ),
                "missing_evidence": (
                    o["selected_assessment"].missing_evidence
                    if o.get("selected_assessment") is not None
                    else []
                ),
                "alternative_candidates": o.get("alternative_candidates") or [],
            }
            for o in outcomes
        ],
        "metrics_scope_note": (
            "Viewpoint evidence levels and top-view quality scores reflect orientation metadata availability "
            "and experimental heuristic framing checks; neither camera nadir orientation nor center alignment "
            "proves physical pole coordinate accuracy or real-world viewpoint classification accuracy without ground truth."
        ),
    }


def save_top_view_selection_artifacts(
    outcomes: list[dict[str, Any]],
    report: dict[str, Any],
    output_dir: Path,
) -> dict[str, str]:
    """Persist top_view_selection_report.json and top_view_candidates.jsonl under output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "top_view_selection_report.json"
    candidates_path = output_dir / "top_view_candidates.jsonl"

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with candidates_path.open("w", encoding="utf-8") as fh:
        for o in outcomes:
            aid = o.get("asset_id")
            status = o.get("selection_status")
            selected_idx = (
                o["selected_assessment"].candidate_index
                if o.get("selected_assessment") is not None
                else None
            )
            for cand in o.get("all_candidates") or []:
                row = {
                    "asset_id": aid,
                    "internal_asset_id": o.get("internal_asset_id"),
                    "selection_status": status,
                    "is_selected": cand.get("candidate_index") == selected_idx,
                    **cand,
                }
                fh.write(json.dumps(row) + "\n")

    return {
        "top_view_selection_report_json": str(report_path),
        "top_view_candidates_jsonl": str(candidates_path),
    }
