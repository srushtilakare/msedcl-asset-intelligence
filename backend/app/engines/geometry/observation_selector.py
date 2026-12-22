"""Phase 5: Observation selection for geometry-based pole height estimation.

Reuses existing tracking (`TrackObservation`, `PhysicalPoleAsset`) and
full-view quality assessment (`full_view_selector`) outputs without modifying
existing pipeline behavior.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from backend.app.engines.geolocation.geo_utils import haversine_meters, is_valid_coordinate
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.full_view_selector import (
    BoundedFrameCache,
    _border_margins_and_clips,
    assess_crop_image_metrics,
    load_unannotated_observation_crop,
)
from backend.app.engines.tracking.tracker import TrackObservation


def _coerce_track_observation(obs: TrackObservation | dict[str, Any]) -> TrackObservation:
    if isinstance(obs, TrackObservation):
        return obs
    return TrackObservation(
        frame_index=int(obs.get("frame_index", 0)),
        source_frame_index=int(obs.get("source_frame_index", obs.get("frame_index", 0))),
        timestamp_ms=float(obs.get("timestamp_ms", 0.0)),
        playback_timestamp=str(obs.get("playback_timestamp", "00:00:00.000")),
        bounding_box=[float(v) for v in (obs.get("bounding_box") or [0, 0, 0, 0])],
        detection_confidence=float(obs.get("detection_confidence", 0.0)),
        detected_class=str(obs.get("detected_class", "electrical_pole")),
        source_video=str(obs.get("source_video", "")),
        source_clip_index=int(obs.get("source_clip_index", 1)),
        image_width=int(obs.get("image_width", 0)),
        image_height=int(obs.get("image_height", 0)),
        sharpness_score=obs.get("sharpness_score"),
        crop_path=obs.get("crop_path"),
        evidence_frame_path=obs.get("evidence_frame_path"),
        telemetry=dict(obs.get("telemetry") or {}),
        session_id=obs.get("session_id"),
    )


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


@dataclass
class HeightObservationAssessment:
    """Suitability score and explicit rejection reasons for one pole height observation."""

    observation: TrackObservation
    candidate_index: int
    eligible_single_view: bool
    eligible_multi_view: bool
    suitability_score: float
    rejection_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    factor_scores: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "candidate_index": self.candidate_index,
            "frame_index": self.observation.frame_index,
            "source_frame_index": self.observation.source_frame_index,
            "source_video": self.observation.source_video,
            "eligible_single_view": self.eligible_single_view,
            "eligible_multi_view": self.eligible_multi_view,
            "suitability_score": round(self.suitability_score, 4),
            "rejection_reasons": list(self.rejection_reasons),
            "warnings": list(self.warnings),
            "factor_scores": {k: round(float(v), 4) for k, v in self.factor_scores.items()},
            "metrics": dict(self.metrics),
        }


@dataclass
class HeightObservationSelectionResult:
    """Ranked observation candidates and multi-view pairs for one physical asset."""

    asset_id: str
    total_observations: int
    eligible_single_view_count: int
    eligible_multi_view_count: int
    best_single_view: HeightObservationAssessment | None
    ranked_candidates: list[HeightObservationAssessment]
    recommended_multi_view_pairs: list[dict[str, Any]]
    rejection_summary: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "total_observations": self.total_observations,
            "eligible_single_view_count": self.eligible_single_view_count,
            "eligible_multi_view_count": self.eligible_multi_view_count,
            "best_single_view": (
                self.best_single_view.to_summary_dict() if self.best_single_view else None
            ),
            "ranked_candidates": [c.to_summary_dict() for c in self.ranked_candidates],
            "recommended_multi_view_pairs": list(self.recommended_multi_view_pairs),
            "rejection_summary": dict(self.rejection_summary),
        }


def assess_observation_for_height(
    obs_or_dict: TrackObservation | dict[str, Any],
    *,
    candidate_index: int = 0,
    min_pole_height_px: float = 60.0,
    min_pole_width_px: float = 8.0,
    min_aspect_ratio: float = 1.35,
    border_margin_px: float = 6.0,
    min_nadir_offset_deg: float = 12.0,
    max_gimbal_pitch_deg: float = -3.0,
    min_relative_altitude_m: float = 2.0,
    max_sync_error_ms: float = 150.0,
    min_sharpness_score: float = 0.15,
    require_gimbal_pose: bool = True,
    require_image_pixels: bool = False,
    frame_cache: BoundedFrameCache | None = None,
) -> HeightObservationAssessment:
    """Evaluate whether a tracked observation is geometrically & visually suitable for height estimation."""
    obs = _coerce_track_observation(obs_or_dict)
    iw = max(1, int(obs.image_width or 1))
    ih = max(1, int(obs.image_height or 1))
    x1, y1, x2, y2 = (float(v) for v in obs.bounding_box)
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    aspect_ratio = bh / max(bw, 1e-6)

    rejections: list[str] = []
    warnings: list[str] = []

    telemetry = obs.telemetry if isinstance(obs.telemetry, dict) else {}
    if bool(telemetry.get("truncated_at_tile_edge", False)):
        rejections.append("truncated_at_tile_edge")

    # 1. Full pole visibility & visible top/base endpoints
    border_info = _border_margins_and_clips(obs, edge_px=border_margin_px)
    if border_info["top_clipped"]:
        rejections.append("pole_top_clipped_at_image_border")
    if border_info["bottom_clipped"]:
        rejections.append("pole_base_clipped_at_image_border")
    if border_info["left_clipped"] or border_info["right_clipped"]:
        warnings.append("pole_side_near_image_border")

    # 2. Pole pixel size & vertical aspect ratio
    if bh < min_pole_height_px or bw < min_pole_width_px:
        rejections.append("pole_pixel_size_too_small")
    if aspect_ratio < min_aspect_ratio:
        rejections.append("aspect_ratio_not_vertical_full_pole")

    pixel_size_score = max(0.0, min(1.0, (bh / 360.0) * 0.75 + (bw / 90.0) * 0.25))
    visibility_score = float(border_info["clearance_score"]) * min(1.0, aspect_ratio / 2.2)

    # 3. Image sharpness (live crop/source pixels when available; precomputed fallback otherwise)
    sharpness_score = 0.0
    image_measured = False
    if bw >= 2.0 and bh >= 2.0:
        crop_bgr, img_src = load_unannotated_observation_crop(
            obs,
            crop_padding=0.04,
            frame_cache=frame_cache,
        )
        if crop_bgr is not None:
            img_metrics = assess_crop_image_metrics(crop_bgr)
            sharpness_score = float(img_metrics["sharpness_score"])
            image_measured = True
        elif require_image_pixels:
            rejections.append("missing_source_image_pixels")

    if not image_measured:
        if obs.sharpness_score is not None and math.isfinite(float(obs.sharpness_score)):
            sharpness_score = max(
                0.0, min(0.85, 1.0 - math.exp(-float(obs.sharpness_score) / 140.0))
            )
            warnings.append("using_precomputed_sharpness_only")
        else:
            sharpness_score = 0.0
            warnings.append("sharpness_unmeasured")

    if (image_measured or obs.sharpness_score is not None) and sharpness_score < min_sharpness_score:
        rejections.append("insufficient_image_sharpness")

    # 4. Camera viewing angle (gimbal pitch / roll)
    orient = telemetry.get("camera_orientation")
    orient_dict = orient if isinstance(orient, dict) else {}
    gimbal_pitch = _safe_float(orient_dict.get("gimbal_pitch"))
    gimbal_yaw = _safe_float(orient_dict.get("gimbal_yaw"))
    gimbal_roll = _safe_float(orient_dict.get("gimbal_roll"))

    viewing_angle_score = 0.0
    nadir_offset_deg: float | None = None
    if gimbal_pitch is None:
        if require_gimbal_pose:
            rejections.append("missing_camera_gimbal_pitch")
        else:
            warnings.append("missing_camera_gimbal_pitch")
    else:
        nadir_offset_deg = abs(gimbal_pitch + 90.0)
        if nadir_offset_deg < min_nadir_offset_deg:
            rejections.append("near_nadir_viewing_angle")
        elif gimbal_pitch > max_gimbal_pitch_deg:
            rejections.append("camera_pitch_too_shallow_or_upward")
        else:
            # Ideal oblique view for seeing both base & top with vertical parallax: ~ -35 deg
            viewing_angle_score = max(0.0, 1.0 - abs(gimbal_pitch - (-35.0)) / 55.0)
            if gimbal_roll is not None and abs(gimbal_roll) > 10.0:
                warnings.append("significant_gimbal_roll")
                viewing_angle_score *= 0.85

    # 5. Telemetry completeness & synchronization quality
    lat = _safe_float(telemetry.get("latitude"))
    lon = _safe_float(telemetry.get("longitude"))
    rel_alt = _safe_float(telemetry.get("relative_altitude"))
    abs_alt = _safe_float(telemetry.get("absolute_altitude"))
    focal_len = _safe_float(telemetry.get("focal_length"))
    sync_err = _safe_float(telemetry.get("sync_error_ms"))
    match_status = str(telemetry.get("telemetry_match_status") or "unknown").lower()

    has_gps = is_valid_coordinate(lat, lon)
    has_alt = rel_alt is not None and rel_alt >= min_relative_altitude_m
    has_focal = focal_len is not None and focal_len > 0.0

    if not has_gps:
        rejections.append("missing_or_invalid_gps_telemetry")
    if not has_alt:
        rejections.append("missing_or_low_relative_altitude")
    if not has_focal:
        rejections.append("missing_focal_length_telemetry")
    if match_status == "unmatched":
        rejections.append("unmatched_telemetry_frame")
    elif sync_err is not None and sync_err > max_sync_error_ms:
        rejections.append("excessive_telemetry_sync_error")

    extra = telemetry.get("extra_telemetry") if isinstance(telemetry.get("extra_telemetry"), dict) else {}
    dzoom = _safe_float(extra.get("dzoom_ratio") or telemetry.get("dzoom_ratio"))
    if dzoom is not None and dzoom > 1.05:
        warnings.append(f"digital_zoom_active:{dzoom:.2f}x")

    telemetry_score = 0.0
    if has_gps:
        telemetry_score += 0.35
    if has_alt:
        telemetry_score += 0.30
    if has_focal:
        telemetry_score += 0.20
    if match_status in {"matched", "tolerance_matched"}:
        telemetry_score += 0.15
    if sync_err is not None and sync_err > 50.0:
        telemetry_score = max(0.0, telemetry_score - 0.10)

    suitability = max(
        0.0,
        min(
            1.0,
            0.25 * visibility_score
            + 0.20 * pixel_size_score
            + 0.20 * sharpness_score
            + 0.20 * viewing_angle_score
            + 0.15 * telemetry_score,
        ),
    )

    eligible_single = len(rejections) == 0
    eligible_multi = eligible_single and has_gps and (gimbal_yaw is not None)

    return HeightObservationAssessment(
        observation=obs,
        candidate_index=candidate_index,
        eligible_single_view=eligible_single,
        eligible_multi_view=eligible_multi,
        suitability_score=suitability,
        rejection_reasons=rejections,
        warnings=warnings,
        factor_scores={
            "visibility": visibility_score,
            "pixel_size": pixel_size_score,
            "sharpness": sharpness_score,
            "viewing_angle": viewing_angle_score,
            "telemetry": telemetry_score,
        },
        metrics={
            "bbox_width_px": round(bw, 1),
            "bbox_height_px": round(bh, 1),
            "aspect_ratio": round(aspect_ratio, 3),
            "image_width": iw,
            "image_height": ih,
            "gimbal_pitch_deg": gimbal_pitch,
            "gimbal_yaw_deg": gimbal_yaw,
            "gimbal_roll_deg": gimbal_roll,
            "nadir_offset_deg": round(nadir_offset_deg, 2) if nadir_offset_deg is not None else None,
            "relative_altitude_m": rel_alt,
            "absolute_altitude_m": abs_alt,
            "focal_length": focal_len,
            "dzoom_ratio": dzoom,
            "sync_error_ms": sync_err,
            "telemetry_match_status": match_status,
            "image_measured": image_measured,
        },
    )


def select_multi_view_height_pairs(
    assessments: Sequence[HeightObservationAssessment],
    *,
    min_baseline_m: float = 1.5,
    max_baseline_m: float = 80.0,
    min_yaw_separation_deg: float = 5.0,
    max_pairs: int = 5,
) -> list[dict[str, Any]]:
    """Select eligible multi-view observation pairs with sufficient GPS baseline & angle diversity."""
    eligible = [a for a in assessments if a.eligible_multi_view]
    pairs: list[dict[str, Any]] = []
    for i in range(len(eligible)):
        for j in range(i + 1, len(eligible)):
            a, b = eligible[i], eligible[j]
            ta, tb = a.observation.telemetry, b.observation.telemetry
            lat_a, lon_a = _safe_float(ta.get("latitude")), _safe_float(ta.get("longitude"))
            lat_b, lon_b = _safe_float(tb.get("latitude")), _safe_float(tb.get("longitude"))
            if lat_a is None or lon_a is None or lat_b is None or lon_b is None:
                continue
            horiz_b = haversine_meters(lat_a, lon_a, lat_b, lon_b)
            alt_a = _safe_float(ta.get("relative_altitude")) or 0.0
            alt_b = _safe_float(tb.get("relative_altitude")) or 0.0
            baseline_3d = math.hypot(horiz_b, alt_b - alt_a)
            if baseline_3d < min_baseline_m or baseline_3d > max_baseline_m:
                continue

            yaw_a = _safe_float(a.metrics.get("gimbal_yaw_deg"))
            yaw_b = _safe_float(b.metrics.get("gimbal_yaw_deg"))
            pitch_a = _safe_float(a.metrics.get("gimbal_pitch_deg"))
            pitch_b = _safe_float(b.metrics.get("gimbal_pitch_deg"))
            yaw_sep = 0.0
            if yaw_a is not None and yaw_b is not None:
                d = abs(yaw_a - yaw_b) % 360.0
                yaw_sep = 360.0 - d if d > 180.0 else d
            pitch_sep = abs(pitch_a - pitch_b) if (pitch_a is not None and pitch_b is not None) else 0.0

            if yaw_sep < min_yaw_separation_deg and baseline_3d < min_baseline_m * 1.5 and pitch_sep < 5.0:
                continue

            pair_score = (
                0.5 * (a.suitability_score + b.suitability_score)
                + 0.25 * min(1.0, baseline_3d / 12.0)
                + 0.25 * min(1.0, max(yaw_sep, pitch_sep) / 30.0)
            )
            pairs.append(
                {
                    "obs_a_index": a.candidate_index,
                    "obs_b_index": b.candidate_index,
                    "frame_a": a.observation.frame_index,
                    "frame_b": b.observation.frame_index,
                    "baseline_3d_m": round(baseline_3d, 3),
                    "horizontal_baseline_m": round(horiz_b, 3),
                    "yaw_separation_deg": round(yaw_sep, 2),
                    "pitch_separation_deg": round(pitch_sep, 2),
                    "pair_score": round(pair_score, 4),
                }
            )

    pairs.sort(key=lambda p: p["pair_score"], reverse=True)
    return pairs[:max_pairs]


def select_height_measurement_observations(
    asset: PhysicalPoleAsset | dict[str, Any],
    observations: Sequence[TrackObservation | dict[str, Any]] | None = None,
    **kwargs: Any,
) -> HeightObservationSelectionResult:
    """Rank observations of a physical asset for pole height measurement suitability."""
    if isinstance(asset, PhysicalPoleAsset):
        asset_id = asset.asset_id
        obs_list = list(observations) if observations is not None else list(asset.observations)
    else:
        asset_id = str(asset.get("asset_id") or asset.get("asset_code") or "unknown_asset")
        obs_list = list(observations) if observations is not None else list(asset.get("observations") or [])

    frame_cache = BoundedFrameCache(max_entries=16)
    assessments: list[HeightObservationAssessment] = []
    rejection_counts: dict[str, int] = {}

    for idx, obs in enumerate(obs_list):
        a = assess_observation_for_height(
            obs,
            candidate_index=idx,
            frame_cache=frame_cache,
            **kwargs,
        )
        assessments.append(a)
        for r in a.rejection_reasons:
            rejection_counts[r] = rejection_counts.get(r, 0) + 1

    ranked = sorted(
        assessments,
        key=lambda a: (1 if a.eligible_single_view else 0, a.suitability_score),
        reverse=True,
    )
    eligible_single = [a for a in ranked if a.eligible_single_view]
    eligible_multi = [a for a in ranked if a.eligible_multi_view]
    pairs = select_multi_view_height_pairs(ranked)

    return HeightObservationSelectionResult(
        asset_id=asset_id,
        total_observations=len(obs_list),
        eligible_single_view_count=len(eligible_single),
        eligible_multi_view_count=len(eligible_multi),
        best_single_view=eligible_single[0] if eligible_single else None,
        ranked_candidates=ranked,
        recommended_multi_view_pairs=pairs,
        rejection_summary=rejection_counts,
    )


def _circular_angle_diff_deg(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return 360.0 - d if d > 180.0 else d


def compute_observation_diversity_metrics(
    selected: Sequence[HeightObservationAssessment],
) -> dict[str, Any]:
    """Quantify spatial baseline, viewing-angle spread, and temporal/frame diversity of observations."""
    n = len(selected)
    if n == 0:
        return {
            "count": 0,
            "frame_span": 0,
            "min_inter_frame_gap": 0,
            "max_baseline_3d_m": 0.0,
            "yaw_span_deg": 0.0,
            "pitch_span_deg": 0.0,
            "focal_span_mm": 0.0,
            "is_nearly_consecutive_cluster": False,
            "diversity_status": "empty",
        }

    frames = sorted(int(a.observation.source_frame_index) for a in selected)
    frame_span = frames[-1] - frames[0]
    min_gap = min((frames[i + 1] - frames[i] for i in range(n - 1)), default=0)

    yaws = [_safe_float(a.metrics.get("gimbal_yaw_deg")) for a in selected]
    yaws_clean = [y for y in yaws if y is not None]
    pitches = [_safe_float(a.metrics.get("gimbal_pitch_deg")) for a in selected]
    pitches_clean = [p for p in pitches if p is not None]
    focals = [_safe_float(a.metrics.get("focal_length")) for a in selected]
    focals_clean = [f for f in focals if f is not None]

    yaw_span = 0.0
    if len(yaws_clean) >= 2:
        yaw_span = max(
            _circular_angle_diff_deg(yaws_clean[i], yaws_clean[j])
            for i in range(len(yaws_clean))
            for j in range(i + 1, len(yaws_clean))
        )
    pitch_span = (max(pitches_clean) - min(pitches_clean)) if len(pitches_clean) >= 2 else 0.0
    focal_span = (max(focals_clean) - min(focals_clean)) if len(focals_clean) >= 2 else 0.0

    max_base = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            ta, tb = selected[i].observation.telemetry, selected[j].observation.telemetry
            lat_a, lon_a = _safe_float(ta.get("latitude")), _safe_float(ta.get("longitude"))
            lat_b, lon_b = _safe_float(tb.get("latitude")), _safe_float(tb.get("longitude"))
            if lat_a is None or lon_a is None or lat_b is None or lon_b is None:
                continue
            hb = haversine_meters(lat_a, lon_a, lat_b, lon_b)
            aa = _safe_float(ta.get("relative_altitude")) or 0.0
            ab = _safe_float(tb.get("relative_altitude")) or 0.0
            b3 = math.hypot(hb, ab - aa)
            if b3 > max_base:
                max_base = b3

    is_cluster = n >= 2 and (frame_span <= 30 and max_base < 2.5 and yaw_span < 4.0)
    if n < 2:
        status = "single_observation_only"
    elif max_base >= 5.0 and (yaw_span >= 8.0 or pitch_span >= 5.0):
        status = "diverse_multi_view"
    elif max_base >= 2.5 or yaw_span >= 6.0 or pitch_span >= 4.0:
        status = "moderate_diversity"
    else:
        status = "clustered_near_consecutive_frames"

    return {
        "count": n,
        "frame_span": int(frame_span),
        "min_inter_frame_gap": int(min_gap),
        "max_baseline_3d_m": round(max_base, 3),
        "yaw_span_deg": round(yaw_span, 2),
        "pitch_span_deg": round(pitch_span, 2),
        "focal_span_mm": round(focal_span, 2),
        "is_nearly_consecutive_cluster": bool(is_cluster),
        "diversity_status": status,
    }


def select_diverse_height_observations(
    assessments: Sequence[HeightObservationAssessment],
    *,
    max_observations: int = 5,
    min_frame_gap: int = 12,
    min_baseline_step_m: float = 2.0,
) -> tuple[list[HeightObservationAssessment], dict[str, Any]]:
    """
    Greedy farthest-point diversity selector preventing near-duplicate consecutive frame clusters
    when wider baselines / viewing angles exist in the physical asset track.
    """
    eligible = sorted(
        [a for a in assessments if a.eligible_single_view],
        key=lambda a: a.suitability_score,
        reverse=True,
    )
    if not eligible:
        return [], compute_observation_diversity_metrics([])

    chosen: list[HeightObservationAssessment] = [eligible[0]]
    remaining = list(eligible[1:])

    while remaining and len(chosen) < max(1, max_observations):
        best_cand = None
        best_score = -1e9
        for cand in remaining:
            tc = cand.observation.telemetry
            clat, clon = _safe_float(tc.get("latitude")), _safe_float(tc.get("longitude"))
            calt = _safe_float(tc.get("relative_altitude")) or 0.0
            cyaw = _safe_float(cand.metrics.get("gimbal_yaw_deg"))
            cframe = int(cand.observation.source_frame_index)

            min_dist_b = float("inf")
            min_f_gap = float("inf")
            min_yaw_d = float("inf")
            for sel in chosen:
                ts = sel.observation.telemetry
                slat, slon = _safe_float(ts.get("latitude")), _safe_float(ts.get("longitude"))
                salt = _safe_float(ts.get("relative_altitude")) or 0.0
                if clat is not None and clon is not None and slat is not None and slon is not None:
                    b = math.hypot(haversine_meters(clat, clon, slat, slon), calt - salt)
                    min_dist_b = min(min_dist_b, b)
                min_f_gap = min(min_f_gap, abs(cframe - int(sel.observation.source_frame_index)))
                syaw = _safe_float(sel.metrics.get("gimbal_yaw_deg"))
                if cyaw is not None and syaw is not None:
                    min_yaw_d = min(min_yaw_d, _circular_angle_diff_deg(cyaw, syaw))

            b_norm = min(1.0, (0.0 if min_dist_b == float("inf") else min_dist_b) / 8.0)
            f_norm = min(1.0, (0.0 if min_f_gap == float("inf") else min_f_gap) / float(max(min_frame_gap, 1) * 3))
            y_norm = min(1.0, (0.0 if min_yaw_d == float("inf") else min_yaw_d) / 20.0)

            near_dup_penalty = 0.0
            if (min_f_gap < min_frame_gap) and (min_dist_b < min_baseline_step_m):
                near_dup_penalty = 0.45

            div_score = 0.40 * cand.suitability_score + 0.35 * b_norm + 0.25 * max(f_norm, y_norm) - near_dup_penalty
            if div_score > best_score:
                best_score = div_score
                best_cand = cand

        if best_cand is None:
            break
        chosen.append(best_cand)
        remaining.remove(best_cand)

    return chosen, compute_observation_diversity_metrics(chosen)
