"""Fragmented within-clip and cross-clip tracklet association with hard identity conflict guards."""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.core.config import settings
from backend.app.engines.detection.pole_detector import compute_iou
from backend.app.engines.geolocation.geo_utils import haversine_meters, is_valid_coordinate
from backend.app.engines.tracking.tracker import PoleTrack, TrackObservation


def resolve_tracklet_association_config(
    *,
    enabled: bool | None = None,
    cross_clip_enabled: bool | None = None,
    within_clip_max_gap_seconds: float | None = None,
    cross_clip_max_gap_seconds: float | None = None,
    min_evidence_factors: int | None = None,
    auto_accept_threshold: float | None = None,
    ambiguity_margin: float | None = None,
    use_appearance_descriptor: bool | None = None,
    spatial_limit_meters: float | None = None,
) -> dict[str, Any]:
    """Resolve and validate opt-in Phase 4B tracklet association settings."""
    eff_enabled = (
        bool(enabled) if enabled is not None else bool(settings.tracklet_association_enabled)
    )
    eff_cross_clip = (
        bool(cross_clip_enabled)
        if cross_clip_enabled is not None
        else bool(settings.tracklet_cross_clip_enabled)
    )
    eff_within_gap = float(
        within_clip_max_gap_seconds
        if within_clip_max_gap_seconds is not None
        else settings.tracklet_within_clip_max_gap_seconds
    )
    eff_cross_gap = float(
        cross_clip_max_gap_seconds
        if cross_clip_max_gap_seconds is not None
        else settings.tracklet_cross_clip_max_gap_seconds
    )
    eff_min_factors = int(
        min_evidence_factors
        if min_evidence_factors is not None
        else settings.tracklet_min_evidence_factors
    )
    eff_auto_thresh = float(
        auto_accept_threshold
        if auto_accept_threshold is not None
        else settings.tracklet_auto_accept_threshold
    )
    eff_margin = float(
        ambiguity_margin
        if ambiguity_margin is not None
        else settings.tracklet_ambiguity_margin
    )
    eff_use_app = (
        bool(use_appearance_descriptor)
        if use_appearance_descriptor is not None
        else bool(settings.tracklet_use_appearance_descriptor)
    )
    eff_spatial_m = float(
        spatial_limit_meters
        if spatial_limit_meters is not None
        else settings.cross_clip_spatial_threshold_meters
    )

    if eff_within_gap <= 0.0 or eff_cross_gap <= 0.0:
        raise ValueError("Tracklet association max gap seconds must be > 0.")
    if eff_min_factors < 1:
        raise ValueError("tracklet_min_evidence_factors must be >= 1.")
    if not (0.0 < eff_auto_thresh <= 1.0):
        raise ValueError("tracklet_auto_accept_threshold must be in (0.0, 1.0].")
    if not (0.0 <= eff_margin <= 0.5):
        raise ValueError("tracklet_ambiguity_margin must be in [0.0, 0.5].")

    return {
        "enabled": eff_enabled,
        "cross_clip_enabled": eff_cross_clip,
        "within_clip_max_gap_seconds": round(eff_within_gap, 3),
        "cross_clip_max_gap_seconds": round(eff_cross_gap, 3),
        "min_evidence_factors": eff_min_factors,
        "auto_accept_threshold": round(eff_auto_thresh, 4),
        "ambiguity_margin": round(eff_margin, 4),
        "use_appearance_descriptor": eff_use_app,
        "spatial_limit_meters": round(eff_spatial_m, 3),
        "experimental_defaults_note": (
            "Tracklet association thresholds are opt-in experimental starting defaults "
            "requiring annotated multi-clip validation before production auto-merge activation."
        ),
    }


def _parse_iso_dt(ts: str | None) -> datetime | None:
    if not ts:
        return None
    cleaned = str(ts).strip().rstrip("Z")
    for candidate in (cleaned, cleaned.replace(" ", "T")):
        try:
            return datetime.fromisoformat(candidate).replace(tzinfo=None)
        except ValueError:
            continue
    return None


def _bbox_cxcywh(box: list[float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (float(v) for v in box)
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return 0.5 * (x1 + x2), 0.5 * (y1 + y2), w, h


def _classify_obs_view(obs: TrackObservation) -> str:
    orient = obs.telemetry.get("camera_orientation")
    if isinstance(orient, dict) and orient.get("gimbal_pitch") is not None:
        if abs(abs(float(orient["gimbal_pitch"])) - 90.0) <= 25.0:
            return "overhead_top_candidate"
    _, _, w, h = _bbox_cxcywh(obs.bounding_box)
    aspect = h / max(1.0, w)
    if aspect <= 1.55:
        return "overhead_top_candidate"
    return "full_pole_candidate"


def compute_lightweight_appearance_descriptor(crop_path: str | None) -> np.ndarray | None:
    """
    Compute a compact normalized HSV + gradient-edge structure descriptor from an existing crop.

    Returns None when the crop file is absent or unreadable; missing evidence is never
    substituted with a synthetic match.
    """
    if not crop_path:
        return None
    path = Path(crop_path)
    if not path.is_file():
        return None
    img = cv2.imread(str(path))
    if img is None or img.size == 0:
        return None
    resized = cv2.resize(img, (48, 96), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256]).astype(np.float32).reshape(-1)
    h_norm = float(np.linalg.norm(hist))
    if h_norm > 1e-8 and math.isfinite(h_norm):
        hist = hist / h_norm

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) + np.pi) * (8.0 / (2.0 * np.pi))
    ang_idx = np.clip(ang.astype(np.int32), 0, 7)
    edge_bins: list[float] = []
    for half in (slice(0, 48), slice(48, 96)):
        sub_idx = ang_idx[half, :]
        sub_mag = mag[half, :]
        e_vec = np.bincount(sub_idx.reshape(-1), weights=sub_mag.reshape(-1), minlength=8).astype(np.float32)
        en = float(np.linalg.norm(e_vec))
        if en > 1e-8:
            e_vec = e_vec / en
        edge_bins.extend(e_vec.tolist())

    combined = np.concatenate([0.75 * hist, 0.55 * np.asarray(edge_bins, dtype=np.float32)])
    norm = float(np.linalg.norm(combined))
    if norm <= 1e-8 or not math.isfinite(norm):
        return None
    return combined / norm


def appearance_cosine_similarity(desc_a: np.ndarray | None, desc_b: np.ndarray | None) -> float | None:
    """Compute bounded [0.0, 1.0] cosine similarity when both descriptors exist."""
    if desc_a is None or desc_b is None:
        return None
    va = np.asarray(desc_a, dtype=np.float64).reshape(-1)
    vb = np.asarray(desc_b, dtype=np.float64).reshape(-1)
    if va.shape != vb.shape or va.size == 0:
        return None
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-8 or nb <= 1e-8:
        return None
    cos = float(np.dot(va, vb) / (na * nb))
    return max(0.0, min(1.0, cos))


@dataclass
class PoleTracklet:
    """Normalized tracklet summary preserving source PoleTrack and observation provenance."""

    tracklet_id: int
    session_id: str | None
    source_clip_index: int
    source_clip_indices: list[int]
    source_video: str | None
    start_timestamp_ms: float
    end_timestamp_ms: float
    start_recording_timestamp: str | None
    end_recording_timestamp: str | None
    start_global_frame: int
    end_global_frame: int
    start_source_frame: int
    end_source_frame: int
    observation_count: int
    bounding_box_history: list[list[float]]
    first_reliable_bbox: list[float]
    last_reliable_bbox: list[float]
    estimated_motion_px_per_s: tuple[float, float]
    confidence_stats: dict[str, float]
    lifecycle_state: str
    is_confirmed: bool
    requires_review: bool
    ambiguity_reasons: list[str]
    representative_crop_paths: list[str]
    telemetry_summary: dict[str, Any]
    start_view_profile: str
    end_view_profile: str
    image_width: int
    image_height: int
    frame_keys: set[tuple[int, int]] = field(default_factory=set)
    source_track: PoleTrack | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("source_track", None)
        d["frame_keys"] = sorted(list(k) for k in self.frame_keys)
        d["estimated_motion_px_per_s"] = list(self.estimated_motion_px_per_s)
        return d


def build_tracklets(tracks: list[PoleTrack]) -> list[PoleTracklet]:
    """Convert raw within-clip `PoleTrack` objects into `PoleTracklet` representations."""
    tracklets: list[PoleTracklet] = []
    for tr in tracks:
        obs_sorted = sorted(tr.observations, key=lambda o: (o.frame_index, o.source_frame_index))
        if not obs_sorted:
            continue
        first_obs = obs_sorted[0]
        last_obs = obs_sorted[-1]
        sess_id = tr.session_id or first_obs.session_id

        # Pick reliable anchor bboxes (prefer >=0.35 conf near head/tail)
        head_obs = next((o for o in obs_sorted[:3] if o.detection_confidence >= 0.35), first_obs)
        tail_obs = next((o for o in reversed(obs_sorted[-3:]) if o.detection_confidence >= 0.35), last_obs)

        # Chronological motion estimate in px/s
        dt_s = max(0.0, (last_obs.timestamp_ms - first_obs.timestamp_ms) / 1000.0)
        if len(obs_sorted) >= 2 and dt_s >= 0.02:
            fcx, fcy, _, _ = _bbox_cxcywh(first_obs.bounding_box)
            lcx, lcy, _, _ = _bbox_cxcywh(last_obs.bounding_box)
            vx = (lcx - fcx) / dt_s
            vy = (lcy - fcy) / dt_s
        else:
            vx, vy = 0.0, 0.0

        rec_timestamps = [
            o.telemetry.get("original_recording_timestamp") or o.telemetry.get("recording_timestamp")
            for o in obs_sorted
        ]
        start_rec = next((t for t in rec_timestamps if t), None)
        end_rec = next((t for t in reversed(rec_timestamps) if t), None)

        gps_pairs = [
            (float(o.telemetry["latitude"]), float(o.telemetry["longitude"]))
            for o in obs_sorted
            if is_valid_coordinate(o.telemetry.get("latitude"), o.telemetry.get("longitude"))
        ]
        crops = [o.crop_path for o in obs_sorted if o.crop_path]
        confs = [float(o.detection_confidence) for o in obs_sorted]

        # Unique source-frame identity within clip (handles source_frame_index resets across clips)
        fkeys = {(int(o.source_clip_index), int(o.source_frame_index)) for o in obs_sorted}

        tracklets.append(
            PoleTracklet(
                tracklet_id=tr.track_id,
                session_id=sess_id,
                source_clip_index=int(first_obs.source_clip_index),
                source_clip_indices=list(tr.source_clip_indices),
                source_video=first_obs.source_video,
                start_timestamp_ms=float(tr.start_timestamp_ms),
                end_timestamp_ms=float(tr.end_timestamp_ms),
                start_recording_timestamp=start_rec,
                end_recording_timestamp=end_rec,
                start_global_frame=int(tr.start_frame),
                end_global_frame=int(tr.end_frame),
                start_source_frame=int(first_obs.source_frame_index),
                end_source_frame=int(last_obs.source_frame_index),
                observation_count=len(obs_sorted),
                bounding_box_history=[list(o.bounding_box) for o in obs_sorted],
                first_reliable_bbox=list(head_obs.bounding_box),
                last_reliable_bbox=list(tail_obs.bounding_box),
                estimated_motion_px_per_s=(round(vx, 3), round(vy, 3)),
                confidence_stats={
                    "min": round(min(confs), 4),
                    "mean": round(sum(confs) / len(confs), 4),
                    "max": round(max(confs), 4),
                },
                lifecycle_state=tr.lifecycle_state,
                is_confirmed=bool(tr.is_confirmed),
                requires_review=bool(tr.requires_review),
                ambiguity_reasons=list(tr.ambiguous_association_reasons),
                representative_crop_paths=list(dict.fromkeys(crops)),
                telemetry_summary={
                    "has_gps": bool(gps_pairs),
                    "start_lat": gps_pairs[0][0] if gps_pairs else None,
                    "start_lon": gps_pairs[0][1] if gps_pairs else None,
                    "end_lat": gps_pairs[-1][0] if gps_pairs else None,
                    "end_lon": gps_pairs[-1][1] if gps_pairs else None,
                },
                start_view_profile=_classify_obs_view(head_obs),
                end_view_profile=_classify_obs_view(tail_obs),
                image_width=max(1, int(first_obs.image_width)),
                image_height=max(1, int(first_obs.image_height)),
                frame_keys=fkeys,
                source_track=tr,
            )
        )
    return tracklets


@dataclass
class TrackletAssociationCandidate:
    """Explicit candidate pair evaluation with evidence breakdown, conflicts, and decision."""

    source_track_id: int
    target_track_id: int
    session_id: str | None
    candidate_scope: str  # within_clip | cross_clip | unrelated_session
    association_score: float
    individual_evidence_scores: dict[str, float | None]
    available_evidence: list[str]
    missing_evidence: list[str]
    hard_conflicts: list[str]
    decision: str  # accepted | rejected | ambiguous | insufficient_evidence
    decision_reason: str
    viewpoint_transition: str = "consistent"
    competing_candidates: list[int] = field(default_factory=list)
    ambiguity_margin_observed: float | None = None
    review_required: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _evaluate_tracklet_pair(
    src: PoleTracklet,
    tgt: PoleTracklet,
    config: dict[str, Any],
    *,
    session_continuity: dict[str, dict[str, Any]] | None = None,
    appearance_descriptors: dict[int, np.ndarray] | None = None,
) -> TrackletAssociationCandidate:
    """Score a bounded `(src -> tgt)` candidate pair cleanly without inflating missing evidence."""
    sess_same = (src.session_id or "__default__") == (tgt.session_id or "__default__")
    same_clip = src.source_clip_index == tgt.source_clip_index
    scope = (
        "unrelated_session"
        if not sess_same
        else ("within_clip" if same_clip else "cross_clip")
    )

    hard_conflicts: list[str] = []
    evidence_scores: dict[str, float | None] = {
        "temporal_compatibility": None,
        "recording_continuity": None,
        "motion_and_spatial_continuity": None,
        "geometry_and_viewpoint": None,
        "gps_supporting": None,
        "appearance_similarity": None,
        "confidence_quality": None,
    }
    available_ev: list[str] = []
    missing_ev: list[str] = []

    if not sess_same:
        hard_conflicts.append("unrelated_recording_session")

    # Simultaneous observations in exact same clip & source frame (never same pole!)
    if src.frame_keys & tgt.frame_keys:
        hard_conflicts.append("simultaneous_observation_conflict")
    elif same_clip:
        src_frames_global = {o.frame_index for o in (src.source_track.observations if src.source_track else [])}
        tgt_frames_global = {o.frame_index for o in (tgt.source_track.observations if tgt.source_track else [])}
        if src_frames_global & tgt_frames_global:
            hard_conflicts.append("simultaneous_observation_conflict")

    playback_gap_ms = tgt.start_timestamp_ms - src.end_timestamp_ms
    if same_clip and playback_gap_ms < -1.0:
        hard_conflicts.append("temporally_inverted_within_clip")

    max_gap_ms = (
        float(config["within_clip_max_gap_seconds"]) * 1000.0
        if same_clip
        else float(config["cross_clip_max_gap_seconds"]) * 1000.0
    )

    # Original recording timestamp continuity check (crucial for cross-clip validation!)
    src_end_dt = _parse_iso_dt(src.end_recording_timestamp)
    tgt_start_dt = _parse_iso_dt(tgt.start_recording_timestamp)
    real_rec_gap_ms: float | None = None
    if src_end_dt is not None and tgt_start_dt is not None:
        real_rec_gap_ms = (tgt_start_dt - src_end_dt).total_seconds() * 1000.0
    elif not same_clip and session_continuity and (src.session_id or "") in session_continuity:
        clip_gaps = session_continuity[src.session_id or ""].get("clip_gaps_ms") or {}
        if (src.source_clip_index, tgt.source_clip_index) in clip_gaps:
            between_clips_ms = float(clip_gaps[(src.source_clip_index, tgt.source_clip_index)])
            real_rec_gap_ms = max(between_clips_ms, playback_gap_ms)

    if not same_clip:
        if not config["cross_clip_enabled"]:
            hard_conflicts.append("cross_clip_disabled")
        if tgt.source_clip_index != src.source_clip_index + 1:
            hard_conflicts.append("non_consecutive_clip_order")
        if real_rec_gap_ms is not None:
            if real_rec_gap_ms < -2000.0 or real_rec_gap_ms > max_gap_ms:
                hard_conflicts.append("recording_continuity_failure")
        elif playback_gap_ms > max_gap_ms:
            hard_conflicts.append("recording_continuity_failure")

    eff_gap_ms = (
        real_rec_gap_ms
        if (real_rec_gap_ms is not None and real_rec_gap_ms > playback_gap_ms)
        else playback_gap_ms
    )
    if eff_gap_ms > max_gap_ms and "recording_continuity_failure" not in hard_conflicts:
        hard_conflicts.append("temporal_gap_exceeded")

    # 1. Temporal compatibility
    if eff_gap_ms >= -1.0 and eff_gap_ms <= max_gap_ms:
        temp_score = max(0.0, 1.0 - (max(0.0, eff_gap_ms) / max(1.0, max_gap_ms)))
        evidence_scores["temporal_compatibility"] = round(temp_score, 4)
        available_ev.append("temporal_compatibility")
    else:
        missing_ev.append("temporal_compatibility")

    # 2. Recording continuity (verified from original recording timestamps / validated clip boundaries)
    if same_clip:
        if src_end_dt is not None and tgt_start_dt is not None and real_rec_gap_ms is not None and real_rec_gap_ms <= max_gap_ms:
            evidence_scores["recording_continuity"] = round(max(0.0, 1.0 - 0.5 * (max(0.0, real_rec_gap_ms) / max(1.0, max_gap_ms))), 4)
            available_ev.append("recording_continuity")
        else:
            # Within single validated clip playback order is continuous
            evidence_scores["recording_continuity"] = 0.75
            available_ev.append("recording_continuity")
    else:
        if real_rec_gap_ms is not None and -2000.0 <= real_rec_gap_ms <= max_gap_ms and tgt.source_clip_index == src.source_clip_index + 1:
            evidence_scores["recording_continuity"] = round(max(0.0, 1.0 - (max(0.0, real_rec_gap_ms) / max(1.0, max_gap_ms))), 4)
            available_ev.append("recording_continuity")
        else:
            missing_ev.append("recording_continuity")

    # 3. Motion and spatial continuity
    sx, sy, sw, sh = _bbox_cxcywh(src.last_reliable_bbox)
    tx, ty, tw, th = _bbox_cxcywh(tgt.first_reliable_bbox)
    dt_s = max(0.0, min(5.0, eff_gap_ms / 1000.0))
    pred_cx = sx + src.estimated_motion_px_per_s[0] * min(dt_s, 1.5)
    pred_cy = sy + src.estimated_motion_px_per_s[1] * min(dt_s, 1.5)

    img_diag = max(1.0, math.hypot(src.image_width, src.image_height))
    dist_pred = math.hypot(tx - pred_cx, ty - pred_cy)
    dist_last = math.hypot(tx - sx, ty - sy)
    min_dist = min(dist_pred, dist_last)
    dist_norm = min_dist / img_diag

    pred_box = [pred_cx - 0.5 * sw, pred_cy - 0.5 * sh, pred_cx + 0.5 * sw, pred_cy + 0.5 * sh]
    iou_pred = compute_iou(pred_box, tgt.first_reliable_bbox)
    iou_last = compute_iou(src.last_reliable_bbox, tgt.first_reliable_bbox)
    best_iou = max(iou_pred, iou_last)

    horiz_shift_norm = abs(tx - sx) / max(1.0, float(src.image_width))
    spatial_gate = 0.36 if (horiz_shift_norm <= 0.08 and eff_gap_ms <= 2000.0) else 0.28
    spatial_dist_score = max(0.0, 1.0 - (dist_norm / spatial_gate))
    motion_spatial_score = min(1.0, max(best_iou, spatial_dist_score) if dist_norm <= spatial_gate else 0.0)
    evidence_scores["motion_and_spatial_continuity"] = round(motion_spatial_score, 4)
    available_ev.append("motion_and_spatial_continuity")

    # 4. Geometry and viewpoint compatibility (handles both full->top and top->full!)
    if src.end_view_profile == tgt.start_view_profile:
        view_trans = "consistent"
        w_sim = min(sw, tw) / max(1.0, max(sw, tw))
        h_sim = min(sh, th) / max(1.0, max(sh, th))
        geom_score = 0.5 * w_sim + 0.5 * h_sim
    else:
        view_trans = (
            "full_to_top" if src.end_view_profile == "full_pole_candidate" else "top_to_full"
        )
        # During nadir/oblique viewpoint transition height aspect changes naturally; check width & x-align
        w_sim = min(sw, tw) / max(1.0, max(sw, tw))
        dx_align = abs(tx - pred_cx) / max(1.0, float(src.image_width))
        align_score = max(0.0, 1.0 - (dx_align / 0.20))
        geom_score = 0.55 * w_sim + 0.45 * align_score

    evidence_scores["geometry_and_viewpoint"] = round(geom_score, 4)
    available_ev.append("geometry_and_viewpoint")

    # 5. GPS supporting evidence (missing != positive!)
    spatial_limit_m = float(config["spatial_limit_meters"])
    if (
        src.telemetry_summary.get("has_gps")
        and tgt.telemetry_summary.get("has_gps")
        and is_valid_coordinate(src.telemetry_summary.get("end_lat"), src.telemetry_summary.get("end_lon"))
        and is_valid_coordinate(tgt.telemetry_summary.get("start_lat"), tgt.telemetry_summary.get("start_lon"))
    ):
        geo_m = haversine_meters(
            float(src.telemetry_summary["end_lat"]),
            float(src.telemetry_summary["end_lon"]),
            float(tgt.telemetry_summary["start_lat"]),
            float(tgt.telemetry_summary["start_lon"]),
        )
        if geo_m > spatial_limit_m:
            hard_conflicts.append("gps_spatial_conflict")
            evidence_scores["gps_supporting"] = 0.0
        else:
            evidence_scores["gps_supporting"] = round(max(0.0, 1.0 - (geo_m / max(1.0, spatial_limit_m))), 4)
        available_ev.append("gps_supporting")
    else:
        missing_ev.append("gps_supporting")

    # 6. Lightweight appearance similarity (capped, missing != positive)
    desc_a = None
    desc_b = None
    if config["use_appearance_descriptor"]:
        if appearance_descriptors is not None:
            desc_a = appearance_descriptors.get(src.tracklet_id)
            desc_b = appearance_descriptors.get(tgt.tracklet_id)
        if desc_a is None and src.representative_crop_paths:
            desc_a = compute_lightweight_appearance_descriptor(src.representative_crop_paths[-1])
        if desc_b is None and tgt.representative_crop_paths:
            desc_b = compute_lightweight_appearance_descriptor(tgt.representative_crop_paths[0])

    app_sim = appearance_cosine_similarity(desc_a, desc_b) if config["use_appearance_descriptor"] else None
    if app_sim is not None:
        evidence_scores["appearance_similarity"] = round(app_sim, 4)
        available_ev.append("appearance_similarity")
    else:
        missing_ev.append("appearance_similarity")

    # 7. Track confidence quality
    conf_q = min(src.confidence_stats["mean"], tgt.confidence_stats["mean"])
    evidence_scores["confidence_quality"] = round(conf_q, 4)
    available_ev.append("confidence_quality")

    # Weighted aggregation over configured baseline weights (missing evidence contributes 0.0)
    app_weight = 0.05 if view_trans != "consistent" else 0.10
    weights = {
        "temporal_compatibility": 0.20,
        "recording_continuity": 0.15,
        "motion_and_spatial_continuity": 0.30,
        "geometry_and_viewpoint": 0.15 + (0.05 if view_trans != "consistent" else 0.0),
        "gps_supporting": 0.10,
        "appearance_similarity": app_weight,
        "confidence_quality": 0.05,
    }
    # Normalize weights to base ~1.0 when optional GPS/appearance are absent or partial?
    # Crucial invariant: missing optional evidence NEVER receives free positive credit,
    # nor can a single factor like GPS or appearance approve a match without spatial + temporal support!
    total_possible_w = sum(weights.values())
    earned = sum(weights[k] * float(evidence_scores[k]) for k in available_ev if evidence_scores[k] is not None)
    # Use core_weight floor cleanly while applying modest reliability discount for missing evidence
    avail_w = sum(weights[k] for k in available_ev)
    if avail_w > 0.0:
        norm_core = earned / total_possible_w
        # Allow strong 4+ core factor matches cleanly while penalizing sparse evidence
        completeness_adj = 0.85 * (earned / avail_w) * min(1.0, avail_w / 0.75) + 0.15 * norm_core
        total_score = round(min(1.0, max(0.0, completeness_adj)), 4)
    else:
        total_score = 0.0

    # Positive evidence count & single-factor / correlated-factor anti-cheat guards:
    # Temporal compatibility and same-clip recording continuity reflect shared time metadata
    # and must NOT count as two independent evidence factors without physical evidence.
    positive_factors = [
        k for k in available_ev
        if k not in {"confidence_quality"} and (evidence_scores[k] or 0.0) >= 0.50
    ]
    independent_dims = set()
    for fk in positive_factors:
        if fk in {"temporal_compatibility", "recording_continuity"}:
            independent_dims.add("temporal_and_continuity")
        else:
            independent_dims.add(fk)
    min_factors = int(config["min_evidence_factors"])
    auto_thresh = float(config["auto_accept_threshold"])

    decision = "rejected"
    reason = "hard_identity_conflict"
    review_req = False

    if hard_conflicts:
        decision = "rejected"
        reason = f"hard_conflict: {', '.join(hard_conflicts)}"
        review_req = False
    elif (evidence_scores["motion_and_spatial_continuity"] or 0.0) < 0.35:
        decision = "rejected"
        if (evidence_scores.get("gps_supporting") or 0.0) >= 0.70 and (evidence_scores.get("appearance_similarity") or 0.0) < 0.50:
            reason = "gps_proximity_alone_insufficient_without_spatial_motion_continuity"
        elif (evidence_scores.get("appearance_similarity") or 0.0) >= 0.70:
            reason = "appearance_similarity_alone_insufficient_without_spatial_motion_continuity"
        else:
            reason = "insufficient_spatial_motion_continuity"
    elif (evidence_scores["geometry_and_viewpoint"] or 0.0) < 0.35:
        decision = "rejected"
        reason = "incompatible_geometry_or_horizontal_offset"
    elif len(independent_dims) < min_factors or (not same_clip and "recording_continuity" in missing_ev):
        decision = "insufficient_evidence"
        reason = (
            "unverified_cross_clip_recording_continuity"
            if (not same_clip and "recording_continuity" in missing_ev)
            else f"only_{len(independent_dims)}_independent_positive_dims_lt_{min_factors}"
        )
        review_req = True
    elif total_score >= auto_thresh:
        decision = "provisional_accept"
        reason = f"multi_factor_score_{total_score:.3f}_gte_{auto_thresh:.2f}"
    elif total_score >= max(0.45, auto_thresh - 0.15):
        decision = "ambiguous"
        reason = f"borderline_score_{total_score:.3f}_below_{auto_thresh:.2f}"
        review_req = True
    else:
        decision = "rejected"
        reason = f"low_association_score_{total_score:.3f}"

    return TrackletAssociationCandidate(
        source_track_id=src.tracklet_id,
        target_track_id=tgt.tracklet_id,
        session_id=src.session_id,
        candidate_scope=scope,
        association_score=total_score,
        individual_evidence_scores=evidence_scores,
        available_evidence=available_ev,
        missing_evidence=missing_ev,
        hard_conflicts=hard_conflicts,
        decision=decision,
        decision_reason=reason,
        viewpoint_transition=view_trans,
        review_required=review_req,
    )


def generate_tracklet_candidates(
    tracklets: list[PoleTracklet],
    config: dict[str, Any],
    *,
    session_continuity: dict[str, dict[str, Any]] | None = None,
    appearance_descriptors: dict[int, np.ndarray] | None = None,
) -> list[TrackletAssociationCandidate]:
    """
    Generate bounded candidate association pairs without exhaustive unrelated comparisons.
    """
    ordered = sorted(
        tracklets,
        key=lambda t: (t.session_id or "", t.source_clip_index, t.start_global_frame, t.tracklet_id),
    )
    max_lookahead_ms = max(
        float(config["within_clip_max_gap_seconds"]),
        float(config["cross_clip_max_gap_seconds"]),
    ) * 1000.0

    candidates: list[TrackletAssociationCandidate] = []
    n = len(ordered)
    for i in range(n):
        src = ordered[i]
        for j in range(i + 1, n):
            tgt = ordered[j]
            # Bounded by session
            if (src.session_id or "") != (tgt.session_id or ""):
                # Still stop iterating unrelated subsequent session groups quickly after checking mismatch boundary
                if tgt.session_id != ordered[j - 1].session_id or j == i + 1:
                    pass
                break
            clip_diff = tgt.source_clip_index - src.source_clip_index
            if clip_diff > 1:
                break
            playback_gap = tgt.start_timestamp_ms - src.end_timestamp_ms
            if clip_diff == 0 and playback_gap > max_lookahead_ms:
                break
            if clip_diff == 1 and playback_gap > max_lookahead_ms:
                # Even if master playback gap already exceeded max lookahead
                break
            cand = _evaluate_tracklet_pair(
                src,
                tgt,
                config,
                session_continuity=session_continuity,
                appearance_descriptors=appearance_descriptors,
            )
            candidates.append(cand)

    return candidates


def associate_tracklets(
    tracks: list[PoleTrack],
    config: dict[str, Any] | None = None,
    *,
    session_continuity: dict[str, dict[str, Any]] | None = None,
    appearance_descriptors: dict[int, np.ndarray] | None = None,
) -> dict[str, Any]:
    """
    Execute Phase 4B fragmented-track and cross-clip association over within-clip `PoleTrack`s.

    Preserves original track IDs & observations, enforces hard conflict & anti-transitivity
    safeguards, resolves ambiguous competition safely, and builds `tracklet_association_report`.
    """
    t0 = time.perf_counter()
    eff_cfg = config if config is not None else resolve_tracklet_association_config()
    tracklets = build_tracklets(tracks)

    if not eff_cfg.get("enabled"):
        # Disabled mode preserves existing pipeline behavior transparently
        groups = [[t.tracklet_id] for t in tracklets]
        conflict_pairs: set[tuple[int, int]] = set()
        for i, a in enumerate(tracklets):
            for b in tracklets[i + 1 :]:
                if (a.session_id or "") == (b.session_id or "") and (a.frame_keys & b.frame_keys):
                    pair = (min(a.tracklet_id, b.tracklet_id), max(a.tracklet_id, b.tracklet_id))
                    conflict_pairs.add(pair)
        dur_s = max(0.0, time.perf_counter() - t0)
        return {
            "enabled": False,
            "config": eff_cfg,
            "tracklets": tracklets,
            "candidates": [],
            "accepted_links": [],
            "ambiguous_links": [],
            "rejected_links": [],
            "insufficient_evidence_links": [],
            "associated_groups": groups,
            "conflict_pairs": sorted(conflict_pairs),
            "report": build_tracklet_association_report(
                tracklets=tracklets,
                candidates=[],
                enabled=False,
                processing_duration_s=dur_s,
            ),
        }

    # Precompute hard conflict adjacency matrix across all tracklets (simultaneous observations & unrelated sessions)
    conflict_adj: dict[int, set[int]] = {t.tracklet_id: set() for t in tracklets}
    by_id: dict[int, PoleTracklet] = {t.tracklet_id: t for t in tracklets}
    for i, a in enumerate(tracklets):
        for b in tracklets[i + 1 :]:
            same_sess = (a.session_id or "__default__") == (b.session_id or "__default__")
            if not same_sess:
                conflict_adj[a.tracklet_id].add(b.tracklet_id)
                conflict_adj[b.tracklet_id].add(a.tracklet_id)
                continue
            if a.frame_keys & b.frame_keys:
                conflict_adj[a.tracklet_id].add(b.tracklet_id)
                conflict_adj[b.tracklet_id].add(a.tracklet_id)

    candidates = generate_tracklet_candidates(
        tracklets,
        eff_cfg,
        session_continuity=session_continuity,
        appearance_descriptors=appearance_descriptors,
    )

    # Also register any candidate-level hard conflicts into conflict_adj
    for cand in candidates:
        if cand.hard_conflicts:
            conflict_adj[cand.source_track_id].add(cand.target_track_id)
            conflict_adj[cand.target_track_id].add(cand.source_track_id)

    # Identify competing ambiguity within ambiguity_margin
    provisional = [c for c in candidates if c.decision == "provisional_accept"]
    margin = float(eff_cfg["ambiguity_margin"])
    by_src: dict[int, list[TrackletAssociationCandidate]] = {}
    by_tgt: dict[int, list[TrackletAssociationCandidate]] = {}
    for c in candidates:
        if not c.hard_conflicts and c.association_score >= float(eff_cfg["auto_accept_threshold"]) - margin:
            by_src.setdefault(c.source_track_id, []).append(c)
            by_tgt.setdefault(c.target_track_id, []).append(c)

    # Deterministic greedy assignment preserving 1-to-1 chaining and checking transitivity + ambiguity
    provisional.sort(key=lambda c: (-c.association_score, c.source_track_id, c.target_track_id))

    has_out: set[int] = set()
    has_in: set[int] = set()
    # Union-find components tracking members cleanly
    comp_id: dict[int, int] = {t.tracklet_id: t.tracklet_id for t in tracklets}
    comp_members: dict[int, set[int]] = {t.tracklet_id: {t.tracklet_id} for t in tracklets}

    accepted_links: list[TrackletAssociationCandidate] = []
    ambiguous_links: list[TrackletAssociationCandidate] = []

    for cand in provisional:
        u = cand.source_track_id
        v = cand.target_track_id
        if u in has_out or v in has_in:
            cand.decision = "rejected"
            cand.decision_reason = "branching_conflict_target_or_source_already_linked"
            continue

        cu = comp_id[u]
        cv = comp_id[v]
        if cu == cv:
            cand.decision = "rejected"
            cand.decision_reason = "already_in_same_tracklet_chain"
            continue

        # Anti-transitivity guard: prevent merging two components containing ANY mutual hard conflict!
        members_u = comp_members[cu]
        members_v = comp_members[cv]
        transitive_conflict = False
        for mu in members_u:
            cset = conflict_adj.get(mu, set())
            if cset & members_v:
                transitive_conflict = True
                break
        if transitive_conflict:
            cand.hard_conflicts.append("transitive_conflict_with_existing_member")
            cand.decision = "rejected"
            cand.decision_reason = "prevented_transitive_chain_across_hard_conflict"
            continue

        # Competing candidate ambiguity guard
        src_comps = [x for x in by_src.get(u, []) if x.target_track_id != v]
        tgt_comps = [x for x in by_tgt.get(v, []) if x.source_track_id != u]
        near_competitors = [
            x for x in (src_comps + tgt_comps)
            if (cand.association_score - x.association_score) <= margin
        ]
        if near_competitors:
            cand.decision = "ambiguous"
            cand.review_required = True
            cand.competing_candidates = sorted(
                {x.target_track_id if x.source_track_id == u else x.source_track_id for x in near_competitors}
            )
            min_diff = min(max(0.0, cand.association_score - x.association_score) for x in near_competitors)
            cand.ambiguity_margin_observed = round(min_diff, 4)
            cand.decision_reason = (
                f"competing_candidate_within_margin ({min_diff:.3f} <= {margin:.2f}); preserved for review"
            )
            ambiguous_links.append(cand)
            continue

        # Accept link! Merge components
        cand.decision = "accepted"
        cand.review_required = (cand.candidate_scope == "cross_clip")
        has_out.add(u)
        has_in.add(v)
        accepted_links.append(cand)

        merged = members_u | members_v
        comp_members[cu] = merged
        for m in merged:
            comp_id[m] = cu

    # Collect final categories for diagnostics
    final_ambiguous = [c for c in candidates if c.decision == "ambiguous"]
    final_rejected = [c for c in candidates if c.decision == "rejected"]
    final_insufficient = [c for c in candidates if c.decision == "insufficient_evidence"]

    # Build deterministic grouped track_id lists preserving chronological order
    seen_comp: set[int] = set()
    associated_groups: list[list[int]] = []
    for t in sorted(tracklets, key=lambda x: (x.start_global_frame, x.tracklet_id)):
        cid = comp_id[t.tracklet_id]
        if cid in seen_comp:
            continue
        seen_comp.add(cid)
        grp_ids = sorted(
            comp_members[cid],
            key=lambda tid: (by_id[tid].start_global_frame, tid),
        )
        associated_groups.append(grp_ids)

    conflict_pairs_out = sorted(
        {
            (min(u, v), max(u, v))
            for u, vs in conflict_adj.items()
            for v in vs
        }
    )
    dur_s = max(0.0, time.perf_counter() - t0)
    report = build_tracklet_association_report(
        tracklets=tracklets,
        candidates=candidates,
        enabled=True,
        processing_duration_s=dur_s,
        cross_clip_enabled=bool(eff_cfg.get("cross_clip_enabled")),
    )

    return {
        "enabled": True,
        "config": eff_cfg,
        "tracklets": tracklets,
        "candidates": candidates,
        "accepted_links": accepted_links,
        "ambiguous_links": final_ambiguous,
        "rejected_links": final_rejected,
        "insufficient_evidence_links": final_insufficient,
        "associated_groups": associated_groups,
        "conflict_pairs": conflict_pairs_out,
        "report": report,
    }


def build_tracklet_association_report(
    *,
    tracklets: list[PoleTracklet],
    candidates: list[TrackletAssociationCandidate],
    enabled: bool,
    processing_duration_s: float = 0.0,
    cross_clip_enabled: bool = True,
) -> dict[str, Any]:
    """Generate `tracklet_association_report.json` with strict terminology and non-fabricated accuracy disclaimers."""
    within_cnt = sum(1 for c in candidates if c.candidate_scope == "within_clip")
    cross_cnt = sum(1 for c in candidates if c.candidate_scope == "cross_clip")
    accepted_cnt = sum(1 for c in candidates if c.decision == "accepted")
    rejected_cnt = sum(1 for c in candidates if c.decision == "rejected")
    ambiguous_cnt = sum(1 for c in candidates if c.decision == "ambiguous")
    insuff_cnt = sum(1 for c in candidates if c.decision == "insufficient_evidence")
    conflict_cnt = sum(1 for c in candidates if c.hard_conflicts)
    cont_fail_cnt = sum(
        1 for c in candidates if "recording_continuity_failure" in c.hard_conflicts or "unverified_cross_clip_recording_continuity" in c.decision_reason
    )

    scores = [float(c.association_score) for c in candidates]
    if scores:
        arr = np.asarray(scores, dtype=np.float64)
        score_dist = {
            "min": round(float(np.min(arr)), 4),
            "mean": round(float(np.mean(arr)), 4),
            "median": round(float(np.percentile(arr, 50)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "max": round(float(np.max(arr)), 4),
        }
    else:
        score_dist = {"min": None, "mean": None, "median": None, "p95": None, "max": None}

    reason_counts = dict(Counter(c.decision_reason for c in candidates))

    risks: list[str] = []
    if not enabled:
        risks.append("Tracklet association is disabled (opt-in default); fragmented tracks remain separate tracklets.")
    if ambiguous_cnt > 0:
        risks.append(f"{ambiguous_cnt} ambiguous tracklet association candidate(s) retained for manual review.")
    if insuff_cnt > 0:
        risks.append(f"{insuff_cnt} candidate pair(s) lacked sufficient multi-factor evidence for automatic linking.")
    if cont_fail_cnt > 0:
        risks.append(f"{cont_fail_cnt} cross-clip pair(s) failed original recording continuity checks.")

    return {
        "report_type": "tracklet_association_report",
        "enabled": enabled,
        "cross_clip_enabled": cross_clip_enabled,
        "terminology_note": (
            "Accepted tracklet associations are NOT unique physical pole duplicate counts removed; "
            "comprehensive physical pole deduplication runs separately in Phase 4C. "
            "Real-world association precision/recall requires annotated physical identities."
        ),
        "ground_truth_metrics": {
            "status": "not_evaluated",
            "real_association_accuracy_measured": False,
        },
        "summary": {
            "total_input_tracks": len(tracklets),
            "potential_association_candidates": len(candidates),
            "within_clip_candidates": within_cnt,
            "cross_clip_candidates": cross_cnt,
            "accepted_associations": accepted_cnt,
            "rejected_associations": rejected_cnt,
            "ambiguous_associations": ambiguous_cnt,
            "insufficient_evidence_associations": insuff_cnt,
            "hard_identity_conflicts": conflict_cnt,
            "recording_continuity_failures": cont_fail_cnt,
            "processing_duration_s": round(processing_duration_s, 4),
        },
        "score_distribution": score_dist,
        "association_reasons": reason_counts,
        "remaining_fragmentation_risks": risks,
    }


def save_tracklet_association_artifacts(
    assoc_result: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Persist `tracklet_association_report.json` and `tracklet_candidates.jsonl`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rep_path = out / "tracklet_association_report.json"
    rep_path.write_text(json.dumps(assoc_result["report"], indent=2, ensure_ascii=False), encoding="utf-8")

    cand_path = out / "tracklet_candidates.jsonl"
    with cand_path.open("w", encoding="utf-8") as fh:
        for c in assoc_result.get("candidates") or []:
            fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    return {
        "report_path": rep_path,
        "candidates_path": cand_path,
    }
