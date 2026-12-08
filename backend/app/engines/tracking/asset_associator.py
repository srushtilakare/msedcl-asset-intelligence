"""Conflict-safe physical pole asset grouping, identity contract, and grouping diagnostics."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.core.config import settings
from backend.app.engines.detection.pole_detector import compute_iou
from backend.app.engines.tracking.tracker import PoleTrack, TrackObservation
from backend.app.engines.tracking.visual_similarity import compute_crop_pair_similarity


def resolve_asset_grouping_config(
    *,
    conflict_safe_enabled: bool | None = None,
    auto_merge_enabled: bool | None = None,
    min_meaningful_evidence: int | None = None,
    auto_merge_threshold: float | None = None,
    ambiguity_margin: float | None = None,
    retain_unconfirmed: bool | None = None,
    cross_clip_max_gap_seconds: float | None = None,
    acceptance_threshold: float | None = None,
    strong_threshold: float | None = None,
) -> dict[str, Any]:
    """Resolve and validate Phase 4C conflict-safe asset grouping settings."""
    # Hard identity conflict protection is enforced unconditionally even when experimental merging is disabled.
    _ = conflict_safe_enabled
    eff_auto_merge = (
        bool(auto_merge_enabled)
        if auto_merge_enabled is not None
        else bool(settings.asset_grouping_auto_merge_enabled)
    )
    eff_min_ev = int(
        min_meaningful_evidence
        if min_meaningful_evidence is not None
        else settings.asset_grouping_min_meaningful_evidence
    )
    eff_thresh = float(
        auto_merge_threshold
        if auto_merge_threshold is not None
        else settings.asset_grouping_auto_merge_threshold
    )
    eff_margin = float(
        ambiguity_margin
        if ambiguity_margin is not None
        else settings.asset_grouping_ambiguity_margin
    )
    eff_retain = (
        bool(retain_unconfirmed)
        if retain_unconfirmed is not None
        else bool(settings.asset_grouping_retain_unconfirmed)
    )
    eff_gap_s = float(
        cross_clip_max_gap_seconds
        if cross_clip_max_gap_seconds is not None
        else settings.cross_clip_max_gap_seconds
    )
    eff_accept = float(
        acceptance_threshold
        if acceptance_threshold is not None
        else getattr(settings, "detection_confidence_threshold", 0.50)
    )
    eff_strong = float(
        strong_threshold
        if strong_threshold is not None
        else getattr(settings, "detection_strong_confidence_threshold", 0.70)
    )

    if eff_min_ev < 1:
        raise ValueError("asset_grouping_min_meaningful_evidence must be >= 1.")
    if not (0.0 < eff_thresh <= 1.0):
        raise ValueError("asset_grouping_auto_merge_threshold must be in (0.0, 1.0].")
    if not (0.0 <= eff_margin <= 0.5):
        raise ValueError("asset_grouping_ambiguity_margin must be in [0.0, 0.5].")
    if eff_gap_s <= 0.0:
        raise ValueError("cross_clip_max_gap_seconds must be > 0.")

    return {
        "conflict_safe_enabled": True,
        "auto_merge_enabled": eff_auto_merge,
        "min_meaningful_evidence": eff_min_ev,
        "auto_merge_threshold": round(eff_thresh, 4),
        "ambiguity_margin": round(eff_margin, 4),
        "retain_unconfirmed": eff_retain,
        "cross_clip_max_gap_seconds": round(eff_gap_s, 3),
        "acceptance_threshold": round(eff_accept, 4),
        "strong_threshold": round(eff_strong, 4),
        "experimental_defaults_note": (
            f"Conflict-safe group auto-merge enabled={eff_auto_merge}; hard identity conflict "
            "and meaningful-evidence guards remain enforced in all modes."
        ),
    }


def _observation_signature(obs: TrackObservation, session_id: str | None) -> str:
    x1, y1, x2, y2 = (round(float(v), 1) for v in obs.bounding_box)
    return (
        f"{session_id or ''}|c{int(obs.source_clip_index)}|sf{int(obs.source_frame_index)}|"
        f"gf{int(obs.frame_index)}|{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}"
    )


def _compute_internal_asset_id(obs_signatures: list[str]) -> str:
    payload = "\n".join(sorted(obs_signatures)).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return f"pole_int_{digest[:16]}"


def _classify_obs_view_type(obs: TrackObservation) -> str:
    orient = obs.telemetry.get("camera_orientation")
    if isinstance(orient, dict) and orient.get("gimbal_pitch") is not None:
        if abs(abs(float(orient["gimbal_pitch"])) - 90.0) <= 25.0:
            return "top_view_candidate"
    x1, y1, x2, y2 = (float(v) for v in obs.bounding_box)
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return "top_view_candidate" if (h / w) <= 1.55 else "full_view_candidate"


@dataclass
class PhysicalPoleAsset:
    """Unique physical electrical pole candidate with deterministic internal identity and preserved provenance."""

    asset_id: str
    supporting_track_ids: list[int]
    observations: list[TrackObservation]
    association_status: str  # confident | ambiguous_requires_review | single_observation | potential_duplicate
    review_required: bool = False
    review_reasons: list[str] = field(default_factory=list)
    association_evidence: dict = field(default_factory=dict)
    internal_asset_id: str | None = None
    supporting_tracklet_ids: list[int] = field(default_factory=list)
    observation_ids: list[str] = field(default_factory=list)
    session_id: str | None = None
    source_clip_indices: list[int] = field(default_factory=list)
    first_timestamp_ms: float = 0.0
    last_timestamp_ms: float = 0.0
    first_global_frame: int = 0
    last_global_frame: int = 0
    first_source_frame: int = 0
    last_source_frame: int = 0
    identity_resolution_status: str = "resolved"  # resolved | requires_identity_review | possible_duplicate | insufficient_evidence | conflicting_association
    has_full_view_evidence: bool = False
    has_top_view_evidence: bool = False
    conflict_track_ids: list[int] = field(default_factory=list)
    full_view_observation_refs: list[dict[str, Any]] = field(default_factory=list)
    top_view_observation_refs: list[dict[str, Any]] = field(default_factory=list)
    track_init_confidence: float = 0.0
    max_detection_confidence: float = 0.0
    median_detection_confidence: float = 0.0
    mean_detection_confidence: float = 0.0
    selected_image_detection_confidence: float | None = None
    supporting_observation_count: int = 0
    accepted_observation_count: int = 0
    strong_observation_count: int = 0
    moderate_observation_count: int = 0
    weak_observation_count: int = 0
    confidence_tier: str = "moderate_candidate"
    acceptance_reason: str = ""
    association_outcome: str = "uncertain_requires_review"

    def to_dict(self) -> dict[str, Any]:
        return {
            "internal_asset_id": self.internal_asset_id,
            "asset_id": self.asset_id,
            "supporting_track_ids": list(self.supporting_track_ids),
            "supporting_tracklet_ids": list(self.supporting_tracklet_ids),
            "observation_ids": list(self.observation_ids),
            "session_id": self.session_id,
            "source_clip_indices": list(self.source_clip_indices),
            "first_timestamp_ms": round(self.first_timestamp_ms, 3),
            "last_timestamp_ms": round(self.last_timestamp_ms, 3),
            "first_global_frame": self.first_global_frame,
            "last_global_frame": self.last_global_frame,
            "first_source_frame": self.first_source_frame,
            "last_source_frame": self.last_source_frame,
            "observation_count": len(self.observations),
            "association_status": self.association_status,
            "identity_resolution_status": self.identity_resolution_status,
            "association_outcome": self.association_outcome,
            "review_required": self.review_required,
            "review_reasons": list(self.review_reasons),
            "track_init_confidence": round(float(self.track_init_confidence), 4),
            "max_detection_confidence": round(float(self.max_detection_confidence), 4),
            "median_detection_confidence": round(float(self.median_detection_confidence), 4),
            "mean_detection_confidence": round(float(self.mean_detection_confidence), 4),
            "selected_image_detection_confidence": (
                round(float(self.selected_image_detection_confidence), 4)
                if self.selected_image_detection_confidence is not None
                else None
            ),
            "supporting_observation_count": int(self.supporting_observation_count),
            "accepted_observation_count": int(self.accepted_observation_count),
            "strong_observation_count": int(self.strong_observation_count),
            "moderate_observation_count": int(self.moderate_observation_count),
            "weak_observation_count": int(self.weak_observation_count),
            "confidence_tier": self.confidence_tier,
            "acceptance_reason": self.acceptance_reason,
            "has_full_view_evidence": self.has_full_view_evidence,
            "has_top_view_evidence": self.has_top_view_evidence,
            "full_view_observation_refs": list(self.full_view_observation_refs),
            "top_view_observation_refs": list(self.top_view_observation_refs),
            "conflict_track_ids": list(self.conflict_track_ids),
            "association_evidence": self.association_evidence,
        }


def _tracks_overlap_in_frame(track_a: PoleTrack, track_b: PoleTrack) -> bool:
    if track_a.session_id and track_b.session_id and track_a.session_id != track_b.session_id:
        return True
    keys_a = {(int(o.source_clip_index), int(o.source_frame_index)) for o in track_a.observations}
    keys_b = {(int(o.source_clip_index), int(o.source_frame_index)) for o in track_b.observations}
    if keys_a & keys_b:
        return True
    # Also guard same-clip global frame index collision
    clips_a = {int(o.source_clip_index) for o in track_a.observations}
    clips_b = {int(o.source_clip_index) for o in track_b.observations}
    if clips_a & clips_b:
        frames_a = {o.frame_index for o in track_a.observations}
        frames_b = {o.frame_index for o in track_b.observations}
        if frames_a & frames_b:
            return True
    return False


def _box_center_distance_norm(obs_a: TrackObservation, obs_b: TrackObservation) -> float:
    ax1, ay1, ax2, ay2 = obs_a.bounding_box
    bx1, by1, bx2, by2 = obs_b.bounding_box
    acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
    bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
    w = max(1.0, float(obs_a.image_width))
    h = max(1.0, float(obs_a.image_height))
    dx = (acx - bcx) / w
    dy = (acy - bcy) / h
    return (dx * dx + dy * dy) ** 0.5


def _track_frame_keys(track: PoleTrack) -> set[tuple[int, int]]:
    return {(int(o.source_clip_index), int(o.source_frame_index)) for o in track.observations}


def _track_same_clip_frames(track: PoleTrack) -> set[tuple[int, int]]:
    return {(int(o.source_clip_index), int(o.frame_index)) for o in track.observations}


def _evaluate_group_merge_evidence(
    grp_a: dict[str, Any],
    grp_b: dict[str, Any],
    *,
    link_obj: Any | None = None,
    conflict_pairs: set[tuple[int, int]],
    min_meaningful_evidence: int = 2,
    max_gap_ms: float = 5000.0,
) -> dict[str, Any]:
    """
    Validate component-level hard identity conflicts and require meaningful physical
    identity evidence before merging two asset groups.
    """
    sess_a = grp_a.get("session_id") or "__default__"
    sess_b = grp_b.get("session_id") or "__default__"
    if sess_a != sess_b:
        return {
            "allowed": False,
            "decision": "rejected",
            "reason": "unrelated_recording_session",
            "hard_conflict": True,
            "transitive_conflict": False,
            "meaningful_factors": [],
        }

    tids_a: list[int] = [t.track_id for t in grp_a["tracks"]]
    tids_b: list[int] = [t.track_id for t in grp_b["tracks"]]
    for ua in tids_a:
        for vb in tids_b:
            pair = (min(ua, vb), max(ua, vb))
            if pair in conflict_pairs:
                is_transitive = link_obj is not None and not (
                    link_obj.source_track_id == ua and link_obj.target_track_id == vb
                )
                return {
                    "allowed": False,
                    "decision": "rejected",
                    "reason": "transitive_component_hard_conflict" if is_transitive else "hard_identity_conflict",
                    "hard_conflict": True,
                    "transitive_conflict": is_transitive,
                    "meaningful_factors": [],
                }

    # Component-level simultaneous observation conflict across ALL member observations
    if (grp_a["frame_keys"] & grp_b["frame_keys"]) or (grp_a["clip_global_keys"] & grp_b["clip_global_keys"]):
        return {
            "allowed": False,
            "decision": "rejected",
            "reason": "component_simultaneous_observation_conflict",
            "hard_conflict": True,
            "transitive_conflict": len(tids_a) > 1 or len(tids_b) > 1,
            "meaningful_factors": [],
        }

    # Order groups chronologically by boundary observations
    obs_a_sorted = sorted(grp_a["observations"], key=lambda o: (o.frame_index, o.source_frame_index))
    obs_b_sorted = sorted(grp_b["observations"], key=lambda o: (o.frame_index, o.source_frame_index))
    if obs_a_sorted[-1].timestamp_ms <= obs_b_sorted[0].timestamp_ms:
        earlier_obs, later_obs = obs_a_sorted[-1], obs_b_sorted[0]
    else:
        earlier_obs, later_obs = obs_b_sorted[-1], obs_a_sorted[0]

    gap_ms = later_obs.timestamp_ms - earlier_obs.timestamp_ms
    if gap_ms < -1.0 or gap_ms > max_gap_ms:
        return {
            "allowed": False,
            "decision": "rejected",
            "reason": f"temporal_gap_exceeded ({gap_ms:.0f}ms > {max_gap_ms:.0f}ms)",
            "hard_conflict": False,
            "transitive_conflict": False,
            "meaningful_factors": [],
        }

    iou = compute_iou(earlier_obs.bounding_box, later_obs.bounding_box)
    center_dist = _box_center_distance_norm(earlier_obs, later_obs)
    ew = max(1.0, earlier_obs.bounding_box[2] - earlier_obs.bounding_box[0])
    eh = max(1.0, earlier_obs.bounding_box[3] - earlier_obs.bounding_box[1])
    lw = max(1.0, later_obs.bounding_box[2] - later_obs.bounding_box[0])
    lh = max(1.0, later_obs.bounding_box[3] - later_obs.bounding_box[1])
    ecx = 0.5 * (earlier_obs.bounding_box[0] + earlier_obs.bounding_box[2])
    lcx = 0.5 * (later_obs.bounding_box[0] + later_obs.bounding_box[2])
    img_w = max(1.0, float(earlier_obs.image_width or 1920))
    horiz_offset_norm = abs(ecx - lcx) / img_w
    w_sim = min(ew, lw) / max(ew, lw)
    h_sim = min(eh, lh) / max(eh, lh)

    view_e = _classify_obs_view_type(earlier_obs)
    view_l = _classify_obs_view_type(later_obs)
    same_view = view_e == view_l

    meaningful_factors: list[str] = []
    visual_similarity_info: dict[str, Any] = {"available": False}

    # Independent visual crop similarity (dHash + SSIM + 4-band spatial HSV/edge embedding)
    best_a = max(obs_a_sorted, key=lambda o: float(o.detection_confidence))
    best_b = max(obs_b_sorted, key=lambda o: float(o.detection_confidence))
    crop_a = earlier_obs.crop_path or best_a.crop_path
    crop_b = later_obs.crop_path or best_b.crop_path
    if crop_a and crop_b and (center_dist <= 0.45 or horiz_offset_norm <= 0.18 or iou >= 0.10):
        visual_similarity_info = compute_crop_pair_similarity(crop_a, crop_b)

    vis_combined = float(visual_similarity_info.get("combined_visual_similarity") or 0.0)
    vis_ok = bool(visual_similarity_info.get("available")) and vis_combined >= 0.72 and (
        center_dist <= 0.42 or horiz_offset_norm <= 0.15 or iou >= 0.12
    )

    if link_obj is not None:
        ev = dict(link_obj.individual_evidence_scores or {})
        spatial_s = float(ev.get("motion_and_spatial_continuity") or 0.0)
        geom_s = float(ev.get("geometry_and_viewpoint") or 0.0)
        app_s = ev.get("appearance_similarity")
        view_trans = getattr(link_obj, "viewpoint_transition", "consistent")

        if spatial_s >= 0.50:
            meaningful_factors.append("spatial_motion_continuity")
        if view_trans == "consistent" and geom_s >= 0.50:
            meaningful_factors.append("structural_geometry_consistency")
        elif view_trans in {"full_to_top", "top_to_full"} and spatial_s >= 0.60 and geom_s >= 0.55:
            meaningful_factors.append("supported_viewpoint_transition")
        if (app_s is not None and float(app_s) >= 0.65 and spatial_s >= 0.45) or vis_ok:
            meaningful_factors.append("visual_crop_similarity" if vis_ok else "appearance_with_spatial_alignment")
    else:
        # Conservative geometric/spatial + visual check without relying on drone GPS or appearance alone
        vert_pan_match = (
            gap_ms <= 2400.0
            and horiz_offset_norm <= 0.07
            and center_dist <= 0.42
            and w_sim >= 0.65
            and h_sim >= 0.55
        )
        if iou >= 0.25 or center_dist <= 0.10 or vert_pan_match:
            meaningful_factors.append("spatial_motion_continuity")
        if same_view and w_sim >= 0.55 and h_sim >= 0.50 and (center_dist <= 0.16 or vert_pan_match):
            meaningful_factors.append("structural_geometry_consistency")
        elif (not same_view) and w_sim >= 0.55 and (center_dist <= 0.12 or (vis_ok and center_dist <= 0.22)):
            meaningful_factors.append("supported_viewpoint_transition")
        if vis_ok:
            meaningful_factors.append("visual_crop_similarity")

    same_clip = int(earlier_obs.source_clip_index) == int(later_obs.source_clip_index)
    consecutive_clips = int(later_obs.source_clip_index) == int(earlier_obs.source_clip_index) + 1
    if not same_clip and not consecutive_clips:
        return {
            "allowed": False,
            "decision": "rejected",
            "merge_decision": "conflicting_association",
            "association_outcome": "strongly_supported_distinct_assets",
            "reason": "non_consecutive_clip_boundary",
            "hard_conflict": True,
            "transitive_conflict": False,
            "meaningful_factors": meaningful_factors,
            "visual_similarity": visual_similarity_info,
        }

    # Block merges lacking meaningful physical identity evidence (e.g. GPS/temporal/continuity-only scores!)
    link_spatial = float((link_obj.individual_evidence_scores or {}).get("motion_and_spatial_continuity") or 0.0) if link_obj is not None else 0.0
    has_spatial_or_panned_visual = (
        "spatial_motion_continuity" in meaningful_factors
        or (
            "visual_crop_similarity" in meaningful_factors
            and ("structural_geometry_consistency" in meaningful_factors or "supported_viewpoint_transition" in meaningful_factors)
            and center_dist <= 0.42
        )
    )
    if len(meaningful_factors) < min_meaningful_evidence or not has_spatial_or_panned_visual:
        is_plausible_dup = (
            ("spatial_motion_continuity" in meaningful_factors)
            or ("visual_crop_similarity" in meaningful_factors)
            or (iou >= 0.15 or center_dist <= 0.12)
            or (link_spatial >= 0.35)
        )
        return {
            "allowed": False,
            "decision": "possible_duplicate" if is_plausible_dup else "rejected",
            "merge_decision": "possible_duplicate_requires_review" if is_plausible_dup else (
                "insufficient_association_evidence" if meaningful_factors else "distinct_physical_poles"
            ),
            "association_outcome": (
                "uncertain_requires_review"
                if is_plausible_dup or meaningful_factors
                else "strongly_supported_distinct_assets"
            ),
            "reason": (
                f"insufficient_meaningful_identity_evidence ({meaningful_factors}); "
                "temporal/continuity/GPS alone cannot merge poles"
            ),
            "hard_conflict": False,
            "transitive_conflict": False,
            "meaningful_factors": meaningful_factors,
            "possible_duplicate": is_plausible_dup,
            "visual_similarity": visual_similarity_info,
        }

    return {
        "allowed": True,
        "decision": "accepted",
        "merge_decision": "supported_same_physical_pole",
        "association_outcome": "strongly_supported_same_asset",
        "reason": (
            f"Verified component merge ({', '.join(meaningful_factors)}; "
            f"gap={gap_ms:.0f}ms, same_clip={same_clip})."
        ),
        "hard_conflict": False,
        "transitive_conflict": False,
        "meaningful_factors": meaningful_factors,
        "cross_clip": not same_clip,
        "visual_similarity": visual_similarity_info,
    }


def group_physical_pole_assets(
    tracks: list[PoleTrack],
    config: dict[str, Any] | None = None,
    *,
    tracklet_association_result: dict[str, Any] | None = None,
    raw_detections_count: int | None = None,
) -> dict[str, Any]:
    """
    Phase 4C conflict-safe physical asset grouping returning `assets`, `report`,
    `track_to_asset`, `observation_to_asset`, and `grouping_decisions`.
    """
    t0 = time.perf_counter()
    eff_cfg = config if config is not None else resolve_asset_grouping_config()
    retain_unconfirmed = bool(eff_cfg["retain_unconfirmed"])
    min_ev = int(eff_cfg["min_meaningful_evidence"])
    max_gap_ms = float(eff_cfg["cross_clip_max_gap_seconds"]) * 1000.0

    # Retain ALL tracks when retain_unconfirmed=True so single/low-conf candidates are never dropped silently
    candidate_tracks = [
        t for t in tracks if retain_unconfirmed or t.is_confirmed
    ]
    if not candidate_tracks and tracks:
        candidate_tracks = list(tracks)

    candidate_tracks.sort(
        key=lambda t: (
            t.session_id or "",
            min(t.source_clip_indices) if t.source_clip_indices else 1,
            t.start_frame,
            t.track_id,
        )
    )

    # 1. Build non-bypassable hard identity conflict pairs across ALL tracks
    conflict_pairs: set[tuple[int, int]] = set()
    conflict_neighbors: dict[int, set[int]] = {t.track_id: set() for t in candidate_tracks}

    def _add_conflict(u: int, v: int) -> None:
        if u == v:
            return
        conflict_pairs.add((min(u, v), max(u, v)))
        conflict_neighbors.setdefault(u, set()).add(v)
        conflict_neighbors.setdefault(v, set()).add(u)

    for i, ta in enumerate(candidate_tracks):
        for tb in candidate_tracks[i + 1 :]:
            if _tracks_overlap_in_frame(ta, tb):
                _add_conflict(ta.track_id, tb.track_id)

    if tracklet_association_result:
        for p in tracklet_association_result.get("conflict_pairs") or []:
            if len(p) == 2:
                _add_conflict(int(p[0]), int(p[1]))
        for rej in tracklet_association_result.get("rejected_links") or []:
            if getattr(rej, "hard_conflicts", None):
                _add_conflict(int(rej.source_track_id), int(rej.target_track_id))

    # 2. Initialize singleton groups (deterministic order, preserving every track & observation)
    grp_by_tid: dict[int, dict[str, Any]] = {}
    groups: list[dict[str, Any]] = []
    for tr in candidate_tracks:
        sess = tr.session_id or (tr.observations[0].session_id if tr.observations else None)
        grp = {
            "tracks": [tr],
            "observations": list(tr.observations),
            "session_id": sess,
            "frame_keys": _track_frame_keys(tr),
            "clip_global_keys": _track_same_clip_frames(tr),
            "merge_notes": [],
            "accepted_links": [],
            "rejected_links": [],
            "meaningful_factors": [],
            "cross_clip": False,
            "conflicting_attempt": False,
            "possible_duplicate": False,
            "ambiguous": bool(tr.requires_review and tr.ambiguous_association_reasons),
            "review_reasons": list(tr.ambiguous_association_reasons) if tr.requires_review else [],
        }
        groups.append(grp)
        grp_by_tid[tr.track_id] = grp

    ambiguous_by_tid: dict[int, list[str]] = {}
    if tracklet_association_result:
        for amb in tracklet_association_result.get("ambiguous_links") or []:
            msg = f"Track {amb.source_track_id}<->{amb.target_track_id}: {amb.decision_reason}"
            ambiguous_by_tid.setdefault(int(amb.source_track_id), []).append(msg)
            ambiguous_by_tid.setdefault(int(amb.target_track_id), []).append(msg)
        for insuf in tracklet_association_result.get("insufficient_evidence_links") or []:
            msg = f"Track {insuf.source_track_id}<->{insuf.target_track_id}: {insuf.decision_reason}"
            ambiguous_by_tid.setdefault(int(insuf.source_track_id), []).append(msg)
            ambiguous_by_tid.setdefault(int(insuf.target_track_id), []).append(msg)

    accepted_group_merges = 0
    rejected_group_merges = 0
    transitive_conflicts_prevented = 0
    cross_clip_used = 0
    grouping_decisions: list[dict[str, Any]] = []

    def _merge_groups(ga: dict[str, Any], gb: dict[str, Any], decision_info: dict[str, Any], link_ref: Any | None = None) -> None:
        nonlocal accepted_group_merges, cross_clip_used
        # Merge gb into ga stably preserving track ID order
        ga["tracks"].extend(gb["tracks"])
        ga["tracks"].sort(key=lambda t: (t.start_frame, t.track_id))
        ga["observations"].extend(gb["observations"])
        ga["frame_keys"] |= gb["frame_keys"]
        ga["clip_global_keys"] |= gb["clip_global_keys"]
        ga["merge_notes"].append(decision_info["reason"])
        ga["meaningful_factors"] = sorted(
            set(ga["meaningful_factors"]) | set(decision_info["meaningful_factors"])
        )
        ga["review_reasons"].extend(gb["review_reasons"])
        if decision_info.get("cross_clip") or gb.get("cross_clip"):
            ga["cross_clip"] = True
            cross_clip_used += 1
        if link_ref is not None:
            ga["accepted_links"].append(
                {"source_track_id": link_ref.source_track_id, "target_track_id": link_ref.target_track_id}
            )
        for tr in gb["tracks"]:
            grp_by_tid[tr.track_id] = ga
        if gb in groups:
            groups.remove(gb)
        accepted_group_merges += 1

    # 3. Validate and apply finalized Phase 4B tracklet accepted links with component-level checks
    if tracklet_association_result and tracklet_association_result.get("accepted_links"):
        acc_links = sorted(
            tracklet_association_result["accepted_links"],
            key=lambda c: (-float(c.association_score), int(c.source_track_id), int(c.target_track_id)),
        )
        for link in acc_links:
            ga = grp_by_tid.get(int(link.source_track_id))
            gb = grp_by_tid.get(int(link.target_track_id))
            if ga is None or gb is None or ga is gb:
                continue
            ev_res = _evaluate_group_merge_evidence(
                ga,
                gb,
                link_obj=link,
                conflict_pairs=conflict_pairs,
                min_meaningful_evidence=min_ev,
                max_gap_ms=max_gap_ms,
            )
            grouping_decisions.append(
                {
                    "source_track_id": link.source_track_id,
                    "target_track_id": link.target_track_id,
                    "origin": "tracklet_association",
                    **ev_res,
                }
            )
            if ev_res["allowed"]:
                _merge_groups(ga, gb, ev_res, link_ref=link)
            else:
                rejected_group_merges += 1
                if ev_res.get("transitive_conflict"):
                    transitive_conflicts_prevented += 1
                if ev_res.get("hard_conflict"):
                    ga["conflicting_attempt"] = True
                    gb["conflicting_attempt"] = True
                    ga["review_reasons"].append(f"Blocked conflicting merge with {link.target_track_id}: {ev_res['reason']}")
                    gb["review_reasons"].append(f"Blocked conflicting merge with {link.source_track_id}: {ev_res['reason']}")
                elif ev_res.get("possible_duplicate"):
                    ga["possible_duplicate"] = True
                    gb["possible_duplicate"] = True
                    ga["review_reasons"].append(f"Possible duplicate with track {link.target_track_id}: {ev_res['reason']}")
                    gb["review_reasons"].append(f"Possible duplicate with track {link.source_track_id}: {ev_res['reason']}")

    # 4. Safe fallback / opt-in group consolidation when no Phase 4B tracklet result enabled or auto_merge_enabled
    allow_legacy_or_auto = (
        (tracklet_association_result is None or not tracklet_association_result.get("enabled"))
        or bool(eff_cfg["auto_merge_enabled"])
    )
    if allow_legacy_or_auto and len(groups) > 1:
        idx = 0
        while idx < len(groups):
            ga = groups[idx]
            merged_any = False
            jdx = idx + 1
            while jdx < len(groups):
                gb = groups[jdx]
                if (ga.get("session_id") or "") != (gb.get("session_id") or ""):
                    jdx += 1
                    continue
                ev_res = _evaluate_group_merge_evidence(
                    ga,
                    gb,
                    link_obj=None,
                    conflict_pairs=conflict_pairs,
                    min_meaningful_evidence=min_ev,
                    max_gap_ms=max_gap_ms,
                )
                # Only record meaningful candidate attempts within max_gap_ms
                obs_a_end = sorted(ga["observations"], key=lambda o: o.frame_index)[-1]
                obs_b_start = sorted(gb["observations"], key=lambda o: o.frame_index)[0]
                if abs(obs_b_start.timestamp_ms - obs_a_end.timestamp_ms) <= max_gap_ms:
                    grouping_decisions.append(
                        {
                            "source_track_id": ga["tracks"][-1].track_id,
                            "target_track_id": gb["tracks"][0].track_id,
                            "origin": "legacy_or_auto_check",
                            **ev_res,
                        }
                    )
                if ev_res["allowed"]:
                    _merge_groups(ga, gb, ev_res, link_ref=None)
                    merged_any = True
                    break
                if ev_res.get("transitive_conflict"):
                    rejected_group_merges += 1
                    transitive_conflicts_prevented += 1
                    ga["conflicting_attempt"] = True
                    gb["conflicting_attempt"] = True
                    ga["review_reasons"].append(f"Blocked conflicting merge with {gb['tracks'][0].track_id}: {ev_res['reason']}")
                    gb["review_reasons"].append(f"Blocked conflicting merge with {ga['tracks'][-1].track_id}: {ev_res['reason']}")
                jdx += 1
            if not merged_any:
                idx += 1

    # 5. Materialize deterministic PhysicalPoleAssets & verify exact 1-to-1 observation ownership
    groups.sort(
        key=lambda g: (
            g.get("session_id") or "",
            min(o.frame_index for o in g["observations"]),
            g["tracks"][0].track_id,
        )
    )

    assets: list[PhysicalPoleAsset] = []
    track_to_asset: dict[int, str] = {}
    observation_to_asset: dict[str, str] = {}
    seen_obs_global: set[str] = set()
    dup_obs_assignments = 0

    for idx, grp in enumerate(groups, start=1):
        sess = grp.get("session_id")
        obs_sorted = sorted(
            grp["observations"],
            key=lambda o: (o.frame_index, o.source_clip_index, o.source_frame_index),
        )
        obs_sigs: list[str] = []
        unique_obs: list[TrackObservation] = []
        for o in obs_sorted:
            sig = _observation_signature(o, sess)
            if sig in seen_obs_global:
                dup_obs_assignments += 1
                continue
            seen_obs_global.add(sig)
            obs_sigs.append(sig)
            unique_obs.append(o)

        if not unique_obs:
            continue

        internal_id = _compute_internal_asset_id(obs_sigs)
        asset_code = f"POLE-{len(assets) + 1:04d}"
        for sig in obs_sigs:
            observation_to_asset[sig] = internal_id
        for tr in grp["tracks"]:
            track_to_asset[tr.track_id] = internal_id

        track_ids = [tr.track_id for tr in grp["tracks"]]
        clips = sorted({int(o.source_clip_index) for o in unique_obs})

        full_refs: list[dict[str, Any]] = []
        top_refs: list[dict[str, Any]] = []
        for o in unique_obs:
            vtype = _classify_obs_view_type(o)
            ref = {
                "frame_index": o.frame_index,
                "source_frame_index": o.source_frame_index,
                "source_clip_index": o.source_clip_index,
                "timestamp_ms": o.timestamp_ms,
                "crop_path": o.crop_path,
                "confidence": o.detection_confidence,
            }
            if vtype == "top_view_candidate":
                top_refs.append(ref)
            else:
                full_refs.append(ref)

        ext_conflicts = sorted(
            {
                cid
                for tid in track_ids
                for cid in conflict_neighbors.get(tid, set())
                if cid not in set(track_ids)
            }
        )

        review_reasons: list[str] = list(grp["review_reasons"])
        for tid in track_ids:
            review_reasons.extend(ambiguous_by_tid.get(tid, []))
        has_ambig_links = any(tid in ambiguous_by_tid for tid in track_ids) or bool(grp["ambiguous"])
        any_unconfirmed = any(not tr.is_confirmed for tr in grp["tracks"])

        if grp["cross_clip"]:
            review_reasons.append(
                "Cross-clip track association combined full/top or context observations; flagged for review."
            )
        if len(unique_obs) == 1:
            review_reasons.append("Asset supported by only a single frame observation.")
        elif any_unconfirmed and not any(tr.is_confirmed for tr in grp["tracks"]):
            review_reasons.append("Candidate track(s) remain unconfirmed / low-confidence.")

        # Explicit 5-state Phase 4C identity resolution status
        if grp["conflicting_attempt"]:
            res_status = "conflicting_association"
        elif grp["possible_duplicate"]:
            res_status = "possible_duplicate"
        elif len(unique_obs) < 2 or (any_unconfirmed and not any(tr.is_confirmed for tr in grp["tracks"]) and len(unique_obs) < 2):
            res_status = "insufficient_evidence"
        elif has_ambig_links or grp["cross_clip"] or review_reasons:
            res_status = "requires_identity_review"
        else:
            res_status = "resolved"

        # Backward-compatible association_status for existing DB/API/tests
        if res_status == "resolved":
            compat_status = "confident"
            assoc_outcome = "strongly_supported_same_asset"
        elif len(unique_obs) == 1 and not grp["conflicting_attempt"] and not grp["possible_duplicate"]:
            compat_status = "single_observation"
            assoc_outcome = "uncertain_requires_review"
        elif res_status == "possible_duplicate":
            compat_status = "potential_duplicate"
            assoc_outcome = "uncertain_requires_review"
        elif res_status == "conflicting_association":
            compat_status = "ambiguous_requires_review"
            assoc_outcome = "strongly_supported_distinct_assets"
        else:
            compat_status = "ambiguous_requires_review"
            assoc_outcome = "uncertain_requires_review"

        accept_thresh = float(eff_cfg.get("acceptance_threshold", getattr(settings, "detection_confidence_threshold", 0.50)))
        strong_thresh = float(eff_cfg.get("strong_threshold", getattr(settings, "detection_strong_confidence_threshold", 0.70)))
        real_obs = [
            o for o in unique_obs if not bool((o.telemetry or {}).get("interpolated_box", False))
        ] or unique_obs
        det_confs = [float(o.detection_confidence) for o in real_obs]
        max_det_conf = max(det_confs) if det_confs else 0.0
        median_det_conf = float(np.median(det_confs)) if det_confs else 0.0
        mean_det_conf = (sum(det_confs) / len(det_confs)) if det_confs else 0.0
        init_obs = real_obs[0] if real_obs else None
        init_conf = float(init_obs.detection_confidence) if init_obs is not None else 0.0
        accepted_obs_cnt = sum(1 for c in det_confs if c >= accept_thresh)
        strong_obs_cnt = sum(1 for c in det_confs if c >= strong_thresh)
        moderate_obs_cnt = sum(1 for c in det_confs if accept_thresh <= c < strong_thresh)
        weak_obs_cnt = sum(1 for c in det_confs if c < accept_thresh)
        if max_det_conf >= strong_thresh:
            asset_conf_tier = "strong_candidate"
        elif max_det_conf >= accept_thresh:
            asset_conf_tier = "moderate_candidate"
        else:
            asset_conf_tier = "weak_candidate"
        if accepted_obs_cnt >= 1 and len(real_obs) >= 2:
            acc_reason = (
                f"Accepted track ({accepted_obs_cnt}/{len(real_obs)} real observations >= {accept_thresh:.2f}, "
                f"tier={asset_conf_tier}, max={max_det_conf:.3f}, median={median_det_conf:.3f}, tracks={len(track_ids)})"
            )
        elif accepted_obs_cnt >= 1:
            acc_reason = f"Single accepted observation >= {accept_thresh:.2f} (tier={asset_conf_tier}, max={max_det_conf:.3f})"
        else:
            acc_reason = f"Below acceptance threshold {accept_thresh:.2f} (max={max_det_conf:.3f})"

        assets.append(
            PhysicalPoleAsset(
                asset_id=asset_code,
                supporting_track_ids=track_ids,
                observations=unique_obs,
                association_status=compat_status,
                review_required=(res_status != "resolved"),
                review_reasons=list(dict.fromkeys(review_reasons)),
                association_evidence={
                    "track_count": len(track_ids),
                    "tracklet_count": len(track_ids),
                    "observation_count": len(unique_obs),
                    "accepted_observation_count": accepted_obs_cnt,
                    "strong_observation_count": strong_obs_cnt,
                    "moderate_observation_count": moderate_obs_cnt,
                    "weak_observation_count": weak_obs_cnt,
                    "confidence_tier": asset_conf_tier,
                    "track_init_confidence": round(init_conf, 4),
                    "max_detection_confidence": round(max_det_conf, 4),
                    "median_detection_confidence": round(median_det_conf, 4),
                    "mean_detection_confidence": round(mean_det_conf, 4),
                    "acceptance_reason": acc_reason,
                    "association_outcome": assoc_outcome,
                    "merge_notes": grp["merge_notes"],
                    "accepted_links": grp["accepted_links"],
                    "rejected_links": grp["rejected_links"],
                    "meaningful_evidence_factors": grp["meaningful_factors"],
                    "conflict_pairs_protected": len(conflict_pairs),
                },
                internal_asset_id=internal_id,
                supporting_tracklet_ids=track_ids,
                observation_ids=obs_sigs,
                session_id=sess,
                source_clip_indices=clips,
                first_timestamp_ms=float(unique_obs[0].timestamp_ms),
                last_timestamp_ms=float(unique_obs[-1].timestamp_ms),
                first_global_frame=int(unique_obs[0].frame_index),
                last_global_frame=int(unique_obs[-1].frame_index),
                first_source_frame=int(unique_obs[0].source_frame_index),
                last_source_frame=int(unique_obs[-1].source_frame_index),
                identity_resolution_status=res_status,
                has_full_view_evidence=bool(full_refs),
                has_top_view_evidence=bool(top_refs),
                conflict_track_ids=ext_conflicts,
                full_view_observation_refs=full_refs,
                top_view_observation_refs=top_refs,
                track_init_confidence=init_conf,
                max_detection_confidence=max_det_conf,
                median_detection_confidence=median_det_conf,
                mean_detection_confidence=mean_det_conf,
                selected_image_detection_confidence=max_det_conf,
                supporting_observation_count=len(real_obs),
                accepted_observation_count=accepted_obs_cnt,
                strong_observation_count=strong_obs_cnt,
                moderate_observation_count=moderate_obs_cnt,
                weak_observation_count=weak_obs_cnt,
                confidence_tier=asset_conf_tier,
                acceptance_reason=acc_reason,
                association_outcome=assoc_outcome,
            )
        )

    # Verify zero unassigned observations
    total_input_obs = sum(len(t.observations) for t in candidate_tracks)
    unassigned_obs = max(0, total_input_obs - len(observation_to_asset) - dup_obs_assignments)

    dur_s = max(0.0, time.perf_counter() - t0)
    report = build_physical_asset_grouping_report(
        assets=assets,
        total_tracks=len(tracks),
        retained_tracks=len(candidate_tracks),
        raw_detections_count=raw_detections_count if raw_detections_count is not None else total_input_obs,
        accepted_group_merges=accepted_group_merges,
        rejected_group_merges=rejected_group_merges,
        hard_identity_conflicts=len(conflict_pairs),
        transitive_conflicts_prevented=transitive_conflicts_prevented,
        cross_clip_used=cross_clip_used,
        unassigned_observations=unassigned_obs,
        duplicate_observation_assignments=dup_obs_assignments,
        processing_duration_s=dur_s,
    )

    return {
        "assets": assets,
        "report": report,
        "track_to_asset": track_to_asset,
        "observation_to_asset": observation_to_asset,
        "grouping_decisions": grouping_decisions,
    }


def build_physical_asset_grouping_report(
    *,
    assets: list[PhysicalPoleAsset],
    total_tracks: int,
    retained_tracks: int,
    raw_detections_count: int,
    accepted_group_merges: int,
    rejected_group_merges: int,
    hard_identity_conflicts: int,
    transitive_conflicts_prevented: int,
    cross_clip_used: int,
    unassigned_observations: int,
    duplicate_observation_assignments: int,
    processing_duration_s: float = 0.0,
) -> dict[str, Any]:
    """Build `physical_asset_grouping_report.json` distinguishing candidate counts from ground-truth accuracy."""
    resolved_cnt = sum(1 for a in assets if a.identity_resolution_status == "resolved")
    unresolved_cnt = len(assets) - resolved_cnt
    possible_dup_cnt = sum(1 for a in assets if a.identity_resolution_status == "possible_duplicate")
    single_obs_cnt = sum(1 for a in assets if len(a.observations) == 1)
    with_full = sum(1 for a in assets if a.has_full_view_evidence)
    with_top = sum(1 for a in assets if a.has_top_view_evidence)
    missing_full = sum(1 for a in assets if not a.has_full_view_evidence)
    missing_top = sum(1 for a in assets if not a.has_top_view_evidence)
    obs_counts = [float(len(a.observations)) for a in assets]

    if obs_counts:
        arr = np.asarray(obs_counts, dtype=np.float64)
        obs_dist = {
            "min": round(float(np.min(arr)), 2),
            "mean": round(float(np.mean(arr)), 2),
            "median": round(float(np.percentile(arr, 50)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "max": round(float(np.max(arr)), 2),
        }
    else:
        obs_dist = {"min": None, "mean": None, "median": None, "p95": None, "max": None}

    status_dist = dict(Counter(a.identity_resolution_status for a in assets))

    return {
        "report_type": "physical_asset_grouping_report",
        "terminology_note": (
            "Candidate asset group reduction (total_tracks -> total_candidate_asset_groups) is NOT verified "
            "duplicate removal. Physical pole recall, duplicate asset rate, and deduplication accuracy require "
            "ground-truth identities (evaluated in Phase 4D)."
        ),
        "ground_truth_metrics": {
            "status": "not_evaluated",
            "physical_deduplication_accuracy_measured": False,
        },
        "summary": {
            "total_raw_detections": raw_detections_count,
            "total_finalized_tracks": total_tracks,
            "total_tracklets": retained_tracks,
            "total_candidate_asset_groups": len(assets),
            "resolved_asset_count": resolved_cnt,
            "unresolved_candidate_count": unresolved_cnt,
            "accepted_group_merges": accepted_group_merges,
            "rejected_group_merges": rejected_group_merges,
            "possible_duplicate_candidates": possible_dup_cnt,
            "hard_identity_conflicts": hard_identity_conflicts,
            "transitive_conflicts_prevented": transitive_conflicts_prevented,
            "cross_clip_associations_used": cross_clip_used,
            "single_observation_candidates_retained": single_obs_cnt,
            "assets_with_full_view_evidence": with_full,
            "assets_with_top_view_evidence": with_top,
            "assets_missing_required_observation_types": {
                "missing_full_view_evidence": missing_full,
                "missing_top_view_evidence": missing_top,
            },
            "unassigned_observations": unassigned_observations,
            "duplicate_observation_assignments": duplicate_observation_assignments,
            "processing_duration_s": round(processing_duration_s, 4),
        },
        "identity_resolution_distribution": status_dist,
        "observations_per_asset": obs_dist,
    }


def save_physical_asset_grouping_artifacts(
    grouping_result: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Persist `physical_asset_grouping_report.json` and `asset_grouping_decisions.jsonl`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rep_path = out / "physical_asset_grouping_report.json"
    rep_path.write_text(json.dumps(grouping_result["report"], indent=2, ensure_ascii=False), encoding="utf-8")

    dec_path = out / "asset_grouping_decisions.jsonl"
    with dec_path.open("w", encoding="utf-8") as fh:
        for row in grouping_result.get("grouping_decisions") or []:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    map_path = out / "track_and_observation_asset_map.json"
    map_payload = {
        "track_to_asset": {str(k): v for k, v in (grouping_result.get("track_to_asset") or {}).items()},
        "observation_to_asset": grouping_result.get("observation_to_asset") or {},
    }
    map_path.write_text(json.dumps(map_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "report_path": rep_path,
        "decisions_path": dec_path,
        "mapping_path": map_path,
    }


def associate_physical_assets(
    tracks: list[PoleTrack],
    include_unconfirmed: bool = True,
    cross_clip_max_gap_seconds: float | None = None,
    cross_clip_spatial_threshold_meters: float | None = None,
    tracklet_association_result: dict | None = None,
    grouping_config: dict[str, Any] | None = None,
) -> list[PhysicalPoleAsset]:
    """
    Backward-compatible entry point returning conflict-safe grouped `PhysicalPoleAsset` list.
    """
    _ = cross_clip_spatial_threshold_meters  # Drone GPS distance is never primary deduplication criterion
    cfg = grouping_config or resolve_asset_grouping_config(
        retain_unconfirmed=include_unconfirmed,
        cross_clip_max_gap_seconds=cross_clip_max_gap_seconds,
    )
    res = group_physical_pole_assets(
        tracks,
        config=cfg,
        tracklet_association_result=tracklet_association_result,
    )
    return res["assets"]
