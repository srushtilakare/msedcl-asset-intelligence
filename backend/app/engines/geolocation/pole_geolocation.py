"""Phase 5C: Strengthened detection-guided neighbouring SRT pole coordinate selection."""

from __future__ import annotations

import bisect
import math
import statistics
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from backend.app.core.config import settings
from backend.app.engines.geolocation.geo_utils import haversine_meters, is_valid_coordinate
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.view_selector import SelectedView


@dataclass
class GeolocationExtensionContext:
    """Optional geometric parameters for future ray-projection/triangulation extensions."""

    camera_intrinsics: dict[str, float] | None = None
    gimbal_pitch_deg: float | None = None
    gimbal_roll_deg: float | None = None
    gimbal_yaw_deg: float | None = None
    drone_yaw_deg: float | None = None
    terrain_elevation_m: float | None = None
    orthomosaic_path: str | None = None


class BaseGeometricGeolocationExtension(ABC):
    """Future extension hook for ray projection, multi-view triangulation, or orthomosaic refinement."""

    @abstractmethod
    def refine_location(
        self,
        asset: PhysicalPoleAsset,
        top_view: SelectedView,
        context: GeolocationExtensionContext,
    ) -> dict[str, Any] | None:
        """Return refined coordinates only when genuine calibration/orientation inputs are available."""


@dataclass
class GeolocationResult:
    """Structured pole-specific geolocation estimate with provenance and quality evidence."""

    asset_id: str
    latitude: float | None
    longitude: float | None
    coordinate_method: str
    coordinate_status: str  # estimated | requires_review | unavailable | verified (manual only)
    selected_frame_index: int
    selected_telemetry_index: int | None
    source_video: str
    source_srt: str | None
    gps_neighbourhood_size: int
    gps_repeat_count: int
    gps_cluster_size: int
    gps_dispersion_meters: float | None
    top_view_suitability: float
    coordinate_quality_score: float
    review_required: bool
    review_reason: str | None
    diagnostic_windows: dict[str, dict] = field(default_factory=dict)
    supporting_evidence: dict[str, Any] = field(default_factory=dict)
    coordinate_evidence_status: str = "estimated_requires_review"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _match_observation(asset: PhysicalPoleAsset | None, selected_view: SelectedView):
    if asset is None:
        return None
    for obs in asset.observations:
        if (
            obs.frame_index == selected_view.frame_index
            and str(obs.source_video) == str(selected_view.source_video)
        ):
            return obs
    for obs in asset.observations:
        if obs.frame_index == selected_view.frame_index:
            return obs
    return None


def _find_telemetry_index(
    telemetry_records: list[dict],
    selected_view: SelectedView,
    asset: PhysicalPoleAsset | None = None,
) -> int | None:
    """
    Locate the synchronized 0-based telemetry record index for the selected top-view frame.

    Prefers exact synchronized provenance (`matched_telemetry_index`, `global_subtitle_index`,
    `source_subtitle_index`) while respecting session and clip boundaries before falling back
    to timestamp lookup.
    """
    if not telemetry_records:
        return None

    obs = _match_observation(asset, selected_view)
    obs_tel = obs.telemetry if (obs is not None and isinstance(obs.telemetry, dict)) else {}
    obs_sess = (obs.session_id if obs is not None else None) or obs_tel.get("session_id")
    asset_sess = getattr(asset, "session_id", None) if asset is not None else None
    expected_sess = obs_sess or asset_sess

    # 1. Exact matched_telemetry_index (0-based internal index from synchronizer)
    matched_idx = obs_tel.get("matched_telemetry_index")
    if isinstance(matched_idx, int) and 0 <= matched_idx < len(telemetry_records):
        rec = telemetry_records[matched_idx]
        rec_sess = rec.get("session_id")
        if expected_sess is None or rec_sess is None or str(rec_sess) == str(expected_sess):
            return matched_idx

    # 2. Exact 1-based subtitle index matching (disambiguating source_srt when present)
    g_sub = obs_tel.get("global_subtitle_index")
    s_sub = obs_tel.get("source_subtitle_index")
    s_srt = obs_tel.get("source_srt") or obs_tel.get("source_srt_filename")
    if g_sub is not None:
        for idx, rec in enumerate(telemetry_records):
            if rec.get("global_subtitle_index") == g_sub:
                if expected_sess is None or rec.get("session_id") is None or str(rec.get("session_id")) == str(expected_sess):
                    return idx
    if s_sub is not None and s_srt:
        s_srt_name = Path(str(s_srt)).name.lower()
        for idx, rec in enumerate(telemetry_records):
            rec_sess = rec.get("session_id")
            if expected_sess is not None and rec_sess is not None and str(rec_sess) != str(expected_sess):
                continue
            rec_srt = rec.get("source_srt_filename") or rec.get("source_srt")
            if rec.get("source_subtitle_index") == s_sub and rec_srt:
                rec_srt_str = str(rec_srt)
                if Path(rec_srt_str).name.lower() == s_srt_name or rec_srt_str.endswith(str(s_srt)):
                    return idx

    # 2.5 Exact recording timestamp or source frame / FrameCnt mapping on matching session/clip
    obs_rec_ts = obs_tel.get("original_recording_timestamp") or obs_tel.get("recording_timestamp")
    obs_src_frame = obs.source_frame_index if obs is not None else selected_view.source_frame_index
    obs_src_vid = Path(str(selected_view.source_video)).name.lower() if selected_view.source_video else None
    if obs_rec_ts or obs_src_frame is not None:
        for idx, rec in enumerate(telemetry_records):
            rec_sess = rec.get("session_id")
            if expected_sess is not None and rec_sess is not None and str(rec_sess) != str(expected_sess):
                continue
            rec_vid = Path(str(rec["source_video"])).name.lower() if rec.get("source_video") else None
            if obs_src_vid and rec_vid and rec_vid != obs_src_vid:
                continue
            if obs_rec_ts and rec.get("original_recording_timestamp") == obs_rec_ts:
                return idx
            rec_sf = rec.get("source_frame_index")
            rec_fc = rec.get("frame_count")
            if obs_src_frame is not None and (
                rec_sf == obs_src_frame or rec_fc == int(obs_src_frame) + 1
            ):
                return idx

    # 3. Timestamp bisect fallback on global_start_ms (preferring matching session/video)
    target_ts = float(selected_view.timestamp_ms)
    starts = [float(r["global_start_ms"]) for r in telemetry_records]
    pos = bisect.bisect_right(starts, target_ts)
    candidates = range(max(0, pos - 4), min(len(telemetry_records), pos + 4))

    best_idx = None
    best_rank = (2, float("inf"))
    for idx in candidates:
        rec = telemetry_records[idx]
        rec_sess = rec.get("session_id")
        if expected_sess is not None and rec_sess is not None and str(rec_sess) != str(expected_sess):
            continue
        s_ms = float(rec["global_start_ms"])
        e_ms = float(rec["global_end_ms"])
        if s_ms <= target_ts <= e_ms:
            dist = abs(target_ts - 0.5 * (s_ms + e_ms))
        else:
            dist = min(abs(target_ts - s_ms), abs(target_ts - e_ms))
        same_vid = 0 if (selected_view.source_video and rec.get("source_video") == selected_view.source_video) else 1
        rank = (same_vid, dist)
        if rank < best_rank:
            best_rank = rank
            best_idx = idx

    if best_idx is not None and best_rank[1] <= max(500.0, settings.sync_tolerance_ms * 4.0):
        return best_idx
    return None


def _clip_key(rec: dict) -> tuple[Any, Any]:
    return (rec.get("source_clip_index"), rec.get("source_srt") or rec.get("source_srt_filename"))


def _is_clip_transition_valid(
    prev_rec: dict,
    next_rec: dict,
    *,
    allow_cross_clip: bool,
    max_clip_gap_ms: float,
    validated_clip_gaps_ms: dict[tuple[int, int], float] | None,
) -> tuple[bool, str | None]:
    if not allow_cross_clip:
        return False, "stopped_at_clip_boundary"

    c_a = prev_rec.get("source_clip_index")
    c_b = next_rec.get("source_clip_index")
    if validated_clip_gaps_ms is not None and c_a is not None and c_b is not None:
        key = (min(int(c_a), int(c_b)), max(int(c_a), int(c_b)))
        if key not in validated_clip_gaps_ms:
            return False, "stopped_at_unvalidated_clip_boundary"
        gap_ms = abs(float(validated_clip_gaps_ms[key]))
        if gap_ms > max_clip_gap_ms:
            return False, "stopped_at_excessive_recording_gap"
        return True, None

    # Timestamp-gap continuity check when explicit transition map isn't supplied
    a_s, a_e = float(prev_rec.get("global_start_ms", 0.0)), float(prev_rec.get("global_end_ms", 0.0))
    b_s, b_e = float(next_rec.get("global_start_ms", 0.0)), float(next_rec.get("global_end_ms", 0.0))
    if a_e <= b_s:
        gap = b_s - a_e
    elif b_e <= a_s:
        gap = a_s - b_e
    else:
        gap = 0.0
    if gap > max_clip_gap_ms:
        return False, "stopped_at_excessive_recording_gap"
    return True, None


def _extract_bounded_telemetry_window(
    records: list[dict],
    center_idx: int,
    half_window: int,
    *,
    allow_cross_clip: bool = True,
    max_clip_gap_ms: float = 5000.0,
    validated_clip_gaps_ms: dict[tuple[int, int], float] | None = None,
) -> dict[str, Any]:
    """Build boundary-aware telemetry index slice up to +/- `half_window` without padding."""
    center_rec = records[center_idx]
    center_sess = center_rec.get("session_id")

    restrictions: list[str] = []
    crossed_clip = False

    left_indices: list[int] = []
    prev_rec = center_rec
    for step in range(1, max(0, int(half_window)) + 1):
        idx = center_idx - step
        if idx < 0:
            restrictions.append("hit_sequence_start")
            break
        rec = records[idx]
        if center_sess is not None and rec.get("session_id") is not None and str(rec.get("session_id")) != str(center_sess):
            restrictions.append("stopped_at_session_boundary_left")
            break
        if _clip_key(rec) != _clip_key(prev_rec):
            ok, reason = _is_clip_transition_valid(
                prev_rec,
                rec,
                allow_cross_clip=allow_cross_clip,
                max_clip_gap_ms=max_clip_gap_ms,
                validated_clip_gaps_ms=validated_clip_gaps_ms,
            )
            if not ok:
                restrictions.append(f"{reason}_left")
                break
            crossed_clip = True
        left_indices.append(idx)
        prev_rec = rec

    right_indices: list[int] = []
    prev_rec = center_rec
    for step in range(1, max(0, int(half_window)) + 1):
        idx = center_idx + step
        if idx >= len(records):
            restrictions.append("hit_sequence_end")
            break
        rec = records[idx]
        if center_sess is not None and rec.get("session_id") is not None and str(rec.get("session_id")) != str(center_sess):
            restrictions.append("stopped_at_session_boundary_right")
            break
        if _clip_key(rec) != _clip_key(prev_rec):
            ok, reason = _is_clip_transition_valid(
                prev_rec,
                rec,
                allow_cross_clip=allow_cross_clip,
                max_clip_gap_ms=max_clip_gap_ms,
                validated_clip_gaps_ms=validated_clip_gaps_ms,
            )
            if not ok:
                restrictions.append(f"{reason}_right")
                break
            crossed_clip = True
        right_indices.append(idx)
        prev_rec = rec

    window_indices = list(reversed(left_indices)) + [center_idx] + right_indices
    return {
        "window_indices": window_indices,
        "left_entries_included": len(left_indices),
        "right_entries_included": len(right_indices),
        "actual_window_size": len(window_indices),
        "expected_max_window_size": 2 * max(0, int(half_window)) + 1,
        "crossed_validated_clip_boundary": crossed_clip,
        "boundary_restrictions": restrictions,
    }


def _coord_pair_key(lat: float, lon: float) -> tuple[float, float]:
    # Preserve original precision cleanly up to 8 decimal places (~1 mm) without merging distinct GPS points
    return (round(float(lat), 8), round(float(lon), 8))


def _analyze_gps_window(
    records: list[dict],
    center_idx: int,
    half_window: int,
    cluster_radius_meters: float,
    *,
    jump_threshold_meters: float | None = None,
    ambiguity_margin: float | None = None,
    allow_cross_clip: bool = True,
    max_clip_gap_ms: float = 5000.0,
    validated_clip_gaps_ms: dict[tuple[int, int], float] | None = None,
) -> dict[str, Any]:
    """Analyze paired GPS repetition, spatial consistency, and ambiguity inside a bounded SRT window."""
    jump_thresh_m = (
        float(jump_threshold_meters)
        if jump_threshold_meters is not None
        else float(settings.gps_jump_threshold_meters)
    )
    ambig_margin = (
        float(ambiguity_margin)
        if ambiguity_margin is not None
        else float(settings.gps_competing_ambiguity_margin)
    )

    win_meta = _extract_bounded_telemetry_window(
        records,
        center_idx,
        half_window,
        allow_cross_clip=allow_cross_clip,
        max_clip_gap_ms=max_clip_gap_ms,
        validated_clip_gaps_ms=validated_clip_gaps_ms,
    )
    window_indices: list[int] = win_meta["window_indices"]
    total_window_entries = len(window_indices)

    # Paired (lat, lon) validation ONLY — never validate or count lat and lon independently
    valid_points: list[tuple[int, float, float, int]] = []
    invalid_or_missing_count = 0
    for idx in window_indices:
        rec = records[idx]
        lat = rec.get("latitude")
        lon = rec.get("longitude")
        try:
            f_lat = float(lat) if lat is not None and not isinstance(lat, bool) else None
            f_lon = float(lon) if lon is not None and not isinstance(lon, bool) else None
        except (TypeError, ValueError):
            f_lat, f_lon = None, None
        if is_valid_coordinate(f_lat, f_lon):
            valid_points.append((idx, float(f_lat), float(f_lon), abs(idx - center_idx)))
        else:
            invalid_or_missing_count += 1

    center_rec = records[center_idx]
    c_lat_raw = center_rec.get("latitude")
    c_lon_raw = center_rec.get("longitude")
    try:
        c_lat = float(c_lat_raw) if c_lat_raw is not None and not isinstance(c_lat_raw, bool) else None
        c_lon = float(c_lon_raw) if c_lon_raw is not None and not isinstance(c_lon_raw, bool) else None
    except (TypeError, ValueError):
        c_lat, c_lon = None, None
    center_ok = is_valid_coordinate(c_lat, c_lon)
    selected_entry_pair = [float(c_lat), float(c_lon)] if center_ok else None

    if not valid_points:
        return {
            "window_half_size": half_window,
            **win_meta,
            "entries_inspected": total_window_entries,
            "total_window_entries": total_window_entries,
            "valid_gps_count": 0,
            "invalid_or_missing_count": invalid_or_missing_count,
            "unique_coordinate_pairs": 0,
            "representative_lat": None,
            "representative_lon": None,
            "selected_entry_coordinate": selected_entry_pair,
            "dominant_coordinate_pair": None,
            "dominant_matches_selected_entry": False,
            "selected_medoid_telemetry_index": None,
            "selected_source_telemetry_index": None,
            "selected_source_subtitle_index": None,
            "repeat_count": 0,
            "exact_pair_count_of_selected": 0,
            "dominant_support_ratio_valid": 0.0,
            "dominant_support_ratio_window": 0.0,
            "dominant_support_denominators": {"valid_entries": 0, "total_window_entries": total_window_entries},
            "dominant_min_temporal_distance_entries": None,
            "dominant_mean_temporal_distance_entries": None,
            "cluster_size": 0,
            "cluster_dispersion_meters": None,
            "dispersion_meters": None,
            "max_consecutive_step_meters": None,
            "mean_consecutive_step_meters": None,
            "path_span_meters": None,
            "competing_cluster_count": 0,
            "competing_candidates": [],
            "spatial_pattern": "insufficient_valid_telemetry",
            "window_selection_method": "none",
            "is_ambiguous": False,
            "ambiguity_reasons": [],
            "center_match_available": False,
            "supporting_telemetry_indices": [],
        }

    # Exact paired coordinate counts & temporal distance stats
    pair_groups: dict[tuple[float, float], list[tuple[int, float, float, int]]] = {}
    for pt in valid_points:
        key = _coord_pair_key(pt[1], pt[2])
        pair_groups.setdefault(key, []).append(pt)

    ranked_pairs = sorted(
        pair_groups.items(),
        key=lambda kv: (
            len(kv[1]),
            -min(p[3] for p in kv[1]),
            -statistics.mean(p[3] for p in kv[1]),
        ),
        reverse=True,
    )

    dom_key, dom_members = ranked_pairs[0]
    max_repeat_count = len(dom_members)
    dom_lat, dom_lon = float(dom_members[0][1]), float(dom_members[0][2])
    dom_min_td = min(p[3] for p in dom_members)
    dom_mean_td = statistics.mean(p[3] for p in dom_members)

    sel_pair_count = (
        len(pair_groups.get(_coord_pair_key(c_lat, c_lon), [])) if center_ok and c_lat is not None and c_lon is not None else 0
    )
    dom_matches_sel = bool(
        center_ok and c_lat is not None and c_lon is not None and _coord_pair_key(c_lat, c_lon) == dom_key
    )

    # Consecutive step distances & total path span
    step_dists: list[float] = []
    for p_prev, p_next in zip(valid_points, valid_points[1:]):
        step_dists.append(haversine_meters(p_prev[1], p_prev[2], p_next[1], p_next[2]))
    max_step_m = max(step_dists) if step_dists else 0.0
    mean_step_m = statistics.mean(step_dists) if step_dists else 0.0
    path_span_m = (
        haversine_meters(valid_points[0][1], valid_points[0][2], valid_points[-1][1], valid_points[-1][2])
        if len(valid_points) >= 2
        else 0.0
    )

    # Spatial clusters around each unique coordinate point within cluster_radius_meters
    clusters: list[list[tuple[int, float, float, int]]] = []
    for pt in valid_points:
        _, lat_a, lon_a, _ = pt
        members = [
            other
            for other in valid_points
            if haversine_meters(lat_a, lon_a, other[1], other[2]) <= cluster_radius_meters
        ]
        clusters.append(members)

    best_cluster = max(
        clusters,
        key=lambda cl: (
            len(cl),
            -sum(item[3] for item in cl) / len(cl),
        ),
    )

    # Observed medoid of best cluster
    medoid = min(
        best_cluster,
        key=lambda cand: (
            sum(haversine_meters(cand[1], cand[2], o[1], o[2]) for o in best_cluster),
            cand[3],
        ),
    )

    # Count distinct spatial clusters separated by > cluster_radius_meters
    distinct_clusters: list[list[tuple[int, float, float, int]]] = []
    used_indices: set[int] = set()
    for cl in sorted(clusters, key=lambda c: len(c), reverse=True):
        cl_ids = {m[0] for m in cl}
        if cl_ids & used_indices:
            continue
        distinct_clusters.append(cl)
        used_indices.update(cl_ids)

    all_distances_m = [haversine_meters(medoid[1], medoid[2], o[1], o[2]) for o in valid_points]
    cluster_distances_m = [haversine_meters(medoid[1], medoid[2], o[1], o[2]) for o in best_cluster]
    dispersion_m = max(all_distances_m) if all_distances_m else 0.0
    cluster_dispersion_m = max(cluster_distances_m) if cluster_distances_m else 0.0

    # Movement & spatial pattern classification
    cumulative_path_m = sum(step_dists)
    is_monotonic_continuous_motion = (
        max_repeat_count < 2
        and len(step_dists) >= 2
        and max_step_m < jump_thresh_m
        and cumulative_path_m > cluster_radius_meters * 1.5
        and (path_span_m / max(1e-6, cumulative_path_m)) >= 0.70
    )
    second_cluster_size = len(distinct_clusters[1]) if len(distinct_clusters) >= 2 else 0
    competing_clusters_close = (
        (not is_monotonic_continuous_motion)
        and len(distinct_clusters) >= 2
        and second_cluster_size >= 2
        and (second_cluster_size / max(1, len(best_cluster))) >= (1.0 - ambig_margin)
    )
    if len(valid_points) < 2:
        spatial_pattern = "insufficient_valid_telemetry"
    elif max_step_m >= jump_thresh_m:
        spatial_pattern = "abrupt_coordinate_jump"
    elif is_monotonic_continuous_motion:
        spatial_pattern = "continuous_drone_movement"
    elif competing_clusters_close:
        spatial_pattern = "multiple_competing_coordinate_clusters"
    elif max_repeat_count >= 2 and dispersion_m <= cluster_radius_meters:
        spatial_pattern = "exact_repeated_coordinate_support"
    elif len(best_cluster) >= 2 and cluster_dispersion_m <= cluster_radius_meters and dispersion_m <= cluster_radius_meters * 1.5:
        spatial_pattern = "spatially_close_coordinate_support"
    elif dispersion_m > cluster_radius_meters:
        spatial_pattern = "continuous_drone_movement"
    else:
        spatial_pattern = "spatially_close_coordinate_support"

    # Competing pair ambiguity check (two distinct pairs separated > cluster_radius_meters or close count)
    ambiguity_reasons: list[str] = []
    if competing_clusters_close:
        ambiguity_reasons.append(
            f"Competing spatial coordinate clusters ({len(best_cluster)} vs {second_cluster_size} entries)."
        )

    runner_up_pair_info = ranked_pairs[1] if len(ranked_pairs) >= 2 else None
    if runner_up_pair_info is not None and max_repeat_count >= 1:
        r_key, r_members = runner_up_pair_info
        r_count = len(r_members)
        r_dist_m = haversine_meters(dom_lat, dom_lon, r_members[0][1], r_members[0][2])
        if r_count >= 2 and r_dist_m > cluster_radius_meters and (r_count / max_repeat_count) >= (1.0 - ambig_margin):
            ambiguity_reasons.append(
                f"Competing repeated coordinate pairs {dom_key} ({max_repeat_count}) vs {r_key} ({r_count}) separated by {r_dist_m:.2f}m."
            )

    # Check discrepancy between dominant pair and center entry
    center_to_dom_dist_m = (
        haversine_meters(c_lat, c_lon, dom_lat, dom_lon)
        if center_ok and c_lat is not None and c_lon is not None
        else None
    )
    if (
        not dom_matches_sel
        and center_to_dom_dist_m is not None
        and center_to_dom_dist_m > cluster_radius_meters
        and (dom_min_td > 1 or max_step_m >= jump_thresh_m)
    ):
        ambiguity_reasons.append(
            f"Dominant window coordinate differs from selected frame GPS by {center_to_dom_dist_m:.2f}m."
        )

    # Do not blindly assign a distant dominant mode across an abrupt movement/jump when anchor is valid
    dom_diverges_across_jump = (
        center_ok
        and c_lat is not None
        and c_lon is not None
        and center_to_dom_dist_m is not None
        and center_to_dom_dist_m > jump_thresh_m
    )

    if dom_diverges_across_jump:
        anchor_local = [
            p
            for p in valid_points
            if haversine_meters(float(c_lat), float(c_lon), p[1], p[2]) <= cluster_radius_meters
        ]
        if len(anchor_local) >= 2:
            # Prefer repeated pair or anchor-closest entry inside anchor's local cluster
            local_pair_counts = Counter((round(p[1], 8), round(p[2], 8)) for p in anchor_local)
            top_local_key, top_local_cnt = local_pair_counts.most_common(1)[0]
            if top_local_cnt >= 2:
                local_matches = [
                    p for p in anchor_local if (round(p[1], 8), round(p[2], 8)) == top_local_key
                ]
                chosen_local = min(local_matches, key=lambda p: p[3])
            else:
                chosen_local = min(anchor_local, key=lambda p: p[3])
            rep_idx, rep_lat, rep_lon = chosen_local[0], float(chosen_local[1]), float(chosen_local[2])
            win_sel_method = "anchor_consistent_cluster"
            support_indices = [p[0] for p in anchor_local]
        else:
            rep_idx, rep_lat, rep_lon = center_idx, float(c_lat), float(c_lon)
            win_sel_method = "anchor_consistent_fallback"
            support_indices = [center_idx]
    elif max_repeat_count >= 2 and (not ambiguity_reasons or len(dom_members) >= 2):
        dom_rep_pt = min(dom_members, key=lambda p: p[3])
        rep_idx, rep_lat, rep_lon = dom_rep_pt[0], float(dom_rep_pt[1]), float(dom_rep_pt[2])
        win_sel_method = "dominant_repeated_pair"
        support_indices = [p[0] for p in dom_members]
    elif len(best_cluster) >= 2:
        rep_idx, rep_lat, rep_lon = medoid[0], float(medoid[1]), float(medoid[2])
        win_sel_method = "spatial_cluster_medoid"
        support_indices = [p[0] for p in best_cluster]
    elif center_ok and c_lat is not None and c_lon is not None:
        rep_idx, rep_lat, rep_lon = center_idx, float(c_lat), float(c_lon)
        win_sel_method = "single_entry_fallback"
        support_indices = [center_idx]
    else:
        rep_idx, rep_lat, rep_lon = medoid[0], float(medoid[1]), float(medoid[2])
        win_sel_method = "single_entry_fallback"
        support_indices = [medoid[0]]

    # Refine dispersion & step metrics if center differed unexpectedly
    if center_to_dom_dist_m is not None and center_to_dom_dist_m > cluster_radius_meters and spatial_pattern == "abrupt_coordinate_jump":
        if not ambiguity_reasons:
            ambiguity_reasons.append(f"Abrupt coordinate jump detected (max step {max_step_m:.2f}m).")

    competing_candidates = [
        {
            "latitude": float(members[0][1]),
            "longitude": float(members[0][2]),
            "exact_repeat_count": len(members),
            "support_ratio_valid": round(len(members) / len(valid_points), 4),
            "min_temporal_distance_entries": min(p[3] for p in members),
            "mean_temporal_distance_entries": round(statistics.mean(p[3] for p in members), 2),
            "distance_from_center_entry_m": (
                round(haversine_meters(c_lat, c_lon, members[0][1], members[0][2]), 3)
                if center_ok and c_lat is not None and c_lon is not None
                else None
            ),
        }
        for _, members in ranked_pairs[:5]
    ]

    rep_rec = records[rep_idx]
    return {
        "window_half_size": half_window,
        **win_meta,
        "entries_inspected": total_window_entries,
        "total_window_entries": total_window_entries,
        "valid_gps_count": len(valid_points),
        "invalid_or_missing_count": invalid_or_missing_count,
        "unique_coordinate_pairs": len(ranked_pairs),
        "representative_lat": rep_lat,
        "representative_lon": rep_lon,
        "selected_medoid_telemetry_index": medoid[0],
        "selected_source_telemetry_index": rep_idx,
        "selected_source_subtitle_index": rep_rec.get("source_subtitle_index"),
        "selected_source_global_subtitle_index": rep_rec.get("global_subtitle_index"),
        "selected_entry_coordinate": selected_entry_pair,
        "dominant_coordinate_pair": [dom_lat, dom_lon],
        "dominant_matches_selected_entry": dom_matches_sel,
        "repeat_count": max_repeat_count,
        "exact_pair_count_of_selected": sel_pair_count,
        "dominant_support_ratio_valid": round(max_repeat_count / len(valid_points), 4),
        "dominant_support_ratio_window": round(max_repeat_count / max(1, total_window_entries), 4),
        "dominant_support_denominators": {
            "valid_entries": len(valid_points),
            "total_window_entries": total_window_entries,
        },
        "dominant_min_temporal_distance_entries": dom_min_td,
        "dominant_mean_temporal_distance_entries": round(dom_mean_td, 2),
        "cluster_size": len(best_cluster),
        "cluster_dispersion_meters": round(cluster_dispersion_m, 3),
        "dispersion_meters": round(dispersion_m, 3),
        "max_consecutive_step_meters": round(max_step_m, 3),
        "mean_consecutive_step_meters": round(mean_step_m, 3),
        "path_span_meters": round(path_span_m, 3),
        "competing_cluster_count": len(distinct_clusters),
        "competing_candidates": competing_candidates,
        "spatial_pattern": spatial_pattern,
        "window_selection_method": win_sel_method,
        "is_ambiguous": bool(ambiguity_reasons),
        "ambiguity_reasons": ambiguity_reasons,
        "center_match_available": center_ok,
        "supporting_telemetry_indices": support_indices,
    }


def _build_asset_provenance(
    asset: PhysicalPoleAsset,
    top_view: SelectedView,
    center_idx: int | None,
    center_rec: dict | None,
    primary: dict[str, Any] | None,
) -> dict[str, Any]:
    obs = _match_observation(asset, top_view)
    obs_tel = obs.telemetry if (obs is not None and isinstance(obs.telemetry, dict)) else {}
    tv_ev = top_view.evidence if isinstance(top_view.evidence, dict) else {}

    rec = center_rec or {}
    return {
        "physical_asset_id": asset.asset_id,
        "internal_asset_id": asset.internal_asset_id,
        "supporting_track_ids": list(asset.supporting_track_ids),
        "selected_observation_frame_index": top_view.frame_index,
        "selected_source_frame_index": top_view.source_frame_index,
        "session_id": (obs.session_id if obs is not None else None) or asset.session_id,
        "source_video_filename": rec.get("source_video_filename") or str(top_view.source_video),
        "source_srt_filename": rec.get("source_srt_filename") or rec.get("source_srt") or obs_tel.get("source_srt"),
        "original_recording_timestamp": rec.get("original_recording_timestamp") or obs_tel.get("original_recording_timestamp"),
        "master_playback_timestamp": top_view.playback_timestamp,
        "matched_telemetry_index": center_idx,
        "source_subtitle_index": rec.get("source_subtitle_index") or obs_tel.get("source_subtitle_index"),
        "global_subtitle_index": rec.get("global_subtitle_index") or obs_tel.get("global_subtitle_index"),
        "sync_matching_method": rec.get("matching_method") or obs_tel.get("matching_method"),
        "sync_match_status": rec.get("telemetry_match_status") or obs_tel.get("telemetry_match_status"),
        "sync_timestamp_difference_ms": rec.get("timestamp_difference_ms") if rec.get("timestamp_difference_ms") is not None else obs_tel.get("timestamp_difference_ms"),
        "viewpoint_evidence_level": tv_ev.get("viewpoint_evidence_level"),
        "original_frame_alignment_score": tv_ev.get("center_proximity"),
        "camera_orientation": rec.get("camera_orientation") or obs_tel.get("camera_orientation"),
        "original_entry_latitude": rec.get("latitude"),
        "original_entry_longitude": rec.get("longitude"),
        # Retained internally strictly for reference; NEVER used as physical pole altitude
        "drone_telemetry_preserved": {
            "relative_altitude": rec.get("relative_altitude") if rec.get("relative_altitude") is not None else obs_tel.get("relative_altitude"),
            "absolute_altitude": rec.get("absolute_altitude") if rec.get("absolute_altitude") is not None else obs_tel.get("absolute_altitude"),
            "focal_length": rec.get("focal_length") if rec.get("focal_length") is not None else obs_tel.get("focal_length"),
            "pole_altitude_note": "drone_altitude_is_aircraft_agl_or_msl_never_pole_height_or_pole_altitude",
        },
        "selected_coordinate_source_telemetry_index": (
            primary.get("selected_source_telemetry_index") if primary is not None else None
        ),
    }


def _extract_valid_direct_coord(
    obs_tel: dict[str, Any] | None,
    center_rec: dict[str, Any] | None,
) -> tuple[float, float, str] | None:
    """Extract a valid directly matched telemetry coordinate when synchronization is valid."""
    if obs_tel and str(obs_tel.get("telemetry_match_status") or "") != "unmatched":
        olat, olon = obs_tel.get("latitude"), obs_tel.get("longitude")
        if is_valid_coordinate(olat, olon):
            return float(olat), float(olon), "observation_telemetry_direct"
    if center_rec:
        clat, clon = center_rec.get("latitude"), center_rec.get("longitude")
        if is_valid_coordinate(clat, clon):
            return float(clat), float(clon), "matched_telemetry_direct"
    return None


def _proxy_selected_view_from_obs(obs: Any, top_view: SelectedView) -> SelectedView:
    """Create a proxy SelectedView referencing an alternate observation of the same asset."""
    return SelectedView(
        view_type="top_view",
        frame_index=int(obs.frame_index),
        source_frame_index=int(obs.source_frame_index),
        timestamp_ms=float(obs.timestamp_ms),
        playback_timestamp=str(obs.playback_timestamp),
        source_video=str(obs.source_video),
        bounding_box=list(obs.bounding_box),
        detection_confidence=float(obs.detection_confidence),
        suitability_score=float(getattr(top_view, "suitability_score", 0.3)),
        selection_method="alternate_observation_fallback",
        image_path=obs.crop_path,
        evidence=dict(getattr(top_view, "evidence", {}) or {}),
        requires_review=True,
        review_reason=getattr(top_view, "review_reason", None),
        is_valid_top_view=bool(getattr(top_view, "is_valid_top_view", False)),
    )


def estimate_pole_geolocation(
    asset: PhysicalPoleAsset,
    top_view: SelectedView,
    telemetry_records: list[dict],
    frame_pole_counts: dict[int, int] | None = None,
    neighbourhood_size: int | None = None,
    diagnostic_windows: list[int] | None = None,
    cluster_radius_meters: float | None = None,
    max_dispersion_meters: float | None = None,
    geometric_extension: BaseGeometricGeolocationExtension | None = None,
    extension_context: GeolocationExtensionContext | None = None,
    *,
    jump_threshold_meters: float | None = None,
    ambiguity_margin: float | None = None,
    allow_cross_clip_window: bool | None = None,
    cross_clip_max_gap_seconds: float | None = None,
    validated_clip_gaps_ms: dict[tuple[int, int], float] | None = None,
) -> GeolocationResult:
    """
    Estimate pole-specific coordinates using detection-guided neighbouring GPS consistency.

    Extracts boundary-safe telemetry windows around synchronized observations, evaluates
    paired coordinate repetition and spatial consistency, applies controlled same-asset and
    alternative-window fallbacks when primary telemetry is sparse/missing, and separates
    coordinate availability from coordinate reliability (never discarding usable valid
    drone coordinates solely due to missing camera orientation or heuristic top-view fallback).
    """
    n_size = int(neighbourhood_size if neighbourhood_size is not None else settings.gps_neighbourhood_frames)
    diag_wins = list(diagnostic_windows if diagnostic_windows is not None else settings.gps_diagnostic_windows)
    radius_m = float(cluster_radius_meters if cluster_radius_meters is not None else settings.gps_cluster_radius_meters)
    max_disp_m = float(max_dispersion_meters if max_dispersion_meters is not None else settings.gps_max_dispersion_meters)
    jump_m = float(jump_threshold_meters if jump_threshold_meters is not None else settings.gps_jump_threshold_meters)
    ambig_m = float(ambiguity_margin if ambiguity_margin is not None else settings.gps_competing_ambiguity_margin)
    cross_clip_ok = bool(
        allow_cross_clip_window if allow_cross_clip_window is not None else settings.gps_allow_cross_clip_window
    )
    max_gap_ms = (
        float(cross_clip_max_gap_seconds if cross_clip_max_gap_seconds is not None else settings.gps_cross_clip_max_gap_seconds)
        * 1000.0
    )

    active_view = top_view
    center_idx = _find_telemetry_index(telemetry_records, active_view, asset=asset)
    center_rec = telemetry_records[center_idx] if center_idx is not None else None

    obs = _match_observation(asset, active_view)
    obs_tel = obs.telemetry if (obs is not None and isinstance(obs.telemetry, dict)) else {}
    obs_sync_status = obs_tel.get("telemetry_match_status")
    tv_ev = top_view.evidence if isinstance(top_view.evidence, dict) else {}
    vp_level = str(tv_ev.get("viewpoint_evidence_level") or ("likely_overhead" if getattr(top_view, "is_valid_top_view", True) else "full_or_side_view"))
    valid_top = bool(getattr(top_view, "is_valid_top_view", True))

    fallback_used = False
    fallback_reasons: list[str] = []
    fallback_source: str | None = None
    observed_invalid_coords = False

    def _run_window(c_idx: int, half_w: int) -> dict[str, Any]:
        return _analyze_gps_window(
            telemetry_records,
            c_idx,
            half_w,
            radius_m,
            jump_threshold_meters=jump_m,
            ambiguity_margin=ambig_m,
            allow_cross_clip=cross_clip_ok,
            max_clip_gap_ms=max_gap_ms,
            validated_clip_gaps_ms=validated_clip_gaps_ms,
        )

    primary: dict[str, Any] | None = None
    diagnostics: dict[str, dict] = {}

    if center_idx is not None and obs_sync_status != "unmatched":
        primary = _run_window(center_idx, n_size)
        if primary.get("invalid_or_missing_count", 0) > 0:
            observed_invalid_coords = True
        for w in diag_wins:
            diagnostics[f"window_{int(w)}"] = _run_window(center_idx, int(w))

    # Step F1/F2: Inspect other eligible/available observations of the SAME physical pole if primary lacks valid coords
    primary_has_coords = (
        primary is not None
        and primary.get("representative_lat") is not None
        and primary.get("representative_lon") is not None
        and is_valid_coordinate(primary["representative_lat"], primary["representative_lon"])
    )

    if not primary_has_coords and getattr(asset, "observations", None):
        other_obs = [
            o
            for o in asset.observations
            if obs is None or (o.frame_index != obs.frame_index or str(o.source_video) != str(obs.source_video))
        ]

        def _alt_obs_rank(o: Any) -> tuple:
            o_tel = o.telemetry if isinstance(o.telemetry, dict) else {}
            unmatched = 1 if str(o_tel.get("telemetry_match_status") or "") == "unmatched" else 0
            has_coords = 0 if is_valid_coordinate(o_tel.get("latitude"), o_tel.get("longitude")) else 1
            bw = max(1.0, float(o.bounding_box[2]) - float(o.bounding_box[0])) if len(o.bounding_box) == 4 else 1.0
            bh = max(1.0, float(o.bounding_box[3]) - float(o.bounding_box[1])) if len(o.bounding_box) == 4 else 1.0
            aspect = bh / bw
            non_compact = 0 if aspect <= 1.65 else 1
            tdiff = abs(float(o.timestamp_ms) - float(top_view.timestamp_ms))
            return (unmatched, has_coords, non_compact, tdiff, int(o.frame_index))

        for alt_o in sorted(other_obs, key=_alt_obs_rank):
            alt_tel = alt_o.telemetry if isinstance(alt_o.telemetry, dict) else {}
            if str(alt_tel.get("telemetry_match_status") or "") == "unmatched":
                continue
            alt_view = _proxy_selected_view_from_obs(alt_o, top_view)
            alt_idx = _find_telemetry_index(telemetry_records, alt_view, asset=asset)
            if alt_idx is not None:
                alt_prim = _run_window(alt_idx, n_size)
                if alt_prim.get("invalid_or_missing_count", 0) > 0:
                    observed_invalid_coords = True
                if (
                    alt_prim.get("representative_lat") is not None
                    and alt_prim.get("representative_lon") is not None
                    and is_valid_coordinate(alt_prim["representative_lat"], alt_prim["representative_lon"])
                ):
                    active_view = alt_view
                    obs = alt_o
                    obs_tel = alt_tel
                    obs_sync_status = obs_tel.get("telemetry_match_status")
                    center_idx = alt_idx
                    center_rec = telemetry_records[center_idx]
                    primary = alt_prim
                    primary_has_coords = True
                    fallback_used = True
                    fallback_source = "alternate_asset_observation_window"
                    fallback_reasons.append(
                        f"Primary frame {top_view.frame_index} lacked valid neighbouring GPS; "
                        f"used synchronized observation frame {alt_o.frame_index} of {asset.asset_id} requiring review."
                    )
                    diagnostics = {f"window_{int(w)}": _run_window(center_idx, int(w)) for w in diag_wins}
                    break

    # Step F4/F5: Inspect controlled alternative windows [5, 15, 30, 60] safely when primary ±N lacks valid GPS
    if not primary_has_coords and center_idx is not None and obs_sync_status != "unmatched":
        alt_window_sizes = sorted({int(w) for w in (diag_wins or [5, 15, 30, 60]) if int(w) > 0 and int(w) != n_size})
        for w in alt_window_sizes:
            cand_win = diagnostics.get(f"window_{w}") or _run_window(center_idx, w)
            cand_lat, cand_lon = cand_win.get("representative_lat"), cand_win.get("representative_lon")
            if not is_valid_coordinate(cand_lat, cand_lon):
                continue
            # Safety guard against pulling coordinates from an unrelated distant pole interval
            step_m = float(cand_win.get("max_consecutive_step_meters") or 0.0)
            span_m = float(cand_win.get("path_span_meters") or 0.0)
            max_safe_span = max(max_disp_m * 3.0, jump_m * 2.0)
            if step_m >= jump_m or span_m > max_safe_span:
                continue
            primary = cand_win
            primary_has_coords = True
            fallback_used = True
            fallback_source = f"alternative_window_{w}"
            fallback_reasons.append(
                f"Primary +-{n_size} telemetry window lacked valid GPS; used bounded +-{w} window fallback requiring review."
            )
            break

    # Step F6: Direct synchronized telemetry coordinate fallback (if window helpers still had no coord)
    direct_coord = None
    if not primary_has_coords:
        direct_coord = _extract_valid_direct_coord(obs_tel, center_rec)
        if direct_coord is not None:
            dlat, dlon, dsrc = direct_coord
            fallback_used = True
            fallback_source = dsrc
            fallback_reasons.append(
                "Only a valid directly matched telemetry entry was available without neighbouring support; requires review."
            )
            if primary is None:
                primary = {
                    "window_size_requested": n_size,
                    "actual_window_size": 1,
                    "window_indices": [center_idx] if center_idx is not None else [],
                    "window_selection_method": "direct_entry_fallback",
                    "entries_inspected": 1,
                    "valid_gps_count": 1,
                    "invalid_or_missing_count": 0,
                    "center_entry_has_valid_gps": True,
                    "center_to_representative_distance_m": 0.0,
                    "representative_lat": dlat,
                    "representative_lon": dlon,
                    "selected_source_telemetry_index": center_idx,
                    "repeat_count": 1,
                    "repetition_ratio": 1.0,
                    "unique_pair_count": 1,
                    "cluster_size": 1,
                    "dispersion_meters": 0.0,
                    "path_span_meters": 0.0,
                    "max_consecutive_step_meters": 0.0,
                    "spatial_pattern": "direct_entry_only",
                    "ambiguity_reasons": [],
                    "competing_candidates": [],
                    "crossed_validated_clip_boundary": False,
                    "boundary_restrictions": [],
                }
            else:
                primary["representative_lat"] = dlat
                primary["representative_lon"] = dlon
                primary["window_selection_method"] = "direct_entry_fallback"
                primary["selected_source_telemetry_index"] = center_idx
                primary["repeat_count"] = max(1, int(primary.get("repeat_count") or 1))
                primary["cluster_size"] = max(1, int(primary.get("cluster_size") or 1))
            primary_has_coords = True

    provenance_base = _build_asset_provenance(asset, active_view, center_idx, center_rec, primary)

    # Check if genuinely no valid synchronized coordinate exists anywhere for this asset
    if center_idx is None and not primary_has_coords:
        return GeolocationResult(
            asset_id=asset.asset_id,
            latitude=None,
            longitude=None,
            coordinate_method="neighbouring_gps_consistency",
            coordinate_status="unavailable",
            coordinate_evidence_status="missing_telemetry",
            selected_frame_index=active_view.frame_index,
            selected_telemetry_index=None,
            source_video=active_view.source_video,
            source_srt=None,
            gps_neighbourhood_size=n_size,
            gps_repeat_count=0,
            gps_cluster_size=0,
            gps_dispersion_meters=None,
            top_view_suitability=top_view.suitability_score,
            coordinate_quality_score=0.0,
            review_required=True,
            review_reason=(
                "Synchronized telemetry entry unavailable across asset observations."
                if valid_top
                else "No suitable overhead top-view observation and synchronized telemetry unavailable across asset observations."
            ),
            supporting_evidence={
                "valid_top_view": valid_top,
                "viewpoint_evidence_level": vp_level,
                "provenance": provenance_base,
                "coordinate_evidence_status": "missing_telemetry",
            },
        )

    source_srt = (center_rec.get("source_srt") or center_rec.get("source_srt_filename")) if center_rec else None
    provenance_full = _build_asset_provenance(asset, active_view, center_idx, center_rec, primary)

    # Check explicitly unmatched observation sync when no fallback observation provided valid telemetry
    if obs_sync_status == "unmatched" and not primary_has_coords:
        return GeolocationResult(
            asset_id=asset.asset_id,
            latitude=None,
            longitude=None,
            coordinate_method="neighbouring_gps_consistency",
            coordinate_status="unavailable",
            coordinate_evidence_status="missing_telemetry",
            selected_frame_index=active_view.frame_index,
            selected_telemetry_index=center_idx,
            source_video=active_view.source_video,
            source_srt=source_srt,
            gps_neighbourhood_size=n_size,
            gps_repeat_count=primary["repeat_count"] if primary else 0,
            gps_cluster_size=primary["cluster_size"] if primary else 0,
            gps_dispersion_meters=primary["dispersion_meters"] if primary else None,
            top_view_suitability=top_view.suitability_score,
            coordinate_quality_score=0.0,
            review_required=True,
            review_reason="Top-view observation telemetry synchronization is marked unmatched and no alternate observation has valid telemetry.",
            diagnostic_windows=diagnostics,
            supporting_evidence={
                "primary_window": primary,
                "valid_top_view": valid_top,
                "viewpoint_evidence_level": vp_level,
                "provenance": provenance_full,
                "coordinate_evidence_status": "missing_telemetry",
            },
        )

    assert primary is not None
    lat = primary["representative_lat"]
    lon = primary["representative_lon"]
    if lat is None or lon is None or not is_valid_coordinate(lat, lon):
        ev_status = "invalid_coordinate" if (observed_invalid_coords or primary["invalid_or_missing_count"] > 0) else "missing_telemetry"
        return GeolocationResult(
            asset_id=asset.asset_id,
            latitude=None,
            longitude=None,
            coordinate_method="neighbouring_gps_consistency",
            coordinate_status="unavailable",
            coordinate_evidence_status=ev_status,
            selected_frame_index=active_view.frame_index,
            selected_telemetry_index=center_idx,
            source_video=active_view.source_video,
            source_srt=source_srt,
            gps_neighbourhood_size=n_size,
            gps_repeat_count=0,
            gps_cluster_size=0,
            gps_dispersion_meters=None,
            top_view_suitability=top_view.suitability_score,
            coordinate_quality_score=0.0,
            review_required=True,
            review_reason=(
                "GPS coordinates in telemetry window were invalid and no fallback coordinate succeeded."
                if ev_status == "invalid_coordinate"
                else "No valid paired GPS coordinates in neighbouring telemetry window or same-asset fallbacks."
            ),
            diagnostic_windows=diagnostics,
            supporting_evidence={
                "primary_window": primary,
                "valid_top_view": valid_top,
                "viewpoint_evidence_level": vp_level,
                "provenance": provenance_full,
                "coordinate_evidence_status": ev_status,
            },
        )

    method = "neighbouring_gps_consistency"
    if geometric_extension is not None and extension_context is not None:
        refined = geometric_extension.refine_location(asset, top_view, extension_context)
        if refined and is_valid_coordinate(refined.get("latitude"), refined.get("longitude")):
            lat = float(refined["latitude"])
            lon = float(refined["longitude"])
            method = str(refined.get("method", "geometric_ray_projection"))

    review_reasons: list[str] = []
    ambiguous_reasons: list[str] = []

    non_top_view_fallback = (not valid_top) or (vp_level in {"full_or_side_view", "unknown_viewpoint", "oblique_top_view"})
    if not valid_top:
        review_reasons.append(
            top_view.review_reason
            or f"No confirmed overhead top-view ({vp_level}); used best available observation fallback requiring review."
        )
    elif top_view.requires_review:
        review_reasons.append(top_view.review_reason or "Low top-view suitability for geolocation.")

    if fallback_reasons:
        review_reasons.extend(fallback_reasons)

    if bool(obs_tel.get("ambiguous_match", False)):
        ambiguous_reasons.append("Frame-to-telemetry match is marked ambiguous.")

    poles_in_frame = (frame_pole_counts or {}).get(active_view.frame_index, 1)
    if poles_in_frame > 1 and method == "neighbouring_gps_consistency":
        ambiguous_reasons.append(
            f"Multiple poles ({poles_in_frame}) visible in selected frame {active_view.frame_index}; "
            "drone GPS alone cannot separate individual pole positions."
        )

    if primary["ambiguity_reasons"]:
        ambiguous_reasons.extend(primary["ambiguity_reasons"])

    disp_m = primary["dispersion_meters"]
    if disp_m is not None and disp_m > max_disp_m:
        review_reasons.append(
            f"GPS dispersion ({disp_m:.2f}m) exceeds threshold ({max_disp_m:.2f}m)."
        )

    if primary["spatial_pattern"] == "continuous_drone_movement":
        review_reasons.append(
            f"Drone appears continuously moving across window (dispersion={disp_m:.2f}m, path_span={primary['path_span_meters']:.2f}m)."
        )
    elif primary["spatial_pattern"] == "abrupt_coordinate_jump":
        ambiguous_reasons.append(
            f"Abrupt GPS jump detected in telemetry window (max_step={primary['max_consecutive_step_meters']:.2f}m)."
        )

    min_req_samples = max(2, min(4, n_size))
    if primary["valid_gps_count"] < min_req_samples:
        review_reasons.append(
            f"Sparse valid GPS samples ({primary['valid_gps_count']}) in neighbourhood."
        )

    if primary["repeat_count"] < 2 and primary["cluster_size"] < 2:
        review_reasons.append("Single isolated coordinate sample without repeat or spatial cluster confirmation.")

    if getattr(asset, "association_status", "") in {"ambiguous_requires_review", "conflicting_association"}:
        review_reasons.append("Physical asset identity resolution carries ambiguous/conflicting review flag.")

    all_reasons = list(dict.fromkeys(ambiguous_reasons + review_reasons))

    # Evidence quality score (heuristic confidence indicator — NEVER measured coordinate accuracy!)
    cluster_ratio = primary["cluster_size"] / max(1, primary["entries_inspected"])
    disp_score = (
        max(0.0, 1.0 - (disp_m / max(1.0, max_disp_m * 2.0)))
        if disp_m is not None
        else 0.0
    )
    obs_support = min(1.0, len(asset.observations) / 3.0)
    assoc_factor = 0.75 if getattr(asset, "association_status", "") == "ambiguous_requires_review" else 1.0
    single_obs_cap = 0.65 if len(asset.observations) <= 1 else 1.0
    multi_pole_penalty = 0.70 if poles_in_frame > 1 and method == "neighbouring_gps_consistency" else 1.0
    ambig_penalty = 0.75 if ambiguous_reasons else 1.0
    fallback_penalty = 0.60 if (non_top_view_fallback or fallback_used) else 1.0

    raw_score = (
        0.35 * top_view.suitability_score
        + 0.25 * cluster_ratio
        + 0.20 * disp_score
        + 0.20 * obs_support
    )
    quality_score = round(
        max(
            0.0,
            min(
                single_obs_cap,
                raw_score * assoc_factor * multi_pole_penalty * ambig_penalty * fallback_penalty,
            ),
        ),
        4,
    )

    if ambiguous_reasons:
        evidence_status = "ambiguous_coordinate"
        compat_status = "requires_review"
    elif (
        non_top_view_fallback
        or fallback_used
        or primary.get("window_selection_method") in {"single_entry_fallback", "direct_entry_fallback"}
    ):
        evidence_status = "fallback_coordinate_estimate"
        compat_status = "requires_review"
    elif all_reasons:
        evidence_status = "estimated_requires_review"
        compat_status = "requires_review"
    else:
        evidence_status = "supported_drone_coordinate_estimate"
        compat_status = "estimated"

    review_required = bool(all_reasons or evidence_status != "supported_drone_coordinate_estimate")

    # Preserve source precision (round conservatively only to 8 decimals / ~1 mm without truncating 6-7 dp GPS)
    out_lat = round(float(lat), 8)
    out_lon = round(float(lon), 8)

    cam_orient = provenance_full.get("camera_orientation")
    has_camera_orientation = isinstance(cam_orient, dict) and any(
        cam_orient.get(k) is not None for k in ("gimbal_pitch", "gimbal_roll", "gimbal_yaw")
    )

    return GeolocationResult(
        asset_id=asset.asset_id,
        latitude=out_lat,
        longitude=out_lon,
        coordinate_method=method,
        coordinate_status=compat_status,
        coordinate_evidence_status=evidence_status,
        selected_frame_index=active_view.frame_index,
        selected_telemetry_index=center_idx,
        source_video=active_view.source_video,
        source_srt=source_srt,
        gps_neighbourhood_size=n_size,
        gps_repeat_count=primary["repeat_count"],
        gps_cluster_size=primary["cluster_size"],
        gps_dispersion_meters=disp_m,
        top_view_suitability=top_view.suitability_score,
        coordinate_quality_score=quality_score,
        review_required=review_required,
        review_reason="; ".join(all_reasons) if all_reasons else None,
        diagnostic_windows=diagnostics,
        supporting_evidence={
            "primary_window": primary,
            "poles_in_selected_frame": poles_in_frame,
            "top_view_selection_method": top_view.selection_method,
            "viewpoint_evidence_level": vp_level,
            "valid_top_view": valid_top,
            "fallback_used": fallback_used,
            "fallback_source": fallback_source,
            "non_top_view_fallback": non_top_view_fallback,
            "supporting_observations": len(asset.observations),
            "coordinate_evidence_status": evidence_status,
            "available_evidence": [
                k
                for k, v in {
                    "top_view": valid_top,
                    "synchronized_telemetry": center_idx is not None,
                    "repeated_gps_pair": primary["repeat_count"] >= 2,
                    "spatial_cluster": primary["cluster_size"] >= 2,
                    "camera_orientation": has_camera_orientation,
                }.items()
                if v
            ],
            "missing_evidence": [
                k
                for k, v in {
                    "camera_orientation": not has_camera_orientation,
                    "camera_intrinsics": True,
                    "ground_survey_dgps_reference": True,
                }.items()
                if v
            ],
            "provenance": provenance_full,
            "note": (
                "Drone GPS estimate from synchronized SRT neighbourhood around selected top-view observation; "
                "drone position is not verified physical pole center accuracy and requires field/ground-truth validation."
            ),
        },
    )
