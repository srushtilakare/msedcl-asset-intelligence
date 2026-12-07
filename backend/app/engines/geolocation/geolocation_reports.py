"""Phase 5C: Cross-asset coordinate conflict detection, geolocation reports, and offline evaluation."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

from backend.app.core.config import settings
from backend.app.engines.geolocation.geo_utils import haversine_meters, is_valid_coordinate
from backend.app.engines.geolocation.pole_geolocation import GeolocationResult


def detect_coordinate_conflicts(
    geo_results: list[GeolocationResult],
    *,
    conflict_distance_meters: float | None = None,
) -> dict[str, Any]:
    """
    Detect identical or closely spaced coordinate estimates and overlapping telemetry windows
    across distinct physical pole assets without merging identities or fabricating offsets.
    """
    dist_thresh = (
        float(conflict_distance_meters)
        if conflict_distance_meters is not None
        else float(settings.gps_conflict_distance_meters)
    )

    conflicts: list[dict[str, Any]] = []
    asset_reasons: dict[str, list[str]] = {}

    for i in range(len(geo_results)):
        a = geo_results[i]
        a_ev = a.supporting_evidence if isinstance(a.supporting_evidence, dict) else {}
        a_win = a_ev.get("primary_window") or {}
        a_indices = set(a_win.get("window_indices") or [])
        a_src_idx = a_win.get("selected_source_telemetry_index")

        for j in range(i + 1, len(geo_results)):
            b = geo_results[j]
            if a.asset_id == b.asset_id:
                continue

            b_ev = b.supporting_evidence if isinstance(b.supporting_evidence, dict) else {}
            b_win = b_ev.get("primary_window") or {}
            b_indices = set(b_win.get("window_indices") or [])
            b_src_idx = b_win.get("selected_source_telemetry_index")

            a_valid = is_valid_coordinate(a.latitude, a.longitude)
            b_valid = is_valid_coordinate(b.latitude, b.longitude)
            if not (a_valid and b_valid):
                continue

            dist_m = haversine_meters(float(a.latitude), float(a.longitude), float(b.latitude), float(b.longitude))
            identical_coords = dist_m < 0.05
            very_close = dist_m <= dist_thresh
            shared_selected_entry = (
                (a_src_idx is not None and a_src_idx == b_src_idx)
                or (a.selected_telemetry_index is not None and a.selected_telemetry_index == b.selected_telemetry_index)
            )
            overlap_indices = sorted(a_indices & b_indices)

            if not (identical_coords or very_close or shared_selected_entry):
                continue

            conflict_types: list[str] = []
            if identical_coords:
                conflict_types.append("identical_selected_coordinates")
            elif very_close:
                conflict_types.append("closely_spaced_coordinate_estimates")
            if shared_selected_entry:
                conflict_types.append("shared_selected_telemetry_entry")
            if overlap_indices:
                conflict_types.append("overlapping_telemetry_support_windows")

            c_rec = {
                "asset_a_id": a.asset_id,
                "asset_b_id": b.asset_id,
                "distance_meters": round(dist_m, 3),
                "conflict_types": conflict_types,
                "shared_selected_telemetry_entry": shared_selected_entry,
                "overlapping_telemetry_count": len(overlap_indices),
                "overlapping_telemetry_indices": overlap_indices[:25],
                "asset_a_coords": [a.latitude, a.longitude],
                "asset_b_coords": [b.latitude, b.longitude],
                "resolution_policy": "preserve_distinct_assets_flag_for_manual_review_never_fabricate_offset",
            }
            conflicts.append(c_rec)

            msg_a = (
                f"Coordinate conflict ({', '.join(conflict_types)}) with distinct pole {b.asset_id} "
                f"(distance={dist_m:.2f}m)."
            )
            msg_b = (
                f"Coordinate conflict ({', '.join(conflict_types)}) with distinct pole {a.asset_id} "
                f"(distance={dist_m:.2f}m)."
            )
            asset_reasons.setdefault(a.asset_id, []).append(msg_a)
            asset_reasons.setdefault(b.asset_id, []).append(msg_b)

    return {
        "conflict_distance_threshold_meters": dist_thresh,
        "total_conflicts": len(conflicts),
        "conflicting_asset_count": len(asset_reasons),
        "conflicts": conflicts,
        "asset_conflict_reasons": asset_reasons,
    }


def apply_coordinate_conflicts_to_results(
    geo_results: list[GeolocationResult],
    conflict_report: dict[str, Any],
) -> None:
    """Propagate conflict review flags onto GeolocationResult objects without altering coordinates or IDs."""
    reasons_map = conflict_report.get("asset_conflict_reasons") or {}
    for g in geo_results:
        c_msgs = reasons_map.get(g.asset_id) or []
        if not c_msgs:
            continue
        g.review_required = True
        if g.coordinate_status == "estimated":
            g.coordinate_status = "requires_review"
        if g.coordinate_evidence_status == "supported_drone_coordinate_estimate":
            g.coordinate_evidence_status = "ambiguous_coordinate"
        combined = [g.review_reason] if g.review_reason else []
        combined.extend(c_msgs)
        g.review_reason = "; ".join(dict.fromkeys(combined))
        if isinstance(g.supporting_evidence, dict):
            g.supporting_evidence["coordinate_conflicts"] = c_msgs
            g.supporting_evidence["coordinate_evidence_status"] = g.coordinate_evidence_status


def build_geolocation_selection_report(
    geo_results: list[GeolocationResult],
    conflict_report: dict[str, Any],
    *,
    effective_config: dict[str, Any] | None = None,
    processing_duration_s: float = 0.0,
) -> dict[str, Any]:
    """Build run-level Phase 5C geolocation quality and provenance report."""
    total = len(geo_results)
    repeat_counts: list[int] = []
    dispersions: list[float] = []
    method_dist: dict[str, int] = {}
    status_dist: dict[str, int] = {}
    boundary_restricted_assets = 0
    missing_camera_orientation = 0
    eligible_top_view_assets = 0
    missing_top_view_assets = 0
    valid_sync_telemetry_assets = 0
    missing_or_invalid_tel_assets = 0

    for g in geo_results:
        ev = g.supporting_evidence if isinstance(g.supporting_evidence, dict) else {}
        prim = ev.get("primary_window") or {}
        prov = ev.get("provenance") or {}
        est_status = g.coordinate_evidence_status
        status_dist[est_status] = status_dist.get(est_status, 0) + 1

        if ev.get("valid_top_view"):
            eligible_top_view_assets += 1
        else:
            missing_top_view_assets += 1

        if g.selected_telemetry_index is not None and est_status not in {"missing_telemetry", "invalid_coordinate"}:
            valid_sync_telemetry_assets += 1
        elif est_status in {"missing_telemetry", "invalid_coordinate"} or g.selected_telemetry_index is None:
            missing_or_invalid_tel_assets += 1

        cam_orient = prov.get("camera_orientation")
        has_gimbal_orient = isinstance(cam_orient, dict) and any(
            cam_orient.get(k) is not None for k in ("gimbal_pitch", "gimbal_roll", "gimbal_yaw")
        )
        if not has_gimbal_orient:
            missing_camera_orientation += 1

        if prim.get("boundary_restrictions"):
            boundary_restricted_assets += 1

        win_method = str(prim.get("window_selection_method") or g.coordinate_method)
        method_dist[win_method] = method_dist.get(win_method, 0) + 1

        if is_valid_coordinate(g.latitude, g.longitude):
            repeat_counts.append(int(g.gps_repeat_count))
            if g.gps_dispersion_meters is not None:
                dispersions.append(float(g.gps_dispersion_meters))

    def _stats(vals: list[float | int]) -> dict[str, Any]:
        if not vals:
            return {"min": None, "mean": None, "median": None, "max": None}
        fvals = [float(v) for v in vals]
        return {
            "min": round(min(fvals), 3),
            "mean": round(statistics.mean(fvals), 3),
            "median": round(statistics.median(fvals), 3),
            "max": round(max(fvals), 3),
        }

    return {
        "phase": "phase_5c_pole_geolocation",
        "effective_config": dict(effective_config or {}),
        "summary": {
            "total_physical_assets": total,
            "assets_with_valid_coordinates": sum(1 for g in geo_results if is_valid_coordinate(g.latitude, g.longitude)),
            "assets_with_unavailable_coordinates": sum(
                1 for g in geo_results if not is_valid_coordinate(g.latitude, g.longitude)
            ),
            "assets_with_eligible_top_view": eligible_top_view_assets,
            "assets_with_missing_top_view": missing_top_view_assets,
            "assets_with_valid_synchronized_telemetry": valid_sync_telemetry_assets,
            "assets_with_missing_or_invalid_telemetry": missing_or_invalid_tel_assets,
            "assets_with_supported_coordinate_estimates": status_dist.get("supported_drone_coordinate_estimate", 0),
            "assets_with_fallback_coordinates": status_dist.get("fallback_coordinate_estimate", 0),
            "assets_requiring_coordinate_review": sum(1 for g in geo_results if g.review_required),
            "assets_with_ambiguous_coordinates": status_dist.get("ambiguous_coordinate", 0),
            "coordinate_evidence_status_distribution": status_dist,
            "exact_repetition_support_stats": _stats(repeat_counts),
            "spatial_dispersion_meters_stats": _stats(dispersions),
            "coordinate_selection_method_distribution": method_dist,
            "window_boundary_restricted_assets": boundary_restricted_assets,
            "coordinate_conflicts_total": int(conflict_report.get("total_conflicts") or 0),
            "conflicting_assets_count": int(conflict_report.get("conflicting_asset_count") or 0),
            "assets_missing_camera_orientation": missing_camera_orientation,
            "processing_duration_s": round(max(0.0, float(processing_duration_s)), 4),
        },
        "known_limitations": [
            "Drone SRT coordinates reflect aircraft GPS at the selected top-view moment, not independently surveyed DGPS physical pole base locations.",
            "Pole altitude and location_code_x/location_code_y remain unavailable without ground survey or calibrated terrain/pole-height models; drone altitude must never be exported as pole altitude.",
            "Camera offset relative to pole top, gimbal tilt, lens intrinsics, and multi-pole frames can cause offset errors even when SRT GPS values repeat consistently.",
        ],
    }


def save_geolocation_artifacts(
    geo_results: list[GeolocationResult],
    conflict_report: dict[str, Any],
    report: dict[str, Any],
    output_dir: Path,
) -> dict[str, str]:
    """Persist geolocation_selection_report.json, geolocation_candidates.jsonl, and coordinate_conflicts.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "geolocation_selection_report.json"
    candidates_path = output_dir / "geolocation_candidates.jsonl"
    conflicts_path = output_dir / "coordinate_conflicts.json"

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    conflicts_path.write_text(json.dumps(conflict_report, indent=2), encoding="utf-8")

    with candidates_path.open("w", encoding="utf-8") as fh:
        for g in geo_results:
            ev = g.supporting_evidence if isinstance(g.supporting_evidence, dict) else {}
            prim = ev.get("primary_window") or {}
            row = {
                "asset_id": g.asset_id,
                "latitude": g.latitude,
                "longitude": g.longitude,
                "coordinate_status": g.coordinate_status,
                "coordinate_evidence_status": g.coordinate_evidence_status,
                "coordinate_method": g.coordinate_method,
                "coordinate_quality_score": g.coordinate_quality_score,
                "review_required": g.review_required,
                "review_reason": g.review_reason,
                "selected_frame_index": g.selected_frame_index,
                "selected_telemetry_index": g.selected_telemetry_index,
                "source_video": g.source_video,
                "source_srt": g.source_srt,
                "primary_window": {
                    k: prim.get(k)
                    for k in (
                        "actual_window_size",
                        "left_entries_included",
                        "right_entries_included",
                        "boundary_restrictions",
                        "valid_gps_count",
                        "invalid_or_missing_count",
                        "unique_coordinate_pairs",
                        "repeat_count",
                        "dominant_support_ratio_valid",
                        "dominant_support_ratio_window",
                        "dominant_matches_selected_entry",
                        "spatial_pattern",
                        "window_selection_method",
                        "dispersion_meters",
                        "max_consecutive_step_meters",
                        "competing_candidates",
                    )
                },
                "diagnostic_windows_summary": {
                    wk: {
                        "actual_window_size": wv.get("actual_window_size"),
                        "representative_lat": wv.get("representative_lat"),
                        "representative_lon": wv.get("representative_lon"),
                        "repeat_count": wv.get("repeat_count"),
                        "dispersion_meters": wv.get("dispersion_meters"),
                        "spatial_pattern": wv.get("spatial_pattern"),
                    }
                    for wk, wv in (g.diagnostic_windows or {}).items()
                },
                "provenance": ev.get("provenance"),
            }
            fh.write(json.dumps(row) + "\n")

    return {
        "geolocation_selection_report_json": str(report_path),
        "geolocation_candidates_jsonl": str(candidates_path),
        "coordinate_conflicts_json": str(conflicts_path),
    }


def evaluate_geolocation_against_ground_truth(
    estimates: list[GeolocationResult] | list[dict[str, Any]],
    references: list[dict[str, Any]],
    *,
    tolerances_meters: list[float] | None = None,
    reference_source: str = "unspecified_reference",
    verification_status: str = "unverified",
) -> dict[str, Any]:
    """
    Offline coordinate evaluator against verified ground-truth physical pole coordinates.

    Strictly matches estimates to references via explicit physical asset identifier
    (`asset_id` / `internal_asset_id` / explicit `matched_asset_id`); NEVER matches
    solely by nearest GPS distance.
    """
    tols = sorted(float(t) for t in (tolerances_meters or [1.0, 3.0, 5.0, 10.0, 15.0]))
    est_by_id: dict[str, dict[str, Any]] = {}
    for item in estimates:
        d = item.to_dict() if hasattr(item, "to_dict") else dict(item)
        aid = d.get("asset_id")
        if aid:
            est_by_id[str(aid)] = d
        prov = (d.get("supporting_evidence") or {}).get("provenance") or {}
        iid = prov.get("internal_asset_id") or d.get("internal_asset_id")
        if iid:
            est_by_id[str(iid)] = d

    errors_m: list[float] = []
    missing_coordinate_count = 0
    unevaluable_reference_count = 0
    matched_count = 0
    per_asset_results: list[dict[str, Any]] = []

    for ref in references:
        ref_id = ref.get("matched_asset_id") or ref.get("asset_id") or ref.get("internal_asset_id")
        gt_lat = ref.get("latitude")
        gt_lon = ref.get("longitude")
        if not ref_id or str(ref_id) not in est_by_id or not is_valid_coordinate(gt_lat, gt_lon):
            unevaluable_reference_count += 1
            per_asset_results.append(
                {
                    "reference_id": ref_id,
                    "status": "unevaluable",
                    "error_meters": None,
                }
            )
            continue

        matched_count += 1
        est = est_by_id[str(ref_id)]
        e_lat = est.get("latitude")
        e_lon = est.get("longitude")
        if not is_valid_coordinate(e_lat, e_lon):
            missing_coordinate_count += 1
            per_asset_results.append(
                {
                    "reference_id": str(ref_id),
                    "status": "missing_estimated_coordinate",
                    "error_meters": None,
                }
            )
            continue

        err = haversine_meters(float(e_lat), float(e_lon), float(gt_lat), float(gt_lon))
        errors_m.append(err)
        per_asset_results.append(
            {
                "reference_id": str(ref_id),
                "status": "evaluated",
                "error_meters": round(err, 3),
                "estimated": [e_lat, e_lon],
                "reference": [gt_lat, gt_lon],
            }
        )

    if errors_m:
        sorted_errs = sorted(errors_m)
        p95_idx = min(len(sorted_errs) - 1, max(0, int(math.ceil(0.95 * len(sorted_errs))) - 1))
        mae = statistics.mean(sorted_errs)
        med = statistics.median(sorted_errs)
        rmse = math.sqrt(sum(e * e for e in sorted_errs) / len(sorted_errs))
        p95 = sorted_errs[p95_idx]
        max_e = sorted_errs[-1]
        within_pct = {
            f"within_{t:g}m_pct": round(100.0 * sum(1 for e in sorted_errs if e <= t) / len(sorted_errs), 2)
            for t in tols
        }
    else:
        mae = med = rmse = p95 = max_e = None
        within_pct = {f"within_{t:g}m_pct": None for t in tols}

    return {
        "evaluation_type": "offline_geolocation_evaluation",
        "reference_source": reference_source,
        "verification_status": verification_status,
        "matching_policy": "explicit_asset_id_or_verified_mapping_only_never_nearest_gps",
        "summary": {
            "total_reference_poles": len(references),
            "matched_reference_poles": matched_count,
            "evaluated_with_coordinates": len(errors_m),
            "missing_coordinate_count": missing_coordinate_count,
            "unevaluable_asset_count": unevaluable_reference_count,
            "mean_absolute_error_meters": round(mae, 3) if mae is not None else None,
            "median_error_meters": round(med, 3) if med is not None else None,
            "rmse_meters": round(rmse, 3) if rmse is not None else None,
            "p95_error_meters": round(p95, 3) if p95 is not None else None,
            "max_error_meters": round(max_e, 3) if max_e is not None else None,
            "tolerance_percentages": within_pct,
        },
        "per_asset_results": per_asset_results,
    }
