"""Detection-guided neighbouring GPS consistency geolocation engine and future extension interface."""

from __future__ import annotations

import bisect
import math
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import asdict, dataclass, field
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
    coordinate_status: str  # estimated | requires_review | unavailable | verified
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _find_telemetry_index(
    telemetry_records: list[dict],
    selected_view: SelectedView,
) -> int | None:
    """Locate the synchronized telemetry record index for the selected top-view frame."""
    if not telemetry_records:
        return None

    # First check exact global_subtitle_index or source_subtitle_index if present in observation telemetry
    target_ts = selected_view.timestamp_ms
    starts = [float(r["global_start_ms"]) for r in telemetry_records]
    pos = bisect.bisect_right(starts, target_ts)
    candidates = range(max(0, pos - 3), min(len(telemetry_records), pos + 3))

    best_idx = None
    best_dist = float("inf")
    for idx in candidates:
        rec = telemetry_records[idx]
        s_ms = float(rec["global_start_ms"])
        e_ms = float(rec["global_end_ms"])
        if s_ms <= target_ts <= e_ms:
            dist = abs(target_ts - 0.5 * (s_ms + e_ms))
        else:
            dist = min(abs(target_ts - s_ms), abs(target_ts - e_ms))
        if dist < best_dist:
            best_dist = dist
            best_idx = idx

    if best_idx is not None and best_dist <= max(500.0, settings.sync_tolerance_ms * 4.0):
        return best_idx
    return None


def _analyze_gps_window(
    records: list[dict],
    center_idx: int,
    half_window: int,
    cluster_radius_meters: float,
) -> dict[str, Any]:
    start_i = max(0, center_idx - half_window)
    end_i = min(len(records), center_idx + half_window + 1)
    window_recs = records[start_i:end_i]

    valid_points: list[tuple[int, float, float, float]] = []
    for idx in range(start_i, end_i):
        rec = records[idx]
        lat = rec.get("latitude")
        lon = rec.get("longitude")
        if is_valid_coordinate(lat, lon):
            valid_points.append((idx, float(lat), float(lon), abs(idx - center_idx)))

    if not valid_points:
        return {
            "window_half_size": half_window,
            "entries_inspected": len(window_recs),
            "valid_gps_count": 0,
            "representative_lat": None,
            "representative_lon": None,
            "repeat_count": 0,
            "cluster_size": 0,
            "dispersion_meters": None,
            "center_match_available": False,
        }

    # Exact repeated (lat, lon) counts
    pair_counts = Counter((round(lat, 7), round(lon, 7)) for _, lat, lon, _ in valid_points)
    max_repeat_count = max(pair_counts.values())

    # Spatial clustering in meters: for each point, count neighbours within cluster_radius_meters
    clusters: list[list[tuple[int, float, float, float]]] = []
    for pt in valid_points:
        _, lat_a, lon_a, _ = pt
        members = [
            other
            for other in valid_points
            if haversine_meters(lat_a, lon_a, other[1], other[2]) <= cluster_radius_meters
        ]
        clusters.append(members)

    # Deterministic selection: largest spatial cluster, tie-broken by closest to center_idx
    best_cluster = max(
        clusters,
        key=lambda cl: (
            len(cl),
            -sum(item[3] for item in cl) / len(cl),
        ),
    )

    # Select medoid of best cluster (actual observed coordinate minimizing sum of distances)
    medoid = min(
        best_cluster,
        key=lambda cand: (
            sum(haversine_meters(cand[1], cand[2], o[1], o[2]) for o in best_cluster),
            cand[3],
        ),
    )

    distances_m = [
        haversine_meters(medoid[1], medoid[2], o[1], o[2])
        for o in best_cluster
    ]
    all_distances_m = [
        haversine_meters(medoid[1], medoid[2], o[1], o[2])
        for o in valid_points
    ]
    dispersion_m = max(all_distances_m) if all_distances_m else 0.0
    cluster_dispersion_m = max(distances_m) if distances_m else 0.0

    center_rec = records[center_idx]
    center_ok = is_valid_coordinate(center_rec.get("latitude"), center_rec.get("longitude"))

    return {
        "window_half_size": half_window,
        "entries_inspected": len(window_recs),
        "valid_gps_count": len(valid_points),
        "representative_lat": medoid[1],
        "representative_lon": medoid[2],
        "selected_medoid_telemetry_index": medoid[0],
        "repeat_count": max_repeat_count,
        "exact_pair_count_of_selected": pair_counts[(round(medoid[1], 7), round(medoid[2], 7))],
        "cluster_size": len(best_cluster),
        "cluster_dispersion_meters": round(cluster_dispersion_m, 3),
        "dispersion_meters": round(dispersion_m, 3),
        "center_match_available": center_ok,
    }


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
) -> GeolocationResult:
    """
    Estimate pole-specific coordinates using detection-guided neighbouring GPS consistency.

    Never claims meter-level physical accuracy without independent verification,
    and flags shared-frame multi-pole ambiguity, low top-view suitability, or
    high GPS dispersion for manual review.
    """
    n_size = (
        neighbourhood_size
        if neighbourhood_size is not None
        else settings.gps_neighbourhood_frames
    )
    diag_wins = (
        diagnostic_windows
        if diagnostic_windows is not None
        else list(settings.gps_diagnostic_windows)
    )
    radius_m = (
        cluster_radius_meters
        if cluster_radius_meters is not None
        else settings.gps_cluster_radius_meters
    )
    max_disp_m = (
        max_dispersion_meters
        if max_dispersion_meters is not None
        else settings.gps_max_dispersion_meters
    )

    center_idx = _find_telemetry_index(telemetry_records, top_view)
    if center_idx is None:
        return GeolocationResult(
            asset_id=asset.asset_id,
            latitude=None,
            longitude=None,
            coordinate_method="neighbouring_gps_consistency",
            coordinate_status="unavailable",
            selected_frame_index=top_view.frame_index,
            selected_telemetry_index=None,
            source_video=top_view.source_video,
            source_srt=None,
            gps_neighbourhood_size=n_size,
            gps_repeat_count=0,
            gps_cluster_size=0,
            gps_dispersion_meters=None,
            top_view_suitability=top_view.suitability_score,
            coordinate_quality_score=0.0,
            review_required=True,
            review_reason="Synchronized telemetry entry unavailable for selected top-view frame.",
        )

    center_rec = telemetry_records[center_idx]
    source_srt = center_rec.get("source_srt")

    primary = _analyze_gps_window(telemetry_records, center_idx, n_size, radius_m)
    diagnostics: dict[str, dict] = {}
    for w in diag_wins:
        diagnostics[f"window_{w}"] = _analyze_gps_window(
            telemetry_records, center_idx, int(w), radius_m
        )

    lat = primary["representative_lat"]
    lon = primary["representative_lon"]
    if lat is None or lon is None:
        return GeolocationResult(
            asset_id=asset.asset_id,
            latitude=None,
            longitude=None,
            coordinate_method="neighbouring_gps_consistency",
            coordinate_status="unavailable",
            selected_frame_index=top_view.frame_index,
            selected_telemetry_index=center_idx,
            source_video=top_view.source_video,
            source_srt=source_srt,
            gps_neighbourhood_size=n_size,
            gps_repeat_count=0,
            gps_cluster_size=0,
            gps_dispersion_meters=None,
            top_view_suitability=top_view.suitability_score,
            coordinate_quality_score=0.0,
            review_required=True,
            review_reason="No valid GPS coordinates in neighbouring telemetry window.",
            diagnostic_windows=diagnostics,
        )

    method = "neighbouring_gps_consistency"
    if geometric_extension is not None and extension_context is not None:
        refined = geometric_extension.refine_location(asset, top_view, extension_context)
        if refined and is_valid_coordinate(refined.get("latitude"), refined.get("longitude")):
            lat = float(refined["latitude"])
            lon = float(refined["longitude"])
            method = refined.get("method", "geometric_ray_projection")

    # Evaluate evidence quality & review triggers
    review_reasons: list[str] = []
    if top_view.requires_review:
        review_reasons.append(
            top_view.review_reason or "Low top-view suitability for geolocation."
        )

    poles_in_frame = (frame_pole_counts or {}).get(top_view.frame_index, 1)
    if poles_in_frame > 1 and method == "neighbouring_gps_consistency":
        review_reasons.append(
            f"Multiple poles ({poles_in_frame}) visible in selected frame {top_view.frame_index}; "
            "drone GPS alone cannot separate individual pole positions."
        )

    disp_m = primary["dispersion_meters"]
    if disp_m is not None and disp_m > max_disp_m:
        review_reasons.append(
            f"GPS dispersion ({disp_m:.2f}m) exceeds threshold ({max_disp_m:.2f}m)."
        )

    if primary["valid_gps_count"] < max(2, min(4, n_size)):
        review_reasons.append(
            f"Sparse valid GPS samples ({primary['valid_gps_count']}) in neighbourhood."
        )

    # Evidence quality score (0..1) — accounts for top-view validity, overhead alignment,
    # GPS consistency vs dispersion, observation count, association confidence, and multi-pole ambiguity.
    valid_top = bool(getattr(top_view, "is_valid_top_view", True))
    cluster_ratio = primary["cluster_size"] / max(1, primary["entries_inspected"])
    disp_score = (
        max(0.0, 1.0 - (disp_m / max(1.0, max_disp_m * 2.0)))
        if disp_m is not None
        else 0.0
    )
    obs_support = min(1.0, len(asset.observations) / 3.0)
    assoc_factor = 0.75 if asset.association_status == "ambiguous_requires_review" else 1.0
    top_validity_factor = 1.0 if valid_top else 0.45
    single_obs_cap = 0.65 if len(asset.observations) <= 1 else 1.0
    multi_pole_penalty = 0.70 if poles_in_frame > 1 and method == "neighbouring_gps_consistency" else 1.0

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
                raw_score * top_validity_factor * assoc_factor * multi_pole_penalty,
            ),
        ),
        4,
    )

    review_required = bool(review_reasons)
    status = "requires_review" if review_required else "estimated"

    return GeolocationResult(
        asset_id=asset.asset_id,
        latitude=round(lat, 7),
        longitude=round(lon, 7),
        coordinate_method=method,
        coordinate_status=status,
        selected_frame_index=top_view.frame_index,
        selected_telemetry_index=center_idx,
        source_video=top_view.source_video,
        source_srt=source_srt,
        gps_neighbourhood_size=n_size,
        gps_repeat_count=primary["repeat_count"],
        gps_cluster_size=primary["cluster_size"],
        gps_dispersion_meters=disp_m,
        top_view_suitability=top_view.suitability_score,
        coordinate_quality_score=quality_score,
        review_required=review_required,
        review_reason="; ".join(review_reasons) if review_reasons else None,
        diagnostic_windows=diagnostics,
        supporting_evidence={
            "primary_window": primary,
            "poles_in_selected_frame": poles_in_frame,
            "top_view_selection_method": top_view.selection_method,
            "valid_top_view": valid_top,
            "supporting_observations": len(asset.observations),
            "note": (
                "Estimated from drone GPS cluster near selected top-view observation; "
                "GPS repetition alone does not prove nadir overhead alignment."
            ),
        },
    )
