"""Physical pole deduplication and cross-clip asset association."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from backend.app.core.config import settings
from backend.app.engines.detection.pole_detector import compute_iou
from backend.app.engines.geolocation.geo_utils import haversine_meters, is_valid_coordinate
from backend.app.engines.tracking.tracker import PoleTrack, TrackObservation


@dataclass
class PhysicalPoleAsset:
    """Unique physical electrical pole consolidated from one or more tracks."""

    asset_id: str
    supporting_track_ids: list[int]
    observations: list[TrackObservation]
    association_status: str  # confident | ambiguous_requires_review | single_observation
    review_required: bool = False
    review_reasons: list[str] = field(default_factory=list)
    association_evidence: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "asset_id": self.asset_id,
            "supporting_track_ids": self.supporting_track_ids,
            "observation_count": len(self.observations),
            "association_status": self.association_status,
            "review_required": self.review_required,
            "review_reasons": self.review_reasons,
            "association_evidence": self.association_evidence,
        }


def _tracks_overlap_in_frame(track_a: PoleTrack, track_b: PoleTrack) -> bool:
    frames_a = {o.frame_index for o in track_a.observations}
    frames_b = {o.frame_index for o in track_b.observations}
    return bool(frames_a & frames_b)


def _track_representative_coord(obs_list: list[TrackObservation]) -> tuple[float | None, float | None]:
    for obs in obs_list:
        lat = obs.telemetry.get("latitude")
        lon = obs.telemetry.get("longitude")
        if is_valid_coordinate(lat, lon):
            return float(lat), float(lon)
    return None, None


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


def associate_physical_assets(
    tracks: list[PoleTrack],
    include_unconfirmed: bool = False,
    cross_clip_max_gap_seconds: float | None = None,
    cross_clip_spatial_threshold_meters: float | None = None,
) -> list[PhysicalPoleAsset]:
    """
    Associate tracks into unique physical pole assets without blindly merging distinct poles.

    Rules:
    - Two tracks co-occurring in the same video frame are NEVER merged (they are distinct poles).
    - Temporary track re-acquisition within a short temporal gap and spatial/box proximity
      may be merged if there is strong trajectory + spatial continuity.
    - Cross-clip or borderline associations are marked as ambiguous_requires_review rather
      than silently collapsing or duplicating without trace.
    """
    max_gap_ms = (
        (
            cross_clip_max_gap_seconds
            if cross_clip_max_gap_seconds is not None
            else settings.cross_clip_max_gap_seconds
        )
        * 1000.0
    )
    spatial_limit_m = (
        cross_clip_spatial_threshold_meters
        if cross_clip_spatial_threshold_meters is not None
        else settings.cross_clip_spatial_threshold_meters
    )

    candidate_tracks = [
        t for t in tracks if include_unconfirmed or t.is_confirmed
    ]
    if not candidate_tracks and tracks:
        # Preserve single-hit tracks flagged for review rather than dropping detections silently
        candidate_tracks = list(tracks)

    candidate_tracks.sort(key=lambda t: (t.start_frame, t.track_id))

    groups: list[dict] = []
    for track in candidate_tracks:
        merged_into = None
        ambiguous_match = False
        merge_reason = ""

        for grp in groups:
            rep_tracks: list[PoleTrack] = grp["tracks"]
            if any(_tracks_overlap_in_frame(rt, track) for rt in rep_tracks):
                continue

            last_track = rep_tracks[-1]
            gap_ms = track.start_timestamp_ms - last_track.end_timestamp_ms
            if gap_ms < 0 or gap_ms > max_gap_ms:
                continue

            last_obs = last_track.observations[-1]
            first_obs = track.observations[0]
            iou = compute_iou(last_obs.bounding_box, first_obs.bounding_box)
            center_dist = _box_center_distance_norm(last_obs, first_obs)

            lat_a, lon_a = _track_representative_coord(list(reversed(last_track.observations)))
            lat_b, lon_b = _track_representative_coord(track.observations)
            geo_dist_m: float | None = None
            if lat_a is not None and lon_a is not None and lat_b is not None and lon_b is not None:
                geo_dist_m = haversine_meters(lat_a, lon_a, lat_b, lon_b)

            same_clip = (
                last_obs.source_clip_index == first_obs.source_clip_index
            )

            # Never merge purely because drone GPS is close (distinct poles can appear under same GPS)!
            # Require visual trajectory continuity (IoU or normalized box proximity).
            visual_continuous = iou >= 0.25 or center_dist <= 0.12
            geo_compatible = geo_dist_m is None or geo_dist_m <= spatial_limit_m

            if visual_continuous and geo_compatible:
                if same_clip and iou >= 0.25:
                    merged_into = grp
                    merge_reason = f"Same-clip trajectory continuation (IoU={iou:.2f}, gap={gap_ms:.0f}ms)."
                    break
                if not same_clip and center_dist <= 0.15:
                    merged_into = grp
                    ambiguous_match = True
                    merge_reason = (
                        f"Cross-clip association (center_dist={center_dist:.3f}, "
                        f"gap={gap_ms:.0f}ms); flagged for review."
                    )
                    break

        if merged_into is not None:
            merged_into["tracks"].append(track)
            merged_into["observations"].extend(track.observations)
            merged_into["reasons"].append(merge_reason)
            if ambiguous_match:
                merged_into["ambiguous"] = True
        else:
            groups.append(
                {
                    "tracks": [track],
                    "observations": list(track.observations),
                    "reasons": [],
                    "ambiguous": False,
                }
            )

    assets: list[PhysicalPoleAsset] = []
    for idx, grp in enumerate(groups, start=1):
        obs_sorted = sorted(grp["observations"], key=lambda o: o.frame_index)
        track_ids = [t.track_id for t in grp["tracks"]]
        review_reasons: list[str] = []

        if grp["ambiguous"]:
            status = "ambiguous_requires_review"
            review_reasons.extend(grp["reasons"])
        elif len(obs_sorted) == 1:
            status = "single_observation"
            review_reasons.append("Asset supported by only a single frame observation.")
        else:
            status = "confident"

        assets.append(
            PhysicalPoleAsset(
                asset_id=f"POLE-{idx:04d}",
                supporting_track_ids=track_ids,
                observations=obs_sorted,
                association_status=status,
                review_required=bool(review_reasons),
                review_reasons=review_reasons,
                association_evidence={
                    "track_count": len(track_ids),
                    "observation_count": len(obs_sorted),
                    "merge_notes": grp["reasons"],
                },
            )
        )

    return assets
