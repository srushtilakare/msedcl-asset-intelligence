"""Image duplicate detection and consolidation for Geotagged Pole Image Processing.

Combines exact binary hashes, decoded image content hashes, perceptual hashes,
SSIM, spatial HSV+Sobel visual similarity, capture timestamps, and GPS proximity.
Auto-consolidates exact duplicates cleanly when metadata agrees, flags near-identical
ambiguous pairs for review, and refuses to merge distinct poles solely by GPS or appearance.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from backend.app.engines.geolocation.geo_utils import haversine_meters, is_valid_coordinate
from backend.app.engines.tracking.visual_similarity import compute_crop_pair_similarity


def _parse_iso_dt(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def _timestamp_delta_seconds(ts_a: str | None, ts_b: str | None) -> float | None:
    da = _parse_iso_dt(ts_a)
    db = _parse_iso_dt(ts_b)
    if da is None or db is None:
        return None
    return abs((da - db).total_seconds())


def analyze_image_duplicates(
    images: list[dict[str, Any]],
    *,
    enabled: bool = True,
    similarity_threshold: float = 0.78,
    gps_proximity_meters: float = 12.0,
    gps_distinct_meters: float = 20.0,
    max_time_delta_seconds: float = 180.0,
) -> dict[str, Any]:
    """
    Deduplicate scanned valid images without deleting or mutating original input files.

    Returns:
      - `groups`: resolved physical asset image groups (1 primary canonical image per group)
      - `exact_consolidated_count`: number of exact/decoded duplicates auto-consolidated
      - `possible_duplicate_pairs`: pairs flagged as `possible_duplicate_requires_review`
      - `distinct_pairs_checked`: pairs confirmed as distinct (`supported_distinct_asset`)
      - `report`: full structured report dictionary (`image_duplicate_report.json`)
    """
    if not enabled or len(images) <= 1:
        groups = [
            {
                "group_id": f"IMGGRP-{idx:04d}",
                "primary_image": img,
                "duplicate_images": [],
                "source_paths": [img["file_path"]],
                "source_filenames": [img["filename"]],
                "duplicate_status": "unique_image",
                "possible_duplicate_of": [],
                "association_evidence": {"method": "single_or_disabled", "exact_matches": 0},
                "review_required": bool(img.get("review_required")),
                "review_reasons": list(img.get("review_reasons") or []),
            }
            for idx, img in enumerate(images, start=1)
        ]
        return {
            "groups": groups,
            "report": {
                "report_type": "image_duplicate_report",
                "enabled": bool(enabled),
                "total_valid_images": len(images),
                "resolved_groups": len(groups),
                "exact_duplicates_consolidated": 0,
                "possible_duplicate_groups": 0,
                "possible_duplicate_pairs": [],
                "distinct_pairs_checked": 0,
                "groups": [
                    {
                        "group_id": g["group_id"],
                        "primary_filename": g["primary_image"]["filename"],
                        "primary_path": g["primary_image"]["file_path"],
                        "duplicate_count": len(g["duplicate_images"]),
                        "duplicate_status": g["duplicate_status"],
                    }
                    for g in groups
                ],
            },
        }

    # Step 1: Exact file-hash & decoded-content-hash consolidation when metadata does not conflict
    ordered = sorted(
        images,
        key=lambda r: (
            0 if r.get("has_valid_gps") and not r.get("gps_conflict") else 1,
            -(int(r.get("width") or 0) * int(r.get("height") or 0)),
            str(r.get("filename") or ""),
            str(r.get("file_path") or ""),
        ),
    )

    groups: list[dict[str, Any]] = []
    exact_consolidated = 0
    exact_events: list[dict[str, Any]] = []

    for img in ordered:
        matched_grp: dict[str, Any] | None = None
        match_type: str | None = None

        for grp in groups:
            pri = grp["primary_image"]
            same_file_hash = bool(img.get("file_sha256") and img["file_sha256"] == pri.get("file_sha256"))
            same_dec_hash = bool(img.get("decoded_sha256") and img["decoded_sha256"] == pri.get("decoded_sha256"))
            if not (same_file_hash or same_dec_hash):
                continue

            # Check whether GPS metadata conflicts materially before auto-consolidating
            gps_disagrees = False
            if pri.get("has_valid_gps") and img.get("has_valid_gps"):
                dist_m = haversine_meters(
                    float(pri["latitude"]),
                    float(pri["longitude"]),
                    float(img["latitude"]),
                    float(img["longitude"]),
                )
                if dist_m > gps_distinct_meters:
                    gps_disagrees = True

            if not gps_disagrees and not img.get("gps_conflict"):
                matched_grp = grp
                match_type = "exact_file_sha256" if same_file_hash else "decoded_content_sha256"
                break

        if matched_grp is not None:
            matched_grp["duplicate_images"].append(img)
            matched_grp["source_paths"].append(img["file_path"])
            matched_grp["source_filenames"].append(img["filename"])
            matched_grp["duplicate_status"] = "supported_duplicate"
            matched_grp["association_evidence"]["exact_matches"] += 1
            matched_grp["association_evidence"].setdefault("match_reasons", []).append(
                f"{img['filename']} matched {matched_grp['primary_image']['filename']} via {match_type}"
            )
            exact_consolidated += 1
            exact_events.append(
                {
                    "primary_path": matched_grp["primary_image"]["file_path"],
                    "duplicate_path": img["file_path"],
                    "match_type": match_type,
                    "decision": "supported_duplicate",
                }
            )
        else:
            groups.append(
                {
                    "group_id": f"IMGGRP-{len(groups) + 1:04d}",
                    "primary_image": img,
                    "duplicate_images": [],
                    "source_paths": [img["file_path"]],
                    "source_filenames": [img["filename"]],
                    "duplicate_status": "unique_image",
                    "possible_duplicate_of": [],
                    "association_evidence": {"method": "primary_candidate", "exact_matches": 0},
                    "review_required": bool(img.get("review_required")),
                    "review_reasons": list(img.get("review_reasons") or []),
                }
            )

    # Step 2: Visual + GPS + timestamp near-duplicate analysis across canonical representatives
    possible_dup_pairs: list[dict[str, Any]] = []
    distinct_pairs_checked = 0

    for i in range(len(groups)):
        ga = groups[i]
        pa = ga["primary_image"]
        for j in range(i + 1, len(groups)):
            gb = groups[j]
            pb = gb["primary_image"]

            both_gps = bool(pa.get("has_valid_gps") and pb.get("has_valid_gps"))
            gps_dist_m: float | None = None
            if both_gps:
                gps_dist_m = round(
                    haversine_meters(
                        float(pa["latitude"]),
                        float(pa["longitude"]),
                        float(pb["latitude"]),
                        float(pb["longitude"]),
                    ),
                    3,
                )
                # Far-apart physical locations stay distinct without even expensive crop compare unless missing GPS
                if gps_dist_m > gps_distinct_meters:
                    distinct_pairs_checked += 1
                    continue

            sim = compute_crop_pair_similarity(pa["file_path"], pb["file_path"])
            vis_score = float(sim.get("combined_visual_similarity") or 0.0) if sim.get("available") else 0.0
            dt_s = _timestamp_delta_seconds(pa.get("capture_timestamp"), pb.get("capture_timestamp"))

            # Never merge solely on GPS or solely on loose appearance; require strong visual similarity
            # + non-conflicting GPS proximity (if GPS exists) + non-distant timestamp (if timestamps exist)
            gps_ok = (gps_dist_m is None) or (gps_dist_m <= gps_proximity_meters)
            time_ok = (dt_s is None) or (dt_s <= max_time_delta_seconds)

            # High visual + compatible GPS/time -> possible duplicate requiring human review (NEVER auto-merged)
            if vis_score >= float(similarity_threshold) and gps_ok and time_ok:
                pair_info = {
                    "group_a": ga["group_id"],
                    "group_b": gb["group_id"],
                    "file_a": pa["filename"],
                    "file_b": pb["filename"],
                    "decision": "possible_duplicate_requires_review",
                    "combined_visual_similarity": round(vis_score, 4),
                    "perceptual_hash_similarity": sim.get("perceptual_hash_similarity"),
                    "ssim": sim.get("ssim"),
                    "embedding_similarity": sim.get("embedding_similarity"),
                    "gps_distance_meters": gps_dist_m,
                    "timestamp_delta_seconds": round(dt_s, 2) if dt_s is not None else None,
                    "reason": (
                        f"Near-identical visual similarity ({vis_score:.3f}) "
                        f"{f'with GPS distance {gps_dist_m:.2f}m' if gps_dist_m is not None else '(GPS unavailable)'}; "
                        "preserved separately for engineer duplicate verification."
                    ),
                }
                possible_dup_pairs.append(pair_info)
                ga["duplicate_status"] = "possible_duplicate"
                gb["duplicate_status"] = "possible_duplicate"
                ga["possible_duplicate_of"].append(gb["group_id"])
                gb["possible_duplicate_of"].append(ga["group_id"])
                ga["review_required"] = True
                gb["review_required"] = True
                ga["review_reasons"].append(
                    f"Possible duplicate of {pb['filename']} (visual_sim={vis_score:.3f}); confirm duplicate or distinct pole."
                )
                gb["review_reasons"].append(
                    f"Possible duplicate of {pa['filename']} (visual_sim={vis_score:.3f}); confirm duplicate or distinct pole."
                )
            else:
                distinct_pairs_checked += 1

    report = {
        "report_type": "image_duplicate_report",
        "enabled": True,
        "total_valid_images": len(images),
        "resolved_groups": len(groups),
        "exact_duplicates_consolidated": exact_consolidated,
        "exact_consolidation_events": exact_events,
        "possible_duplicate_groups": sum(1 for g in groups if g["possible_duplicate_of"]),
        "possible_duplicate_pairs": possible_dup_pairs,
        "distinct_pairs_checked": distinct_pairs_checked,
        "safety_note": (
            "Only exact binary or decoded pixel duplicates with consistent metadata are automatically consolidated. "
            "Near-identical viewpoints and poles sharing camera GPS are flagged as possible_duplicate_requires_review "
            "and never merged solely on coordinates or appearance."
        ),
        "groups": [
            {
                "group_id": g["group_id"],
                "primary_filename": g["primary_image"]["filename"],
                "primary_path": g["primary_image"]["file_path"],
                "source_filenames": g["source_filenames"],
                "duplicate_count": len(g["duplicate_images"]),
                "duplicate_status": g["duplicate_status"],
                "possible_duplicate_of": g["possible_duplicate_of"],
                "review_required": g["review_required"],
            }
            for g in groups
        ],
    }
    return {"groups": groups, "report": report}
