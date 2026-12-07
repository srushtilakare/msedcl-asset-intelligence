"""Geolocation-only recomputation utility for existing surveys.

Re-parses source DJI SRT files using the fixed telemetry parser, refreshes
frame-to-SRT synchronization, re-runs top-view selection and pole geolocation,
and reports exact before/after changes without re-running detection, tracking,
or electrical classification inference.

Default mode is --dry-run (strictly read-only). Pass --apply to persist changes
after creating a timestamped SQLite database backup.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure project root is importable when invoked as `python scripts/recompute_geolocation.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from backend.app.core.config import settings
from backend.app.database.models import (
    DetectedAssetTrack,
    GeolocationEstimate,
    PhysicalAsset,
    RecordingSessionRecord,
    SelectedObservation,
)
from backend.app.database.session import SessionLocal
from backend.app.engines.geolocation.geo_utils import is_valid_coordinate
from backend.app.engines.geolocation.geolocation_reports import (
    apply_coordinate_conflicts_to_results,
    build_geolocation_selection_report,
    detect_coordinate_conflicts,
    save_geolocation_artifacts,
)
from backend.app.engines.geolocation.pole_geolocation import (
    GeolocationResult,
    estimate_pole_geolocation,
)
from backend.app.engines.telemetry.master_srt import generate_master_srt
from backend.app.engines.telemetry.srt_parser import parse_srt_file
from backend.app.engines.telemetry.synchronizer import synchronize_session
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.full_view_selector import BoundedFrameCache
from backend.app.engines.tracking.top_view_selector import (
    build_top_view_selection_report,
    save_top_view_selection_artifacts,
)
from backend.app.engines.tracking.tracker import TrackObservation
from backend.app.engines.tracking.view_selector import select_best_top_view_with_report
from backend.app.engines.video.metadata import VideoMetadata, parse_rational
from backend.app.repositories import pipeline_repository as repo


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _is_manually_verified(asset: PhysicalAsset) -> bool:
    if asset.coordinate_status == "verified":
        return True
    if asset.coordinate_method == "authorized_human_review":
        return True
    for r in getattr(asset, "review_records", []) or []:
        if r.decision in {"approved", "corrected"} and (
            r.reviewed_latitude is not None or r.reviewed_longitude is not None
        ):
            return True
    return False


def _clip_gaps_from_merge_report(merge_report: dict[str, Any]) -> dict[tuple[int, int], float]:
    gaps: dict[tuple[int, int], float] = {}
    clip_offs = merge_report.get("clip_offsets") or []
    for prev_c, next_c in zip(clip_offs, clip_offs[1:]):
        gv = next_c.get("recording_gap_from_previous_clip_ms")
        if gv is not None:
            gaps[(int(prev_c["clip_index"]), int(next_c["clip_index"]))] = float(gv)
    return gaps


def _build_observation(raw: dict[str, Any], synced_frame_map: dict[int, dict[str, Any]]) -> TrackObservation:
    g_frame = int(raw["frame_index"])
    base_tel = dict(raw.get("telemetry") or {})
    synced = synced_frame_map.get(g_frame)
    if synced is not None:
        refreshed = dict(base_tel)
        for key in (
            "latitude",
            "longitude",
            "coordinate_valid",
            "telemetry_match_status",
            "matching_method",
            "matched_telemetry_index",
            "global_subtitle_index",
            "source_subtitle_index",
            "source_srt",
            "source_srt_filename",
            "same_clip_telemetry_range",
            "timestamp_difference_ms",
            "sync_error_ms",
            "ambiguous_match",
            "ambiguous_candidate_indices",
            "original_recording_timestamp",
            "relative_altitude",
            "absolute_altitude",
            "focal_length",
            "camera_orientation",
            "session_id",
        ):
            if key in synced:
                refreshed[key] = synced[key]
        base_tel = refreshed

    return TrackObservation(
        frame_index=g_frame,
        source_frame_index=int(raw.get("source_frame_index", g_frame)),
        timestamp_ms=float(raw["timestamp_ms"]),
        playback_timestamp=str(raw.get("playback_timestamp") or "00:00:00.000"),
        bounding_box=[float(v) for v in raw["bounding_box"]],
        detection_confidence=float(raw["detection_confidence"]),
        detected_class=str(raw.get("detected_class") or "electrical_pole"),
        source_video=str(raw["source_video"]),
        source_clip_index=int(raw.get("source_clip_index", 1)),
        image_width=int(raw.get("image_width", 1920)),
        image_height=int(raw.get("image_height", 1080)),
        sharpness_score=float(raw.get("sharpness_score", 0.0)),
        crop_path=raw.get("crop_path"),
        evidence_frame_path=raw.get("evidence_frame_path"),
        telemetry=base_tel,
        session_id=raw.get("session_id"),
    )


def _resync_session(
    sess_manifest: dict[str, Any],
    merge_report: dict[str, Any],
    output_dir: Path,
    probe_packets: bool = False,
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]], dict[str, Any], dict[str, Any]]:
    srt_entries_map: dict[str, list[Any]] = {}
    srt_reports_map: dict[str, dict[str, Any]] = {}
    video_metadata_map: dict[str, VideoMetadata] = {}

    for clip in sess_manifest.get("clips") or []:
        srt_path = clip.get("srt_path")
        vid_path = clip.get("video_path")
        if srt_path and Path(srt_path).is_file():
            entries, srep = parse_srt_file(srt_path)
            srt_entries_map[str(srt_path)] = entries
            srt_reports_map[str(srt_path)] = srep
        if vid_path:
            fps_float = parse_rational(clip.get("r_frame_rate"))
            res_str = str(clip.get("resolution") or "1920x1080")
            try:
                w_px, h_px = (int(x) for x in res_str.lower().split("x", 1))
            except Exception:
                w_px, h_px = 1920, 1080
            video_metadata_map[str(vid_path)] = VideoMetadata(
                filename=str(clip.get("filename") or Path(vid_path).name),
                source_path=str(vid_path),
                file_size_bytes=0,
                duration_seconds=float(clip.get("duration_seconds") or 0.0),
                frame_count=clip.get("frame_count"),
                r_frame_rate=clip.get("r_frame_rate"),
                r_frame_rate_float=fps_float,
                avg_frame_rate=clip.get("r_frame_rate"),
                avg_frame_rate_float=fps_float,
                width=w_px,
                height=h_px,
                resolution=res_str,
                codec_name=clip.get("codec_name"),
            )

    srt_rep = generate_master_srt(
        sess_manifest,
        srt_entries_map,
        merge_report,
        output_dir=output_dir,
        srt_reports_map=srt_reports_map,
    )
    sync_rep = synchronize_session(
        sess_manifest,
        video_metadata_map,
        merge_report,
        master_telemetry_path=srt_rep["master_telemetry_path"],
        output_dir=output_dir,
        sync_tolerance_ms=settings.sync_tolerance_ms,
        probe_packets=probe_packets,
    )
    telemetry_records = _load_jsonl(Path(srt_rep["master_telemetry_path"]))
    frame_rows = _load_jsonl(Path(sync_rep["frame_mapping_path"]))
    frame_map = {int(r["global_frame_index"]): r for r in frame_rows if "global_frame_index" in r}
    return telemetry_records, frame_map, srt_rep, sync_rep


def recompute_survey_geolocation(
    survey_id: str,
    *,
    apply: bool = False,
    probe_packets: bool = False,
    output_report: Path | None = None,
) -> dict[str, Any]:
    survey_dir = settings.processed_data_dir / survey_id
    manifest_path = survey_dir / "manifests" / "session_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Session manifest not found: {manifest_path}")

    session_manifest = _load_json(manifest_path)

    with SessionLocal() as db:
        ctx = repo.get_survey_context(db, survey_id)
        if ctx is None:
            raise ValueError(f"SurveyRun not found in database: {survey_id}")

        db_assets = list(
            db.scalars(
                select(PhysicalAsset)
                .where(PhysicalAsset.survey_run_id == survey_id)
                .options(
                    selectinload(PhysicalAsset.selected_observations),
                    selectinload(PhysicalAsset.geolocation_estimates),
                    selectinload(PhysicalAsset.review_records),
                )
                .order_by(PhysicalAsset.asset_code)
            ).all()
        )
        db_tracks = list(
            db.scalars(
                select(DetectedAssetTrack)
                .where(DetectedAssetTrack.survey_run_id == survey_id)
                .order_by(DetectedAssetTrack.track_number)
            ).all()
        )
        db_sessions = {
            s.session_code: s
            for s in db.scalars(
                select(RecordingSessionRecord).where(RecordingSessionRecord.survey_run_id == survey_id)
            ).all()
        }

        if not db_assets:
            raise ValueError(f"No persisted PhysicalAsset records found for survey {survey_id}")

        # Build track lookup by track_number from DB or tracks/*.json
        tracks_by_sid_num: dict[tuple[str, int], dict[str, Any]] = {}
        for t_row in db_tracks:
            sid_name = next((k for k, v in db_sessions.items() if v.id == t_row.session_id), "session_001")
            obs_list = json.loads(t_row.observations_json) if t_row.observations_json else []
            tracks_by_sid_num[(sid_name, int(t_row.track_number))] = {
                "track_id": int(t_row.track_number),
                "observations": obs_list,
            }

        for sess_entry in session_manifest.get("sessions") or []:
            sid = sess_entry["session_id"]
            t_json = survey_dir / "tracks" / f"{sid}_tracks.json"
            if t_json.is_file():
                for t_rec in _load_json(t_json):
                    tracks_by_sid_num[(sid, int(t_rec["track_id"]))] = t_rec

        before_summary = {
            "total_assets": len(db_assets),
            "valid_coordinates": sum(1 for a in db_assets if is_valid_coordinate(a.latitude, a.longitude)),
            "status_counts": dict(Counter(a.coordinate_status for a in db_assets)),
            "review_required": sum(1 for a in db_assets if a.review_required),
        }

        temp_ctx = tempfile.TemporaryDirectory(prefix="msedcl_geo_dryrun_")
        try:
            sess_telemetry: dict[str, list[dict[str, Any]]] = {}
            sess_frame_map: dict[str, dict[int, dict[str, Any]]] = {}
            sess_clip_gaps: dict[str, dict[tuple[int, int], float]] = {}
            sess_sync_reports: dict[str, dict[str, Any]] = {}
            sess_srt_reports: dict[str, dict[str, Any]] = {}

            for sess_entry in session_manifest.get("sessions") or []:
                sid = sess_entry["session_id"]
                live_sess_dir = survey_dir / "sessions" / sid
                merge_path = live_sess_dir / "video" / "video_merge_report.json"
                merge_report = _load_json(merge_path) if merge_path.is_file() else {}
                out_dir = live_sess_dir if apply else (Path(temp_ctx.name) / sid)
                out_dir.mkdir(parents=True, exist_ok=True)
                t_recs, f_map, srt_rep, sync_rep = _resync_session(
                    sess_entry,
                    merge_report,
                    output_dir=out_dir,
                    probe_packets=probe_packets,
                )
                sess_telemetry[sid] = t_recs
                sess_frame_map[sid] = f_map
                sess_clip_gaps[sid] = _clip_gaps_from_merge_report(merge_report)
                sess_srt_reports[sid] = srt_rep
                sess_sync_reports[sid] = sync_rep

            frame_cache = BoundedFrameCache(max_entries=16)
            recomputed_bundles: list[dict[str, Any]] = []
            top_view_outcomes: list[dict[str, Any]] = []
            geo_results: list[GeolocationResult] = []

            # Precompute frame pole counts across assets using observation frame_index
            raw_asset_objs: list[tuple[PhysicalAsset, str, PhysicalPoleAsset, dict[str, Any] | None]] = []
            frame_pole_counts_by_sid: dict[str, dict[int, int]] = {}

            for db_asset in db_assets:
                sid = next((k for k, v in db_sessions.items() if v.id == db_asset.session_id), "session_001")
                ev_path = survey_dir / "assets" / db_asset.asset_code / "evidence.json"
                ev_payload = _load_json(ev_path) if ev_path.is_file() else None
                supp_track_ids = [
                    int(tid) for tid in (json.loads(db_asset.supporting_track_ids_json) if db_asset.supporting_track_ids_json else [])
                ]
                allowed_obs_ids = set((ev_payload or {}).get("asset", {}).get("observation_ids") or [])

                obs_objs: list[TrackObservation] = []
                f_map = sess_frame_map.get(sid, {})
                for tid in supp_track_ids:
                    t_rec = tracks_by_sid_num.get((sid, tid))
                    if not t_rec:
                        continue
                    for raw_o in t_rec.get("observations") or []:
                        obs_id = f"{sid}|c{int(raw_o.get('source_clip_index', 1))}|sf{int(raw_o.get('source_frame_index', raw_o['frame_index']))}|gf{int(raw_o['frame_index'])}|{round(float(raw_o['bounding_box'][0]),1)},{round(float(raw_o['bounding_box'][1]),1)},{round(float(raw_o['bounding_box'][2]),1)},{round(float(raw_o['bounding_box'][3]),1)}"
                        if allowed_obs_ids and obs_id not in allowed_obs_ids:
                            continue
                        obs_objs.append(_build_observation(raw_o, f_map))

                # Fallback if allowed_obs_ids filtered everything
                if not obs_objs:
                    for tid in supp_track_ids:
                        t_rec = tracks_by_sid_num.get((sid, tid))
                        if t_rec:
                            for raw_o in t_rec.get("observations") or []:
                                obs_objs.append(_build_observation(raw_o, f_map))

                if not obs_objs:
                    raise ValueError(f"Could not reconstruct observations for {db_asset.asset_code}")

                pole_asset = PhysicalPoleAsset(
                    internal_asset_id=(ev_payload or {}).get("internal_asset_id") or f"recompute_{db_asset.asset_code}",
                    asset_id=db_asset.asset_code,
                    supporting_track_ids=supp_track_ids,
                    observations=obs_objs,
                    association_status=db_asset.association_status,
                    session_id=sid,
                    source_clip_indices=sorted({o.source_clip_index for o in obs_objs}),
                )
                raw_asset_objs.append((db_asset, sid, pole_asset, ev_payload))
                fpc = frame_pole_counts_by_sid.setdefault(sid, {})
                for fi in {o.frame_index for o in obs_objs}:
                    fpc[fi] = fpc.get(fi, 0) + 1

            for db_asset, sid, pole_asset, ev_payload in raw_asset_objs:
                top_view, _, tv_out = select_best_top_view_with_report(
                    pole_asset,
                    frame_cache=frame_cache,
                    require_synchronized_telemetry=True,
                    require_source_image=True,
                )
                top_view_outcomes.append(tv_out)

                geo_res = estimate_pole_geolocation(
                    asset=pole_asset,
                    top_view=top_view,
                    telemetry_records=sess_telemetry[sid],
                    frame_pole_counts=frame_pole_counts_by_sid.get(sid),
                    validated_clip_gaps_ms=sess_clip_gaps.get(sid) or None,
                )

                verified_preserved = _is_manually_verified(db_asset)
                if verified_preserved:
                    geo_res = GeolocationResult(
                        asset_id=db_asset.asset_code,
                        latitude=db_asset.latitude,
                        longitude=db_asset.longitude,
                        coordinate_method=db_asset.coordinate_method or "authorized_human_review",
                        coordinate_status="verified",
                        coordinate_evidence_status="manually_verified",
                        selected_frame_index=top_view.frame_index,
                        selected_telemetry_index=(
                            db_asset.geolocation_estimates[-1].selected_telemetry_index
                            if db_asset.geolocation_estimates
                            else None
                        ),
                        source_video=db_asset.source_video or top_view.source_video,
                        source_srt=db_asset.source_srt,
                        gps_neighbourhood_size=geo_res.gps_neighbourhood_size,
                        gps_repeat_count=geo_res.gps_repeat_count,
                        gps_cluster_size=geo_res.gps_cluster_size,
                        gps_dispersion_meters=db_asset.gps_dispersion_meters,
                        top_view_suitability=top_view.suitability_score,
                        coordinate_quality_score=float(db_asset.coordinate_quality_score or 1.0),
                        review_required=False,
                        review_reason=None,
                        diagnostic_windows=geo_res.diagnostic_windows,
                        supporting_evidence={
                            **geo_res.supporting_evidence,
                            "verified_preserved": True,
                            "coordinate_evidence_status": "manually_verified",
                        },
                    )

                geo_results.append(geo_res)
                recomputed_bundles.append(
                    {
                        "db_asset": db_asset,
                        "sid": sid,
                        "pole_asset": pole_asset,
                        "top_view": top_view,
                        "top_view_out": tv_out,
                        "geo_res": geo_res,
                        "verified_preserved": verified_preserved,
                        "ev_payload": ev_payload,
                        "ev_path": survey_dir / "assets" / db_asset.asset_code / "evidence.json",
                    }
                )

            conflict_report = detect_coordinate_conflicts(geo_results)
            non_verified_results = [b["geo_res"] for b in recomputed_bundles if not b["verified_preserved"]]
            apply_coordinate_conflicts_to_results(non_verified_results, conflict_report)

            tv_report = build_top_view_selection_report(top_view_outcomes)
            geo_report = build_geolocation_selection_report(geo_results, conflict_report)

            comparisons: list[dict[str, Any]] = []
            for b in recomputed_bundles:
                da: PhysicalAsset = b["db_asset"]
                gr: GeolocationResult = b["geo_res"]
                tv = b["top_view"]
                comparisons.append(
                    {
                        "asset_code": da.asset_code,
                        "predicted_class": da.predicted_class,
                        "classification_confidence": da.classification_confidence,
                        "verified_preserved": b["verified_preserved"],
                        "before": {
                            "latitude": da.latitude,
                            "longitude": da.longitude,
                            "coordinate_status": da.coordinate_status,
                            "coordinate_quality_score": da.coordinate_quality_score,
                            "review_required": da.review_required,
                        },
                        "after": {
                            "latitude": gr.latitude,
                            "longitude": gr.longitude,
                            "coordinate_status": gr.coordinate_status,
                            "coordinate_evidence_status": gr.coordinate_evidence_status,
                            "coordinate_quality_score": gr.coordinate_quality_score,
                            "gps_dispersion_meters": gr.gps_dispersion_meters,
                            "gps_repeat_count": gr.gps_repeat_count,
                            "selected_frame_index": gr.selected_frame_index,
                            "selected_telemetry_index": gr.selected_telemetry_index,
                            "valid_top_view": tv.is_valid_top_view,
                            "viewpoint_evidence_level": (tv.evidence or {}).get("viewpoint_evidence_level"),
                            "source_video": Path(gr.source_video).name if gr.source_video else None,
                            "source_srt": Path(gr.source_srt).name if gr.source_srt else None,
                            "review_required": gr.review_required,
                            "review_reason": gr.review_reason,
                        },
                    }
                )

            after_summary = {
                "total_assets": len(geo_results),
                "valid_coordinates": sum(1 for g in geo_results if is_valid_coordinate(g.latitude, g.longitude)),
                "unavailable_coordinates": sum(1 for g in geo_results if not is_valid_coordinate(g.latitude, g.longitude)),
                "status_counts": dict(Counter(g.coordinate_status for g in geo_results)),
                "evidence_status_counts": dict(Counter(g.coordinate_evidence_status for g in geo_results)),
                "review_required": sum(1 for g in geo_results if g.review_required),
                "coordinate_conflicts_total": int(conflict_report.get("total_conflicts") or 0),
                "conflicting_assets_count": int(conflict_report.get("conflicting_asset_count") or 0),
                "verified_preserved_count": sum(1 for b in recomputed_bundles if b["verified_preserved"]),
            }

            result_payload: dict[str, Any] = {
                "survey_id": survey_id,
                "mode": "apply" if apply else "dry_run",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "before_summary": before_summary,
                "after_summary": after_summary,
                "telemetry_sync_summary": {
                    sid: {
                        "total_video_frames": srep.get("total_video_frames"),
                        "matched_frames": srep.get("matched_frames"),
                        "missing_coordinate_frames": srep.get("missing_coordinate_frames"),
                        "verification_status": srep.get("verification_status"),
                    }
                    for sid, srep in sess_sync_reports.items()
                },
                "top_view_report_summary": tv_report.get("summary"),
                "geolocation_report_summary": geo_report.get("summary"),
                "conflict_summary": {
                    "total_conflicts": conflict_report.get("total_conflicts"),
                    "conflicting_asset_count": conflict_report.get("conflicting_asset_count"),
                    "conflicts": conflict_report.get("conflicts"),
                },
                "asset_comparisons": comparisons,
            }

            if apply:
                # 1. Backup SQLite DB if applicable
                backup_path_str: str | None = None
                db_file = Path(settings.database_path)
                if db_file.is_file():
                    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                    backup_dir = db_file.parent / "backups"
                    backup_dir.mkdir(parents=True, exist_ok=True)
                    backup_path = backup_dir / f"{db_file.stem}_backup_{ts_tag}{db_file.suffix}"
                    shutil.copy2(db_file, backup_path)
                    backup_path_str = str(backup_path)
                result_payload["database_backup_path"] = backup_path_str

                # 2. Save Phase 5B/5C report artifacts
                reports_dir = survey_dir / "reports"
                save_top_view_selection_artifacts(top_view_outcomes, tv_report, reports_dir)
                save_geolocation_artifacts(geo_results, conflict_report, geo_report, reports_dir)

                # 3. Single DB transaction updating ONLY geolocation fields + top_view SelectedObservation + GeolocationEstimate
                try:
                    for b in recomputed_bundles:
                        da = b["db_asset"]
                        gr = b["geo_res"]
                        tv = b["top_view"]
                        if b["verified_preserved"]:
                            continue

                        da.latitude = gr.latitude
                        da.longitude = gr.longitude
                        da.coordinate_method = gr.coordinate_method
                        da.coordinate_status = gr.coordinate_status
                        da.coordinate_quality_score = gr.coordinate_quality_score
                        da.gps_dispersion_meters = gr.gps_dispersion_meters
                        da.source_video = gr.source_video or da.source_video
                        da.source_srt = gr.source_srt
                        da.source_frame_index = tv.source_frame_index
                        da.global_frame_index = gr.selected_frame_index
                        prov = (gr.supporting_evidence or {}).get("provenance") or {}
                        if prov.get("recording_timestamp"):
                            da.recording_timestamp = prov["recording_timestamp"]

                        cls_obs = next((o for o in da.selected_observations if o.view_type == "classification_view"), None)
                        combined_review_req = bool(
                            gr.review_required
                            or (cls_obs.requires_review if cls_obs else False)
                            or da.association_status in {"ambiguous_requires_review", "potential_duplicate", "uncertain_identity", "requires_review"}
                        )
                        combined_reasons = [r for r in [gr.review_reason, cls_obs.review_reason if cls_obs else None] if r]
                        da.review_required = combined_review_req
                        da.review_reason = "; ".join(dict.fromkeys(combined_reasons)) if combined_reasons else None

                        # Update or insert top_view SelectedObservation ONLY (never touch classification_view!)
                        top_obs_row = next((o for o in da.selected_observations if o.view_type == "top_view"), None)
                        if top_obs_row is not None:
                            top_obs_row.frame_index = tv.frame_index
                            top_obs_row.source_frame_index = tv.source_frame_index
                            top_obs_row.timestamp_ms = tv.timestamp_ms
                            top_obs_row.playback_timestamp = tv.playback_timestamp
                            top_obs_row.source_video = tv.source_video
                            top_obs_row.bbox_json = json.dumps(tv.bounding_box)
                            top_obs_row.detection_confidence = tv.detection_confidence
                            top_obs_row.suitability_score = tv.suitability_score
                            top_obs_row.selection_method = tv.selection_method
                            top_obs_row.evidence_json = json.dumps(tv.evidence)
                            top_obs_row.requires_review = tv.requires_review
                            top_obs_row.review_reason = tv.review_reason
                        else:
                            db.add(
                                SelectedObservation(
                                    physical_asset_id=da.id,
                                    view_type="top_view",
                                    frame_index=tv.frame_index,
                                    source_frame_index=tv.source_frame_index,
                                    timestamp_ms=tv.timestamp_ms,
                                    playback_timestamp=tv.playback_timestamp,
                                    source_video=tv.source_video,
                                    bbox_json=json.dumps(tv.bounding_box),
                                    detection_confidence=tv.detection_confidence,
                                    suitability_score=tv.suitability_score,
                                    selection_method=tv.selection_method,
                                    image_path=tv.image_path,
                                    evidence_json=json.dumps(tv.evidence),
                                    requires_review=tv.requires_review,
                                    review_reason=tv.review_reason,
                                )
                            )

                        db.add(
                            GeolocationEstimate(
                                physical_asset_id=da.id,
                                latitude=gr.latitude,
                                longitude=gr.longitude,
                                coordinate_method=gr.coordinate_method,
                                coordinate_status=gr.coordinate_status,
                                selected_frame_index=gr.selected_frame_index,
                                selected_telemetry_index=gr.selected_telemetry_index,
                                source_video=gr.source_video,
                                source_srt=gr.source_srt,
                                gps_neighbourhood_size=gr.gps_neighbourhood_size,
                                gps_repeat_count=gr.gps_repeat_count,
                                gps_cluster_size=gr.gps_cluster_size,
                                gps_dispersion_meters=gr.gps_dispersion_meters,
                                top_view_suitability=gr.top_view_suitability,
                                coordinate_quality_score=gr.coordinate_quality_score,
                                review_required=gr.review_required,
                                review_reason=gr.review_reason,
                                diagnostics_json=json.dumps(
                                    {
                                        "diagnostic_windows": gr.diagnostic_windows,
                                        "supporting_evidence": gr.supporting_evidence,
                                    }
                                ),
                            )
                        )

                        # Update asset evidence.json geolocation & top_view keys without touching full_view/classification
                        if b["ev_path"].is_file() and isinstance(b["ev_payload"], dict):
                            evp = dict(b["ev_payload"])
                            evp["top_view"] = {
                                "view_type": tv.view_type,
                                "frame_index": tv.frame_index,
                                "source_frame_index": tv.source_frame_index,
                                "timestamp_ms": tv.timestamp_ms,
                                "playback_timestamp": tv.playback_timestamp,
                                "source_video": tv.source_video,
                                "bounding_box": tv.bounding_box,
                                "detection_confidence": tv.detection_confidence,
                                "suitability_score": tv.suitability_score,
                                "selection_method": tv.selection_method,
                                "image_path": tv.image_path,
                                "evidence": tv.evidence,
                                "requires_review": tv.requires_review,
                                "review_reason": tv.review_reason,
                                "is_valid_top_view": tv.is_valid_top_view,
                            }
                            evp["geolocation"] = gr.to_dict()
                            b["ev_path"].write_text(json.dumps(evp, indent=2, ensure_ascii=False), encoding="utf-8")

                    for sid, db_sess in db_sessions.items():
                        if sid in sess_srt_reports and sid in sess_sync_reports:
                            db_sess.master_srt_path = sess_srt_reports[sid]["master_srt_path"]
                            db_sess.master_telemetry_path = sess_srt_reports[sid]["master_telemetry_path"]
                            db_sess.frame_mapping_path = sess_sync_reports[sid]["frame_mapping_path"]

                    db.commit()
                except Exception:
                    db.rollback()
                    raise

            if output_report is not None:
                output_report.parent.mkdir(parents=True, exist_ok=True)
                output_report.write_text(json.dumps(result_payload, indent=2, ensure_ascii=False), encoding="utf-8")

            return result_payload
        finally:
            temp_ctx.cleanup()


def _print_summary(res: dict[str, Any]) -> None:
    bef = res["before_summary"]
    aft = res["after_summary"]
    print(f"Survey ID: {res['survey_id']} | Mode: {res['mode']}")
    print(f"Before -> valid_coords={bef['valid_coordinates']}/{bef['total_assets']}, statuses={bef['status_counts']}")
    print(
        f"After  -> valid_coords={aft['valid_coordinates']}/{aft['total_assets']}, "
        f"unavailable={aft['unavailable_coordinates']}, statuses={aft['status_counts']}, "
        f"evidence={aft['evidence_status_counts']}, conflicts={aft['coordinate_conflicts_total']}"
    )
    print("\nFirst 10 assets:")
    print(f"{'Asset':<10} {'Class':<12} {'Before':<24} {'After':<28} {'Quality':<8} {'Status':<16} {'EvidenceStatus'}")
    for c in res["asset_comparisons"][:10]:
        b = c["before"]
        a = c["after"]
        b_coord = f"{b['latitude']:.6f},{b['longitude']:.6f}" if b["latitude"] is not None and b["longitude"] is not None else "Unavailable"
        a_coord = f"{a['latitude']:.8f},{a['longitude']:.8f}" if a["latitude"] is not None and a["longitude"] is not None else "Unavailable"
        print(
            f"{c['asset_code']:<10} {str(c['predicted_class'] or '-'):<12} "
            f"{b_coord:<24} {a_coord:<28} {a['coordinate_quality_score']:<8.4f} "
            f"{a['coordinate_status']:<16} {a['coordinate_evidence_status']}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Recompute pole geolocation for a completed survey without rerunning ML inference.")
    parser.add_argument("--survey-id", required=True, help="SurveyRun UUID to recompute.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Simulate recomputation and print/export comparison without modifying DB (default).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply recomputed geolocation to DB (with SQLite backup) and Phase 5B/5C reports.",
    )
    parser.add_argument(
        "--probe-packets",
        action="store_true",
        help="Run ffprobe packet probing during resynchronization (off by default for fast offline recompute).",
    )
    parser.add_argument("--output-report", type=Path, default=None, help="Optional JSON path to save detailed dry-run/apply comparison.")
    args = parser.parse_args()

    res = recompute_survey_geolocation(
        args.survey_id,
        apply=bool(args.apply),
        probe_packets=bool(args.probe_packets),
        output_report=args.output_report,
    )
    _print_summary(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
