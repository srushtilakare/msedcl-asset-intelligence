"""Cached-artifact offline pipeline replay & Experiments A-F comparison utility.

Loads persisted RT-DETR detections (never re-running detector inference), refreshes
SRT/telemetry synchronization using the fixed SRT parser, replays:
  detections -> tracking -> tracklet association -> physical asset grouping
  -> full/top view selection -> geolocation -> cached classification reconciliation
  -> pole candidate verification

Default mode is strictly non-destructive dry-run writing experimental comparison artifacts
without modifying original detections or SQLite survey records.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from backend.app.core.config import settings
from backend.app.database.models import PhysicalAsset, RecordingSessionRecord, ReviewRecord
from backend.app.database.session import SessionLocal
from backend.app.engines.detection.pole_detector import PoleDetectionRecord, is_supported_pole_class
from backend.app.engines.classification.pole_classifier import _normalized_entropy
from backend.app.engines.geolocation.geo_utils import is_valid_coordinate
from backend.app.engines.geolocation.geolocation_reports import (
    apply_coordinate_conflicts_to_results,
    detect_coordinate_conflicts,
)
from backend.app.engines.geolocation.pole_geolocation import estimate_pole_geolocation
from backend.app.engines.telemetry.master_srt import generate_master_srt
from backend.app.engines.telemetry.srt_parser import parse_srt_file
from backend.app.engines.telemetry.synchronizer import synchronize_session
from backend.app.engines.tracking.asset_associator import (
    PhysicalPoleAsset,
    group_physical_pole_assets,
    resolve_asset_grouping_config,
)
from backend.app.engines.tracking.candidate_verifier import (
    CandidateVerificationResult,
    resolve_candidate_verification_config,
    verify_physical_pole_candidate,
)
from backend.app.engines.tracking.full_view_selector import BoundedFrameCache
from backend.app.engines.tracking.physical_evaluator import (
    evaluate_physical_assets,
    load_ground_truth_file,
)
from backend.app.engines.tracking.tracker import ByteTrackStyleTracker, PoleTrack
from backend.app.engines.tracking.tracklet_associator import (
    associate_tracklets,
    resolve_tracklet_association_config,
)
from backend.app.engines.tracking.view_selector import (
    select_best_classification_view,
    select_best_top_view_with_report,
)
from backend.app.engines.video.metadata import VideoMetadata, parse_rational


EXPERIMENT_PRESETS: dict[str, dict[str, Any]] = {
    "A_baseline": {
        "label": "Experiment A — Existing Baseline (test_last06 effective config)",
        "suppress_same_frame_duplicates": False,
        "enable_camera_motion_compensation": False,
        "max_center_distance_ratio": 0.22,
        "local_dist_ratio_limit": 2.4,
        "spatial_min_score": 0.45,
        "min_scale_similarity": 0.45,
        "tracklet_association_enabled": False,
        "tracklet_auto_accept_threshold": 0.65,
        "asset_grouping_auto_merge_enabled": False,
        "candidate_verification_enabled": False,
    },
    "B_improved_tracking": {
        "label": "Experiment B — Improved Temporal Tracking & Same-Frame Dedup",
        "suppress_same_frame_duplicates": True,
        "enable_camera_motion_compensation": True,
        "max_center_distance_ratio": 0.28,
        "local_dist_ratio_limit": 3.5,
        "spatial_min_score": 0.34,
        "min_scale_similarity": 0.32,
        "tracklet_association_enabled": False,
        "tracklet_auto_accept_threshold": 0.65,
        "asset_grouping_auto_merge_enabled": False,
        "candidate_verification_enabled": False,
    },
    "C_tracklet_association": {
        "label": "Experiment C — Improved Tracking + Tracklet Association",
        "suppress_same_frame_duplicates": True,
        "enable_camera_motion_compensation": True,
        "max_center_distance_ratio": 0.28,
        "local_dist_ratio_limit": 3.5,
        "spatial_min_score": 0.34,
        "min_scale_similarity": 0.32,
        "tracklet_association_enabled": True,
        "tracklet_auto_accept_threshold": 0.65,
        "asset_grouping_auto_merge_enabled": False,
        "candidate_verification_enabled": False,
    },
    "D_conflict_safe_grouping": {
        "label": "Experiment D — Improved Tracking + Tracklet + Conflict-Safe Grouping",
        "suppress_same_frame_duplicates": True,
        "enable_camera_motion_compensation": True,
        "max_center_distance_ratio": 0.28,
        "local_dist_ratio_limit": 3.5,
        "spatial_min_score": 0.34,
        "min_scale_similarity": 0.32,
        "tracklet_association_enabled": True,
        "tracklet_auto_accept_threshold": 0.62,
        "asset_grouping_auto_merge_enabled": True,
        "candidate_verification_enabled": False,
    },
    "E_candidate_verification": {
        "label": "Experiment E — Baseline Tracking/Grouping + Candidate Verification",
        "suppress_same_frame_duplicates": False,
        "enable_camera_motion_compensation": False,
        "max_center_distance_ratio": 0.22,
        "local_dist_ratio_limit": 2.4,
        "spatial_min_score": 0.45,
        "min_scale_similarity": 0.45,
        "tracklet_association_enabled": False,
        "tracklet_auto_accept_threshold": 0.65,
        "asset_grouping_auto_merge_enabled": False,
        "candidate_verification_enabled": True,
    },
    "F_combined": {
        "label": "Experiment F — Combined Tracking, Tracklet, Grouping & Verification",
        "suppress_same_frame_duplicates": True,
        "enable_camera_motion_compensation": True,
        "max_center_distance_ratio": 0.28,
        "local_dist_ratio_limit": 3.5,
        "spatial_min_score": 0.34,
        "min_scale_similarity": 0.32,
        "tracklet_association_enabled": True,
        "tracklet_auto_accept_threshold": 0.62,
        "asset_grouping_auto_merge_enabled": True,
        "candidate_verification_enabled": True,
    },
    "G_conf_060_combined": {
        "label": "Experiment G — Conf >= 0.60 Acceptance + Support >= 0.35 + No Low-Conf New Tracks",
        "suppress_same_frame_duplicates": True,
        "enable_camera_motion_compensation": True,
        "max_center_distance_ratio": 0.28,
        "local_dist_ratio_limit": 3.5,
        "spatial_min_score": 0.34,
        "min_scale_similarity": 0.32,
        "tracklet_association_enabled": True,
        "tracklet_auto_accept_threshold": 0.62,
        "asset_grouping_auto_merge_enabled": True,
        "candidate_verification_enabled": True,
        "acceptance_threshold": 0.60,
        "support_threshold": 0.35,
        "allow_low_confidence_new_tracks": False,
        "same_frame_iou_threshold": 0.50,
    },
    "P9_A_current_retest": {
        "label": "P9-A — Current Retest Baseline (0.25 runtime override, dedup/assoc off)",
        "suppress_same_frame_duplicates": False,
        "enable_camera_motion_compensation": False,
        "max_center_distance_ratio": 0.22,
        "local_dist_ratio_limit": 2.4,
        "spatial_min_score": 0.45,
        "min_scale_similarity": 0.45,
        "tracklet_association_enabled": False,
        "tracklet_auto_accept_threshold": 0.65,
        "asset_grouping_auto_merge_enabled": False,
        "candidate_verification_enabled": True,
        "acceptance_threshold": 0.25,
        "support_threshold": 0.25,
        "allow_low_confidence_new_tracks": True,
        "same_frame_iou_threshold": 0.50,
    },
    "P9_B_conf_enforced": {
        "label": "P9-B — Confidence Enforced Only (>=0.60 init, >=0.35 support, no low-conf new tracks)",
        "suppress_same_frame_duplicates": False,
        "enable_camera_motion_compensation": False,
        "max_center_distance_ratio": 0.22,
        "local_dist_ratio_limit": 2.4,
        "spatial_min_score": 0.45,
        "min_scale_similarity": 0.45,
        "tracklet_association_enabled": False,
        "tracklet_auto_accept_threshold": 0.65,
        "asset_grouping_auto_merge_enabled": False,
        "candidate_verification_enabled": False,
        "acceptance_threshold": 0.60,
        "support_threshold": 0.35,
        "allow_low_confidence_new_tracks": False,
        "same_frame_iou_threshold": 0.50,
    },
    "P9_C_conf_plus_same_frame_dedup": {
        "label": "P9-C — Confidence Enforced + Same-Frame Box Dedup",
        "suppress_same_frame_duplicates": True,
        "enable_camera_motion_compensation": False,
        "max_center_distance_ratio": 0.22,
        "local_dist_ratio_limit": 2.4,
        "spatial_min_score": 0.45,
        "min_scale_similarity": 0.45,
        "tracklet_association_enabled": False,
        "tracklet_auto_accept_threshold": 0.65,
        "asset_grouping_auto_merge_enabled": False,
        "candidate_verification_enabled": False,
        "acceptance_threshold": 0.60,
        "support_threshold": 0.35,
        "allow_low_confidence_new_tracks": False,
        "same_frame_iou_threshold": 0.50,
    },
    "P9_D_conf_plus_temporal_tracking": {
        "label": "P9-D — Confidence + Same-Frame Dedup + Temporal Tracking & Tracklet Assoc",
        "suppress_same_frame_duplicates": True,
        "enable_camera_motion_compensation": True,
        "max_center_distance_ratio": 0.28,
        "local_dist_ratio_limit": 3.5,
        "spatial_min_score": 0.34,
        "min_scale_similarity": 0.32,
        "tracklet_association_enabled": True,
        "tracklet_auto_accept_threshold": 0.62,
        "asset_grouping_auto_merge_enabled": False,
        "candidate_verification_enabled": False,
        "acceptance_threshold": 0.60,
        "support_threshold": 0.35,
        "allow_low_confidence_new_tracks": False,
        "same_frame_iou_threshold": 0.50,
    },
    "P9_E_conf_plus_asset_dedup": {
        "label": "P9-E — Confidence + Temporal Tracking + Visual/Geo Physical Asset Dedup",
        "suppress_same_frame_duplicates": True,
        "enable_camera_motion_compensation": True,
        "max_center_distance_ratio": 0.28,
        "local_dist_ratio_limit": 3.5,
        "spatial_min_score": 0.34,
        "min_scale_similarity": 0.32,
        "tracklet_association_enabled": True,
        "tracklet_auto_accept_threshold": 0.62,
        "asset_grouping_auto_merge_enabled": True,
        "candidate_verification_enabled": False,
        "acceptance_threshold": 0.60,
        "support_threshold": 0.35,
        "allow_low_confidence_new_tracks": False,
        "same_frame_iou_threshold": 0.50,
    },
    "P9_F_combined_plus_verification": {
        "label": "P9-F — Combined Confidence + Same-Frame Dedup + Tracking + Asset Dedup + Non-Pole Verif",
        "suppress_same_frame_duplicates": True,
        "enable_camera_motion_compensation": True,
        "max_center_distance_ratio": 0.28,
        "local_dist_ratio_limit": 3.5,
        "spatial_min_score": 0.34,
        "min_scale_similarity": 0.32,
        "tracklet_association_enabled": True,
        "tracklet_auto_accept_threshold": 0.62,
        "asset_grouping_auto_merge_enabled": True,
        "candidate_verification_enabled": True,
        "acceptance_threshold": 0.60,
        "support_threshold": 0.35,
        "allow_low_confidence_new_tracks": False,
        "same_frame_iou_threshold": 0.50,
    },
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _clip_gaps_from_merge_report(merge_report: dict[str, Any]) -> dict[tuple[int, int], float]:
    gaps: dict[tuple[int, int], float] = {}
    for prev_c, next_c in zip(merge_report.get("clip_offsets") or [], (merge_report.get("clip_offsets") or [])[1:]):
        gv = next_c.get("recording_gap_from_previous_clip_ms")
        if gv is not None:
            gaps[(int(prev_c["clip_index"]), int(next_c["clip_index"]))] = float(gv)
    return gaps


def _prepare_resynced_telemetry(
    session_manifest: dict[str, Any],
    survey_dir: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[int, dict[str, Any]]], dict[str, dict[tuple[int, int], float]]]:
    telemetry_by_sid: dict[str, list[dict[str, Any]]] = {}
    frame_map_by_sid: dict[str, dict[int, dict[str, Any]]] = {}
    clip_gaps_by_sid: dict[str, dict[tuple[int, int], float]] = {}

    with tempfile.TemporaryDirectory(prefix="msedcl_replay_tel_") as tmp:
        for sess in session_manifest.get("sessions") or []:
            sid = sess["session_id"]
            merge_path = survey_dir / "sessions" / sid / "video" / "video_merge_report.json"
            merge_report = _load_json(merge_path) if merge_path.is_file() else {}
            srt_entries_map: dict[str, list[Any]] = {}
            srt_reports_map: dict[str, Any] = {}
            video_metadata_map: dict[str, VideoMetadata] = {}
            for clip in sess.get("clips") or []:
                sp = clip.get("srt_path")
                vp = clip.get("video_path")
                if sp and Path(sp).is_file():
                    entries, srep = parse_srt_file(sp)
                    srt_entries_map[str(Path(sp).resolve())] = entries
                    srt_reports_map[str(Path(sp).resolve())] = srep
                if vp:
                    fps_val = parse_rational(clip.get("r_frame_rate"))
                    res_s = str(clip.get("resolution") or "1920x1080")
                    try:
                        wx, hx = (int(x) for x in res_s.lower().split("x", 1))
                    except Exception:
                        wx, hx = 1920, 1080
                    video_metadata_map[str(vp)] = VideoMetadata(
                        filename=str(clip.get("filename") or Path(vp).name),
                        source_path=str(vp),
                        file_size_bytes=0,
                        duration_seconds=float(clip.get("duration_seconds") or 0.0),
                        frame_count=clip.get("frame_count"),
                        r_frame_rate=clip.get("r_frame_rate"),
                        r_frame_rate_float=fps_val,
                        avg_frame_rate=clip.get("r_frame_rate"),
                        avg_frame_rate_float=fps_val,
                        width=wx,
                        height=hx,
                        resolution=res_s,
                        codec_name=clip.get("codec_name"),
                    )
            out_dir = Path(tmp) / sid
            out_dir.mkdir(parents=True, exist_ok=True)
            srt_rep = generate_master_srt(sess, srt_entries_map, merge_report, output_dir=out_dir, srt_reports_map=srt_reports_map)
            sync_rep = synchronize_session(
                sess,
                video_metadata_map,
                merge_report,
                master_telemetry_path=srt_rep["master_telemetry_path"],
                output_dir=out_dir,
                sync_tolerance_ms=settings.sync_tolerance_ms,
                probe_packets=False,
            )
            telemetry_by_sid[sid] = _load_jsonl(Path(srt_rep["master_telemetry_path"]))
            frows = _load_jsonl(Path(sync_rep["frame_mapping_path"]))
            frame_map_by_sid[sid] = {int(r["global_frame_index"]): r for r in frows if "global_frame_index" in r}
            clip_gaps_by_sid[sid] = _clip_gaps_from_merge_report(merge_report)

    return telemetry_by_sid, frame_map_by_sid, clip_gaps_by_sid


def _obs_bbox_key(source_video: str | None, frame_index: int, bbox: list[float]) -> tuple[str, int, float, float, float, float]:
    return (
        Path(str(source_video or "")).name,
        int(frame_index),
        round(float(bbox[0]), 1),
        round(float(bbox[1]), 1),
        round(float(bbox[2]), 1),
        round(float(bbox[3]), 1),
    )


def _load_existing_classification_lookup(
    survey_id: str,
    tracks_by_sid: dict[str, list[dict[str, Any]]],
) -> tuple[dict[tuple[str, int], dict[str, Any]], dict[tuple[str, int, float, float, float, float], str], dict[str, str], list[dict[str, Any]]]:
    """Map `(session_code, original_track_id) -> cls_info`, obs key -> `asset_code`, and return raw DB asset summaries."""
    cls_by_orig_tid: dict[tuple[str, int], dict[str, Any]] = {}
    obs_to_orig_code: dict[tuple[str, int, float, float, float, float], str] = {}
    manual_review_by_code: dict[str, str] = {}
    existing_db_assets: list[dict[str, Any]] = []

    with SessionLocal() as db:
        sess_code_by_db_id: dict[str, str] = {}
        for rs in db.scalars(
            select(RecordingSessionRecord).where(RecordingSessionRecord.survey_run_id == survey_id)
        ).all():
            sess_code_by_db_id[rs.id] = rs.session_code

        db_assets = list(
            db.scalars(
                select(PhysicalAsset)
                .where(PhysicalAsset.survey_run_id == survey_id)
                .options(
                    selectinload(PhysicalAsset.classification_results),
                    selectinload(PhysicalAsset.review_records),
                )
                .order_by(PhysicalAsset.asset_code)
            ).all()
        )
        tmap: dict[tuple[str, int], dict[str, Any]] = {}
        for sid, tlist in tracks_by_sid.items():
            for t in tlist:
                tmap[(sid, int(t["track_id"]))] = t

        for a in db_assets:
            sid_code = sess_code_by_db_id.get(a.session_id or "", "session_001")
            tids = json.loads(a.supporting_track_ids_json or "[]")
            cr = a.classification_results[-1] if a.classification_results else None
            probs = json.loads(cr.probabilities_json) if (cr and cr.probabilities_json) else {}
            latest_rev = sorted(a.review_records, key=lambda r: r.created_at)[-1] if a.review_records else None
            if latest_rev is not None:
                manual_review_by_code[a.asset_code] = latest_rev.decision
            obs_confs: list[float] = []
            obs_cnt = 0
            for tid in tids:
                tr_d = tmap.get((sid_code, int(tid)))
                if tr_d:
                    for o in tr_d.get("observations") or []:
                        obs_cnt += 1
                        if o.get("detection_confidence") is not None:
                            obs_confs.append(float(o["detection_confidence"]))
            info = {
                "asset_code": a.asset_code,
                "session_code": sid_code,
                "predicted_class": a.predicted_class,
                "classification_confidence": a.classification_confidence,
                "probabilities": probs,
                "manual_decision": latest_rev.decision if latest_rev else None,
            }
            existing_db_assets.append(
                {
                    "asset_code": a.asset_code,
                    "session_code": sid_code,
                    "predicted_class": a.predicted_class,
                    "classification_confidence": a.classification_confidence,
                    "selected_detection_confidence": a.detection_confidence,
                    "max_detection_confidence": max(obs_confs) if obs_confs else (a.detection_confidence or 0.0),
                    "min_detection_confidence": min(obs_confs) if obs_confs else (a.detection_confidence or 0.0),
                    "observation_count": obs_cnt or 1,
                    "association_status": a.association_status,
                    "review_required": bool(a.review_required),
                    "review_decision": latest_rev.decision if latest_rev else None,
                    "source_video": Path(a.source_video).name if a.source_video else "",
                    "global_frame_index": a.global_frame_index,
                    "classification_image_path": a.classification_image_path,
                    "probabilities": probs,
                }
            )
            for tid in tids:
                cls_by_orig_tid[(sid_code, int(tid))] = info
                tr_d = tmap.get((sid_code, int(tid)))
                if tr_d:
                    for o in tr_d.get("observations") or []:
                        key = _obs_bbox_key(o.get("source_video"), int(o["frame_index"]), o["bounding_box"])
                        obs_to_orig_code[key] = a.asset_code

    return cls_by_orig_tid, obs_to_orig_code, manual_review_by_code, existing_db_assets


def _reconcile_cached_classification(
    asset: PhysicalPoleAsset,
    cls_by_orig_tid: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    """Reconcile already-computed classification evidence across merged member tracks (zero ConvNeXt calls)."""
    member_cls: list[dict[str, Any]] = []
    sid = asset.session_id or "session_001"
    for tid in asset.supporting_track_ids:
        c = cls_by_orig_tid.get((sid, int(tid)))
        if c and c.get("predicted_class"):
            member_cls.append(c)

    if not member_cls:
        return {
            "predicted_class": None,
            "classification_confidence": None,
            "probabilities": {},
            "observation_agreement": None,
            "entropy": None,
            "top2_margin": None,
            "requires_reclassification_check": True,
        }

    # Quality/probability-weighted consensus without blindly picking highest confidence
    agg_probs: dict[str, float] = {}
    class_votes: Counter[str] = Counter()
    for mc in member_cls:
        pcls = str(mc["predicted_class"])
        class_votes[pcls] += 1
        probs = mc.get("probabilities") or {pcls: float(mc.get("classification_confidence") or 0.5)}
        for k, v in probs.items():
            agg_probs[k] = agg_probs.get(k, 0.0) + float(v)

    total = sum(agg_probs.values())
    if total > 0:
        agg_probs = {k: round(v / total, 4) for k, v in agg_probs.items()}
    else:
        agg_probs = {}

    if agg_probs:
        best_cls = max(agg_probs.items(), key=lambda kv: kv[1])[0]
        best_conf = float(agg_probs[best_cls])
    else:
        best_cls = class_votes.most_common(1)[0][0]
        best_conf = float(member_cls[0].get("classification_confidence") or 0.0)

    agreement = class_votes[best_cls] / max(1, len(member_cls))
    sorted_p = sorted((float(v) for v in agg_probs.values()), reverse=True) if agg_probs else []
    top2_margin = round(sorted_p[0] - sorted_p[1], 4) if len(sorted_p) >= 2 else None
    entropy = round(_normalized_entropy(agg_probs), 4) if agg_probs else None
    return {
        "predicted_class": best_cls,
        "classification_confidence": round(best_conf, 4),
        "probabilities": agg_probs,
        "observation_agreement": round(agreement, 4),
        "entropy": entropy,
        "top2_margin": top2_margin,
        "member_predictions": [
            {"orig_asset": m["asset_code"], "class": m["predicted_class"], "conf": m["classification_confidence"]}
            for m in member_cls
        ],
        "requires_reclassification_check": len(class_votes) > 1,
    }


def _load_audit_ground_truth(audit_csv: Path | None) -> list[dict[str, Any]]:
    if audit_csv is None or not audit_csv.is_file():
        return []
    gt_rows: list[dict[str, Any]] = []
    with audit_csv.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            flag = str(row.get("is_genuine_pole") or "").strip().lower()
            if flag in {"true", "yes", "1", "pole"}:
                gt_id = str(row.get("ground_truth_pole_id") or row["asset_id"]).strip()
                gt_rows.append(
                    {
                        "physical_id": gt_id,
                        "asset_code": row["asset_id"],
                        "source_video": row.get("source_video"),
                        "global_frame_index": int(row["global_frame_index"]) if str(row.get("global_frame_index") or "").isdigit() else None,
                        "ground_truth_class": row.get("ground_truth_class") or None,
                        "is_genuine_pole": True,
                    }
                )
    return gt_rows


def run_single_experiment(
    *,
    survey_id: str,
    survey_dir: Path,
    exp_key: str,
    exp_cfg: dict[str, Any],
    session_manifest: dict[str, Any],
    detections_by_sid: dict[str, list[dict[str, Any]]],
    telemetry_by_sid: dict[str, list[dict[str, Any]]],
    frame_map_by_sid: dict[str, dict[int, dict[str, Any]]],
    clip_gaps_by_sid: dict[str, dict[tuple[int, int], float]],
    cls_by_orig_tid: dict[tuple[str, int], dict[str, Any]],
    obs_to_orig_code: dict[tuple[str, int, float, float, float, float], str],
    det_conf_floor: float = 0.25,
    gt_file: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    raw_dets_total = 0
    retained_dets_total = 0
    accepted_dets_total = 0
    filtered_low_conf_total = 0
    low_conf_support_used_total = 0
    all_tracks: list[PoleTrack] = []
    all_tracklets: list[Any] = []
    tracklet_candidates: list[Any] = []
    grouped_assets: list[PhysicalPoleAsset] = []
    grouping_decisions_all: list[dict[str, Any]] = []
    suppressed_dup_boxes = 0

    accept_thresh = float(exp_cfg.get("acceptance_threshold", det_conf_floor))
    allow_low_new = bool(exp_cfg.get("allow_low_confidence_new_tracks", True))
    if not allow_low_new:
        supp_thresh = min(accept_thresh, float(exp_cfg.get("support_threshold", 0.35)))
        high_track_thresh = accept_thresh
        low_track_thresh = supp_thresh
        stream_floor = supp_thresh
    else:
        high_track_thresh = float(exp_cfg.get("acceptance_threshold", 0.45))
        low_track_thresh = float(exp_cfg.get("support_threshold", 0.15))
        stream_floor = float(det_conf_floor)

    for sess in session_manifest.get("sessions") or []:
        sid = sess["session_id"]
        raw_list = detections_by_sid.get(sid) or []
        raw_dets_total += len(raw_list)
        accepted_in_sess = sum(
            1
            for d in raw_list
            if float(d.get("detection_confidence") or 0.0) >= accept_thresh
            and is_supported_pole_class(None, str(d.get("detected_class") or "electrical_pole"))
        )
        accepted_dets_total += accepted_in_sess
        filtered = [
            d
            for d in raw_list
            if float(d.get("detection_confidence") or 0.0) >= stream_floor
            and is_supported_pole_class(None, str(d.get("detected_class") or "electrical_pole"))
        ]
        retained_dets_total += len(filtered)
        filtered_low_conf_total += max(0, len(raw_list) - accepted_in_sess)

        # Group filtered cached detections by chronological global_frame_index
        by_frame: dict[int, list[PoleDetectionRecord]] = {}
        for d in filtered:
            rec = PoleDetectionRecord(
                detection_id=str(d["detection_id"]),
                frame_index=int(d["frame_index"]),
                source_frame_index=int(d["source_frame_index"]),
                timestamp_ms=float(d["timestamp_ms"]),
                playback_timestamp=str(d["playback_timestamp"]),
                bounding_box=[float(v) for v in d["bounding_box"]],
                detection_confidence=float(d["detection_confidence"]),
                detected_class=str(d.get("detected_class") or "electrical_pole"),
                source_video=str(d["source_video"]),
                source_clip_index=int(d["source_clip_index"]),
                image_width=int(d.get("image_width", 1920)),
                image_height=int(d.get("image_height", 1080)),
                sharpness_score=d.get("sharpness_score"),
                crop_path=d.get("crop_path"),
                evidence_frame_path=d.get("evidence_frame_path"),
            )
            by_frame.setdefault(rec.frame_index, []).append(rec)

        tracker = ByteTrackStyleTracker(
            session_id=sid,
            iou_threshold=0.3,
            max_age_frames=30,
            max_age_seconds=2.0,
            high_conf_threshold=high_track_thresh,
            low_conf_threshold=low_track_thresh,
            max_center_distance_ratio=float(exp_cfg["max_center_distance_ratio"]),
            local_dist_ratio_limit=float(exp_cfg["local_dist_ratio_limit"]),
            spatial_min_score=float(exp_cfg["spatial_min_score"]),
            min_scale_similarity=float(exp_cfg["min_scale_similarity"]),
            enable_camera_motion_compensation=bool(exp_cfg["enable_camera_motion_compensation"]),
            suppress_same_frame_duplicates=bool(exp_cfg["suppress_same_frame_duplicates"]),
            same_frame_iou_threshold=float(exp_cfg.get("same_frame_iou_threshold", 0.50)),
            allow_low_confidence_new_tracks=allow_low_new,
        )
        f_map = frame_map_by_sid.get(sid, {})
        for f_idx in sorted(by_frame.keys()):
            dets_f = by_frame[f_idx]
            tel_f = f_map.get(f_idx)
            tracker.update(f_idx, dets_f, telemetry=tel_f, frame_timestamp_ms=dets_f[0].timestamp_ms)

        suppressed_dup_boxes += tracker._suppressed_same_frame_duplicates
        low_conf_support_used_total += tracker._low_conf_support_used_count
        sess_tracks = tracker.finalize_all()
        all_tracks.extend(sess_tracks)

        t_cfg = resolve_tracklet_association_config(
            enabled=bool(exp_cfg["tracklet_association_enabled"]),
            auto_accept_threshold=float(exp_cfg["tracklet_auto_accept_threshold"]),
        )
        g_cfg = resolve_asset_grouping_config(
            auto_merge_enabled=bool(exp_cfg["asset_grouping_auto_merge_enabled"]),
            acceptance_threshold=accept_thresh,
        )
        clip_gaps = clip_gaps_by_sid.get(sid) or {}
        sess_conn = {sid: {"clip_gaps_ms": clip_gaps}} if clip_gaps else None
        t_res = associate_tracklets(sess_tracks, config=t_cfg, session_continuity=sess_conn)
        all_tracklets.extend(t_res.get("tracklets") or [])
        tracklet_candidates.extend(t_res.get("candidates") or [])

        g_res = group_physical_pole_assets(
            sess_tracks,
            config=g_cfg,
            tracklet_association_result=t_res,
            raw_detections_count=len(filtered),
        )
        for a in g_res["assets"]:
            a.asset_id = f"POLE-{len(grouped_assets) + 1:04d}"
            grouped_assets.append(a)
        grouping_decisions_all.extend(g_res.get("grouping_decisions") or [])

    # View selection + geolocation + classification reconciliation + candidate verification
    cache = BoundedFrameCache(max_entries=16)
    verif_cfg = resolve_candidate_verification_config(
        enabled=bool(exp_cfg["candidate_verification_enabled"]),
    )

    # Track original asset_code provenance per observation (especially needed when tracker track IDs shift in Exp B/C/D/F)
    frame_pole_counts_by_sid: dict[str, dict[int, int]] = {}
    for a in grouped_assets:
        fpc = frame_pole_counts_by_sid.setdefault(a.session_id or "session_001", {})
        for fi in {o.frame_index for o in a.observations}:
            fpc[fi] = fpc.get(fi, 0) + 1

    asset_outputs: list[dict[str, Any]] = []
    geo_results: list[Any] = []
    verif_results: list[CandidateVerificationResult] = []
    prelim_views: list[tuple[PhysicalPoleAsset, Any, Any, Any]] = []

    for a in grouped_assets:
        sid = a.session_id or "session_001"
        top_view, _, tv_out = select_best_top_view_with_report(
            a, frame_cache=cache, require_synchronized_telemetry=True, require_source_image=True
        )
        cls_view, cls_obs = select_best_classification_view(a, frame_cache=cache)
        geo_res = estimate_pole_geolocation(
            asset=a,
            top_view=top_view,
            telemetry_records=telemetry_by_sid.get(sid) or [],
            frame_pole_counts=frame_pole_counts_by_sid.get(sid),
            validated_clip_gaps_ms=clip_gaps_by_sid.get(sid) or None,
        )
        geo_results.append(geo_res)
        prelim_views.append((a, top_view, cls_view, cls_obs))

    conflict_report = detect_coordinate_conflicts(geo_results)
    apply_coordinate_conflicts_to_results(geo_results, conflict_report)

    for (a, top_view, cls_view, cls_obs), geo_res in zip(prelim_views, geo_results):
        orig_codes = sorted(
            {
                obs_to_orig_code[_obs_bbox_key(o.source_video, int(o.frame_index), o.bounding_box)]
                for o in a.observations
                if _obs_bbox_key(o.source_video, int(o.frame_index), o.bounding_box) in obs_to_orig_code
            }
        )
        # Reconcile existing classifications using session-scoped original asset track map or obs lookup
        orig_tids_matched = []
        sid_cur = a.session_id or "session_001"
        for oc in orig_codes:
            for (tid_sid, tid_k), cinfo in cls_by_orig_tid.items():
                if cinfo["asset_code"] == oc:
                    orig_tids_matched.append((tid_sid, tid_k))
        cls_proxy_asset = PhysicalPoleAsset(
            asset_id=a.asset_id,
            supporting_track_ids=[tk for _, tk in orig_tids_matched] or a.supporting_track_ids,
            observations=a.observations,
            association_status=a.association_status,
            session_id=(orig_tids_matched[0][0] if orig_tids_matched else sid_cur),
        )
        cls_rec = _reconcile_cached_classification(cls_proxy_asset, cls_by_orig_tid)

        if verif_cfg["enabled"]:
            verif = verify_physical_pole_candidate(
                a,
                crop_image_path=cls_obs.crop_path,
                classification_info=cls_rec,
                config=verif_cfg,
            )
        else:
            verif = CandidateVerificationResult(
                asset_id=a.asset_id,
                verification_status="unverified_disabled",
                suspicion_score=0.0,
                support_score=1.0,
                suspected_category_hint=None,
                review_required=False,
            )
        verif_results.append(verif)

        review_req = bool(a.review_required or geo_res.review_required or verif.review_required)
        asset_outputs.append(
            {
                "asset_id": a.asset_id,
                "original_asset_codes": orig_codes,
                "track_ids": a.supporting_track_ids,
                "observation_count": len(a.observations),
                "source_video": Path(str(cls_view.source_video)).name,
                "source_frame_index": cls_view.source_frame_index,
                "global_frame_index": cls_view.frame_index,
                "full_view_image_path": cls_obs.crop_path,
                "detection_confidence": max(o.detection_confidence for o in a.observations),
                "predicted_class": cls_rec["predicted_class"],
                "classification_confidence": cls_rec["classification_confidence"],
                "latitude": geo_res.latitude,
                "longitude": geo_res.longitude,
                "coordinate_status": geo_res.coordinate_status,
                "coordinate_evidence_status": geo_res.coordinate_evidence_status,
                "association_status": a.association_status,
                "identity_resolution_status": a.identity_resolution_status,
                "verification_status": verif.verification_status,
                "suspicion_score": verif.suspicion_score,
                "suspected_category_hint": verif.suspected_category_hint,
                "heuristic_flags": verif.heuristic_flags,
                "review_required": review_req,
                "review_reasons": list(dict.fromkeys([*a.review_reasons, *(verif.review_reasons or []), *([geo_res.review_reason] if geo_res.review_reason else [])])),
                "conflict_track_ids": a.conflict_track_ids,
                "association_evidence": a.association_evidence,
            }
        )

    verif_counts = Counter(v.verification_status for v in verif_results)
    possible_dup_decisions = [d for d in grouping_decisions_all if d.get("decision") == "possible_duplicate"]
    accepted_merge_decisions = [d for d in grouping_decisions_all if d.get("decision") == "accepted"]
    ambig_assets = [a for a in grouped_assets if a.identity_resolution_status in {"requires_identity_review", "conflicting_association", "possible_duplicate"}]
    distinct_simul = sum(1 for a in grouped_assets if len(a.conflict_track_ids) > 0)
    valid_coords = sum(1 for g in geo_results if is_valid_coordinate(g.latitude, g.longitude))

    eval_report = None
    if gt_file is not None and gt_file.is_file():
        gt_data = load_ground_truth_file(gt_file)
        eval_report = evaluate_physical_assets(
            gt_data,
            {
                "assets": [a.to_dict() for a in grouped_assets],
                "tracks": [t.to_dict() for t in all_tracks],
            },
            strict_gt=False,
        )

    dur_s = round(time.perf_counter() - t0, 3)
    return {
        "experiment_key": exp_key,
        "label": exp_cfg["label"],
        "config": exp_cfg,
        "counts": {
            "raw_detector_predictions": raw_dets_total,
            "accepted_detections": accepted_dets_total,
            "filtered_low_confidence_detections": filtered_low_conf_total,
            "low_conf_track_support_count": low_conf_support_used_total,
            "retained_detections": retained_dets_total,
            "suppressed_same_frame_duplicate_boxes": suppressed_dup_boxes,
            "temporal_tracks": len(all_tracks),
            "single_observation_tracks": sum(1 for t in all_tracks if t.hit_count <= 1),
            "tracklets": len(all_tracklets),
            "proposed_physical_asset_groups": len(grouped_assets),
            "suspected_false_positives": verif_counts.get("suspected_false_positive", 0),
            "insufficient_observation_evidence": verif_counts.get("insufficient_observation_evidence", 0),
            "requires_pole_verification": verif_counts.get("requires_pole_verification", 0),
            "supported_pole_candidates": verif_counts.get("supported_pole_candidate", 0),
            "possible_duplicate_pairs": len(possible_dup_decisions),
            "automatically_resolved_duplicate_groups": len(accepted_merge_decisions),
            "ambiguous_associations": len(ambig_assets),
            "distinct_simultaneous_poles_preserved": distinct_simul,
            "assets_with_valid_coordinates": valid_coords,
            "coordinate_conflicts_total": int(conflict_report.get("total_conflicts") or 0),
            "review_required_assets": sum(1 for o in asset_outputs if o["review_required"]),
            "processing_duration_s": dur_s,
            "ground_truth_evaluated": bool(eval_report is not None),
        },
        "ground_truth_evaluation": eval_report,
        "assets": asset_outputs,
        "tracklet_candidates": [c.to_dict() if hasattr(c, "to_dict") else c for c in tracklet_candidates],
        "grouping_decisions": grouping_decisions_all,
        "verification_results": [v.to_dict() for v in verif_results],
        "conflict_report": conflict_report,
    }


def _run_confidence_sweep(detections: list[dict[str, Any]], thresholds: list[float]) -> list[dict[str, Any]]:
    rows = []
    for t in thresholds:
        ret = [d for d in detections if float(d["detection_confidence"]) >= t]
        tracker = ByteTrackStyleTracker(iou_threshold=0.3, max_age_frames=30, max_age_seconds=2.0)
        by_f: dict[int, list[PoleDetectionRecord]] = {}
        for d in ret:
            rec = PoleDetectionRecord(
                detection_id=str(d["detection_id"]),
                frame_index=int(d["frame_index"]),
                source_frame_index=int(d["source_frame_index"]),
                timestamp_ms=float(d["timestamp_ms"]),
                playback_timestamp=str(d["playback_timestamp"]),
                bounding_box=[float(v) for v in d["bounding_box"]],
                detection_confidence=float(d["detection_confidence"]),
                detected_class=str(d.get("detected_class") or "electrical_pole"),
                source_video=str(d["source_video"]),
                source_clip_index=int(d["source_clip_index"]),
                image_width=int(d.get("image_width", 1920)),
                image_height=int(d.get("image_height", 1080)),
            )
            by_f.setdefault(rec.frame_index, []).append(rec)
        for fi in sorted(by_f.keys()):
            tracker.update(fi, by_f[fi], frame_timestamp_ms=by_f[fi][0].timestamp_ms)
        tracks = tracker.finalize_all()
        g_res = group_physical_pole_assets(tracks, raw_detections_count=len(ret))
        rows.append(
            {
                "threshold": t,
                "retained_detections": len(ret),
                "temporal_tracks": len(tracks),
                "retained_physical_asset_candidates": len(g_res["assets"]),
                "single_obs_tracks": sum(1 for tr in tracks if tr.hit_count <= 1),
                "confirmed_tracks": sum(1 for tr in tracks if tr.is_confirmed),
                "note": "Cached RT-DETR floor was 0.25; predictions below 0.25 were never saved.",
            }
        )
    return rows


def _write_comparison_artifacts(
    out_dir: Path,
    results: list[dict[str, Any]],
    sweep_rows: list[dict[str, Any]],
    baseline_assets: list[dict[str, Any]],
    combined_res: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. configuration_comparison.csv
    cfg_csv = out_dir / "configuration_comparison.csv"
    cols = [
        "experiment_key",
        "label",
        "raw_detector_predictions",
        "retained_detections",
        "suppressed_same_frame_duplicate_boxes",
        "temporal_tracks",
        "single_observation_tracks",
        "tracklets",
        "proposed_physical_asset_groups",
        "suspected_false_positives",
        "insufficient_observation_evidence",
        "possible_duplicate_pairs",
        "automatically_resolved_duplicate_groups",
        "ambiguous_associations",
        "distinct_simultaneous_poles_preserved",
        "assets_with_valid_coordinates",
        "coordinate_conflicts_total",
        "review_required_assets",
        "processing_duration_s",
    ]
    with cfg_csv.open("w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=cols)
        w.writeheader()
        for r in results:
            w.writerow({"experiment_key": r["experiment_key"], "label": r["label"], **{k: r["counts"][k] for k in cols[2:]}})

    # 2. before_after_asset_comparison.csv (comparing combined F vs original asset codes)
    ba_csv = out_dir / "before_after_asset_comparison.csv"
    with ba_csv.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "proposed_asset_id",
            "original_asset_codes",
            "source_video",
            "global_frame_index",
            "observation_count",
            "predicted_class",
            "classification_confidence",
            "detection_confidence",
            "latitude",
            "longitude",
            "coordinate_status",
            "association_status",
            "identity_resolution_status",
            "verification_status",
            "suspicion_score",
            "suspected_category_hint",
            "review_required",
            "review_reasons",
        ]
        w = csv.DictWriter(handle, fieldnames=fields)
        w.writeheader()
        for a in combined_res["assets"]:
            w.writerow(
                {
                    "proposed_asset_id": a["asset_id"],
                    "original_asset_codes": "; ".join(a["original_asset_codes"]),
                    "source_video": a["source_video"],
                    "global_frame_index": a["global_frame_index"],
                    "observation_count": a["observation_count"],
                    "predicted_class": a["predicted_class"] or "",
                    "classification_confidence": a["classification_confidence"] or "",
                    "detection_confidence": round(a["detection_confidence"], 4),
                    "latitude": f"{a['latitude']:.8f}" if a["latitude"] is not None else "",
                    "longitude": f"{a['longitude']:.8f}" if a["longitude"] is not None else "",
                    "coordinate_status": a["coordinate_status"],
                    "association_status": a["association_status"],
                    "identity_resolution_status": a["identity_resolution_status"],
                    "verification_status": a["verification_status"],
                    "suspicion_score": a["suspicion_score"],
                    "suspected_category_hint": a["suspected_category_hint"] or "",
                    "review_required": a["review_required"],
                    "review_reasons": "; ".join(a["review_reasons"]),
                }
            )

    # 3. Diagnostic JSON / JSONL artifacts
    (out_dir / "physical_association_comparison.json").write_text(
        json.dumps(
            {
                "note": "Diagnostic counts without full ground-truth annotations; asset count reduction alone does not prove higher accuracy.",
                "experiments": [{k: r[k] for k in ("experiment_key", "label", "config", "counts", "ground_truth_evaluation")} for r in results],
                "confidence_threshold_sweep": sweep_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "proposed_asset_groups.json").write_text(
        json.dumps(
            {
                "experiment": combined_res["experiment_key"],
                "total_proposed_groups": len(combined_res["assets"]),
                "groups": combined_res["assets"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "confidence_threshold_sweep.json").write_text(json.dumps(sweep_rows, indent=2), encoding="utf-8")

    with (out_dir / "false_positive_candidates.jsonl").open("w", encoding="utf-8") as f:
        for a in combined_res["assets"]:
            if a["verification_status"] in {"suspected_false_positive", "insufficient_observation_evidence"}:
                f.write(json.dumps(a) + "\n")

    with (out_dir / "duplicate_candidate_pairs.jsonl").open("w", encoding="utf-8") as f:
        for d in combined_res["grouping_decisions"]:
            f.write(json.dumps(d) + "\n")

    (out_dir / "candidate_verification_report.json").write_text(
        json.dumps(
            {
                "experiment": combined_res["experiment_key"],
                "summary": dict(Counter(v["verification_status"] for v in combined_res["verification_results"])),
                "candidates": combined_res["verification_results"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    baseline_res = results[0] if results else combined_res
    base_tracks = max(1, baseline_res["counts"]["temporal_tracks"])
    comb_tracks = combined_res["counts"]["temporal_tracks"]
    (out_dir / "tracking_fragmentation_report.json").write_text(
        json.dumps(
            {
                "baseline_experiment": baseline_res["experiment_key"],
                "combined_experiment": combined_res["experiment_key"],
                "baseline_tracks": baseline_res["counts"]["temporal_tracks"],
                "baseline_single_observation_tracks": baseline_res["counts"]["single_observation_tracks"],
                "combined_tracks": comb_tracks,
                "combined_single_observation_tracks": combined_res["counts"]["single_observation_tracks"],
                "suppressed_same_frame_duplicate_boxes": combined_res["counts"]["suppressed_same_frame_duplicate_boxes"],
                "track_reduction_count": baseline_res["counts"]["temporal_tracks"] - comb_tracks,
                "track_reduction_ratio": round((baseline_res["counts"]["temporal_tracks"] - comb_tracks) / base_tracks, 4),
                "per_experiment": [
                    {
                        "experiment_key": r["experiment_key"],
                        "temporal_tracks": r["counts"]["temporal_tracks"],
                        "single_observation_tracks": r["counts"]["single_observation_tracks"],
                        "single_observation_ratio": round(
                            r["counts"]["single_observation_tracks"] / max(1, r["counts"]["temporal_tracks"]),
                            4,
                        ),
                        "suppressed_same_frame_duplicate_boxes": r["counts"]["suppressed_same_frame_duplicate_boxes"],
                        "tracklets": r["counts"]["tracklets"],
                        "proposed_physical_asset_groups": r["counts"]["proposed_physical_asset_groups"],
                    }
                    for r in results
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    gt_eval = combined_res.get("ground_truth_evaluation")
    (out_dir / "accuracy_evaluation_report.json").write_text(
        json.dumps(
            {
                "evaluation_status": "evaluated" if gt_eval is not None else "not_evaluated_missing_manual_ground_truth",
                "ground_truth_evaluated": bool(gt_eval is not None),
                "ground_truth_evaluation": gt_eval,
                "note": (
                    "Full ground-truth precision/recall computed from user-supplied --gt-file."
                    if gt_eval is not None
                    else "No manual ground-truth file supplied (--gt-file). Precision, recall, and false-positive rate are NOT fabricated; inspect reports/ground_truth_review_template.csv or reports/asset_contact_sheet.html and rerun with --gt-file once reviewed."
                ),
                "diagnostic_comparison": [
                    {
                        "experiment_key": r["experiment_key"],
                        "label": r["label"],
                        "counts": r["counts"],
                    }
                    for r in results
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 4. Before/After Visual HTML Comparison (Section 22)
    merged_groups = [a for a in combined_res["assets"] if len(a["original_asset_codes"]) > 1]
    veg_suspected = [a for a in combined_res["assets"] if a.get("suspected_category_hint") == "possible_vegetation_or_foliage_heuristic"]
    veh_suspected = [a for a in combined_res["assets"] if a.get("suspected_category_hint") == "possible_vehicle_or_horizontal_structure_heuristic"]
    other_suspected = [
        a for a in combined_res["assets"]
        if a["verification_status"] in {"suspected_false_positive", "insufficient_observation_evidence"}
        and a not in veg_suspected and a not in veh_suspected
    ]
    ambig_groups = [a for a in combined_res["assets"] if a["identity_resolution_status"] in {"possible_duplicate", "conflicting_association"}]
    distinct_nearby = [a for a in combined_res["assets"] if len(a.get("conflict_track_ids") or []) > 0]

    def _card(a: dict[str, Any]) -> str:
        ip = a.get("full_view_image_path")
        uri = Path(ip).resolve().as_uri() if ip and Path(ip).is_file() else ""
        return (
            f'<div class="card"><strong>{html.escape(a["asset_id"])}</strong> '
            f'<small>Orig: {html.escape(", ".join(a["original_asset_codes"]) or "-")}</small><br/>'
            f'{f"<img src=\"{html.escape(uri)}\" />" if uri else ""}'
            f'<div>{html.escape(str(a["predicted_class"]))} ({a["classification_confidence"]}) | det={a["detection_confidence"]:.3f} | obs={a["observation_count"]}</div>'
            f'<div>Status: {html.escape(a["verification_status"])} (susp={a["suspicion_score"]})</div>'
            f'<div class="reasons">{html.escape("; ".join(a["review_reasons"][:4]))}</div></div>'
        )

    sections = [
        ("1. Suspected Vegetation / Foliage Heuristic (Unconfirmed)", veg_suspected),
        ("2. Suspected Vehicle / Horizontal Structure Heuristic (Unconfirmed)", veh_suspected),
        ("3. Other Suspected Non-Pole / Insufficient Evidence Candidates", other_suspected),
        ("4. Automatically Resolved / Merged Duplicate Groups (Experiment F)", merged_groups),
        ("5. Ambiguous / Conflicting Duplicate Candidates", ambig_groups),
        ("6. Distinct Nearby / Simultaneous Poles Preserved Separately", distinct_nearby[:15]),
    ]
    sec_html = "".join(
        f"<h2>{html.escape(title)} ({len(items)})</h2><div class='grid'>{''.join(_card(it) for it in items) or '<p>None</p>'}</div>"
        for title, items in sections
    )
    (out_dir / "before_after_comparison.html").write_text(
        f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Before/After Association Comparison</title>
        <style>body{{font-family:system-ui;margin:20px;background:#f8fafc}}.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}}.card{{background:#fff;border:1px solid #cbd5e1;border-radius:6px;padding:8px;font-size:11px}}.card img{{width:100%;height:160px;object-fit:contain;background:#f1f5f9;margin:4px 0}}.reasons{{color:#92400e;margin-top:4px}}</style>
        </head><body><h1>Cached-Artifact Replay Visual Comparison</h1>{sec_html}</body></html>""",
        encoding="utf-8",
    )


def _run_threshold_evaluation_sweep(
    *,
    survey_id: str,
    survey_dir: Path,
    thresholds: list[float],
    session_manifest: dict[str, Any],
    detections_by_sid: dict[str, list[dict[str, Any]]],
    telemetry_by_sid: dict[str, list[dict[str, Any]]],
    frame_map_by_sid: dict[str, dict[int, dict[str, Any]]],
    clip_gaps_by_sid: dict[str, dict[tuple[int, int], float]],
    cls_by_orig_tid: dict[tuple[str, int], dict[str, Any]],
    obs_to_orig_code: dict[tuple[str, int, float, float, float, float], str],
    manual_review_by_code: dict[str, str],
    existing_db_assets: list[dict[str, Any]],
    gt_file: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[float, dict[str, Any]]]:
    """Run full cached-artifact replay across evaluated acceptance thresholds."""
    sweep_summary: list[dict[str, Any]] = []
    runs_by_thresh: dict[float, dict[str, Any]] = {}
    has_manual_labels = bool(manual_review_by_code)

    all_cached_list = [d for dl in detections_by_sid.values() for d in dl]
    raw_strong_cnt = sum(1 for d in all_cached_list if float(d.get("detection_confidence") or 0.0) >= 0.70)
    raw_moderate_cnt = sum(1 for d in all_cached_list if 0.50 <= float(d.get("detection_confidence") or 0.0) < 0.70)
    raw_weak_cnt = sum(1 for d in all_cached_list if 0.25 <= float(d.get("detection_confidence") or 0.0) < 0.50)

    for th in thresholds:
        cfg = {
            **EXPERIMENT_PRESETS["G_conf_060_combined"],
            "label": f"Threshold Sweep @ {th:.2f} (Two-stage support >= {min(0.35, th):.2f}, no low-conf new tracks)",
            "acceptance_threshold": th,
            "support_threshold": min(0.35, th),
            "allow_low_confidence_new_tracks": False,
        }
        res = run_single_experiment(
            survey_id=survey_id,
            survey_dir=survey_dir,
            exp_key=f"thresh_{th:.2f}",
            exp_cfg=cfg,
            session_manifest=session_manifest,
            detections_by_sid=detections_by_sid,
            telemetry_by_sid=telemetry_by_sid,
            frame_map_by_sid=frame_map_by_sid,
            clip_gaps_by_sid=clip_gaps_by_sid,
            cls_by_orig_tid=cls_by_orig_tid,
            obs_to_orig_code=obs_to_orig_code,
            gt_file=gt_file,
        )
        runs_by_thresh[th] = res
        c = res["counts"]

        # Count potentially missed genuine poles heuristic: existing DB assets dropped below `th` that had >=2 obs or >=0.75 cls conf
        retained_orig_codes = {oc for a in res["assets"] for oc in a.get("original_asset_codes") or []}
        dropped_assets = [ea for ea in existing_db_assets if ea["asset_code"] not in retained_orig_codes]
        pot_missed = sum(
            1
            for da in dropped_assets
            if int(da.get("observation_count") or 1) >= 2
            or float(da.get("classification_confidence") or 0.0) >= 0.75
        )
        rem_susp_high = sum(
            1
            for a in res["assets"]
            if float(a.get("detection_confidence") or 0.0) >= th
            and a.get("verification_status") == "suspected_false_positive"
        )
        confirmed_fp_removed = (
            sum(
                1
                for da in dropped_assets
                if manual_review_by_code.get(da["asset_code"]) in {"rejected", "reject_non_pole"}
            )
            if has_manual_labels
            else None
        )
        confirmed_poles_retained = (
            sum(
                1
                for ea in existing_db_assets
                if ea["asset_code"] in retained_orig_codes
                and manual_review_by_code.get(ea["asset_code"]) in {"approved", "confirm_pole"}
            )
            if has_manual_labels
            else None
        )

        susp_total = sum(
            1
            for a in res["assets"]
            if a.get("verification_status") == "suspected_false_positive"
        )
        accepted_strong_cnt = sum(1 for d in all_cached_list if float(d.get("detection_confidence") or 0.0) >= max(th, 0.70))
        accepted_moderate_cnt = sum(1 for d in all_cached_list if max(th, 0.50) <= float(d.get("detection_confidence") or 0.0) < 0.70)
        weak_rec_cands = sum(1 for d in all_cached_list if 0.25 <= float(d.get("detection_confidence") or 0.0) < th)

        sweep_summary.append(
            {
                "threshold": th,
                "original_detection_count": c["raw_detector_predictions"],
                "accepted_detection_count": c["accepted_detections"],
                "filtered_detection_count": c["filtered_low_confidence_detections"],
                "strong_candidates_ge_0_70": raw_strong_cnt,
                "moderate_candidates_0_50_to_0_70": raw_moderate_cnt,
                "weak_recovery_candidates_0_25_to_0_50": raw_weak_cnt,
                "accepted_strong_count": accepted_strong_cnt,
                "accepted_moderate_count": accepted_moderate_cnt,
                "below_threshold_recovery_candidates": weak_rec_cands,
                "low_conf_track_support_count": c["low_conf_track_support_count"],
                "temporal_tracks": c["temporal_tracks"],
                "single_observation_tracks": c["single_observation_tracks"],
                "proposed_physical_asset_count": c["proposed_physical_asset_groups"],
                "suspicious_non_pole_candidates": susp_total,
                "assets_with_valid_coordinates": c["assets_with_valid_coordinates"],
                "manually_confirmed_false_positives_removed": confirmed_fp_removed,
                "manually_confirmed_genuine_poles_retained": confirmed_poles_retained,
                "potentially_missed_genuine_poles_heuristic": pot_missed,
                "remaining_high_confidence_suspicious_objects": rem_susp_high,
                "cache_limitation": "Cached RT-DETR predictions had floor 0.25; predictions below 0.25 were never saved.",
            }
        )
    return sweep_summary, runs_by_thresh


def _write_threshold_comparison_artifacts(
    out_dir: Path,
    survey_id: str,
    primary_threshold: float,
    thresholds: list[float],
    sweep_summary: list[dict[str, Any]],
    runs_by_thresh: dict[float, dict[str, Any]],
    existing_db_assets: list[dict[str, Any]],
) -> None:
    (out_dir / "threshold_evaluation_sweep.json").write_text(
        json.dumps(
            {
                "survey_id": survey_id,
                "primary_experimental_threshold": primary_threshold,
                "cache_limitation": "Cached RT-DETR detections were originally persisted with floor 0.25; lower thresholds (<0.25) were never saved.",
                "evaluation_note": "Lower physical asset count alone does not prove accuracy without verified ground-truth labels.",
                "thresholds": sweep_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if sweep_summary:
        csv_path = out_dir / "threshold_evaluation_sweep.csv"
        fields = list(sweep_summary[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for r in sweep_summary:
                w.writerow(r)

    # Visual HTML Contact Sheet (Section 13)
    nearest_t = min(thresholds, key=lambda x: abs(x - primary_threshold))
    primary_run = runs_by_thresh[nearest_t]
    retained_by_orig: dict[str, dict[str, Any]] = {}
    for a in primary_run["assets"]:
        for oc in a.get("original_asset_codes") or []:
            retained_by_orig[oc] = a

    # Precompute threshold membership per original asset code
    orig_in_thresh: dict[float, set[str]] = {}
    for th, r in runs_by_thresh.items():
        orig_in_thresh[th] = {oc for a in r["assets"] for oc in (a.get("original_asset_codes") or [])}

    retained_cards: list[dict[str, Any]] = []
    filtered_low_cards: list[dict[str, Any]] = []
    suspicious_high_cards: list[dict[str, Any]] = []
    recovery_review_cards: list[dict[str, Any]] = []

    for ea in existing_db_assets:
        ac = ea["asset_code"]
        max_det = float(ea.get("max_detection_confidence") or 0.0)
        sel_det = float(ea.get("selected_detection_confidence") or 0.0)
        cls_conf = float(ea.get("classification_confidence") or 0.0)
        obs_cnt = int(ea.get("observation_count") or 1)
        prop_a = retained_by_orig.get(ac)
        ver_status = prop_a["verification_status"] if prop_a else "filtered_below_threshold"
        susp_score = prop_a["suspicion_score"] if prop_a else None

        card_info = {
            **ea,
            "max_det": max_det,
            "sel_det": sel_det,
            "cls_conf": cls_conf,
            "obs_cnt": obs_cnt,
            "proposed_id": prop_a["asset_id"] if prop_a else "—",
            "ver_status": ver_status,
            "susp_score": susp_score,
            "review_reasons": prop_a.get("review_reasons", []) if prop_a else [],
        }

        if ac in orig_in_thresh.get(nearest_t, set()):
            retained_cards.append(card_info)
            if (prop_a and prop_a.get("verification_status") == "suspected_false_positive") or cls_conf < 0.60:
                suspicious_high_cards.append(card_info)
        else:
            filtered_low_cards.append(card_info)
            if cls_conf >= 0.75 or obs_cnt >= 2 or max_det >= 0.45:
                recovery_review_cards.append(card_info)

    def _th_badges(ac: str, max_det: float) -> str:
        badges = []
        for th in thresholds:
            kept = ac in orig_in_thresh.get(th, set())
            cls_css = "kept" if kept else "filt"
            lbl = "PASS" if kept else "FILT"
            badges.append(f'<span class="b {cls_css}">{th:.2f}:{lbl}</span>')
        return " ".join(badges)

    def _render_asset_card(item: dict[str, Any]) -> str:
        ip = item.get("classification_image_path")
        uri = Path(ip).resolve().as_uri() if ip and Path(ip).is_file() else ""
        reasons = "; ".join(item.get("review_reasons") or [])
        return (
            f'<div class="card">'
            f'<div><strong>{html.escape(item["asset_code"])}</strong> '
            f'<small>(Proposed @ {nearest_t:.2f}: {html.escape(str(item["proposed_id"]))})</small></div>'
            f'{f"<img src=\"{html.escape(uri)}\" loading=\"lazy\" />" if uri else ""}'
            f'<div><b>{html.escape(str(item.get("predicted_class") or "—"))}</b> | Cls: {item["cls_conf"]:.2f} | MaxDet: {item["max_det"]:.3f} (Sel: {item["sel_det"]:.3f})</div>'
            f'<div>Obs: {item["obs_cnt"]} | Video: {html.escape(str(item.get("source_video") or ""))} f={item.get("global_frame_index")}</div>'
            f'<div>Assoc: {html.escape(str(item.get("association_status")))} | RevReq: {item.get("review_required")} | Status: {html.escape(str(item["ver_status"]))}</div>'
            f'<div class="badges">{_th_badges(item["asset_code"], item["max_det"])}</div>'
            f'{f"<div class=\"reasons\">{html.escape(reasons[:220])}</div>" if reasons else ""}'
            f'</div>'
        )

    sec_defs = [
        (f"1. Retained Candidates (Threshold >= {nearest_t:.2f})", retained_cards),
        (f"2. Filtered Low-Confidence Candidates (< {nearest_t:.2f} — Unverified, Never Auto-Labeled Non-Poles)", filtered_low_cards),
        (f"3. Suspicious High-Confidence Candidates (>= {nearest_t:.2f} Flagged or Low Cls Conf)", suspicious_high_cards),
        (f"4. Possible Genuine Poles Requiring Recovery or Review (< {nearest_t:.2f} with Multi-Obs, MaxDet>=0.45, or Cls>=0.75)", recovery_review_cards),
    ]
    summary_rows = "".join(
        f"<tr><td>{r['threshold']:.2f}</td><td>{r['original_detection_count']}</td><td>{r['accepted_detection_count']}</td>"
        f"<td>{r['filtered_detection_count']}</td><td>{r['strong_candidates_ge_0_70']}</td><td>{r['accepted_moderate_count']}</td>"
        f"<td>{r['below_threshold_recovery_candidates']}</td><td>{r['low_conf_track_support_count']}</td>"
        f"<td>{r['proposed_physical_asset_count']}</td><td>{r['potentially_missed_genuine_poles_heuristic']}</td>"
        f"<td>{r['suspicious_non_pole_candidates']}</td></tr>"
        for r in sweep_summary
    )
    sections_html = "".join(
        f"<h2>{html.escape(t)} ({len(items)})</h2><div class='grid'>{''.join(_render_asset_card(it) for it in items) or '<p>None</p>'}</div>"
        for t, items in sec_defs
    )
    (out_dir / "threshold_comparison_contact_sheet.html").write_text(
        f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Detection Confidence Threshold Comparison — {html.escape(survey_id)}</title>
        <style>body{{font-family:system-ui;margin:20px;background:#f8fafc;color:#0f172a}}table{{border-collapse:collapse;width:100%;max-width:1100px;margin:12px 0;background:#fff;font-size:12px}}th,td{{border:1px solid #cbd5e1;padding:6px 8px;text-align:right}}th:first-child,td:first-child{{text-align:left}}.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:12px}}.card{{background:#fff;border:1px solid #cbd5e1;border-radius:6px;padding:8px;font-size:11px}}.card img{{width:100%;height:170px;object-fit:contain;background:#f1f5f9;margin:4px 0}}.badges{{margin-top:4px;display:flex;flex-wrap:wrap;gap:3px}}.b{{padding:1px 4px;border-radius:3px;font-family:monospace;font-size:10px}}.kept{{background:#dcfce7;color:#166534}}.filt{{background:#fee2e2;color:#991b1b}}.reasons{{color:#92400e;margin-top:4px;font-size:10px}}</style>
        </head><body>
        <h1>Detection Confidence Threshold Comparison — Survey {html.escape(survey_id)}</h1>
        <p><strong>Note:</strong> Cached RT-DETR detections had collection floor <code>0.25</code>. Unverified filtered items are NOT auto-labeled as confirmed non-poles; inspect crops below before final approval.</p>
        <table><thead><tr><th>Threshold</th><th>Orig Dets</th><th>Accepted (&ge;T)</th><th>Filtered (&lt;T)</th><th>Strong (&ge;0.70)</th><th>Moderate ([max(T,0.50),0.70))</th><th>Weak Rec (&lt;T)</th><th>Track Support</th><th>Proposed Assets</th><th>Potentially Missed Poles (Heuristic)</th><th>Suspicious Candidates</th></tr></thead><tbody>{summary_rows}</tbody></table>
        {sections_html}
        </body></html>""",
        encoding="utf-8",
    )

    gt_template_path = out_dir / "ground_truth_annotation_template.csv"
    with gt_template_path.open("w", newline="", encoding="utf-8") as gt_fh:
        gt_fields = [
            "original_asset_code",
            "proposed_asset_at_primary",
            "source_video",
            "global_frame_index",
            "observation_count",
            "max_detection_confidence",
            "selected_detection_confidence",
            "predicted_class",
            "classification_confidence",
            "verification_status_at_primary",
            "passes_0_50",
            "passes_0_70",
            "gt_pole_id",
            "verification_status",
            "is_genuine_pole",
            "pole_class",
            "false_positive_category",
            "notes",
        ]
        gw = csv.DictWriter(gt_fh, fieldnames=gt_fields)
        gw.writeheader()
        for ea in existing_db_assets:
            ac = ea["asset_code"]
            prop_a = retained_by_orig.get(ac)
            max_det = float(ea.get("max_detection_confidence") or 0.0)
            gw.writerow(
                {
                    "original_asset_code": ac,
                    "proposed_asset_at_primary": prop_a["asset_id"] if prop_a else "",
                    "source_video": ea.get("source_video") or "",
                    "global_frame_index": ea.get("global_frame_index") or "",
                    "observation_count": int(ea.get("observation_count") or 1),
                    "max_detection_confidence": round(max_det, 4),
                    "selected_detection_confidence": round(float(ea.get("selected_detection_confidence") or 0.0), 4),
                    "predicted_class": ea.get("predicted_class") or "",
                    "classification_confidence": round(float(ea.get("classification_confidence") or 0.0), 4),
                    "verification_status_at_primary": prop_a["verification_status"] if prop_a else "filtered_below_threshold",
                    "passes_0_50": max_det >= 0.50,
                    "passes_0_70": max_det >= 0.70,
                    "gt_pole_id": "",
                    "verification_status": "",
                    "is_genuine_pole": "",
                    "pole_class": "",
                    "false_positive_category": "",
                    "notes": "",
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay pole tracking, association, grouping, and verification from cached detections (dry-run by default).")
    parser.add_argument("--survey-id", required=True)
    parser.add_argument("--experiment", default="all", choices=[*EXPERIMENT_PRESETS.keys(), "priority9", "all"])
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--gt-file", type=Path, default=None, help="Optional Phase 4D ground-truth JSON/CSV file for physical identity/detection evaluation.")
    parser.add_argument("--acceptance-threshold", type=float, default=None, help="Override experimental acceptance confidence threshold (e.g. 0.60).")
    parser.add_argument("--threshold-sweep", default="0.35,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80", help="Comma-separated acceptance thresholds to evaluate.")
    parser.add_argument("--iou-sweep", default="0.50,0.65,0.80", help="Comma-separated same-frame dedup IoU thresholds to compare.")
    parser.add_argument("--apply-corrections", action="store_true", help="Mark dropped/merged baseline DB assets via non-destructive review records (requires --approve).")
    parser.add_argument("--approve", action="store_true", help="Explicit confirmation required together with --apply-corrections to mutate SQLite review records.")
    args = parser.parse_args()

    survey_dir = settings.processed_data_dir / args.survey_id
    out_dir = args.output_dir or (survey_dir / "reports" / "replay_experiments")
    session_manifest = _load_json(survey_dir / "manifests" / "session_manifest.json")

    detections_by_sid: dict[str, list[dict[str, Any]]] = {}
    tracks_by_sid: dict[str, list[dict[str, Any]]] = {}
    for sess in session_manifest.get("sessions") or []:
        sid = sess["session_id"]
        detections_by_sid[sid] = _load_jsonl(survey_dir / "detections" / f"{sid}_detections.jsonl")
        tjson = survey_dir / "tracks" / f"{sid}_tracks.json"
        if tjson.is_file():
            tracks_by_sid[sid] = _load_json(tjson)

    telemetry_by_sid, frame_map_by_sid, clip_gaps_by_sid = _prepare_resynced_telemetry(session_manifest, survey_dir)
    cls_by_orig_tid, obs_to_orig_code, manual_review_by_code, existing_db_assets = _load_existing_classification_lookup(
        args.survey_id, tracks_by_sid
    )

    if args.experiment == "priority9":
        exp_keys = [k for k in EXPERIMENT_PRESETS.keys() if k.startswith("P9_")]
    elif args.experiment == "all":
        exp_keys = [k for k in EXPERIMENT_PRESETS.keys() if not k.startswith("P9_")]
    else:
        exp_keys = [args.experiment]
    results = []
    for ek in exp_keys:
        cfg = dict(EXPERIMENT_PRESETS[ek])
        if args.acceptance_threshold is not None and ek in {"F_combined", "G_conf_060_combined", "P9_F_combined_plus_verification"}:
            cfg["acceptance_threshold"] = float(args.acceptance_threshold)
            cfg["allow_low_confidence_new_tracks"] = False
            cfg["support_threshold"] = min(0.35, float(args.acceptance_threshold))
        res = run_single_experiment(
            survey_id=args.survey_id,
            survey_dir=survey_dir,
            exp_key=ek,
            exp_cfg=cfg,
            session_manifest=session_manifest,
            detections_by_sid=detections_by_sid,
            telemetry_by_sid=telemetry_by_sid,
            frame_map_by_sid=frame_map_by_sid,
            clip_gaps_by_sid=clip_gaps_by_sid,
            cls_by_orig_tid=cls_by_orig_tid,
            obs_to_orig_code=obs_to_orig_code,
            gt_file=args.gt_file,
        )
        results.append(res)
        c = res["counts"]
        print(
            f"{ek:<34} | raw={c['raw_detector_predictions']} acc={c['accepted_detections']} sup_dup={c['suppressed_same_frame_duplicate_boxes']} "
            f"tracks={c['temporal_tracks']} (1hit={c['single_observation_tracks']}) assets={c['proposed_physical_asset_groups']} "
            f"merges={c['automatically_resolved_duplicate_groups']} susp_fp={c['suspected_false_positives']} "
            f"coords={c['assets_with_valid_coordinates']}"
        )

    all_cached_dets = [d for dl in detections_by_sid.values() for d in dl]
    sweep_rows = _run_confidence_sweep(all_cached_dets, [0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
    combined = next(
        (r for r in results if r["experiment_key"] == "P9_F_combined_plus_verification"),
        next(
            (r for r in results if r["experiment_key"] == "G_conf_060_combined"),
            next((r for r in results if r["experiment_key"] == "F_combined"), results[-1]),
        ),
    )
    _write_comparison_artifacts(out_dir, results, sweep_rows, combined["assets"], combined)

    iou_list = [float(x.strip()) for x in str(args.iou_sweep).split(",") if x.strip()]
    if iou_list:
        iou_rows = []
        base_p9 = dict(EXPERIMENT_PRESETS["P9_F_combined_plus_verification"])
        if args.acceptance_threshold is not None:
            base_p9["acceptance_threshold"] = float(args.acceptance_threshold)
        for iou_v in iou_list:
            icfg = dict(base_p9, same_frame_iou_threshold=iou_v)
            ires = run_single_experiment(
                survey_id=args.survey_id,
                survey_dir=survey_dir,
                exp_key=f"iou_{iou_v:.2f}",
                exp_cfg=icfg,
                session_manifest=session_manifest,
                detections_by_sid=detections_by_sid,
                telemetry_by_sid=telemetry_by_sid,
                frame_map_by_sid=frame_map_by_sid,
                clip_gaps_by_sid=clip_gaps_by_sid,
                cls_by_orig_tid=cls_by_orig_tid,
                obs_to_orig_code=obs_to_orig_code,
                gt_file=args.gt_file,
            )
            iou_rows.append({"iou_threshold": iou_v, "counts": ires["counts"]})
            c_i = ires["counts"]
            print(
                f"  IoU={iou_v:.2f} | sup_dup={c_i['suppressed_same_frame_duplicate_boxes']} "
                f"tracks={c_i['temporal_tracks']} assets={c_i['proposed_physical_asset_groups']} "
                f"susp_fp={c_i['suspected_false_positives']} coords={c_i['assets_with_valid_coordinates']}"
            )
        (out_dir / "iou_threshold_comparison.json").write_text(json.dumps(iou_rows, indent=2), encoding="utf-8")

    thresh_list = [float(x.strip()) for x in str(args.threshold_sweep).split(",") if x.strip()]
    if thresh_list:
        primary_t = float(args.acceptance_threshold) if args.acceptance_threshold is not None else 0.50
        th_summary, th_runs = _run_threshold_evaluation_sweep(
            survey_id=args.survey_id,
            survey_dir=survey_dir,
            thresholds=thresh_list,
            session_manifest=session_manifest,
            detections_by_sid=detections_by_sid,
            telemetry_by_sid=telemetry_by_sid,
            frame_map_by_sid=frame_map_by_sid,
            clip_gaps_by_sid=clip_gaps_by_sid,
            cls_by_orig_tid=cls_by_orig_tid,
            obs_to_orig_code=obs_to_orig_code,
            manual_review_by_code=manual_review_by_code,
            existing_db_assets=existing_db_assets,
            gt_file=args.gt_file,
        )
        _write_threshold_comparison_artifacts(
            out_dir=out_dir,
            survey_id=args.survey_id,
            primary_threshold=primary_t,
            thresholds=thresh_list,
            sweep_summary=th_summary,
            runs_by_thresh=th_runs,
            existing_db_assets=existing_db_assets,
        )
        print("\nThreshold evaluation sweep:")
        for tr in th_summary:
            print(
                f"  T={tr['threshold']:.2f} | raw={tr['original_detection_count']} acc={tr['accepted_detection_count']} "
                f"filt={tr['filtered_detection_count']} supp={tr['low_conf_track_support_count']} "
                f"assets={tr['proposed_physical_asset_count']} pot_missed={tr['potentially_missed_genuine_poles_heuristic']} "
                f"susp_high={tr['remaining_high_confidence_suspicious_objects']}"
            )

    print(f"\nSaved replay artifacts to: {out_dir}")

    if args.apply_corrections:
        if not args.approve:
            print("DRY-RUN SAFETY BLOCK: --apply-corrections requires explicit --approve flag. Database was NOT modified.")
            return 2
        import shutil
        from datetime import datetime, timezone

        db_file = Path(settings.database_path)
        if db_file.is_file():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            bak_path = db_file.with_name(f"{db_file.stem}_backup_{stamp}{db_file.suffix}")
            shutil.copy2(db_file, bak_path)
            print(f"Created SQLite backup: {bak_path}")

        retained_orig = {oc for a in combined["assets"] for oc in (a.get("original_asset_codes") or [])}
        updated_cnt = 0
        with SessionLocal() as db:
            db_assets = list(db.scalars(select(PhysicalAsset).where(PhysicalAsset.survey_run_id == args.survey_id)).all())
            for pa in db_assets:
                if pa.asset_code not in retained_orig and pa.association_status not in {"rejected_non_pole", "superseded_duplicate"}:
                    pa.association_status = "filtered_low_confidence"
                    pa.review_required = True
                    pa.review_reason = (pa.review_reason + "; " if pa.review_reason else "") + (
                        f"Filtered during approved confidence replay ({combined['experiment_key']})"
                    )
                    db.add(
                        ReviewRecord(
                            physical_asset_id=pa.id,
                            reviewer="approved_replay_operator",
                            decision="reject_non_pole",
                            notes=f"Approved confidence filtering replay ({combined['experiment_key']})",
                        )
                    )
                    updated_cnt += 1
            db.commit()
        print(f"Applied non-destructive review updates to {updated_cnt} dropped candidates for survey {args.survey_id}.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
