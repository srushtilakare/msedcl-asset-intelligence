"""Multi-view DJI image sorting, view identification, sequence-aware pole association,
top-view geolocation, and diagnostic report / contact-sheet generation.

Supports flexible oblique/front/full/top capture orders without hardcoding 3-image
triplets, preserves untouched original DJI files, prevents transitive conflicts, and
never fabricates coordinates or merges distinct physical poles solely by proximity.
"""

from __future__ import annotations

import base64
import csv
import html
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.engines.detection.pole_detector import (
    PoleDetectionRecord,
    compute_laplacian_sharpness,
    crop_pole_region,
)
from backend.app.engines.geolocation.geo_utils import haversine_meters
from backend.app.engines.input.image_metadata import load_orientation_corrected_bgr
from backend.app.engines.tracking.candidate_verifier import (
    suppress_same_frame_duplicate_detections,
)
from backend.app.engines.tracking.visual_similarity import compute_crop_pair_similarity


def _parse_dt(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def _angular_diff_deg(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    d = abs(float(a) - float(b)) % 360.0
    return 360.0 - d if d > 180.0 else d


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dlon = math.radians(lon2 - lon1)
    y = math.sin(dlon) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlon)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def sort_and_partition_capture_sessions(
    images: list[dict[str, Any]],
    *,
    session_gap_seconds: float = 300.0,
) -> dict[str, Any]:
    """
    Chronologically sort images using original capture metadata and DJI sequence
    numbers, then partition independent recording sessions without merging unrelated flights.
    """
    enriched: list[dict[str, Any]] = []
    missing_ts_count = 0
    ts_conflict_count = 0
    missing_seq_count = 0

    for idx, im in enumerate(images):
        rec = dict(im)
        dt = _parse_dt(rec.get("capture_timestamp"))
        epoch = dt.timestamp() if dt is not None else None
        seq = rec.get("dji_sequence_number")
        if dt is None:
            missing_ts_count += 1
        if rec.get("timestamp_conflict"):
            ts_conflict_count += 1
        if seq is None:
            missing_seq_count += 1

        rec["_capture_epoch"] = epoch
        rec["_rel_dir_key"] = str(rec.get("relative_directory") or ".")
        rec["_sort_key"] = (
            rec["_rel_dir_key"],
            0 if epoch is not None else 1,
            float(epoch) if epoch is not None else float("inf"),
            0 if seq is not None else 1,
            int(seq) if seq is not None else 10**9,
            str(rec.get("filename") or ""),
            str(rec.get("file_path") or ""),
            idx,
        )
        enriched.append(rec)

    ordered = sorted(enriched, key=lambda r: r["_sort_key"])

    # Partition sessions safely on folder change, large temporal gap, or sharp sequence reset
    sessions: list[list[dict[str, Any]]] = []
    seq_rows: list[dict[str, Any]] = []
    cur_sess: list[dict[str, Any]] = []

    for pos, rec in enumerate(ordered):
        break_reasons: list[str] = []
        time_delta_prev: float | None = None
        seq_delta_prev: int | None = None
        same_second_tie = False

        if cur_sess:
            prev = cur_sess[-1]
            if rec["_rel_dir_key"] != prev["_rel_dir_key"]:
                break_reasons.append("directory_session_boundary")
            if rec["_capture_epoch"] is not None and prev["_capture_epoch"] is not None:
                time_delta_prev = round(rec["_capture_epoch"] - prev["_capture_epoch"], 3)
                if time_delta_prev > float(session_gap_seconds):
                    break_reasons.append(f"time_gap>{session_gap_seconds:.0f}s")
                if abs(time_delta_prev) < 0.001:
                    same_second_tie = True
            elif (rec["_capture_epoch"] is None) != (prev["_capture_epoch"] is None):
                break_reasons.append("missing_timestamp_partition")

            s_cur = rec.get("dji_sequence_number")
            s_prev = prev.get("dji_sequence_number")
            if s_cur is not None and s_prev is not None:
                seq_delta_prev = int(s_cur) - int(s_prev)
                # Negative jump indicates DJI filename counter reset
                if seq_delta_prev < 0 and (time_delta_prev is None or time_delta_prev > 15.0):
                    break_reasons.append("dji_sequence_reset")

        if break_reasons and cur_sess:
            sessions.append(cur_sess)
            cur_sess = []
            time_delta_prev = None
            seq_delta_prev = None

        sess_num = len(sessions) + 1
        session_id = f"DJI-SESS-{sess_num:03d}"
        rec["session_id"] = session_id
        rec["session_position"] = len(cur_sess)
        rec["global_sequence_order"] = pos + 1
        cur_sess.append(rec)

        seq_rows.append(
            {
                "global_order": pos + 1,
                "session_id": session_id,
                "session_position": rec["session_position"] + 1,
                "filename": rec["filename"],
                "relative_file_path": rec.get("relative_file_path") or rec["filename"],
                "dji_sequence_number": rec.get("dji_sequence_number"),
                "capture_timestamp": rec.get("capture_timestamp"),
                "timestamp_source": rec.get("timestamp_source"),
                "timestamp_conflict": bool(rec.get("timestamp_conflict")),
                "same_second_tie": same_second_tie,
                "time_delta_from_prev_s": time_delta_prev,
                "sequence_delta_from_prev": seq_delta_prev,
                "session_break_reasons": "; ".join(break_reasons) if break_reasons else None,
                "gimbal_pitch_degree": (rec.get("telemetry") or {}).get("gimbal_pitch_degree"),
                "gimbal_yaw_degree": (rec.get("telemetry") or {}).get("gimbal_yaw_degree"),
                "relative_altitude": (rec.get("telemetry") or {}).get("relative_altitude"),
                "latitude": rec.get("latitude"),
                "longitude": rec.get("longitude"),
                "camera_model": rec.get("camera_model"),
            }
        )

    if cur_sess:
        sessions.append(cur_sess)

    return {
        "ordered_images": ordered,
        "sessions": sessions,
        "capture_sequence_rows": seq_rows,
        "stats": {
            "total_images": len(ordered),
            "sessions_detected": len(sessions),
            "missing_timestamp_count": missing_ts_count,
            "timestamp_conflict_count": ts_conflict_count,
            "missing_sequence_number_count": missing_seq_count,
        },
    }


def _inspect_image_metrics_and_cached_detections(
    ordered_images: list[dict[str, Any]],
    *,
    det_adapter: Any | None,
    det_infer_thresh: float,
    det_accept_thresh: float,
    top_view_pitch_min: float = -90.5,
    top_view_pitch_max: float = -85.0,
    detection_cache: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Evaluate image sharpness/exposure/overhead structure cues and run cached RT-DETR
    detection on non-top images (never repeating inference on the same image hash).
    """
    cache = detection_cache if detection_cache is not None else {}

    for rec in ordered_images:
        key = str(rec.get("file_sha256") or rec["file_path"])
        tel = rec.get("telemetry") or {}
        pitch = tel.get("gimbal_pitch_degree")
        is_nadir_pitch = (
            pitch is not None
            and float(top_view_pitch_min) <= float(pitch) <= float(top_view_pitch_max)
        )

        if key in cache:
            rec["_inspection"] = cache[key]
            continue

        upright_bgr, applied_ori = load_orientation_corrected_bgr(rec["file_path"])
        img_h, img_w = upright_bgr.shape[:2]
        gray = cv2.cvtColor(upright_bgr, cv2.COLOR_BGR2GRAY)
        sharpness = round(compute_laplacian_sharpness(upright_bgr), 3)
        mean_luma = float(np.mean(gray))
        std_luma = float(np.std(gray))
        exposure_score = round(
            max(0.0, min(1.0, (1.0 - abs(mean_luma - 122.0) / 130.0) * 0.65 + min(1.0, std_luma / 55.0) * 0.35)),
            4,
        )

        # Overhead edge concentration near image center (supporting cue only for nadir images)
        cy1, cy2 = int(img_h * 0.25), int(img_h * 0.75)
        cx1, cx2 = int(img_w * 0.25), int(img_w * 0.75)
        center_crop = gray[cy1:cy2, cx1:cx2]
        center_lap = float(cv2.Laplacian(center_crop, cv2.CV_64F).var()) if center_crop.size > 0 else 0.0
        center_structure_score = round(min(1.0, center_lap / 220.0), 4)

        raw_dets: list[dict[str, Any]] = []
        accepted_dets: list[dict[str, Any]] = []
        suppressed_dups = 0
        det_ran = False

        # Run RT-DETR only on non-top candidates when detector is enabled/available
        if det_adapter is not None and not is_nadir_pitch:
            det_ran = True
            raw_preds = det_adapter.detect(upright_bgr, conf_threshold=det_infer_thresh)
            recs: list[PoleDetectionRecord] = []
            for r_idx, rp in enumerate(raw_preds):
                raw_dets.append(
                    {
                        "bounding_box": [round(float(v), 2) for v in rp.bounding_box],
                        "confidence": round(float(rp.confidence), 4),
                        "class_name": str(rp.class_name),
                    }
                )
                if float(rp.confidence) < float(det_accept_thresh):
                    continue
                x1, y1, x2, y2 = (float(v) for v in rp.bounding_box)
                recs.append(
                    PoleDetectionRecord(
                        detection_id=f"mvd_{rec['filename']}_{r_idx}",
                        frame_index=int(rec.get("global_sequence_order") or 1),
                        source_frame_index=int(rec.get("dji_sequence_number") or rec.get("global_sequence_order") or 1),
                        timestamp_ms=float((rec.get("_capture_epoch") or 0.0) * 1000.0),
                        playback_timestamp=str(rec.get("capture_timestamp") or rec["filename"]),
                        bounding_box=[x1, y1, x2, y2],
                        detection_confidence=float(rp.confidence),
                        detected_class=rp.class_name,
                        source_video=rec["filename"],
                        source_clip_index=1,
                        image_width=img_w,
                        image_height=img_h,
                        crop_path=None,
                    )
                )
            kept_dets, sup_ev = suppress_same_frame_duplicate_detections(recs, iou_threshold=0.50)
            suppressed_dups = len(sup_ev)
            for kd in kept_dets:
                x1, y1, x2, y2 = kd.bounding_box
                bw = max(1.0, x2 - x1)
                bh = max(1.0, y2 - y1)
                h_ratio = bh / float(max(1, img_h))
                w_ratio = bw / float(max(1, img_w))
                edge_margin_y = min(y1, img_h - y2) / float(max(1, img_h))
                edge_margin_x = min(x1, img_w - x2) / float(max(1, img_w))
                clipped = edge_margin_y < 0.015 or edge_margin_x < 0.015
                cx_norm = ((x1 + x2) * 0.5) / float(max(1, img_w))
                center_dist = abs(cx_norm - 0.5)
                # Full-pole completeness favors clear vertical pole span not clipped at top/bottom
                span_score = 1.0 - min(1.0, abs(h_ratio - 0.62) / 0.55)
                if clipped:
                    span_score *= 0.65
                completeness = round(
                    max(0.0, min(1.0, span_score * 0.65 + (1.0 - min(1.0, center_dist * 1.6)) * 0.35)),
                    4,
                )
                accepted_dets.append(
                    {
                        "bounding_box": [round(float(v), 2) for v in kd.bounding_box],
                        "confidence": round(float(kd.detection_confidence), 4),
                        "class_name": str(kd.detected_class),
                        "height_ratio": round(h_ratio, 4),
                        "width_ratio": round(w_ratio, 4),
                        "clipped": clipped,
                        "center_offset_x": round(center_dist, 4),
                        "completeness_score": completeness,
                    }
                )

        info = {
            "width": img_w,
            "height": img_h,
            "applied_orientation": applied_ori,
            "sharpness": sharpness,
            "sharpness_norm": round(min(1.0, sharpness / 180.0), 4),
            "resolution_norm": round(min(1.0, (img_w * img_h) / float(4000 * 3000)), 4),
            "exposure_score": exposure_score,
            "center_structure_score": center_structure_score,
            "detection_ran": det_ran,
            "raw_detections": raw_dets,
            "accepted_detections": accepted_dets,
            "suppressed_duplicates": suppressed_dups,
        }
        cache[key] = info
        rec["_inspection"] = info

    return cache


def identify_view_candidates(
    ordered_images: list[dict[str, Any]],
    *,
    top_view_pitch_min: float = -90.5,
    top_view_pitch_max: float = -85.0,
) -> dict[str, Any]:
    """
    Score every image independently as a top-view, full-view, and supporting front-view candidate
    using orientation metadata, GPS availability, image quality, and pole detections.
    """
    top_rows: list[dict[str, Any]] = []
    full_rows: list[dict[str, Any]] = []

    for rec in ordered_images:
        tel = rec.get("telemetry") or {}
        insp = rec.get("_inspection") or {}
        pitch = tel.get("gimbal_pitch_degree")
        has_gps = bool(rec.get("has_valid_gps") and not rec.get("gps_conflict"))
        dets = insp.get("accepted_detections") or []
        best_det = max(dets, key=lambda d: (d["completeness_score"] * 0.55 + d["confidence"] * 0.45)) if dets else None

        # Top-view evaluation
        is_confirmed_nadir = pitch is not None and float(top_view_pitch_min) <= float(pitch) <= float(top_view_pitch_max)
        is_near_nadir = pitch is not None and -85.0 < float(pitch) <= -78.0
        pitch_score = 1.0 if is_confirmed_nadir else (0.55 if is_near_nadir else 0.05)
        gps_score = 1.0 if has_gps else (0.35 if rec.get("has_valid_gps") else 0.0)
        rel_alt_score = 1.0 if tel.get("relative_altitude") is not None else 0.4
        top_score = round(
            pitch_score * 0.50
            + gps_score * 0.25
            + float(insp.get("center_structure_score") or 0.3) * 0.15
            + rel_alt_score * 0.10,
            4,
        )

        # Full-view evaluation (non-top preference)
        non_top_pitch_score = (
            1.0
            if (pitch is not None and -82.0 <= float(pitch) <= -15.0)
            else (0.45 if pitch is None else (0.55 if is_near_nadir else 0.05))
        )
        if insp.get("detection_ran"):
            det_comp = float(best_det["completeness_score"]) if best_det else 0.0
            det_conf = float(best_det["confidence"]) if best_det else 0.0
            det_score = det_comp * 0.60 + det_conf * 0.40
        else:
            # Preview / metadata-only mode fallback heuristic
            det_score = 0.50
        # Wider lens models (e.g., DJI Hasselblad L3D-100c vs tele FC9284) capture complete full-pole context more often
        cam = str(rec.get("camera_model") or "").upper()
        wide_bonus = 0.06 if ("L3D" in cam or "L1D" in cam or "L2D" in cam) else 0.0
        full_score = round(
            min(
                1.0,
                non_top_pitch_score * 0.25
                + det_score * 0.42
                + float(insp.get("sharpness_norm") or 0.5) * 0.14
                + float(insp.get("resolution_norm") or 0.5) * 0.10
                + float(insp.get("exposure_score") or 0.5) * 0.09
                + wide_bonus,
            ),
            4,
        )

        # Supporting front-view suitability
        front_score = round(
            min(
                1.0,
                non_top_pitch_score * 0.30
                + (float(best_det["confidence"]) if best_det else 0.35) * 0.35
                + float(insp.get("sharpness_norm") or 0.5) * 0.20
                + float(insp.get("exposure_score") or 0.5) * 0.15,
            ),
            4,
        )

        view_role_hint = "top_view_candidate" if is_confirmed_nadir else (
            "near_nadir_fallback" if is_near_nadir else (
                "missing_gimbal_requires_review" if pitch is None else "oblique_pole_candidate"
            )
        )
        rec["view_scores"] = {
            "is_confirmed_nadir_pitch": is_confirmed_nadir,
            "is_near_nadir_pitch": is_near_nadir,
            "top_view_score": top_score,
            "full_view_score": full_score,
            "front_view_score": front_score,
            "best_detection": best_det,
            "detections_count": len(dets),
            "view_role_hint": view_role_hint,
        }

        if is_confirmed_nadir or is_near_nadir:
            top_rows.append(
                {
                    "filename": rec["filename"],
                    "session_id": rec["session_id"],
                    "capture_timestamp": rec.get("capture_timestamp"),
                    "dji_sequence_number": rec.get("dji_sequence_number"),
                    "gimbal_pitch_degree": pitch,
                    "gimbal_yaw_degree": tel.get("gimbal_yaw_degree"),
                    "relative_altitude": tel.get("relative_altitude"),
                    "has_valid_gps": has_gps,
                    "latitude": rec.get("latitude"),
                    "longitude": rec.get("longitude"),
                    "center_structure_score": insp.get("center_structure_score"),
                    "top_view_score": top_score,
                    "candidate_tier": "nadir_confirmed" if is_confirmed_nadir else "near_nadir_fallback",
                }
            )
        else:
            full_rows.append(
                {
                    "filename": rec["filename"],
                    "session_id": rec["session_id"],
                    "camera_model": rec.get("camera_model"),
                    "capture_timestamp": rec.get("capture_timestamp"),
                    "dji_sequence_number": rec.get("dji_sequence_number"),
                    "gimbal_pitch_degree": pitch,
                    "detections_count": len(dets),
                    "best_det_confidence": best_det["confidence"] if best_det else None,
                    "best_det_completeness": best_det["completeness_score"] if best_det else None,
                    "clipped": best_det["clipped"] if best_det else None,
                    "sharpness": insp.get("sharpness"),
                    "full_view_score": full_score,
                    "front_view_score": front_score,
                    "view_role_hint": view_role_hint,
                }
            )

    return {
        "top_view_candidates": top_rows,
        "full_view_candidates": full_rows,
    }


def _derive_adaptive_windows(
    sessions: list[list[dict[str, Any]]],
    *,
    configured_max_time_s: float | None,
    configured_max_spatial_m: float | None,
) -> dict[str, Any]:
    """Derive defensible adaptive association windows from folder capture cadence when unset."""
    burst_dts: list[float] = []
    for sess in sessions:
        for i in range(1, len(sess)):
            t1, t0 = sess[i].get("_capture_epoch"), sess[i - 1].get("_capture_epoch")
            if t1 is not None and t0 is not None:
                dt = float(t1) - float(t0)
                if 0.0 < dt <= 90.0:
                    burst_dts.append(dt)

    if configured_max_time_s is not None:
        eff_time_s = float(configured_max_time_s)
        time_source = "configured"
    elif burst_dts:
        med_dt = float(np.median(burst_dts))
        p75_dt = float(np.percentile(burst_dts, 75))
        eff_time_s = round(max(32.0, min(95.0, max(med_dt * 3.0, p75_dt * 2.4))), 1)
        time_source = "adaptive_folder_cadence"
    else:
        eff_time_s = 60.0
        time_source = "default_fallback"

    # Account for typical oblique camera standoff: rel_alt / tan(|pitch|) ~ 15-35m
    standoffs: list[float] = []
    for sess in sessions:
        for rec in sess:
            tel = rec.get("telemetry") or {}
            ra = tel.get("relative_altitude")
            p = tel.get("gimbal_pitch_degree")
            if ra is not None and p is not None and -80.0 <= float(p) <= -20.0:
                standoffs.append(abs(float(ra)) / max(0.35, math.tan(math.radians(abs(float(p))))))

    if configured_max_spatial_m is not None:
        eff_spatial_m = float(configured_max_spatial_m)
        spatial_source = "configured"
    elif standoffs:
        p75_standoff = float(np.percentile(standoffs, 75))
        eff_spatial_m = round(max(25.0, min(65.0, p75_standoff * 1.75 + 10.0)), 1)
        spatial_source = "adaptive_oblique_standoff"
    else:
        eff_spatial_m = 40.0
        spatial_source = "default_fallback"

    return {
        "max_time_gap_seconds": eff_time_s,
        "time_window_source": time_source,
        "max_spatial_gap_meters": eff_spatial_m,
        "spatial_window_source": spatial_source,
        "median_inter_capture_s": round(float(np.median(burst_dts)), 2) if burst_dts else None,
        "estimated_oblique_standoff_m": round(float(np.median(standoffs)), 2) if standoffs else None,
    }


def _score_candidate_association(
    non_top: dict[str, Any],
    anchor: dict[str, Any],
    *,
    max_time_s: float,
    max_spatial_m: float,
    intervening_top_anchors: int,
) -> dict[str, Any]:
    """Compute interpretable 6-factor association score between a non-top view and a top anchor."""
    # 1. Temporal consistency
    dt_s: float | None = None
    if non_top.get("_capture_epoch") is not None and anchor.get("_capture_epoch") is not None:
        dt_s = abs(float(non_top["_capture_epoch"]) - float(anchor["_capture_epoch"]))
        temporal_score = max(0.0, 1.0 - (dt_s / max(1.0, max_time_s * 1.15)))
    else:
        temporal_score = 0.25

    # Penalize crossing another pole's top anchor unless GPS distance contradicts the divider
    if intervening_top_anchors > 0:
        temporal_score *= max(0.15, 1.0 - 0.55 * intervening_top_anchors)

    # 2. Capture sequence consistency
    seq_gap: int | None = None
    if non_top.get("dji_sequence_number") is not None and anchor.get("dji_sequence_number") is not None:
        seq_gap = abs(int(non_top["dji_sequence_number"]) - int(anchor["dji_sequence_number"]))
        seq_score = max(0.0, 1.0 - (seq_gap - 1) * 0.16)
    else:
        seq_score = 0.45

    # 3. Spatial consistency (haversine distance + gimbal-bearing alignment when drone hovered back -> moved over pole)
    gps_dist_m: float | None = None
    bearing_diff: float | None = None
    if non_top.get("has_valid_gps") and anchor.get("has_valid_gps"):
        gps_dist_m = round(
            haversine_meters(
                float(non_top["latitude"]),
                float(non_top["longitude"]),
                float(anchor["latitude"]),
                float(anchor["longitude"]),
            ),
            3,
        )
        spatial_score = max(0.0, 1.0 - (gps_dist_m / max(5.0, max_spatial_m * 1.2)))
        nt_yaw = (non_top.get("telemetry") or {}).get("gimbal_yaw_degree")
        if gps_dist_m >= 3.0 and nt_yaw is not None:
            move_bearing = _bearing_deg(
                float(non_top["latitude"]),
                float(non_top["longitude"]),
                float(anchor["latitude"]),
                float(anchor["longitude"]),
            )
            # Oblique before top points TOWARD anchor; oblique after top sits opposite
            raw_diff = _angular_diff_deg(nt_yaw, move_bearing)
            is_after = (
                non_top.get("_capture_epoch") is not None
                and anchor.get("_capture_epoch") is not None
                and float(non_top["_capture_epoch"]) > float(anchor["_capture_epoch"])
            )
            eff_bearing_diff = _angular_diff_deg((nt_yaw + 180.0) % 360.0, move_bearing) if is_after else raw_diff
            bearing_diff = round(float(eff_bearing_diff), 2) if eff_bearing_diff is not None else None
            if eff_bearing_diff is not None and eff_bearing_diff <= 45.0:
                spatial_score = min(1.0, spatial_score + 0.12)
            elif eff_bearing_diff is not None and eff_bearing_diff > 105.0 and gps_dist_m > 8.0:
                spatial_score *= 0.60
    else:
        spatial_score = 0.35

    # 4. Camera orientation consistency
    nt_tel = non_top.get("telemetry") or {}
    an_tel = anchor.get("telemetry") or {}
    yaw_diff = _angular_diff_deg(nt_tel.get("gimbal_yaw_degree"), an_tel.get("gimbal_yaw_degree"))
    if yaw_diff is None:
        yaw_diff = _angular_diff_deg(nt_tel.get("flight_yaw_degree"), an_tel.get("flight_yaw_degree"))
    if yaw_diff is not None:
        orientation_score = max(0.0, 1.0 - (yaw_diff / 110.0))
    else:
        orientation_score = 0.45

    # 5. Visual / scene compatibility (low weight between -55 oblique vs -90 nadir; prevents total cutoff when sky/ground differs)
    vis = compute_crop_pair_similarity(non_top["file_path"], anchor["file_path"])
    vis_raw = float(vis.get("combined_visual_similarity") or 0.0) if vis.get("available") else 0.35
    visual_score = round(min(1.0, 0.25 + vis_raw * 0.75), 4)

    # 6. Pole structural & altitude consistency
    ra1, ra2 = nt_tel.get("relative_altitude"), an_tel.get("relative_altitude")
    alt_diff = abs(float(ra1) - float(ra2)) if (ra1 is not None and ra2 is not None) else None
    alt_score = max(0.0, 1.0 - (alt_diff / 18.0)) if alt_diff is not None else 0.5
    det_present = 1.0 if ((non_top.get("view_scores") or {}).get("detections_count", 0) > 0) else 0.45
    structural_score = round(alt_score * 0.55 + det_present * 0.45, 4)

    # Hard feasibility checks
    hard_block_reasons: list[str] = []
    if dt_s is not None and dt_s > max_time_s * 1.45:
        hard_block_reasons.append(f"time_gap_exceeded({dt_s:.1f}s)")
    if gps_dist_m is not None and gps_dist_m > max_spatial_m * 1.35:
        hard_block_reasons.append(f"gps_distance_exceeded({gps_dist_m:.1f}m)")
    if intervening_top_anchors >= 2:
        hard_block_reasons.append("crossed_multiple_top_anchors")

    composite = round(
        temporal_score * 0.32
        + seq_score * 0.16
        + spatial_score * 0.24
        + orientation_score * 0.12
        + visual_score * 0.06
        + structural_score * 0.10,
        4,
    )
    if hard_block_reasons:
        composite = round(composite * 0.25, 4)

    return {
        "temporal_consistency": round(temporal_score, 4),
        "capture_sequence_consistency": round(seq_score, 4),
        "spatial_consistency": round(spatial_score, 4),
        "camera_orientation_consistency": round(orientation_score, 4),
        "visual_similarity": visual_score,
        "pole_structural_consistency": structural_score,
        "composite_score": composite,
        "time_delta_s": round(dt_s, 2) if dt_s is not None else None,
        "sequence_gap": seq_gap,
        "gps_distance_m": gps_dist_m,
        "yaw_diff_deg": round(yaw_diff, 2) if yaw_diff is not None else None,
        "bearing_diff_deg": bearing_diff,
        "relative_alt_diff_m": round(alt_diff, 2) if alt_diff is not None else None,
        "intervening_top_anchors": intervening_top_anchors,
        "hard_block_reasons": hard_block_reasons,
    }


def _check_pairwise_conflict(
    a: dict[str, Any],
    b: dict[str, Any],
    *,
    max_time_s: float,
    max_spatial_m: float,
) -> str | None:
    """Prevent transitive A-B-C merges when A and C exhibit conflicting flight geometry/timing."""
    if a.get("session_id") != b.get("session_id"):
        return "session_mismatch"
    if a.get("_capture_epoch") is not None and b.get("_capture_epoch") is not None:
        dt = abs(float(a["_capture_epoch"]) - float(b["_capture_epoch"]))
        if dt > max_time_s * 1.55:
            return f"transitive_time_conflict({dt:.1f}s)"
    if a.get("has_valid_gps") and b.get("has_valid_gps"):
        dist = haversine_meters(float(a["latitude"]), float(a["longitude"]), float(b["latitude"]), float(b["longitude"]))
        if dist > max_spatial_m * 1.45:
            return f"transitive_spatial_conflict({dist:.1f}m)"
    yaw_a = (a.get("telemetry") or {}).get("gimbal_yaw_degree")
    yaw_b = (b.get("telemetry") or {}).get("gimbal_yaw_degree")
    ydiff = _angular_diff_deg(yaw_a, yaw_b)
    if ydiff is not None and ydiff > 115.0:
        if a.get("has_valid_gps") and b.get("has_valid_gps"):
            dist = haversine_meters(float(a["latitude"]), float(a["longitude"]), float(b["latitude"]), float(b["longitude"]))
            if dist > 10.0:
                return f"transitive_yaw_reversal({ydiff:.1f}deg,{dist:.1f}m)"
    return None


def _select_intended_pole_bbox(
    full_img: dict[str, Any],
    top_img: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    When RT-DETR detects multiple distinct poles in full_view, select the intended pole closest to the
    central / foreground line aligned with top view, and flag ambiguity when two prominent poles compete.
    """
    insp = full_img.get("_inspection") or {}
    dets = list(insp.get("accepted_detections") or [])
    if not dets:
        w, h = int(insp.get("width") or full_img.get("width") or 1), int(insp.get("height") or full_img.get("height") or 1)
        return {
            "selected_det": None,
            "bbox": [0.0, 0.0, float(w), float(h)],
            "detection_confidence": None,
            "multi_pole_count": 0,
            "ambiguous_intended": False,
            "reason": "no_valid_pole_detected_in_full_view",
        }
    if len(dets) == 1:
        d0 = dets[0]
        return {
            "selected_det": d0,
            "bbox": list(d0["bounding_box"]),
            "detection_confidence": d0["confidence"],
            "multi_pole_count": 1,
            "ambiguous_intended": False,
            "reason": None,
        }

    # Score each pole by completeness, center proximity, and confidence
    ranked = sorted(
        dets,
        key=lambda d: (
            -(d["completeness_score"] * 0.55 + d["confidence"] * 0.30 + (1.0 - min(1.0, d["center_offset_x"] * 2.0)) * 0.15)
        ),
    )
    top_d = ranked[0]
    sec_d = ranked[1]
    s1 = top_d["completeness_score"] * 0.55 + top_d["confidence"] * 0.30 + (1.0 - min(1.0, top_d["center_offset_x"] * 2.0)) * 0.15
    s2 = sec_d["completeness_score"] * 0.55 + sec_d["confidence"] * 0.30 + (1.0 - min(1.0, sec_d["center_offset_x"] * 2.0)) * 0.15
    ambig = abs(s1 - s2) < 0.08
    return {
        "selected_det": top_d,
        "bbox": list(top_d["bounding_box"]),
        "detection_confidence": top_d["confidence"],
        "multi_pole_count": len(dets),
        "ambiguous_intended": ambig,
        "reason": (
            f"Multiple distinct poles ({len(dets)}) detected in full view '{full_img['filename']}'; "
            + ("competing candidates have close foreground scores (verify intended pole)." if ambig else "selected primary foreground centered pole.")
        ),
    }


def associate_multi_view_dji_poles(
    valid_images: list[dict[str, Any]],
    *,
    det_adapter: Any | None = None,
    det_infer_thresh: float = 0.25,
    det_accept_thresh: float = 0.50,
    top_view_pitch_min: float = -90.5,
    top_view_pitch_max: float = -85.0,
    max_time_gap_seconds: float | None = None,
    max_spatial_gap_meters: float | None = None,
    session_gap_seconds: float = 300.0,
    min_group_association_score: float = 0.45,
    ambiguity_margin: float = 0.12,
    gps_conflict_threshold_meters: float = 5.0,
    duplicate_similarity_threshold: float = 0.80,
) -> dict[str, Any]:
    """
    Complete multi-view DJI workflow:
    1. Exact binary/decoded duplicate elimination (without merging distinct views).
    2. Chronological sorting + recording-session partitioning.
    3. Cached RT-DETR inspection + view candidate scoring (top, full, front).
    4. Top-view anchored global conflict-free matching + transitive conflict prevention.
    5. Incomplete group & unmatched image retention + post-grouping duplicate flagging.
    """
    # 1. Consolidate exact binary/pixel duplicates first
    deduped_imgs: list[dict[str, Any]] = []
    exact_dups_by_hash: dict[str, list[dict[str, Any]]] = {}
    exact_dup_events: list[dict[str, Any]] = []
    for im in valid_images:
        dkey = str(im.get("decoded_sha256") or im.get("file_sha256") or im["file_path"])
        bucket = exact_dups_by_hash.setdefault(dkey, [])
        if not bucket:
            bucket.append(im)
            deduped_imgs.append(im)
        else:
            exact_dup_events.append(
                {
                    "primary_filename": bucket[0]["filename"],
                    "duplicate_filename": im["filename"],
                    "match_type": "exact_decoded_or_file_sha256",
                    "decision": "supported_duplicate",
                }
            )

    # 2. Chronological sort & recording session separation
    sort_res = sort_and_partition_capture_sessions(
        deduped_imgs, session_gap_seconds=session_gap_seconds
    )
    ordered = sort_res["ordered_images"]
    sessions = sort_res["sessions"]

    # 3. Cached detections & view identification
    _inspect_image_metrics_and_cached_detections(
        ordered,
        det_adapter=det_adapter,
        det_infer_thresh=det_infer_thresh,
        det_accept_thresh=det_accept_thresh,
        top_view_pitch_min=top_view_pitch_min,
        top_view_pitch_max=top_view_pitch_max,
    )
    view_info = identify_view_candidates(
        ordered,
        top_view_pitch_min=top_view_pitch_min,
        top_view_pitch_max=top_view_pitch_max,
    )

    windows = _derive_adaptive_windows(
        sessions,
        configured_max_time_s=max_time_gap_seconds,
        configured_max_spatial_m=max_spatial_gap_meters,
    )
    eff_max_t = windows["max_time_gap_seconds"]
    eff_max_m = windows["max_spatial_gap_meters"]

    candidate_edges: list[dict[str, Any]] = []
    pole_groups: list[dict[str, Any]] = []
    unmatched_records: list[dict[str, Any]] = []
    transitive_conflicts_prevented: list[dict[str, Any]] = []

    # 4. Session-by-session top-view anchored conflict-free association
    for sess in sessions:
        sid = sess[0]["session_id"]

        # Build top-view clusters (consolidate immediate consecutive nadir shots over the same hover)
        raw_tops = [
            im
            for im in sess
            if im["view_scores"]["is_confirmed_nadir_pitch"]
        ]
        # Fallback to near-nadir ONLY when no confirmed nadir images exist in this session
        used_near_nadir_fallback = False
        if not raw_tops:
            raw_tops = [im for im in sess if im["view_scores"]["is_near_nadir_pitch"]]
            used_near_nadir_fallback = bool(raw_tops)

        top_clusters: list[dict[str, Any]] = []
        top_anchor_member_paths: set[str] = set()
        for t_im in raw_tops:
            if top_clusters:
                last_c = top_clusters[-1]
                p_prev = last_c["primary_top"]
                dt_t = (
                    abs(float(t_im["_capture_epoch"]) - float(p_prev["_capture_epoch"]))
                    if (t_im.get("_capture_epoch") is not None and p_prev.get("_capture_epoch") is not None)
                    else None
                )
                dist_t = (
                    haversine_meters(float(t_im["latitude"]), float(t_im["longitude"]), float(p_prev["latitude"]), float(p_prev["longitude"]))
                    if (t_im.get("has_valid_gps") and p_prev.get("has_valid_gps"))
                    else None
                )
                # Ensure no non-top image lies strictly between these two nadir shots
                no_between = (int(t_im["session_position"]) - int(p_prev["session_position"])) == 1
                if no_between and (dt_t is None or dt_t <= 15.0) and (dist_t is None or dist_t <= 4.5):
                    last_c["top_views"].append(t_im)
                    if t_im["view_scores"]["top_view_score"] > last_c["primary_top"]["view_scores"]["top_view_score"]:
                        last_c["primary_top"] = t_im
                    top_anchor_member_paths.add(t_im["file_path"])
                    continue
            top_clusters.append(
                {
                    "anchor_id": f"{sid}-TOP-{len(top_clusters) + 1:03d}",
                    "session_id": sid,
                    "primary_top": t_im,
                    "top_views": [t_im],
                }
            )
            top_anchor_member_paths.add(t_im["file_path"])

        non_tops = [im for im in sess if im["file_path"] not in top_anchor_member_paths]

        # Score all non-top -> top_cluster edges within search horizon
        edges_by_img: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
        all_scored_edges: list[tuple[float, float, dict[str, Any], dict[str, Any], dict[str, Any]]] = []

        anchor_positions = [int(c["primary_top"]["session_position"]) for c in top_clusters]
        for nt in non_tops:
            nt_pos = int(nt["session_position"])
            scores_for_nt: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for cl in top_clusters:
                an = cl["primary_top"]
                an_pos = int(an["session_position"])
                if abs(nt_pos - an_pos) > 6:
                    continue
                lo, hi = min(nt_pos, an_pos), max(nt_pos, an_pos)
                intervening = sum(1 for ap in anchor_positions if lo < ap < hi)
                sb = _score_candidate_association(
                    nt,
                    an,
                    max_time_s=eff_max_t,
                    max_spatial_m=eff_max_m,
                    intervening_top_anchors=intervening,
                )
                scores_for_nt.append((cl, sb))
                candidate_edges.append(
                    {
                        "session_id": sid,
                        "non_top_filename": nt["filename"],
                        "top_anchor_id": cl["anchor_id"],
                        "top_anchor_filename": an["filename"],
                        **sb,
                    }
                )
            scores_for_nt.sort(key=lambda pair: -pair[1]["composite_score"])
            if scores_for_nt:
                edges_by_img[nt["file_path"]] = scores_for_nt
                best_cl, best_sb = scores_for_nt[0]
                sec_score = scores_for_nt[1][1]["composite_score"] if len(scores_for_nt) > 1 else 0.0
                margin = round(best_sb["composite_score"] - sec_score, 4)
                all_scored_edges.append(
                    (best_sb["composite_score"], margin, nt, best_cl, best_sb)
                )

        # Global assignment by highest affinity + anchor disambiguation margin
        all_scored_edges.sort(key=lambda t: (-t[0], -t[1], t[2]["filename"]))
        assigned_imgs: set[str] = set()
        cluster_members: dict[str, list[tuple[dict[str, Any], dict[str, Any], float]]] = {
            c["anchor_id"]: [] for c in top_clusters
        }

        for score, margin, nt, target_cl, sb in all_scored_edges:
            if nt["file_path"] in assigned_imgs:
                continue
            if sb["hard_block_reasons"] or score < float(min_group_association_score):
                continue

            # Check transitive conflict against already-accepted members in target_cl
            existing = cluster_members[target_cl["anchor_id"]]
            conflict_found: str | None = None
            for ex_im, _, _ in existing:
                c_reason = _check_pairwise_conflict(
                    ex_im, nt, max_time_s=eff_max_t, max_spatial_m=eff_max_m
                )
                if c_reason:
                    conflict_found = f"{ex_im['filename']} vs {nt['filename']}: {c_reason}"
                    break
            if conflict_found:
                transitive_conflicts_prevented.append(
                    {
                        "session_id": sid,
                        "anchor_id": target_cl["anchor_id"],
                        "rejected_filename": nt["filename"],
                        "reason": conflict_found,
                    }
                )
                continue

            assigned_imgs.add(nt["file_path"])
            cluster_members[target_cl["anchor_id"]].append((nt, sb, margin))

        # Finalize groups anchored on top_clusters
        for cl in top_clusters:
            members = cluster_members[cl["anchor_id"]]
            non_top_imgs = [m[0] for m in members]
            review_reasons: list[str] = []
            assoc_status = "supported_same_pole"

            if used_near_nadir_fallback:
                review_reasons.append("Top view selected via near-nadir fallback (gimbal pitch not within -90..-85 deg).")
                assoc_status = "requires_manual_review"

            top_views = cl["top_views"]
            primary_top = cl["primary_top"]
            top_gps_conflict = False
            if len(top_views) > 1:
                for tv in top_views[1:]:
                    if primary_top.get("has_valid_gps") and tv.get("has_valid_gps"):
                        tdist = haversine_meters(
                            float(primary_top["latitude"]),
                            float(primary_top["longitude"]),
                            float(tv["latitude"]),
                            float(tv["longitude"]),
                        )
                        if tdist > float(gps_conflict_threshold_meters):
                            top_gps_conflict = True
                review_reasons.append(
                    f"Multiple candidate top views ({len(top_views)}) in anchor cluster"
                    + (" with conflicting GPS coordinates." if top_gps_conflict else ".")
                )
                assoc_status = "ambiguous_association" if top_gps_conflict else "requires_manual_review"

            if not primary_top.get("has_valid_gps") or primary_top.get("gps_conflict"):
                review_reasons.append("Top-view image lacks unambiguous GPS metadata; coordinates require verification.")

            if any(m[2] < float(ambiguity_margin) and len(edges_by_img.get(m[0]["file_path"], [])) > 1 for m in members):
                review_reasons.append("Competing nearby top-view anchor had close association margin; confirm group.")
                assoc_status = "ambiguous_association"

            full_view_img: dict[str, Any] | None = None
            front_view_img: dict[str, Any] | None = None
            if non_top_imgs:
                ranked_full = sorted(
                    non_top_imgs,
                    key=lambda r: (
                        -(r["view_scores"]["full_view_score"]),
                        str(r["filename"]),
                    ),
                )
                full_view_img = ranked_full[0]
                if len(ranked_full) > 1:
                    if abs(ranked_full[0]["view_scores"]["full_view_score"] - ranked_full[1]["view_scores"]["full_view_score"]) < 0.04:
                        review_reasons.append(
                            f"Front/full selection close between {ranked_full[0]['filename']} and {ranked_full[1]['filename']}; verify preferred full view."
                        )
                    front_candidates = [r for r in ranked_full[1:]]
                    front_candidates.sort(key=lambda r: -r["view_scores"]["front_view_score"])
                    front_view_img = front_candidates[0]
                else:
                    # Valid group with full + top and missing front view continues safely
                    review_reasons.append("Missing dedicated front-view image; associated full and top views cleanly.")
            else:
                assoc_status = "incomplete_group"
                review_reasons.append("Missing full-view image for top-view candidate; retained for review.")

            pole_groups.append(
                {
                    "session_id": sid,
                    "top_view": primary_top,
                    "additional_top_views": [t for t in top_views if t["file_path"] != primary_top["file_path"]],
                    "full_view": full_view_img,
                    "front_view": front_view_img,
                    "extra_oblique_views": [
                        r for r in non_top_imgs
                        if r is not full_view_img and r is not front_view_img
                    ],
                    "member_scores": [
                        {"filename": m[0]["filename"], "margin": m[2], **m[1]} for m in members
                    ],
                    "association_status": assoc_status,
                    "top_gps_conflict": top_gps_conflict,
                    "review_reasons": review_reasons,
                }
            )

        # Handle leftover non-top images with no matched top-view anchor
        unassigned = [nt for nt in non_tops if nt["file_path"] not in assigned_imgs]
        used_leftover: set[str] = set()
        for idx_u, u_im in enumerate(unassigned):
            if u_im["file_path"] in used_leftover:
                continue
            cluster_u = [u_im]
            used_leftover.add(u_im["file_path"])
            for v_im in unassigned[idx_u + 1 :]:
                if v_im["file_path"] in used_leftover:
                    continue
                if _check_pairwise_conflict(u_im, v_im, max_time_s=eff_max_t, max_spatial_m=15.0) is None:
                    dt_uv = (
                        abs(float(v_im["_capture_epoch"]) - float(u_im["_capture_epoch"]))
                        if (u_im.get("_capture_epoch") is not None and v_im.get("_capture_epoch") is not None)
                        else None
                    )
                    if dt_uv is None or dt_uv <= max(20.0, eff_max_t * 0.6):
                        cluster_u.append(v_im)
                        used_leftover.add(v_im["file_path"])

            has_det = any((im.get("view_scores") or {}).get("detections_count", 0) > 0 for im in cluster_u)
            if len(cluster_u) >= 2 or has_det or not det_adapter:
                ranked_u = sorted(cluster_u, key=lambda r: -r["view_scores"]["full_view_score"])
                fv = ranked_u[0]
                fr = ranked_u[1] if len(ranked_u) > 1 else None
                pole_groups.append(
                    {
                        "session_id": sid,
                        "top_view": None,
                        "additional_top_views": [],
                        "full_view": fv,
                        "front_view": fr,
                        "extra_oblique_views": ranked_u[2:],
                        "member_scores": [],
                        "association_status": "incomplete_group",
                        "top_gps_conflict": False,
                        "review_reasons": [
                            "Missing top-view image; coordinates kept blank rather than substituting full/front GPS."
                        ],
                    }
                )
            else:
                unmatched_records.append(
                    {
                        "filename": u_im["filename"],
                        "file_path": u_im["file_path"],
                        "session_id": sid,
                        "capture_timestamp": u_im.get("capture_timestamp"),
                        "dji_sequence_number": u_im.get("dji_sequence_number"),
                        "gimbal_pitch_degree": (u_im.get("telemetry") or {}).get("gimbal_pitch_degree"),
                        "detections_count": (u_im.get("view_scores") or {}).get("detections_count", 0),
                        "reason": "unmatched_non_top_image_without_pole_or_top_anchor",
                    }
                )

    # 5. Finalize asset-level fields, intended pole bbox, top-view GPS & post-grouping deduplication
    resolved_groups: list[dict[str, Any]] = []
    pole_groups.sort(
        key=lambda g: (
            g["session_id"],
            int((g["full_view"] or g["top_view"])["session_position"]),
        )
    )

    for g_idx, grp in enumerate(pole_groups, start=1):
        gid = f"MVGRP-{g_idx:04d}"
        fv = grp["full_view"]
        tv = grp["top_view"]
        fr = grp["front_view"]
        primary_ref = fv or tv
        reasons = list(grp["review_reasons"])

        # Top-view-only GPS policy
        lat: float | None = None
        lon: float | None = None
        coord_src = "unavailable"
        coord_status = "unavailable"
        if tv is not None:
            if tv.get("has_valid_gps"):
                lat = round(float(tv["latitude"]), 8)
                lon = round(float(tv["longitude"]), 8)
                coord_src = f"top_view_{tv.get('coordinate_source') or 'image_metadata'}"
                coord_status = (
                    "requires_review"
                    if (tv.get("gps_conflict") or grp["top_gps_conflict"])
                    else "extracted_top_view_image_metadata"
                )
            else:
                coord_src = "top_view_missing_gps"
                coord_status = "unavailable"
        else:
            coord_src = "missing_top_view"
            coord_status = "unavailable"

        # Intended pole bounding box on full view
        bbox_info = _select_intended_pole_bbox(fv, tv) if fv is not None else {
            "selected_det": None,
            "bbox": None,
            "detection_confidence": None,
            "multi_pole_count": 0,
            "ambiguous_intended": False,
            "reason": "missing_full_view_image",
        }
        if bbox_info.get("reason"):
            reasons.append(str(bbox_info["reason"]))

        # Overall completeness label
        is_complete = bool(tv is not None and fv is not None and fr is not None)
        missing_views = [
            name
            for name, ref in (("top_view", tv), ("full_view", fv), ("front_view", fr))
            if ref is None
        ]
        scores = grp["member_scores"]
        mean_assoc = round(sum(m["composite_score"] for m in scores) / len(scores), 4) if scores else 0.0

        resolved_groups.append(
            {
                "group_id": gid,
                "session_id": grp["session_id"],
                "association_status": grp["association_status"],
                "is_complete_triplet": is_complete,
                "missing_views": missing_views,
                "top_view": tv,
                "full_view": fv,
                "front_view": fr,
                "additional_top_views": grp["additional_top_views"],
                "extra_oblique_views": grp["extra_oblique_views"],
                "primary_image": primary_ref,
                "source_filenames": [
                    x["filename"]
                    for x in [fv, tv, fr, *grp["additional_top_views"], *grp["extra_oblique_views"]]
                    if x is not None
                ],
                "source_paths": [
                    x["file_path"]
                    for x in [fv, tv, fr, *grp["additional_top_views"], *grp["extra_oblique_views"]]
                    if x is not None
                ],
                "latitude": lat,
                "longitude": lon,
                "coordinate_source": coord_src,
                "coordinate_status": coord_status,
                "top_view_gps_conflict": bool(grp["top_gps_conflict"] or (tv and tv.get("gps_conflict"))),
                "bbox_info": bbox_info,
                "mean_association_score": mean_assoc,
                "member_scores": scores,
                "possible_duplicate_of": [],
                "duplicate_status": "unique_pole_group",
                "review_required": bool(
                    grp["association_status"] != "supported_same_pole"
                    or lat is None
                    or bbox_info.get("ambiguous_intended")
                    or bbox_info.get("multi_pole_count", 0) != 1
                    or not fv
                ),
                "review_reasons": list(dict.fromkeys(reasons)),
            }
        )

    # 6. Post-grouping visual + spatial deduplication (never merge distinct nearby poles automatically)
    possible_dup_pairs: list[dict[str, Any]] = []
    for i in range(len(resolved_groups)):
        ga = resolved_groups[i]
        fa = ga["full_view"]
        if fa is None:
            continue
        for j in range(i + 1, len(resolved_groups)):
            gb = resolved_groups[j]
            fb = gb["full_view"]
            if fb is None:
                continue
            gps_dist: float | None = None
            if ga["latitude"] is not None and ga["longitude"] is not None and gb["latitude"] is not None and gb["longitude"] is not None:
                gps_dist = round(
                    haversine_meters(ga["latitude"], ga["longitude"], gb["latitude"], gb["longitude"]),
                    3,
                )
                if gps_dist > 15.0:
                    continue
            sim = compute_crop_pair_similarity(fa["file_path"], fb["file_path"])
            vscore = float(sim.get("combined_visual_similarity") or 0.0) if sim.get("available") else 0.0
            if vscore >= float(duplicate_similarity_threshold) and (gps_dist is None or gps_dist <= 10.0):
                ga["possible_duplicate_of"].append(gb["group_id"])
                gb["possible_duplicate_of"].append(ga["group_id"])
                ga["duplicate_status"] = "possible_duplicate"
                gb["duplicate_status"] = "possible_duplicate"
                ga["review_required"] = True
                gb["review_required"] = True
                ga["review_reasons"].append(
                    f"Possible duplicate pole group with {gb['group_id']} (visual_sim={vscore:.3f})."
                )
                gb["review_reasons"].append(
                    f"Possible duplicate pole group with {ga['group_id']} (visual_sim={vscore:.3f})."
                )
                possible_dup_pairs.append(
                    {
                        "group_a": ga["group_id"],
                        "group_b": gb["group_id"],
                        "full_view_a": fa["filename"],
                        "full_view_b": fb["filename"],
                        "visual_similarity": round(vscore, 4),
                        "gps_distance_m": gps_dist,
                        "decision": "possible_duplicate_requires_review",
                    }
                )

    return {
        "ordered_images": ordered,
        "sessions": sessions,
        "capture_sequence_rows": sort_res["capture_sequence_rows"],
        "sequence_stats": sort_res["stats"],
        "view_candidates": view_info,
        "windows": windows,
        "candidate_edges": candidate_edges,
        "groups": resolved_groups,
        "unmatched_images": unmatched_records,
        "exact_duplicate_events": exact_dup_events,
        "possible_duplicate_pairs": possible_dup_pairs,
        "transitive_conflicts_prevented": transitive_conflicts_prevented,
        "summary": {
            "total_images": len(valid_images),
            "deduped_unique_images": len(deduped_imgs),
            "exact_duplicates_consolidated": len(exact_dup_events),
            "images_with_valid_gps": sum(1 for r in valid_images if r.get("has_valid_gps")),
            "images_with_dji_metadata": sum(1 for r in valid_images if r.get("has_dji_metadata")),
            "top_view_candidates": len(view_info["top_view_candidates"]),
            "full_view_candidates": len(view_info["full_view_candidates"]),
            "proposed_pole_groups": len(resolved_groups),
            "complete_groups": sum(1 for g in resolved_groups if g["is_complete_triplet"]),
            "incomplete_groups": sum(1 for g in resolved_groups if not g["is_complete_triplet"]),
            "ambiguous_groups": sum(1 for g in resolved_groups if g["association_status"] == "ambiguous_association"),
            "duplicate_candidates": len(possible_dup_pairs),
            "unmatched_images_count": len(unmatched_records),
            "transitive_conflicts_prevented": len(transitive_conflicts_prevented),
        },
    }


def _make_inline_thumb_data_uri(image_path: str | None, max_dim: int = 240) -> str | None:
    if not image_path or not Path(image_path).is_file():
        return None
    try:
        bgr, _ = load_orientation_corrected_bgr(image_path)
        h, w = bgr.shape[:2]
        scale = min(1.0, float(max_dim) / float(max(w, h, 1)))
        tw, th = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
        thumb = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        if not ok:
            return None
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return None


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return str(path)


def write_multi_view_reports(
    report_dirs: list[Path],
    *,
    mv_result: dict[str, Any],
    geo_report: dict[str, Any] | None = None,
    summary_payload: dict[str, Any] | None = None,
    asset_codes_by_group_id: dict[str, str] | None = None,
) -> dict[str, str]:
    """
    Write all 12 required diagnostic CSV/JSON/JSONL/HTML reports for DJI Multi-View processing.
    """
    group_map = asset_codes_by_group_id or {}
    written: dict[str, str] = {}

    meta_rows = [
        {
            "filename": r["filename"],
            "relative_file_path": r.get("relative_file_path") or r["filename"],
            "session_id": r.get("session_id"),
            "dji_sequence_number": r.get("dji_sequence_number"),
            "capture_timestamp": r.get("capture_timestamp"),
            "exif_datetime_original": r.get("exif_datetime_original"),
            "timestamp_source": r.get("timestamp_source"),
            "timestamp_conflict": r.get("timestamp_conflict"),
            "latitude": r.get("latitude"),
            "longitude": r.get("longitude"),
            "coordinate_source": r.get("coordinate_source"),
            "gps_conflict": r.get("gps_conflict"),
            "gps_altitude": (r.get("telemetry") or {}).get("exif_gps_altitude"),
            "relative_altitude": (r.get("telemetry") or {}).get("relative_altitude"),
            "absolute_altitude": (r.get("telemetry") or {}).get("absolute_altitude"),
            "gimbal_pitch_degree": (r.get("telemetry") or {}).get("gimbal_pitch_degree"),
            "gimbal_yaw_degree": (r.get("telemetry") or {}).get("gimbal_yaw_degree"),
            "gimbal_roll_degree": (r.get("telemetry") or {}).get("gimbal_roll_degree"),
            "flight_yaw_degree": (r.get("telemetry") or {}).get("flight_yaw_degree"),
            "width": r.get("width"),
            "height": r.get("height"),
            "camera_model": r.get("camera_model"),
            "exif_orientation": r.get("exif_orientation"),
            "file_sha256": r.get("file_sha256"),
        }
        for r in mv_result["ordered_images"]
    ]
    meta_cols = list(meta_rows[0].keys()) if meta_rows else [
        "filename", "relative_file_path", "session_id", "dji_sequence_number", "capture_timestamp"
    ]

    seq_rows = mv_result["capture_sequence_rows"]
    seq_cols = list(seq_rows[0].keys()) if seq_rows else ["global_order", "session_id", "filename"]

    top_rows = mv_result["view_candidates"]["top_view_candidates"]
    top_cols = list(top_rows[0].keys()) if top_rows else ["filename", "session_id", "gimbal_pitch_degree", "top_view_score"]

    full_rows = mv_result["view_candidates"]["full_view_candidates"]
    full_cols = list(full_rows[0].keys()) if full_rows else ["filename", "session_id", "full_view_score", "front_view_score"]

    grp_rows = []
    for g in mv_result["groups"]:
        ac = group_map.get(g["group_id"], g["group_id"])
        grp_rows.append(
            {
                "group_id": g["group_id"],
                "asset_code": ac,
                "session_id": g["session_id"],
                "association_status": g["association_status"],
                "is_complete_triplet": g["is_complete_triplet"],
                "missing_views": "; ".join(g["missing_views"]),
                "full_view_filename": g["full_view"]["filename"] if g["full_view"] else None,
                "top_view_filename": g["top_view"]["filename"] if g["top_view"] else None,
                "front_view_filename": g["front_view"]["filename"] if g["front_view"] else None,
                "latitude": g["latitude"],
                "longitude": g["longitude"],
                "coordinate_status": g["coordinate_status"],
                "coordinate_source": g["coordinate_source"],
                "mean_association_score": g["mean_association_score"],
                "detection_confidence": g["bbox_info"].get("detection_confidence"),
                "multi_pole_count": g["bbox_info"].get("multi_pole_count"),
                "possible_duplicate_of": "; ".join(g["possible_duplicate_of"]),
                "review_required": g["review_required"],
                "review_reasons": "; ".join(g["review_reasons"]),
            }
        )
    grp_cols = list(grp_rows[0].keys()) if grp_rows else [
        "group_id", "asset_code", "association_status", "full_view_filename", "top_view_filename", "front_view_filename"
    ]

    unm_rows = mv_result["unmatched_images"]
    unm_cols = list(unm_rows[0].keys()) if unm_rows else [
        "filename", "file_path", "session_id", "capture_timestamp", "dji_sequence_number", "reason"
    ]

    grouping_json = {
        "report_type": "image_grouping_report",
        "summary": mv_result["summary"],
        "sequence_stats": mv_result["sequence_stats"],
        "windows_used": mv_result["windows"],
        "transitive_conflicts_prevented": mv_result["transitive_conflicts_prevented"],
        "groups": grp_rows,
    }
    dup_json = {
        "report_type": "image_duplicate_report",
        "enabled": True,
        "exact_duplicates_consolidated": mv_result["summary"]["exact_duplicates_consolidated"],
        "exact_consolidation_events": mv_result["exact_duplicate_events"],
        "possible_duplicate_groups": len({p["group_a"] for p in mv_result["possible_duplicate_pairs"]} | {p["group_b"] for p in mv_result["possible_duplicate_pairs"]}),
        "possible_duplicate_pairs": mv_result["possible_duplicate_pairs"],
    }

    # Build lightweight visual contact sheet HTML
    cards_html: list[str] = []
    unmatched_cards: list[str] = []
    for g in mv_result["groups"]:
        ac = group_map.get(g["group_id"], g["group_id"])
        fv_uri = _make_inline_thumb_data_uri(g["full_view"]["file_path"]) if g["full_view"] else None
        tv_uri = _make_inline_thumb_data_uri(g["top_view"]["file_path"]) if g["top_view"] else None
        fr_uri = _make_inline_thumb_data_uri(g["front_view"]["file_path"]) if g["front_view"] else None

        def _img_cell(title: str, item: dict[str, Any] | None, uri: str | None) -> str:
            if not item:
                return f"<div class='slot missing'><strong>{title}</strong><div>Missing</div></div>"
            pitch = (item.get("telemetry") or {}).get("gimbal_pitch_degree")
            return (
                f"<div class='slot'><strong>{title}</strong>"
                + (f"<img src='{uri}' alt='{html.escape(item['filename'])}'/>" if uri else "<div class='noimg'>Preview unavailable</div>")
                + f"<div class='meta'>{html.escape(item['filename'])}<br/>TS: {html.escape(str(item.get('capture_timestamp') or '—'))}<br/>Pitch: {pitch if pitch is not None else '—'}°</div></div>"
            )

        lat_s = f"{g['latitude']:.8f}, {g['longitude']:.8f}" if g["latitude"] is not None else "Unavailable"
        badge_cls = "warn" if g["review_required"] else "ok"
        score_txt = ", ".join(
            f"{m['filename']}: {m['composite_score']:.2f} (T={m['temporal_consistency']:.2f}, S={m['spatial_consistency']:.2f}, O={m['camera_orientation_consistency']:.2f})"
            for m in g["member_scores"]
        ) or "—"
        card = (
            f"<div class='card'>"
            f"<div class='hdr'><span><strong>{html.escape(ac)}</strong> ({html.escape(g['group_id'])}) · {html.escape(g['session_id'])}</span>"
            f"<span class='badge {badge_cls}'>{html.escape(g['association_status'])}</span></div>"
            f"<div class='grid3'>"
            f"{_img_cell('Front View', g['front_view'], fr_uri)}"
            f"{_img_cell('Full View (Exported)', g['full_view'], fv_uri)}"
            f"{_img_cell('Top View (GPS Source)', g['top_view'], tv_uri)}"
            f"</div>"
            f"<div class='foot'><strong>Top-View GPS:</strong> {html.escape(lat_s)} ({html.escape(g['coordinate_status'])}) | "
            f"<strong>Score:</strong> {g['mean_association_score']:.3f} [{html.escape(score_txt)}] | "
            f"<strong>Review:</strong> {html.escape('; '.join(g['review_reasons']) or 'Ready')}</div>"
            f"</div>"
        )
        cards_html.append(card)
        if g["association_status"] in {"incomplete_group", "ambiguous_association"}:
            unmatched_cards.append(f"<li>{html.escape(ac)} ({html.escape(g['association_status'])}): {html.escape('; '.join(g['review_reasons']))}</li>")

    for u in unm_rows:
        unmatched_cards.append(
            f"<li>{html.escape(u['filename'])} ({html.escape(str(u.get('session_id') or ''))}): {html.escape(str(u.get('reason') or ''))}</li>"
        )

    contact_html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<title>DJI Multi-View Pole Association Contact Sheet</title>
<style>
body{{font-family:system-ui,Segoe UI,sans-serif;margin:20px;background:#f8fafc;color:#0f172a}}
h1,h2{{margin:0 0 10px}} .sum{{background:#fff;border:1px solid #cbd5e1;padding:12px;border-radius:8px;margin-bottom:16px;font-size:13px}}
.card{{background:#fff;border:1px solid #cbd5e1;border-radius:8px;padding:12px;margin-bottom:14px}}
.hdr{{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;font-size:13px}}
.badge{{padding:2px 8px;border-radius:4px;font-size:11px;font-weight:600}}
.ok{{background:#dcfce7;color:#166534}} .warn{{background:#fef3c7;color:#92400e}}
.grid3{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}}
.slot{{border:1px solid #e2e8f0;padding:6px;border-radius:6px;background:#f8fafc;font-size:11px}}
.slot.missing{{background:#fff7ed;border-style:dashed;color:#9a3412;display:flex;flex-direction:column;justify-content:center;align-items:center;min-height:140px}}
.slot img{{width:100%;max-height:180px;object-fit:contain;background:#000;border-radius:4px;margin:4px 0}}
.foot{{margin-top:8px;font-size:11px;color:#334155}}
</style></head><body>
<h1>DJI Multi-View Pole Association Contact Sheet</h1>
<div class="sum">
Total Images: <b>{mv_result['summary']['total_images']}</b> |
Proposed Pole Groups: <b>{mv_result['summary']['proposed_pole_groups']}</b> |
Complete: <b>{mv_result['summary']['complete_groups']}</b> |
Incomplete: <b>{mv_result['summary']['incomplete_groups']}</b> |
Ambiguous: <b>{mv_result['summary']['ambiguous_groups']}</b> |
Unmatched Images: <b>{mv_result['summary']['unmatched_images_count']}</b> |
Windows: Time &le; {mv_result['windows']['max_time_gap_seconds']}s ({mv_result['windows']['time_window_source']}),
Spatial &le; {mv_result['windows']['max_spatial_gap_meters']}m ({mv_result['windows']['spatial_window_source']})
</div>
{''.join(cards_html)}
<h2>Unmatched &amp; Ambiguous Items</h2>
<ul>{''.join(unmatched_cards) or '<li>None</li>'}</ul>
</body></html>"""

    for d in report_dirs:
        d.mkdir(parents=True, exist_ok=True)
        p_meta = _write_csv(d / "image_metadata.csv", meta_cols, meta_rows)
        p_seq = _write_csv(d / "capture_sequence.csv", seq_cols, seq_rows)
        p_top = _write_csv(d / "top_view_candidates.csv", top_cols, top_rows)
        p_full = _write_csv(d / "full_view_candidates.csv", full_cols, full_rows)
        p_grp_csv = _write_csv(d / "proposed_pole_groups.csv", grp_cols, grp_rows)
        p_unm = _write_csv(d / "unmatched_images.csv", unm_cols, unm_rows)

        p_assoc = d / "image_association_candidates.jsonl"
        with p_assoc.open("w", encoding="utf-8") as afh:
            for edge in mv_result["candidate_edges"]:
                afh.write(json.dumps(edge, ensure_ascii=False) + "\n")

        p_grp_json = d / "image_grouping_report.json"
        p_grp_json.write_text(json.dumps(grouping_json, indent=2, ensure_ascii=False), encoding="utf-8")

        p_dup = d / "image_duplicate_report.json"
        p_dup.write_text(json.dumps(dup_json, indent=2, ensure_ascii=False), encoding="utf-8")

        if geo_report is not None:
            p_geo = d / "image_geolocation_report.json"
            p_geo.write_text(json.dumps(geo_report, indent=2, ensure_ascii=False), encoding="utf-8")
            written["image_geolocation_report"] = str(p_geo)

        if summary_payload is not None:
            p_sum = d / "image_processing_summary.json"
            p_sum.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
            written["image_processing_summary"] = str(p_sum)

        p_html = d / "multi_view_contact_sheet.html"
        p_html.write_text(contact_html, encoding="utf-8")

        written.update(
            {
                "image_metadata": p_meta,
                "capture_sequence": p_seq,
                "top_view_candidates": p_top,
                "full_view_candidates": p_full,
                "image_association_candidates": str(p_assoc),
                "proposed_pole_groups": p_grp_csv,
                "image_grouping_report": str(p_grp_json),
                "image_duplicate_report": str(p_dup),
                "unmatched_images": p_unm,
                "multi_view_contact_sheet": str(p_html),
            }
        )

    return written
