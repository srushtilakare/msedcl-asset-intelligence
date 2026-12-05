"""Offline physical pole ground-truth validation, identity matching, tracking metrics, and benchmarking."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.engines.detection.pole_detector import compute_iou
from backend.app.engines.tracking.tracker import _hungarian_min_cost


class GroundTruthValidationError(ValueError):
    """Raised when manually annotated ground-truth files contain blocking schema or identity errors."""

    def __init__(self, errors: list[dict[str, Any]], warnings: list[dict[str, Any]] | None = None) -> None:
        self.errors = errors
        self.warnings = warnings or []
        summary = "; ".join(f"{e.get('code')}: {e.get('message')}" for e in errors[:5])
        super().__init__(f"Ground-truth validation failed with {len(errors)} error(s): {summary}")


def _video_key(source_video: str | None) -> str:
    if not source_video:
        return ""
    return Path(str(source_video).replace("\\", "/")).name.lower()


def load_ground_truth_file(gt_path: str | Path) -> dict[str, Any]:
    """Load a ground-truth annotation dataset from JSON or CSV without modifying it."""
    path = Path(gt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Ground-truth file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Ground-truth JSON root must be a JSON object.")
        return data

    if suffix == ".csv":
        annotations: list[dict[str, Any]] = []
        empty_frames: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row_idx, row in enumerate(reader, start=2):
                ver_status = str(row.get("verification_status") or "verified").strip().lower()
                gt_id = str(row.get("gt_pole_id") or "").strip()
                sess_id = str(row.get("session_id") or "").strip()
                src_vid = str(row.get("source_video") or "").strip()
                s_frame_raw = row.get("source_frame_index")
                try:
                    s_frame = int(s_frame_raw) if s_frame_raw not in (None, "") else None
                except ValueError:
                    s_frame = -999
                if ver_status == "verified_empty" and not gt_id:
                    empty_frames.append(
                        {
                            "session_id": sess_id,
                            "source_video": src_vid,
                            "source_frame_index": s_frame,
                            "verified": True,
                            "row": row_idx,
                        }
                    )
                    continue
                bbox = None
                try:
                    if all(row.get(k) not in (None, "") for k in ("x1", "y1", "x2", "y2")):
                        bbox = [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]
                except ValueError:
                    bbox = []
                g_frame_raw = row.get("global_frame_index")
                ts_raw = row.get("timestamp_ms")
                lat_raw = row.get("latitude")
                lon_raw = row.get("longitude")
                annotations.append(
                    {
                        "gt_pole_id": gt_id,
                        "session_id": sess_id,
                        "source_video": src_vid,
                        "source_frame_index": s_frame,
                        "global_frame_index": int(g_frame_raw) if g_frame_raw not in (None, "") else None,
                        "timestamp_ms": float(ts_raw) if ts_raw not in (None, "") else None,
                        "bounding_box": bbox,
                        "pole_class": (row.get("pole_class") or "").strip() or None,
                        "observation_type": (row.get("observation_type") or "").strip() or None,
                        "latitude": float(lat_raw) if lat_raw not in (None, "") else None,
                        "longitude": float(lon_raw) if lon_raw not in (None, "") else None,
                        "verification_status": ver_status or "verified",
                        "notes": (row.get("notes") or "").strip() or None,
                    }
                )
        return {
            "schema_version": "1.0",
            "survey_id": path.stem,
            "annotation_completeness": {
                "status": "csv_imported_segments",
                "is_full_survey_complete": False,
                "explicit_empty_frames": empty_frames,
            },
            "annotations": annotations,
        }

    raise ValueError(f"Unsupported ground-truth file format '{suffix}'. Expected .json or .csv.")


def validate_ground_truth_dataset(gt_data: dict[str, Any]) -> dict[str, Any]:
    """
    Validate ground-truth annotations and completeness declarations strictly without
    silently repairing conflicting ground-truth physical identities.
    """
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    annotations = gt_data.get("annotations")
    if annotations is None or not isinstance(annotations, list):
        errors.append({"code": "missing_annotations_list", "message": "Top-level 'annotations' list is required."})
        return {"valid": False, "errors": errors, "warnings": warnings}

    comp = gt_data.get("annotation_completeness") or {}
    if not isinstance(comp, dict):
        errors.append({"code": "invalid_completeness_block", "message": "'annotation_completeness' must be an object."})
        comp = {}

    is_full = bool(comp.get("is_full_survey_complete", False))
    reviewed_clips = comp.get("reviewed_clips") or []
    explicit_empty = comp.get("explicit_empty_frames") or []

    reviewed_ranges: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    declared_sessions: set[str] = set()
    for ridx, rc in enumerate(reviewed_clips):
        rsess = str(rc.get("session_id") or "").strip()
        rvid = _video_key(rc.get("source_video"))
        if not rsess or not rvid:
            errors.append({"code": "invalid_reviewed_clip_ref", "index": ridx, "message": "Reviewed clip requires session_id and source_video."})
            continue
        declared_sessions.add(rsess)
        sf = rc.get("start_source_frame")
        ef = rc.get("end_source_frame")
        if sf is None or ef is None or int(sf) < 0 or int(ef) < int(sf):
            errors.append({"code": "invalid_reviewed_frame_range", "index": ridx, "message": f"Invalid reviewed frame range {sf}..{ef}."})
            continue
        if is_full and rc.get("exhaustive") is False:
            errors.append(
                {
                    "code": "inconsistent_completeness_declaration",
                    "index": ridx,
                    "message": "is_full_survey_complete=True conflicts with reviewed_clips entry having exhaustive=False.",
                }
            )
        reviewed_ranges[(rsess, rvid)].append((int(sf), int(ef)))

    seen_identity_per_frame: dict[tuple[str, str, int, str], int] = {}
    boxes_per_frame: dict[tuple[str, str, int], list[tuple[str, list[float], int]]] = defaultdict(list)
    annotated_pole_frame_keys: set[tuple[str, str, int]] = set()
    ann_sessions: set[str] = set()

    for idx, ann in enumerate(annotations):
        gt_id = str(ann.get("gt_pole_id") or "").strip()
        sess_id = str(ann.get("session_id") or "").strip()
        src_vid = _video_key(ann.get("source_video"))
        sframe = ann.get("source_frame_index")

        if not gt_id:
            errors.append({"code": "missing_gt_pole_id", "index": idx, "message": "Missing required 'gt_pole_id'."})
        if not sess_id:
            errors.append({"code": "missing_session_id", "index": idx, "message": "Missing required 'session_id'."})
        else:
            ann_sessions.add(sess_id)
        if not src_vid:
            errors.append({"code": "missing_source_video", "index": idx, "message": "Missing required 'source_video'."})

        if sframe is None or not isinstance(sframe, int) or isinstance(sframe, bool) or sframe < 0:
            errors.append({"code": "invalid_frame_reference", "index": idx, "message": f"Invalid source_frame_index={sframe}."})
            continue

        gframe = ann.get("global_frame_index")
        if gframe is not None and (not isinstance(gframe, int) or isinstance(gframe, bool) or gframe < 0):
            errors.append({"code": "invalid_global_frame_reference", "index": idx, "message": f"Invalid global_frame_index={gframe}."})

        ts_ms = ann.get("timestamp_ms")
        if ts_ms is not None:
            try:
                ts_f = float(ts_ms)
                if not math.isfinite(ts_f) or ts_f < 0.0:
                    errors.append({"code": "invalid_timestamp", "index": idx, "message": f"Invalid timestamp_ms={ts_ms}."})
            except (TypeError, ValueError):
                errors.append({"code": "invalid_timestamp", "index": idx, "message": f"Non-numeric timestamp_ms={ts_ms}."})

        bbox = ann.get("bounding_box")
        valid_box = False
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            errors.append({"code": "invalid_bounding_box", "index": idx, "message": f"Invalid bounding_box={bbox}."})
        else:
            try:
                x1, y1, x2, y2 = (float(v) for v in bbox)
                if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
                    errors.append({"code": "invalid_bounding_box", "index": idx, "message": f"Non-finite or degenerate bounding_box={bbox}."})
                else:
                    valid_box = True
                    fbox = [x1, y1, x2, y2]
            except (TypeError, ValueError):
                errors.append({"code": "invalid_bounding_box", "index": idx, "message": f"Non-numeric bounding_box={bbox}."})

        lat, lon = ann.get("latitude"), ann.get("longitude")
        if lat is not None and not (-90.0 <= float(lat) <= 90.0):
            errors.append({"code": "invalid_coordinate", "index": idx, "message": f"Out-of-range latitude={lat}."})
        if lon is not None and not (-180.0 <= float(lon) <= 180.0):
            errors.append({"code": "invalid_coordinate", "index": idx, "message": f"Out-of-range longitude={lon}."})

        if gt_id and sess_id and src_vid:
            id_key = (sess_id, src_vid, sframe, gt_id)
            if id_key in seen_identity_per_frame:
                errors.append(
                    {
                        "code": "multiple_incompatible_observations_for_same_identity",
                        "index": idx,
                        "message": f"Duplicate/conflicting annotation for '{gt_id}' in {sess_id}/{src_vid} frame {sframe}.",
                    }
                )
            else:
                seen_identity_per_frame[id_key] = idx

            fkey = (sess_id, src_vid, sframe)
            annotated_pole_frame_keys.add(fkey)

            if valid_box:
                for prev_id, prev_box, prev_idx in boxes_per_frame[fkey]:
                    if prev_id != gt_id and compute_iou(fbox, prev_box) >= 0.85:
                        errors.append(
                            {
                                "code": "conflicting_physical_identities",
                                "index": idx,
                                "message": f"Nearly identical boxes in {src_vid} frame {sframe} labeled with conflicting IDs '{prev_id}' (row {prev_idx}) and '{gt_id}' (row {idx}).",
                            }
                        )
                boxes_per_frame[fkey].append((gt_id, fbox, idx))

            if reviewed_ranges:
                in_range = any(lo <= sframe <= hi for lo, hi in reviewed_ranges.get((sess_id, src_vid), []))
                if not in_range:
                    warnings.append(
                        {
                            "code": "annotation_outside_reviewed_segments",
                            "index": idx,
                            "message": f"Annotation at {sess_id}/{src_vid} frame {sframe} lies outside declared reviewed_clips segments.",
                        }
                    )

    if declared_sessions and not ann_sessions.issubset(declared_sessions):
        missing_s = sorted(ann_sessions - declared_sessions)
        errors.append(
            {
                "code": "incorrect_recording_session_reference",
                "message": f"Annotations reference session(s) {missing_s} absent from annotation_completeness.reviewed_clips.",
            }
        )

    for eidx, ef in enumerate(explicit_empty):
        esess = str(ef.get("session_id") or "").strip()
        evid = _video_key(ef.get("source_video"))
        eframe = ef.get("source_frame_index")
        if not esess or not evid or not isinstance(eframe, int) or isinstance(eframe, bool) or eframe < 0:
            errors.append({"code": "invalid_empty_frame_reference", "index": eidx, "message": f"Invalid explicit_empty_frames entry: {ef}."})
            continue
        if (esess, evid, eframe) in annotated_pole_frame_keys:
            errors.append(
                {
                    "code": "inconsistent_empty_frame_declaration",
                    "index": eidx,
                    "message": f"Frame {esess}/{evid}:{eframe} declared in explicit_empty_frames also contains pole annotations.",
                }
            )

    if not annotations and not explicit_empty and not reviewed_clips:
        warnings.append({"code": "empty_ground_truth", "message": "Ground-truth file contains zero annotations and zero reviewed empty frames."})

    return {"valid": len(errors) == 0, "errors": errors, "warnings": warnings}


def load_predicted_survey_artifacts(artifact_dir: str | Path) -> dict[str, Any]:
    """
    Load persisted Phase 4C physical assets, Phase 4A tracks, and Phase 3/4 diagnostic reports
    from a survey `processed/{survey_id}` artifact directory (without touching DB or inference).
    """
    root = Path(artifact_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Survey artifact directory not found: {root}")

    tracks_dir = root / "tracks"
    assets_dir = root / "assets"
    det_dir = root / "detections"

    # Load tracks grouped by (session_id, track_id)
    tracks_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    all_tracks: list[dict[str, Any]] = []
    if tracks_dir.is_dir():
        for tf in sorted(tracks_dir.glob("*_tracks.json")):
            sid_file = tf.stem.replace("_tracks", "")
            raw_list = json.loads(tf.read_text(encoding="utf-8"))
            if isinstance(raw_list, list):
                for tr in raw_list:
                    sid = str(tr.get("session_id") or sid_file)
                    tr["session_id"] = sid
                    tracks_by_key[(sid, int(tr["track_id"]))] = tr
                    all_tracks.append(tr)

    # Load physical assets (either assets/POLE-*/evidence.json or consolidated assets/physical_assets.json)
    predicted_assets: list[dict[str, Any]] = []
    standalone_json = assets_dir / "physical_assets.json"
    if standalone_json.is_file():
        payload = json.loads(standalone_json.read_text(encoding="utf-8"))
        items = payload.get("assets") if isinstance(payload, dict) else payload
        if isinstance(items, list):
            predicted_assets.extend(items)
    elif assets_dir.is_dir():
        for pdir in sorted(assets_dir.iterdir()):
            ev_file = pdir / "evidence.json"
            if pdir.is_dir() and ev_file.is_file():
                ev = json.loads(ev_file.read_text(encoding="utf-8"))
                asset_dict = dict(ev.get("asset") or {})
                asset_dict.setdefault("internal_asset_id", asset_dict.get("asset_id"))
                predicted_assets.append(asset_dict)

    if not predicted_assets and not all_tracks:
        raise ValueError(
            f"Incompatible or incomplete artifact directory '{root}': no assets/evidence.json, physical_assets.json, or tracks found."
        )

    # Attach track observations onto each PhysicalAsset if not embedded directly
    for asset in predicted_assets:
        if asset.get("observations"):
            continue
        sess = str(asset.get("session_id") or "")
        attached: list[dict[str, Any]] = []
        for tid in asset.get("supporting_track_ids") or []:
            tr = tracks_by_key.get((sess, int(tid)))
            if tr is None and not sess:
                # Fallback lookup by track_id alone when single-session mock
                tr = next((t for (s_k, t_k), t in tracks_by_key.items() if t_k == int(tid)), None)
            if tr is not None:
                for obs in tr.get("observations") or []:
                    obs_copy = dict(obs)
                    obs_copy.setdefault("session_id", tr.get("session_id"))
                    obs_copy["_track_id"] = int(tid)
                    attached.append(obs_copy)
        asset["observations"] = attached

    def _read_opt_json(p: Path) -> dict[str, Any] | None:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    cov_rep = _read_opt_json(det_dir / "detection_coverage_report.json")
    tq_rep = _read_opt_json(tracks_dir / "tracking_quality_report.json")
    ta_rep = _read_opt_json(tracks_dir / "tracklet_association_report.json")
    grp_rep = _read_opt_json(assets_dir / "physical_asset_grouping_report.json")

    return {
        "artifact_dir": str(root),
        "assets": predicted_assets,
        "tracks": all_tracks,
        "detection_coverage_report": cov_rep,
        "tracking_quality_report": tq_rep,
        "tracklet_association_report": ta_rep,
        "physical_asset_grouping_report": grp_rep,
    }


def _build_annotated_frame_set(gt_data: dict[str, Any]) -> tuple[set[tuple[str, str, int]], dict[str, Any]]:
    comp = gt_data.get("annotation_completeness") or {}
    annotated_frames: set[tuple[str, str, int]] = set()
    exhaustive_frames = 0
    for ann in gt_data.get("annotations") or []:
        annotated_frames.add(
            (str(ann["session_id"]), _video_key(ann["source_video"]), int(ann["source_frame_index"]))
        )
    for ef in comp.get("explicit_empty_frames") or []:
        annotated_frames.add(
            (str(ef["session_id"]), _video_key(ef["source_video"]), int(ef["source_frame_index"]))
        )
    for rc in comp.get("reviewed_clips") or []:
        if rc.get("exhaustive", True):
            rsess = str(rc["session_id"])
            rvid = _video_key(rc["source_video"])
            for f in range(int(rc["start_source_frame"]), int(rc["end_source_frame"]) + 1):
                annotated_frames.add((rsess, rvid, f))
                exhaustive_frames += 1

    completeness_info = {
        "status": comp.get("status", "annotated_frames_only"),
        "is_full_survey_complete": bool(comp.get("is_full_survey_complete", False)),
        "annotated_frames_count": len(annotated_frames),
        "exhaustive_segment_frames_count": exhaustive_frames,
        "explicit_empty_frames_count": len(comp.get("explicit_empty_frames") or []),
        "reviewed_clips_count": len(comp.get("reviewed_clips") or []),
    }
    return annotated_frames, completeness_info


def evaluate_physical_assets(
    gt_data: dict[str, Any],
    artifacts: dict[str, Any],
    *,
    iou_threshold: float = 0.50,
    strict_gt: bool = True,
) -> dict[str, Any]:
    """
    Evaluate predicted physical assets and tracks against manually verified ground-truth
    physical pole identities with strict 1-to-1 primary matching + split/merge/duplicate breakdowns.
    """
    if not (0.0 < float(iou_threshold) <= 1.0):
        raise ValueError(f"iou_threshold must be in (0.0, 1.0], got {iou_threshold}")

    gt_val = validate_ground_truth_dataset(gt_data)
    if strict_gt and not gt_val["valid"]:
        raise GroundTruthValidationError(gt_val["errors"], gt_val["warnings"])

    annotations = gt_data.get("annotations") or []
    annotated_frames, completeness_info = _build_annotated_frame_set(gt_data)
    assets = artifacts.get("assets") or []
    tracks = artifacts.get("tracks") or []

    # Organize GT annotations by frame and by gt_pole_id
    gt_by_frame: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    gt_poles: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ann in annotations:
        fkey = (str(ann["session_id"]), _video_key(ann["source_video"]), int(ann["source_frame_index"]))
        gt_by_frame[fkey].append(ann)
        gt_poles[str(ann["gt_pole_id"])].append(ann)

    # Index predicted assets and their observations by frame
    pred_assets_by_key: dict[str, dict[str, Any]] = {}
    pred_obs_by_frame: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    unannotated_obs_total = 0
    total_pred_obs = 0
    pred_obs_per_asset: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for idx, asset in enumerate(assets):
        akey = str(asset.get("internal_asset_id") or asset.get("asset_id") or f"asset_{idx:04d}")
        pred_assets_by_key[akey] = asset
        asset_sess = str(asset.get("session_id") or "")
        for obs in asset.get("observations") or []:
            total_pred_obs += 1
            osess = str(obs.get("session_id") or asset_sess)
            ovid = _video_key(obs.get("source_video"))
            sframe = int(obs.get("source_frame_index", obs.get("frame_index", 0)))
            fkey = (osess, ovid, sframe)
            wrapped = {
                "asset_key": akey,
                "asset_code": asset.get("asset_id") or akey,
                "track_id": obs.get("_track_id"),
                "frame_key": fkey,
                "obs": obs,
                "in_annotated_frame": fkey in annotated_frames,
            }
            pred_obs_per_asset[akey].append(wrapped)
            if wrapped["in_annotated_frame"]:
                pred_obs_by_frame[fkey].append(wrapped)
            else:
                unannotated_obs_total += 1

    # Observation-level 1-to-1 matching per annotated frame
    obs_matches_by_pair: dict[tuple[str, str], list[float]] = defaultdict(list)  # (asset_key, gt_pole_id) -> [ious]
    gt_matched_count = 0
    obs_fp_on_annotated = 0
    obs_matches_by_gt_frame: dict[tuple[str, tuple[str, str, int]], dict[str, Any]] = {}
    obs_matches_by_track_obs: list[dict[str, Any]] = []

    all_match_frames = sorted(set(gt_by_frame.keys()) | set(pred_obs_by_frame.keys()))
    for fkey in all_match_frames:
        f_gts = gt_by_frame.get(fkey, [])
        f_preds = pred_obs_by_frame.get(fkey, [])
        if not f_gts:
            obs_fp_on_annotated += len(f_preds)
            continue
        if not f_preds:
            continue

        # Hungarian 1-to-1 cost matrix maximize IoU
        cost = np.full((len(f_preds), len(f_gts)), 1e6, dtype=np.float64)
        ious = np.zeros((len(f_preds), len(f_gts)), dtype=np.float64)
        for pi, p in enumerate(f_preds):
            pbox = p["obs"]["bounding_box"]
            for gi, g in enumerate(f_gts):
                v = compute_iou(pbox, g["bounding_box"])
                ious[pi, gi] = v
                if v >= float(iou_threshold):
                    cost[pi, gi] = 1.0 - v

        pairs = _hungarian_min_cost(cost)
        matched_pi: set[int] = set()
        for pi, gi in pairs:
            if float(ious[pi, gi]) < float(iou_threshold):
                continue
            matched_pi.add(pi)
            gt_matched_count += 1
            p_item = f_preds[pi]
            g_item = f_gts[gi]
            akey = p_item["asset_key"]
            gid = str(g_item["gt_pole_id"])
            iou_v = float(ious[pi, gi])
            obs_matches_by_pair[(akey, gid)].append(iou_v)
            obs_matches_by_gt_frame[(gid, fkey)] = {
                "asset_key": akey,
                "track_id": p_item["track_id"],
                "session_id": fkey[0],
                "clip": fkey[1],
                "source_frame_index": fkey[2],
                "iou": round(iou_v, 4),
            }
            if p_item["track_id"] is not None:
                obs_matches_by_track_obs.append(
                    {
                        "session_id": fkey[0],
                        "track_id": int(p_item["track_id"]),
                        "gt_pole_id": gid,
                        "source_frame_index": fkey[2],
                        "clip": fkey[1],
                        "global_frame_index": int(p_item["obs"].get("frame_index", fkey[2])),
                        "iou": iou_v,
                    }
                )
        obs_fp_on_annotated += (len(f_preds) - len(matched_pi))

    # Build Predicted-Asset <-> Ground-Truth-Pole incidence relationships
    gt_set_of_asset: dict[str, set[str]] = defaultdict(set)
    asset_set_of_gt: dict[str, set[str]] = defaultdict(set)
    for (akey, gid), iou_list in obs_matches_by_pair.items():
        if iou_list:
            gt_set_of_asset[akey].add(gid)
            asset_set_of_gt[gid].add(akey)

    unevaluable_assets: list[dict[str, Any]] = []
    evaluable_asset_keys: list[str] = []
    for akey in sorted(pred_assets_by_key.keys()):
        asset_obs = pred_obs_per_asset.get(akey, [])
        has_ann_obs = any(o["in_annotated_frame"] for o in asset_obs)
        if not has_ann_obs and not gt_set_of_asset.get(akey):
            a_obj = pred_assets_by_key[akey]
            unevaluable_assets.append(
                {
                    "internal_asset_id": akey,
                    "asset_code": a_obj.get("asset_id") or akey,
                    "observation_count": len(asset_obs),
                    "reason": "all_observations_on_unannotated_frames",
                }
            )
        else:
            evaluable_asset_keys.append(akey)

    # Primary 1-to-1 Hungarian matching between evaluable predicted assets and GT physical poles
    gt_ids_sorted = sorted(gt_poles.keys())
    matched_pairs: list[dict[str, Any]] = []
    matched_assets: set[str] = set()
    matched_gts: set[str] = set()
    ambiguous_identity_matches: list[dict[str, Any]] = []

    if evaluable_asset_keys and gt_ids_sorted:
        p_idx_map = {k: i for i, k in enumerate(evaluable_asset_keys)}
        g_idx_map = {k: i for i, k in enumerate(gt_ids_sorted)}
        cost_id = np.full((len(evaluable_asset_keys), len(gt_ids_sorted)), 1e6, dtype=np.float64)
        score_id = np.zeros((len(evaluable_asset_keys), len(gt_ids_sorted)), dtype=np.float64)

        for (akey, gid), iou_list in obs_matches_by_pair.items():
            if akey not in p_idx_map or gid not in g_idx_map:
                continue
            mean_iou = sum(iou_list) / len(iou_list)
            s_val = len(iou_list) + 0.01 * mean_iou
            pi, gi = p_idx_map[akey], g_idx_map[gid]
            score_id[pi, gi] = s_val
            cost_id[pi, gi] = -s_val

        for pi, gi in _hungarian_min_cost(cost_id):
            if float(score_id[pi, gi]) <= 0.0:
                continue
            akey = evaluable_asset_keys[pi]
            gid = gt_ids_sorted[gi]
            ious = obs_matches_by_pair[(akey, gid)]
            matched_assets.add(akey)
            matched_gts.add(gid)
            a_obj = pred_assets_by_key[akey]

            # Check competing ties for ambiguity reporting
            ties = [
                gt_ids_sorted[alt_gi]
                for alt_gi in range(len(gt_ids_sorted))
                if alt_gi != gi and abs(float(score_id[pi, alt_gi]) - float(score_id[pi, gi])) <= 0.05 and float(score_id[pi, alt_gi]) > 0.0
            ]
            if ties:
                ambiguous_identity_matches.append(
                    {
                        "internal_asset_id": akey,
                        "matched_gt_pole_id": gid,
                        "competing_gt_pole_ids": ties,
                        "score": round(float(score_id[pi, gi]), 4),
                    }
                )

            matched_pairs.append(
                {
                    "internal_asset_id": akey,
                    "asset_code": a_obj.get("asset_id") or akey,
                    "gt_pole_id": gid,
                    "matched_observations": len(ious),
                    "total_gt_observations": len(gt_poles[gid]),
                    "mean_observation_iou": round(sum(ious) / len(ious), 4),
                    "association_status": a_obj.get("association_status"),
                    "identity_resolution_status": a_obj.get("identity_resolution_status"),
                    "review_required": bool(a_obj.get("review_required")),
                }
            )

    # Disjoint error partition over evaluable_asset_keys & gt_ids_sorted (NO double counting!)
    missed_poles: list[dict[str, Any]] = []
    for gid in gt_ids_sorted:
        if gid not in matched_gts:
            missed_poles.append(
                {
                    "gt_pole_id": gid,
                    "session_id": gt_poles[gid][0].get("session_id"),
                    "source_videos": sorted({_video_key(g.get("source_video")) for g in gt_poles[gid]}),
                    "gt_observation_count": len(gt_poles[gid]),
                }
            )

    duplicate_records: list[dict[str, Any]] = []
    false_positive_assets: list[dict[str, Any]] = []
    for akey in evaluable_asset_keys:
        if akey in matched_assets:
            continue
        a_obj = pred_assets_by_key[akey]
        gset = sorted(gt_set_of_asset.get(akey, set()))
        if gset:
            duplicate_records.append(
                {
                    "internal_asset_id": akey,
                    "asset_code": a_obj.get("asset_id") or akey,
                    "matched_gt_pole_ids": gset,
                    "observation_count": len(pred_obs_per_asset.get(akey, [])),
                    "identity_resolution_status": a_obj.get("identity_resolution_status"),
                }
            )
        else:
            false_positive_assets.append(
                {
                    "internal_asset_id": akey,
                    "asset_code": a_obj.get("asset_id") or akey,
                    "observation_count": len(pred_obs_per_asset.get(akey, [])),
                    "identity_resolution_status": a_obj.get("identity_resolution_status"),
                }
            )

    # Incorrect merge events (1 predicted asset mapped to >= 2 GT poles) & splits (1 GT pole across >= 2 predicted assets)
    incorrect_merges: list[dict[str, Any]] = []
    gt_affected_by_merges: set[str] = set()
    for akey, gset in sorted(gt_set_of_asset.items()):
        if len(gset) >= 2:
            a_obj = pred_assets_by_key[akey]
            gt_affected_by_merges.update(gset)
            incorrect_merges.append(
                {
                    "internal_asset_id": akey,
                    "asset_code": a_obj.get("asset_id") or akey,
                    "merged_gt_pole_ids": sorted(gset),
                    "gt_poles_affected_count": len(gset),
                    "matched_obs_per_gt": {g: len(obs_matches_by_pair[(akey, g)]) for g in sorted(gset)},
                }
            )

    incorrect_splits: list[dict[str, Any]] = []
    for gid, aset in sorted(asset_set_of_gt.items()):
        if len(aset) >= 2:
            incorrect_splits.append(
                {
                    "gt_pole_id": gid,
                    "split_asset_ids": sorted(aset),
                    "split_asset_count": len(aset),
                    "matched_obs_per_asset": {a: len(obs_matches_by_pair[(a, gid)]) for a in sorted(aset)},
                }
            )

    # Aggregate physical metrics
    total_gt_poles = len(gt_ids_sorted)
    total_pred_all = len(assets)
    resolved_pred = sum(
        1 for a in assets
        if (a.get("identity_resolution_status") == "resolved") or (a.get("identity_resolution_status") is None and a.get("association_status") == "confident")
    )
    unresolved_pred = total_pred_all - resolved_pred
    review_req_cnt = sum(1 for a in assets if bool(a.get("review_required")))
    correct_tp = len(matched_pairs)
    evaluable_pred_cnt = len(evaluable_asset_keys)

    precision = round(correct_tp / evaluable_pred_cnt, 4) if evaluable_pred_cnt > 0 else None
    recall = round(correct_tp / total_gt_poles, 4) if total_gt_poles > 0 else None
    f1 = (
        round((2.0 * precision * recall) / (precision + recall), 4)
        if (precision is not None and recall is not None and (precision + recall) > 0.0)
        else (0.0 if (precision is not None and recall is not None) else None)
    )
    abs_err = abs(evaluable_pred_cnt - total_gt_poles)
    rel_err = round(abs_err / total_gt_poles, 4) if total_gt_poles > 0 else None
    review_rate = round(review_req_cnt / total_pred_all, 4) if total_pred_all > 0 else None

    # Lightweight tracking quality metrics over annotated observations
    tracking_metrics = _compute_tracking_quality_metrics(
        gt_poles=gt_poles,
        tracks=tracks,
        obs_matches_by_gt_frame=obs_matches_by_gt_frame,
        obs_matches_by_track_obs=obs_matches_by_track_obs,
        asset_set_of_gt=asset_set_of_gt,
    )

    warnings_out = list(gt_val["warnings"])
    if not completeness_info["is_full_survey_complete"]:
        warnings_out.append(
            {
                "code": "incomplete_survey_ground_truth",
                "message": (
                    "Ground-truth annotation covers reviewed segments only (is_full_survey_complete=False); "
                    "reported physical recall/precision applies strictly to annotated segments, NOT full-survey recall."
                ),
            }
        )

    cov_rep = artifacts.get("detection_coverage_report") or {}
    obs_meas = cov_rep.get("observed_measurements") or {}
    sec_inf = cov_rep.get("secondary_inference") or {}
    adap_rec = cov_rep.get("adaptive_recovery") or {}
    model_calls = sec_inf.get("total_model_calls")
    if model_calls is None and obs_meas.get("successfully_processed_frames") is not None:
        model_calls = obs_meas.get("successfully_processed_frames")

    return {
        "report_type": "physical_asset_ground_truth_evaluation",
        "evaluation_scope": (
            "full_survey" if completeness_info["is_full_survey_complete"] else "annotated_segments_only"
        ),
        "real_accuracy_measured": bool(gt_data.get("real_accuracy_measured", False)),
        "ground_truth_validation": gt_val,
        "annotation_completeness": completeness_info,
        "matching_config": {
            "observation_iou_threshold": float(iou_threshold),
            "requires_same_session_clip_and_source_frame": True,
            "gps_only_matching_disabled": True,
        },
        "metric_definitions": {
            "physical_pole_precision": "correct_one_to_one_matches / evaluable_predicted_assets (excluding unevaluable unannotated-frame assets)",
            "physical_pole_recall": "correct_one_to_one_matches / total_annotated_gt_physical_poles (within annotated scope only when incomplete)",
            "extra_duplicate_asset_records": "evaluable predicted assets matching >=1 GT pole that was already matched 1-to-1 by another predicted asset",
            "false_positive_assets": "evaluable predicted assets with >=1 observation in annotated frames matching 0 GT poles",
            "incorrect_merge_events": "count of predicted assets containing matched observations from >=2 distinct GT poles",
            "incorrect_split_events": "count of GT poles whose matched observations span >=2 distinct predicted assets",
            "tracking_identity_switches": "within-clip transitions of predicted track_id for chronological matched observations of a GT pole plus cross-GT transitions inside a track",
            "note_mot_metrics": "IDF1/HOTA/MOTA are NOT reported; lightweight identity-switch and fragmentation metrics are used instead.",
        },
        "physical_asset_metrics": {
            "total_annotated_gt_physical_poles": total_gt_poles,
            "total_predicted_asset_candidates": total_pred_all,
            "total_evaluable_predicted_assets": evaluable_pred_cnt,
            "total_resolved_predicted_assets": resolved_pred,
            "total_unresolved_predicted_assets": unresolved_pred,
            "unevaluable_predicted_assets_count": len(unevaluable_assets),
            "correct_one_to_one_matches": correct_tp,
            "physical_pole_precision": precision,
            "physical_pole_recall": recall,
            "physical_pole_f1_score": f1,
            "missed_physical_pole_count": len(missed_poles),
            "extra_duplicate_asset_record_count": len(duplicate_records),
            "false_positive_asset_count": len(false_positive_assets),
            "incorrect_merge_event_count": len(incorrect_merges),
            "gt_poles_affected_by_merges_count": len(gt_affected_by_merges),
            "incorrect_split_event_count": len(incorrect_splits),
            "absolute_physical_asset_count_error": abs_err,
            "relative_count_error": rel_err,
            "manual_identity_review_rate": review_rate,
        },
        "observation_metrics": {
            "total_gt_observations": len(annotations),
            "matched_gt_observations": gt_matched_count,
            "missed_gt_observations": len(annotations) - gt_matched_count,
            "total_predicted_observations": total_pred_obs,
            "predicted_observations_on_unannotated_frames": unannotated_obs_total,
            "false_positive_observations_on_annotated_frames": obs_fp_on_annotated,
            "observation_assignment_errors": obs_fp_on_annotated,
        },
        "tracking_metrics": tracking_metrics,
        "runtime_context": {
            "artifact_dir": artifacts.get("artifact_dir"),
            "effective_model_config": cov_rep.get("effective_model_configuration"),
            "total_model_calls": model_calls,
            "total_wall_seconds": (cov_rep.get("observed_measurements") or {}).get("actual_inference_throughput", {}).get("total_wall_seconds"),
            "adaptive_overhead_s": adap_rec.get("total_processing_overhead_s"),
            "secondary_overhead_s": sec_inf.get("total_processing_overhead_s"),
        },
        "details": {
            "identity_matches": matched_pairs,
            "missed_physical_poles": missed_poles,
            "duplicate_asset_records": duplicate_records,
            "false_positive_assets": false_positive_assets,
            "incorrect_asset_merges": incorrect_merges,
            "incorrect_asset_splits": incorrect_splits,
            "unevaluable_assets": unevaluable_assets,
            "ambiguous_identity_matches": ambiguous_identity_matches,
        },
        "warnings": warnings_out,
    }


def _compute_tracking_quality_metrics(
    *,
    gt_poles: dict[str, list[dict[str, Any]]],
    tracks: list[dict[str, Any]],
    obs_matches_by_gt_frame: dict[tuple[str, tuple[str, str, int]], dict[str, Any]],
    obs_matches_by_track_obs: list[dict[str, Any]],
    asset_set_of_gt: dict[str, set[str]],
) -> dict[str, Any]:
    """Compute lightweight tracking identity-switch, fragmentation, recovery, and cross-clip metrics."""
    total_gt_obs = sum(len(v) for v in gt_poles.values())
    if total_gt_obs == 0:
        return {
            "available": False,
            "reason": "zero_ground_truth_observations",
            "ground_truth_identity_coverage": None,
            "identity_switches": None,
            "track_fragmentations": None,
            "track_recoveries": None,
            "incorrect_track_associations": None,
            "cross_clip_identity_continuity": None,
        }

    gt_coverage = round(len(obs_matches_by_gt_frame) / total_gt_obs, 4)

    # GT-centric chronological track_id switches & fragmentations
    gt_id_switches = 0
    fragmentations = 0
    for gid, gt_list in sorted(gt_poles.items()):
        ordered_gt = sorted(
            gt_list,
            key=lambda g: (
                str(g.get("session_id")),
                int(g.get("global_frame_index") if g.get("global_frame_index") is not None else g.get("source_frame_index", 0)),
                int(g.get("source_frame_index", 0)),
            ),
        )
        matched_tids: list[tuple[str, int]] = []
        gaps = 0
        prev_matched = True
        for g in ordered_gt:
            fkey = (str(g["session_id"]), _video_key(g["source_video"]), int(g["source_frame_index"]))
            m = obs_matches_by_gt_frame.get((gid, fkey))
            if m and m.get("track_id") is not None:
                matched_tids.append((m["clip"], int(m["track_id"])))
                if not prev_matched and len(matched_tids) >= 2:
                    gaps += 1
                prev_matched = True
            else:
                if matched_tids:
                    prev_matched = False

        for (c1, tid1), (c2, tid2) in zip(matched_tids, matched_tids[1:]):
            if c1 == c2 and tid1 != tid2:
                gt_id_switches += 1
        distinct_tids = len({tid_pair for tid_pair in matched_tids})
        if distinct_tids > 1:
            fragmentations += max(gaps, distinct_tids - 1)

    # Track-centric incorrect associations & recoveries
    gt_by_track: dict[tuple[str, int], set[str]] = defaultdict(set)
    for m in obs_matches_by_track_obs:
        gt_by_track[(m["session_id"], m["track_id"])].add(m["gt_pole_id"])

    incorrect_track_assoc = sum(1 for gids in gt_by_track.values() if len(gids) >= 2)
    track_recoveries = 0
    for tr in tracks:
        key = (str(tr.get("session_id") or ""), int(tr["track_id"]))
        if int(tr.get("recovered_count") or 0) > 0 and len(gt_by_track.get(key, set())) == 1:
            track_recoveries += int(tr["recovered_count"])

    # Cross-clip identity continuity over GT poles spanning >=2 clips
    multi_clip_gts = [
        gid for gid, g_list in gt_poles.items()
        if len({_video_key(g.get("source_video")) for g in g_list}) >= 2
    ]
    if multi_clip_gts:
        preserved = sum(1 for gid in multi_clip_gts if len(asset_set_of_gt.get(gid, set())) == 1)
        cross_clip_cont: float | None = round(preserved / len(multi_clip_gts), 4)
    else:
        cross_clip_cont = None

    return {
        "available": True,
        "ground_truth_identity_coverage": gt_coverage,
        "identity_switches": gt_id_switches,
        "track_fragmentations": fragmentations,
        "track_recoveries": track_recoveries,
        "incorrect_track_associations": incorrect_track_assoc,
        "multi_clip_gt_poles_count": len(multi_clip_gts),
        "cross_clip_identity_continuity": cross_clip_cont,
    }


def compare_configurations(
    gt_data: dict[str, Any],
    artifact_entries: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """
    Benchmark multiple persisted survey configurations (`[{"label": ..., "artifact_dir": ...}]`)
    against the same ground-truth dataset without repeating inference.
    """
    gt_val = validate_ground_truth_dataset(gt_data)
    if not gt_val["valid"]:
        raise GroundTruthValidationError(gt_val["errors"], gt_val["warnings"])

    rows: list[dict[str, Any]] = []
    evaluations: dict[str, dict[str, Any]] = {}
    scopes: set[str] = set()
    source_video_sets: set[tuple[str, ...]] = set()

    for entry in artifact_entries:
        label = str(entry["label"])
        art_dir = Path(entry["artifact_dir"])
        artifacts = load_predicted_survey_artifacts(art_dir)
        ev = evaluate_physical_assets(gt_data, artifacts, iou_threshold=iou_threshold, strict_gt=True)
        evaluations[label] = ev
        scopes.add(ev["evaluation_scope"])

        vids_seen = sorted(
            {
                _video_key(o.get("source_video"))
                for a in (artifacts.get("assets") or [])
                for o in (a.get("observations") or [])
                if o.get("source_video")
            }
        )
        source_video_sets.add(tuple(vids_seen))

        pm = ev["physical_asset_metrics"]
        tm = ev["tracking_metrics"]
        rt = ev["runtime_context"]
        eff_cfg = (rt.get("effective_model_config") or {})
        rows.append(
            {
                "label": label,
                "artifact_dir": str(art_dir),
                "evaluation_scope": ev["evaluation_scope"],
                "sampling_mode": eff_cfg.get("sampling_mode"),
                "target_sampling_fps": eff_cfg.get("target_sampling_fps"),
                "imgsz": eff_cfg.get("imgsz"),
                "model_version": eff_cfg.get("model_version"),
                "physical_pole_recall": pm["physical_pole_recall"],
                "physical_pole_precision": pm["physical_pole_precision"],
                "physical_pole_f1": pm["physical_pole_f1_score"],
                "missed_poles": pm["missed_physical_pole_count"],
                "duplicate_records": pm["extra_duplicate_asset_record_count"],
                "false_positive_assets": pm["false_positive_asset_count"],
                "incorrect_merges": pm["incorrect_merge_event_count"],
                "incorrect_splits": pm["incorrect_split_event_count"],
                "manual_review_rate": pm["manual_identity_review_rate"],
                "identity_switches": tm.get("identity_switches"),
                "track_fragmentations": tm.get("track_fragmentations"),
                "total_model_calls": rt.get("total_model_calls"),
                "total_wall_seconds": rt.get("total_wall_seconds"),
                "adaptive_overhead_s": rt.get("adaptive_overhead_s"),
                "secondary_overhead_s": rt.get("secondary_overhead_s"),
                "source_videos_observed": list(vids_seen),
            }
        )

    comparability_warning: str | None = None
    if len(source_video_sets) > 1:
        comparability_warning = (
            "Compared configurations processed different source video sets; results are NOT directly equivalent."
        )

    return {
        "report_type": "physical_asset_benchmark_comparison",
        "observation_iou_threshold": float(iou_threshold),
        "real_accuracy_measured": bool(gt_data.get("real_accuracy_measured", False)),
        "comparable_sources": len(source_video_sets) <= 1,
        "comparability_warning": comparability_warning,
        "comparisons": rows,
        "evaluations_by_label": evaluations,
    }


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            serialized = {
                k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                for k, v in r.items()
            }
            writer.writerow(serialized)
    return path


def save_physical_evaluation_reports(
    evaluation: dict[str, Any],
    output_dir: str | Path,
    *,
    comparison: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Write all required Phase 4D JSON and CSV evaluation artifacts cleanly."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    eval_json = out / "physical_asset_evaluation.json"
    eval_json.write_text(json.dumps(evaluation, indent=2, ensure_ascii=False), encoding="utf-8")

    pm = evaluation["physical_asset_metrics"]
    om = evaluation["observation_metrics"]
    tm = evaluation["tracking_metrics"]
    summary_row = {
        "evaluation_scope": evaluation["evaluation_scope"],
        "real_accuracy_measured": evaluation["real_accuracy_measured"],
        "observation_iou_threshold": evaluation["matching_config"]["observation_iou_threshold"],
        **pm,
        **om,
        "identity_switches": tm.get("identity_switches"),
        "track_fragmentations": tm.get("track_fragmentations"),
        "track_recoveries": tm.get("track_recoveries"),
        "ground_truth_identity_coverage": tm.get("ground_truth_identity_coverage"),
        "cross_clip_identity_continuity": tm.get("cross_clip_identity_continuity"),
    }
    summary_csv = _write_csv(
        out / "physical_asset_evaluation_summary.csv",
        list(summary_row.keys()),
        [summary_row],
    )

    det = evaluation["details"]
    paths: dict[str, Path] = {
        "physical_asset_evaluation": eval_json,
        "physical_asset_evaluation_summary": summary_csv,
        "physical_asset_identity_matches": _write_csv(
            out / "physical_asset_identity_matches.csv",
            [
                "internal_asset_id", "asset_code", "gt_pole_id", "matched_observations",
                "total_gt_observations", "mean_observation_iou", "association_status",
                "identity_resolution_status", "review_required",
            ],
            det["identity_matches"],
        ),
        "missed_physical_poles": _write_csv(
            out / "missed_physical_poles.csv",
            ["gt_pole_id", "session_id", "source_videos", "gt_observation_count"],
            det["missed_physical_poles"],
        ),
        "duplicate_asset_records": _write_csv(
            out / "duplicate_asset_records.csv",
            ["internal_asset_id", "asset_code", "matched_gt_pole_ids", "observation_count", "identity_resolution_status"],
            det["duplicate_asset_records"],
        ),
        "incorrect_asset_merges": _write_csv(
            out / "incorrect_asset_merges.csv",
            ["internal_asset_id", "asset_code", "merged_gt_pole_ids", "gt_poles_affected_count", "matched_obs_per_gt"],
            det["incorrect_asset_merges"],
        ),
        "incorrect_asset_splits": _write_csv(
            out / "incorrect_asset_splits.csv",
            ["gt_pole_id", "split_asset_ids", "split_asset_count", "matched_obs_per_asset"],
            det["incorrect_asset_splits"],
        ),
        "unevaluable_assets": _write_csv(
            out / "unevaluable_assets.csv",
            ["internal_asset_id", "asset_code", "observation_count", "reason"],
            det["unevaluable_assets"],
        ),
    }

    if comparison is not None:
        comp_json = out / "benchmark_comparison.json"
        comp_json.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")
        paths["benchmark_comparison_json"] = comp_json
        comp_rows = comparison.get("comparisons") or []
        if comp_rows:
            comp_csv = _write_csv(out / "benchmark_comparison.csv", list(comp_rows[0].keys()), comp_rows)
            paths["benchmark_comparison_csv"] = comp_csv

    return paths
