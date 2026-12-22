"""Read-only selection of diverse DJI M3T physical poles for Priority 02 height validation.

Reuses existing SQLite `physical_assets` and `detected_asset_tracks` without
modifying production DB records, running RT-DETR, or altering raw videos/SRTs.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.engines.geometry import select_height_measurement_observations

TARGET_SURVEYS = ("ZP Quarter 2", "zp", "last6")


def _parse_json_safe(raw: str | None) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def _lookup_dzoom_from_master_telemetry(
    survey_id: str,
    session_id: str | None,
    global_subtitle_index: int | None,
    cache: dict[tuple[str, str], dict[int, float]],
) -> float | None:
    if not session_id or global_subtitle_index is None:
        return None
    key = (survey_id, session_id)
    if key not in cache:
        mapping: dict[int, float] = {}
        tele_path = (
            Path("data/processed")
            / survey_id
            / "sessions"
            / session_id
            / "telemetry"
            / "master_telemetry.jsonl"
        )
        if tele_path.is_file():
            with tele_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    t = line.strip()
                    if not t:
                        continue
                    rec = json.loads(t)
                    gsub = rec.get("global_subtitle_index")
                    extra = rec.get("extra_telemetry") or {}
                    dz = extra.get("dzoom_ratio")
                    if gsub is not None and dz is not None:
                        try:
                            mapping[int(gsub)] = float(dz)
                        except (TypeError, ValueError):
                            pass
        cache[key] = mapping
    return cache[key].get(int(global_subtitle_index))


def discover_eligible_assets(db_path: Path) -> list[dict[str, Any]]:
    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        placeholders = ",".join("?" for _ in TARGET_SURVEYS)
        surveys = con.execute(
            f"SELECT id, name FROM survey_runs WHERE name IN ({placeholders})",
            TARGET_SURVEYS,
        ).fetchall()

        dzoom_cache: dict[tuple[str, str], dict[int, float]] = {}
        discovered: list[dict[str, Any]] = []

        for survey_id, survey_name in surveys:
            assets = con.execute(
                """
                SELECT id, session_id, asset_code, predicted_class, latitude, longitude,
                       coordinate_status, gps_dispersion_meters, supporting_track_ids_json,
                       association_status, top_view_image_path, classification_image_path
                FROM physical_assets
                WHERE survey_run_id = ?
                ORDER BY asset_code
                """,
                (survey_id,),
            ).fetchall()

            tracks_by_num: dict[int, list[dict[str, Any]]] = {}
            for tnum, obs_raw in con.execute(
                """
                SELECT track_number, observations_json
                FROM detected_asset_tracks
                WHERE survey_run_id = ? AND observations_json IS NOT NULL
                """,
                (survey_id,),
            ).fetchall():
                tracks_by_num[int(tnum)] = _parse_json_safe(obs_raw) or []

            for (
                asset_id,
                session_id,
                asset_code,
                predicted_class,
                lat,
                lon,
                coord_status,
                gps_disp,
                tids_raw,
                assoc_status,
                top_view_img,
                cls_view_img,
            ) in assets:
                tids = _parse_json_safe(tids_raw) or []
                obs_all: list[dict[str, Any]] = []
                for tid in tids:
                    obs_all.extend(tracks_by_num.get(int(tid), []))
                if not obs_all:
                    continue

                # Enrich dzoom_ratio from master_telemetry.jsonl (read-only) when absent
                for o in obs_all:
                    tel = o.get("telemetry") or {}
                    if "dzoom_ratio" not in tel:
                        dz = _lookup_dzoom_from_master_telemetry(
                            survey_id,
                            o.get("session_id") or session_id,
                            tel.get("global_subtitle_index"),
                            dzoom_cache,
                        )
                        if dz is not None:
                            tel["dzoom_ratio"] = dz

                sel = select_height_measurement_observations(
                    {"asset_id": asset_code},
                    obs_all,
                )
                elig = [c for c in sel.ranked_candidates if c.eligible_single_view]
                if not elig:
                    continue

                pitches = [
                    float(c.metrics["gimbal_pitch_deg"])
                    for c in elig
                    if c.metrics.get("gimbal_pitch_deg") is not None
                ]
                focals = [
                    float(c.metrics["focal_length"])
                    for c in elig
                    if c.metrics.get("focal_length") is not None
                ]
                dzooms = [
                    float(c.metrics["dzoom_ratio"])
                    for c in elig
                    if c.metrics.get("dzoom_ratio") is not None
                ]
                rel_alts = [
                    float(c.metrics["relative_altitude_m"])
                    for c in elig
                    if c.metrics.get("relative_altitude_m") is not None
                ]
                heights_px = [float(c.metrics["bbox_height_px"]) for c in elig]

                discovered.append(
                    {
                        "survey_id": survey_id,
                        "survey_name": survey_name,
                        "session_id": session_id,
                        "asset_id": asset_id,
                        "asset_code": asset_code,
                        "predicted_class": predicted_class,
                        "association_status": assoc_status,
                        "asset_latitude": lat,
                        "asset_longitude": lon,
                        "coordinate_status": coord_status,
                        "gps_dispersion_meters": gps_disp,
                        "supporting_track_ids": tids,
                        "total_obs": len(obs_all),
                        "eligible_obs_count": len(elig),
                        "multi_view_pairs": sel.recommended_multi_view_pairs,
                        "pitch_min": min(pitches) if pitches else None,
                        "pitch_max": max(pitches) if pitches else None,
                        "focal_min": min(focals) if focals else None,
                        "focal_max": max(focals) if focals else None,
                        "dzoom_max": max(dzooms) if dzooms else 1.0,
                        "rel_alt_min": min(rel_alts) if rel_alts else None,
                        "rel_alt_max": max(rel_alts) if rel_alts else None,
                        "bbox_h_min": min(heights_px) if heights_px else None,
                        "bbox_h_max": max(heights_px) if heights_px else None,
                        "eligible_candidates": elig,
                    }
                )
        return discovered
    finally:
        con.close()


def select_diverse_poles(
    discovered: list[dict[str, Any]],
    *,
    target_poles: int = 14,
    max_obs_per_pole: int = 3,
) -> list[dict[str, Any]]:
    """
    Pick a diverse sample of up to `target_poles` physical assets across surveys,
    electrical categories, zoom levels, pitch angles, and multi-view availability.
    """
    selected: list[dict[str, Any]] = []
    chosen_ids: set[str] = set()
    seen_signatures: set[tuple[Any, ...]] = set()

    def _asset_signature(item: dict[str, Any]) -> tuple[Any, ...]:
        c0 = item["eligible_candidates"][0].observation
        return (
            Path(str(c0.source_video)).name,
            int(c0.source_frame_index),
            round(float(c0.bounding_box[0]) / 20.0),
            round(float(c0.bounding_box[1]) / 20.0),
        )

    def add_if_new(item: dict[str, Any]) -> None:
        sig = _asset_signature(item)
        if item["asset_id"] not in chosen_ids and sig not in seen_signatures and len(selected) < target_poles:
            chosen_ids.add(item["asset_id"])
            seen_signatures.add(sig)
            selected.append(item)

    # 1. Guarantee coverage across surveys & zoomed/oblique buckets first
    # Prioritize multi-observation poles with multi-view pairs and varied pitch/zoom
    ranked_pool = sorted(
        discovered,
        key=lambda d: (
            1 if d["multi_view_pairs"] else 0,
            1 if (d["dzoom_max"] or 1.0) > 1.05 else 0,
            min(6, d["eligible_obs_count"]),
            d["eligible_candidates"][0].suitability_score,
        ),
        reverse=True,
    )

    # Ensure each target survey contributes at least 3 poles if available
    for sname in TARGET_SURVEYS:
        survey_items = [d for d in ranked_pool if d["survey_name"] == sname]
        # Prefer diverse classes within the survey
        seen_cls: set[str] = set()
        for item in survey_items:
            cls_key = str(item["predicted_class"] or "unknown")
            if cls_key not in seen_cls:
                add_if_new(item)
                seen_cls.add(cls_key)
                if sum(1 for s in selected if s["survey_name"] == sname) >= 4:
                    break
        for item in survey_items:
            if sum(1 for s in selected if s["survey_name"] == sname) >= 4:
                break
            add_if_new(item)

    # 2. Fill remaining slots prioritizing zoomed, different categories, & tall/small pixel sizes
    for item in ranked_pool:
        if len(selected) >= target_poles:
            break
        add_if_new(item)

    # 3. For each selected pole, pick up to `max_obs_per_pole` diverse observations
    for item in selected:
        elig = item["eligible_candidates"]
        chosen_obs = []
        if item["multi_view_pairs"]:
            top_pair = item["multi_view_pairs"][0]
            idx_set = {top_pair["obs_a_index"], top_pair["obs_b_index"]}
            for c in elig:
                if c.candidate_index in idx_set:
                    chosen_obs.append(c)
        for c in elig:
            if len(chosen_obs) >= max_obs_per_pole:
                break
            if all(c.candidate_index != x.candidate_index for x in chosen_obs):
                # Prefer distinct frame spacing (>= 10 frames apart) if possible
                if not chosen_obs or min(abs(c.observation.frame_index - x.observation.frame_index) for x in chosen_obs) >= 8:
                    chosen_obs.append(c)
        for c in elig:
            if len(chosen_obs) >= max_obs_per_pole:
                break
            if all(c.candidate_index != x.candidate_index for x in chosen_obs):
                chosen_obs.append(c)
        item["selected_candidates"] = chosen_obs

    return selected


def extract_original_frame(
    obs_dict_or_obj,
    out_path: Path,
) -> tuple[bool, str]:
    """Reuse existing unannotated evidence frame or extract exact source frame to PNG."""
    if out_path.is_file() and out_path.stat().st_size > 0:
        return True, "already_extracted"

    ev_path = obs_dict_or_obj.evidence_frame_path
    if ev_path and "annotated" not in Path(ev_path).name.lower() and Path(ev_path).is_file():
        img = cv2.imread(str(ev_path))
        if img is not None and img.size > 0:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), img)
            return True, "copied_cached_evidence_frame"

    src_video = obs_dict_or_obj.source_video
    if src_video and Path(src_video).is_file():
        cap = cv2.VideoCapture(str(src_video))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(obs_dict_or_obj.source_frame_index)))
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_path), frame)
                return True, "extracted_from_source_video"
        finally:
            cap.release()
    return False, "source_video_missing"


def main() -> None:
    parser = argparse.ArgumentParser(description="Select diverse real M3T poles for height estimation.")
    parser.add_argument("--db", default="data/msedcl.db")
    parser.add_argument("--out-dir", default="reports/height_estimation")
    parser.add_argument("--target-poles", type=int, default=14)
    parser.add_argument("--max-obs-per-pole", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    discovered = discover_eligible_assets(Path(args.db))
    print(f"Discovered {len(discovered)} physical assets with >=1 height-eligible observation across {TARGET_SURVEYS}.")

    if args.dry_run:
        for d in discovered:
            print(
                f"  [{d['survey_name']}] {d['asset_code']} | cls={d['predicted_class']} | "
                f"elig={d['eligible_obs_count']}/{d['total_obs']} | pairs={len(d['multi_view_pairs'])} | "
                f"pitch=({d['pitch_min']:.1f}..{d['pitch_max']:.1f}) | fl=({d['focal_min']}..{d['focal_max']}) | "
                f"dzoom_max={d['dzoom_max']} | h_px=({d['bbox_h_min']:.0f}..{d['bbox_h_max']:.0f})"
            )
        return

    selected = select_diverse_poles(
        discovered,
        target_poles=args.target_poles,
        max_obs_per_pole=args.max_obs_per_pole,
    )
    out_dir = Path(args.out_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    sel_rows: list[dict[str, Any]] = []
    gt_rows: list[dict[str, Any]] = []

    for item in selected:
        survey_tag = item["survey_name"].lower().replace(" ", "_")
        gt_rows.append(
            {
                "survey_id": item["survey_id"],
                "survey_name": item["survey_name"],
                "physical_asset_id": item["asset_id"],
                "asset_code": item["asset_code"],
                "pole_category": item["predicted_class"] or "",
                "measured_height_m": "",
                "measurement_method": "",
                "verification_source": "",
                "measurement_date": "",
                "notes": f"PENDING_FIELD_GROUND_TRUTH (eligible_obs={item['eligible_obs_count']})",
            }
        )

        for rank_idx, cand in enumerate(item["selected_candidates"], start=1):
            obs = cand.observation
            tel = obs.telemetry or {}
            orient = tel.get("camera_orientation") or {}
            frame_filename = f"{survey_tag}_{item['asset_code']}_gf{obs.frame_index}_sf{obs.source_frame_index}.png"
            frame_path = frames_dir / frame_filename
            ok, frame_src = extract_original_frame(obs, frame_path)
            if not ok:
                continue

            obs_id = f"{item['asset_code']}_obs{rank_idx}_gf{obs.frame_index}"
            sel_rows.append(
                {
                    "survey_id": item["survey_id"],
                    "survey_name": item["survey_name"],
                    "session_id": item["session_id"] or obs.session_id or "",
                    "asset_id": item["asset_id"],
                    "asset_code": item["asset_code"],
                    "pole_category": item["predicted_class"] or "",
                    "observation_id": obs_id,
                    "candidate_rank": rank_idx,
                    "suitability_score": round(cand.suitability_score, 4),
                    "frame_index": obs.frame_index,
                    "source_frame_index": obs.source_frame_index,
                    "source_clip_index": obs.source_clip_index,
                    "playback_timestamp": obs.playback_timestamp,
                    "recording_timestamp": tel.get("original_recording_timestamp") or "",
                    "source_video": obs.source_video,
                    "extracted_frame_path": frame_path.as_posix(),
                    "frame_extraction_source": frame_src,
                    "image_width": obs.image_width,
                    "image_height": obs.image_height,
                    "bbox_x1": round(obs.bounding_box[0], 2),
                    "bbox_y1": round(obs.bounding_box[1], 2),
                    "bbox_x2": round(obs.bounding_box[2], 2),
                    "bbox_y2": round(obs.bounding_box[3], 2),
                    "bbox_width_px": cand.metrics.get("bbox_width_px"),
                    "bbox_height_px": cand.metrics.get("bbox_height_px"),
                    "detection_confidence": round(obs.detection_confidence, 4),
                    "sharpness_score": round(cand.factor_scores.get("sharpness", 0.0), 4),
                    "drone_latitude": tel.get("latitude"),
                    "drone_longitude": tel.get("longitude"),
                    "relative_altitude_m": tel.get("relative_altitude"),
                    "absolute_altitude_m": tel.get("absolute_altitude"),
                    "focal_length_35mm_equiv": tel.get("focal_length"),
                    "dzoom_ratio": cand.metrics.get("dzoom_ratio") or 1.0,
                    "gimbal_yaw_deg": orient.get("gimbal_yaw"),
                    "gimbal_pitch_deg": orient.get("gimbal_pitch"),
                    "gimbal_roll_deg": orient.get("gimbal_roll"),
                    "telemetry_match_status": tel.get("telemetry_match_status"),
                    "sync_error_ms": tel.get("sync_error_ms"),
                    "asset_latitude": item["asset_latitude"],
                    "asset_longitude": item["asset_longitude"],
                    "asset_coordinate_status": item["coordinate_status"],
                    "asset_gps_dispersion_m": item["gps_dispersion_meters"],
                }
            )

    if sel_rows:
        with (out_dir / "selected_measurement_observations.csv").open(
            "w", newline="", encoding="utf-8"
        ) as fh:
            w = csv.DictWriter(fh, fieldnames=list(sel_rows[0].keys()))
            w.writeheader()
            w.writerows(sel_rows)

    if gt_rows:
        with (out_dir / "ground_truth_template.csv").open(
            "w", newline="", encoding="utf-8"
        ) as fh:
            w = csv.DictWriter(fh, fieldnames=list(gt_rows[0].keys()))
            w.writeheader()
            w.writerows(gt_rows)

    print(
        f"Selected {len(selected)} physical poles and extracted {len(sel_rows)} unannotated frames "
        f"into {frames_dir}."
    )


if __name__ == "__main__":
    main()
