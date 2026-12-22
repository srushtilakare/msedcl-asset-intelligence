"""Phase 3 benchmark, geometry quality evaluation, and HTML comparison runner.

Produces all Phase 3.6 reports cleanly without modifying production database records,
approved Excel schemas, trained model weights, or raw media.
"""

from __future__ import annotations

import csv
import html
import json
import math
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.engines.geometry.camera_models import (
    build_intrinsics_from_dji_srt,
    geodetic_to_enu,
    project_plumb_direction_in_pixel_space,
)
from backend.app.engines.geometry.endpoint_detector import extract_pole_endpoints_with_mask
from backend.app.engines.geometry.measurement_result import aggregate_pole_height_measurement
from backend.app.engines.geometry.observation_selector import (
    assess_observation_for_height,
    compute_observation_diversity_metrics,
    select_diverse_height_observations,
)
from backend.app.engines.geometry.pole_height_prototype import (
    MultiViewObservationInput,
    estimate_height_multi_view_triangulation,
    estimate_height_single_view_ground_plane,
)
from backend.app.engines.tracking.tracker import TrackObservation

METHODS = ("hough_v1", "contour_v2", "mask_v3")


def _sf(val: Any) -> float | None:
    if val is None or val == "" or isinstance(val, bool):
        return None
    try:
        out = float(val)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def _row_to_track_observation(row: dict[str, str]) -> TrackObservation:
    """Reconstruct a lightweight `TrackObservation` from CSV row without hitting raw MP4s."""
    return TrackObservation(
        frame_index=int(row["frame_index"]),
        source_frame_index=int(row["source_frame_index"]),
        timestamp_ms=0.0,
        playback_timestamp=row.get("playback_timestamp", ""),
        bounding_box=[
            float(row["bbox_x1"]),
            float(row["bbox_y1"]),
            float(row["bbox_x2"]),
            float(row["bbox_y2"]),
        ],
        detection_confidence=float(_sf(row.get("detection_confidence")) or 0.5),
        detected_class="electrical_pole",
        source_video=row.get("source_video", ""),
        source_clip_index=int(_sf(row.get("source_clip_index")) or 0),
        image_width=int(row["image_width"]),
        image_height=int(row["image_height"]),
        sharpness_score=_sf(row.get("sharpness_score")),
        telemetry={
            "latitude": _sf(row.get("drone_latitude")),
            "longitude": _sf(row.get("drone_longitude")),
            "relative_altitude": _sf(row.get("relative_altitude_m")),
            "absolute_altitude": _sf(row.get("absolute_altitude_m")),
            "focal_length": _sf(row.get("focal_length_35mm_equiv")),
            "dzoom_ratio": _sf(row.get("dzoom_ratio")) or 1.0,
            "camera_orientation": {
                "gimbal_yaw": _sf(row.get("gimbal_yaw_deg")),
                "gimbal_pitch": _sf(row.get("gimbal_pitch_deg")),
                "gimbal_roll": _sf(row.get("gimbal_roll_deg")) or 0.0,
            },
            "telemetry_match_status": row.get("telemetry_match_status") or "matched",
            "sync_error_ms": _sf(row.get("sync_error_ms")),
        },
    )


def _discover_physical_clusters(
    selected_rows: list[dict[str, str]],
    annotations: dict[str, dict[str, str]],
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    """
    Detect repeated physical poles across surveys (`ZP Quarter 2` vs `zp`) using
    world ENU reprojection of annotated pole bases + source clip identity, to prevent
    evaluation leakage between dev and eval splits.
    """
    by_asset: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in selected_rows:
        by_asset[(r["survey_name"], r["asset_code"])].append(r)

    # First group capture groups (2026-10-20 site vs 2026-10-09 last6 Agrasen HT site)
    enu_centers: dict[tuple[str, str], tuple[float, float]] = {}
    lat0, lon0 = 19.837, 75.866
    for key, rs in by_asset.items():
        pts: list[tuple[float, float]] = []
        for r in rs:
            ann = annotations.get(r["observation_id"], {})
            bu, bv = _sf(ann.get("base_u_px")), _sf(ann.get("base_v_px"))
            tu, tv = _sf(ann.get("top_u_px")), _sf(ann.get("top_v_px"))
            if bu is None or bv is None or tu is None or tv is None:
                continue
            k = build_intrinsics_from_dji_srt(
                srt_focal_length_mm=float(r["focal_length_35mm_equiv"]),
                image_width=int(r["image_width"]),
                image_height=int(r["image_height"]),
                dzoom_ratio=float(r["dzoom_ratio"]),
            )
            res = estimate_height_single_view_ground_plane(
                intrinsics=k,
                camera_height_above_ground_m=float(r["relative_altitude_m"]),
                gimbal_yaw_deg=float(r["gimbal_yaw_deg"]),
                gimbal_pitch_deg=float(r["gimbal_pitch_deg"]),
                gimbal_roll_deg=float(_sf(r.get("gimbal_roll_deg")) or 0.0),
                base_pixel=(bu, bv),
                top_pixel=(tu, tv),
                require_verified_calibration=False,
            )
            dlat, dlon = _sf(r.get("drone_latitude")), _sf(r.get("drone_longitude"))
            if res.base_point_enu and dlat is not None and dlon is not None:
                cam = geodetic_to_enu(dlat, dlon, 0.0, lat0, lon0, 0.0)
                pts.append((cam[0] + res.base_point_enu[0], cam[1] + res.base_point_enu[1]))
        if pts:
            enu_centers[key] = (
                sum(p[0] for p in pts) / len(pts),
                sum(p[1] for p in pts) / len(pts),
            )

    # Greedy single-linkage clustering (< 3.5 m apart on base ENU) within site
    clusters: list[list[tuple[str, str]]] = []
    for key in by_asset.keys():
        p = enu_centers.get(key)
        placed = False
        if p is not None:
            for cl in clusters:
                for other in cl:
                    po = enu_centers.get(other)
                    if po is not None and math.hypot(p[0] - po[0], p[1] - po[1]) <= 3.5:
                        cl.append(key)
                        placed = True
                        break
                if placed:
                    break
        if not placed:
            clusters.append([key])

    asset_meta: dict[tuple[str, str], dict[str, Any]] = {}
    cluster_summary: list[dict[str, Any]] = []
    for idx, cl in enumerate(clusters, start=1):
        cid = f"PHY-{idx:02d}"
        surveys_in_cl = sorted({k[0] for k in cl})
        # Capture site assignment: Site1 (`ZP Quarter 2` / `zp`) vs Site2 (`last6` Agrasen HT)
        site = "Site2_Eval_AgrasenHT" if all(s == "last6" for s in surveys_in_cl) else "Site1_Dev_ZP"
        is_dup = len(cl) > 1
        rep_key = cl[0]
        cluster_summary.append(
            {
                "physical_cluster_id": cid,
                "capture_group_split": site,
                "representative_asset": f"{rep_key[0]}/{rep_key[1]}",
                "member_assets": [f"{s}/{a}" for s, a in cl],
                "member_count": len(cl),
                "is_repeated_across_surveys_or_tracks": is_dup,
            }
        )
        for rank_i, key in enumerate(cl):
            asset_meta[key] = {
                "physical_cluster_id": cid,
                "capture_group_split": site,
                "is_cluster_representative": rank_i == 0,
                "is_cross_survey_duplicate": is_dup,
                "cluster_members": [f"{s}/{a}" for s, a in cl],
            }
    return asset_meta, cluster_summary


def _compute_full_track_diverse_comparison(
    selected_rows: list[dict[str, str]],
    db_path: Path | None,
) -> list[dict[str, Any]]:
    """
    Compare selected 3-observation diversity against greedy diverse selector on the full
    read-only SQLite track pool (when `db_path` exists). Never modifies the DB.
    """
    by_asset: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in selected_rows:
        by_asset[(r["survey_name"], r["asset_code"])].append(r)

    db_tracks_by_asset: dict[tuple[str, str], list[dict[str, Any]]] = {}
    if db_path is not None and db_path.is_file():
        con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        try:
            surveys = con.execute("SELECT id, name FROM survey_runs").fetchall()
            sname_by_id = {sid: sname for sid, sname in surveys}
            tracks_cache: dict[tuple[str, int], list[dict[str, Any]]] = {}
            for sid, tnum, obs_raw in con.execute(
                "SELECT survey_run_id, track_number, observations_json FROM detected_asset_tracks WHERE observations_json IS NOT NULL"
            ).fetchall():
                try:
                    tracks_cache[(sid, int(tnum))] = json.loads(obs_raw)
                except Exception:
                    pass
            for sid, acode, tids_raw in con.execute(
                "SELECT survey_run_id, asset_code, supporting_track_ids_json FROM physical_assets"
            ).fetchall():
                sname = sname_by_id.get(sid)
                if not sname or (sname, acode) not in by_asset:
                    continue
                tids = json.loads(tids_raw) if tids_raw else []
                obs_all = []
                for tid in tids:
                    obs_all.extend(tracks_cache.get((sid, int(tid)), []))
                if obs_all:
                    db_tracks_by_asset[(sname, acode)] = obs_all
        finally:
            con.close()

    div_rows: list[dict[str, Any]] = []
    for (sname, acode), rs in by_asset.items():
        sel_assessments = [assess_observation_for_height(_row_to_track_observation(r)) for r in rs]
        sel_div = compute_observation_diversity_metrics(sel_assessments)

        full_elig_count = None
        div_selector_status = "db_unavailable"
        div_selector_baseline = None
        div_selector_yaw_span = None
        div_selector_frame_span = None

        full_obs = db_tracks_by_asset.get((sname, acode))
        if full_obs:
            # Copy focal/dzoom fallback if missing in raw track dict
            all_assess = [assess_observation_for_height(o, require_image_pixels=False) for o in full_obs]
            full_elig_count = sum(1 for a in all_assess if a.eligible_single_view)
            chosen_div, chosen_m = select_diverse_height_observations(
                all_assess, max_observations=len(rs), min_frame_gap=12, min_baseline_step_m=2.0
            )
            if chosen_div:
                div_selector_status = chosen_m["diversity_status"]
                div_selector_baseline = chosen_m["max_baseline_3d_m"]
                div_selector_yaw_span = chosen_m["yaw_span_deg"]
                div_selector_frame_span = chosen_m["frame_span"]

        div_rows.append(
            {
                "survey_name": sname,
                "asset_code": acode,
                "pole_category": rs[0].get("pole_category") or "",
                "selected_count": sel_div["count"],
                "selected_frames": ";".join(str(r["source_frame_index"]) for r in rs),
                "selected_frame_span": sel_div["frame_span"],
                "selected_min_inter_frame_gap": sel_div["min_inter_frame_gap"],
                "selected_max_baseline_3d_m": sel_div["max_baseline_3d_m"],
                "selected_yaw_span_deg": sel_div["yaw_span_deg"],
                "selected_pitch_span_deg": sel_div["pitch_span_deg"],
                "selected_focal_span_mm": sel_div["focal_span_mm"],
                "is_nearly_consecutive_cluster": sel_div["is_nearly_consecutive_cluster"],
                "selected_diversity_status": sel_div["diversity_status"],
                "full_track_eligible_count": full_elig_count if full_elig_count is not None else "",
                "diverse_selector_status": div_selector_status,
                "diverse_selector_max_baseline_m": div_selector_baseline if div_selector_baseline is not None else "",
                "diverse_selector_yaw_span_deg": div_selector_yaw_span if div_selector_yaw_span is not None else "",
                "diverse_selector_frame_span": div_selector_frame_span if div_selector_frame_span is not None else "",
            }
        )
    return div_rows


def _render_overlay_crop(
    img_bgr: np.ndarray,
    bbox_xyxy: list[float],
    manual_top: tuple[float, float] | None,
    manual_base: tuple[float, float] | None,
    c2_res: Any,
    m3_res: Any,
    mask_u8: np.ndarray | None,
    mask_roi_xyxy: tuple[int, int, int, int] | None,
    out_path: Path,
) -> str:
    """Create a tight zoomed visual comparison crop with mask, manual, contour_v2 & mask_v3 markers."""
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw, bh = max(20.0, x2 - x1), max(40.0, y2 - y1)
    pad_x = max(45.0, 0.35 * bw)
    pad_y = max(40.0, 0.14 * bh)
    cx1 = max(0, int(math.floor(x1 - pad_x)))
    cy1 = max(0, int(math.floor(y1 - pad_y)))
    cx2 = min(w, int(math.ceil(x2 + pad_x)))
    cy2 = min(h, int(math.ceil(y2 + pad_y)))

    canvas = img_bgr.copy()
    if mask_u8 is not None and mask_roi_xyxy is not None:
        rx1, ry1, rx2, ry2 = mask_roi_xyxy
        overlay = canvas[ry1:ry2, rx1:rx2].copy()
        fg = mask_u8 > 0
        overlay[fg] = (0.55 * overlay[fg] + 0.45 * np.array([255, 220, 0], dtype=np.float32)).astype(np.uint8)
        canvas[ry1:ry2, rx1:rx2] = overlay

    # BBox (yellow)
    cv2.rectangle(canvas, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), (0, 215, 255), 2)

    # contour_v2 (orange)
    if c2_res and c2_res.success and c2_res.top_pixel and c2_res.base_pixel:
        pt_t = (int(round(c2_res.top_pixel[0])), int(round(c2_res.top_pixel[1])))
        pt_b = (int(round(c2_res.base_pixel[0])), int(round(c2_res.base_pixel[1])))
        cv2.line(canvas, pt_t, pt_b, (0, 140, 255), 2)
        cv2.rectangle(canvas, (pt_t[0] - 5, pt_t[1] - 5), (pt_t[0] + 5, pt_t[1] + 5), (0, 140, 255), 2)
        cv2.rectangle(canvas, (pt_b[0] - 5, pt_b[1] - 5), (pt_b[0] + 5, pt_b[1] + 5), (0, 140, 255), 2)

    # mask_v3 (cyan)
    if m3_res and m3_res.success and m3_res.top_pixel and m3_res.base_pixel:
        pt_t = (int(round(m3_res.top_pixel[0])), int(round(m3_res.top_pixel[1])))
        pt_b = (int(round(m3_res.base_pixel[0])), int(round(m3_res.base_pixel[1])))
        cv2.line(canvas, pt_t, pt_b, (255, 235, 0), 2)
        cv2.circle(canvas, pt_t, 6, (255, 235, 0), 2)
        cv2.circle(canvas, pt_b, 6, (255, 235, 0), 2)

    # Manual (green)
    if manual_top and manual_base:
        pt_t = (int(round(manual_top[0])), int(round(manual_top[1])))
        pt_b = (int(round(manual_base[0])), int(round(manual_base[1])))
        cv2.line(canvas, pt_t, pt_b, (40, 235, 60), 2)
        cv2.circle(canvas, pt_t, 6, (40, 235, 60), -1)
        cv2.circle(canvas, pt_b, 6, (40, 235, 60), -1)

    crop = canvas[cy1:cy2, cx1:cx2]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return out_path.name


def _summarize_benchmark_group(rows: list[dict[str, Any]], scope_name: str) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for m in METHODS:
        sub = [r for r in rows if r["method"] == m]
        if not sub:
            continue
        ok = [r for r in sub if r["success"]]
        te = [r["top_error_px"] for r in ok if r["top_error_px"] is not None]
        be = [r["base_error_px"] for r in ok if r["base_error_px"] is not None]
        nt = [r["norm_top_error"] for r in ok if r["norm_top_error"] is not None]
        nb = [r["norm_base_error"] for r in ok if r["norm_base_error"] is not None]
        he_signed = [r["proxy_height_error_m"] for r in ok if r["proxy_height_error_m"] is not None]
        he_abs = [r["proxy_abs_height_error_m"] for r in ok if r["proxy_abs_height_error_m"] is not None]
        n = len(sub)
        summaries.append(
            {
                "split_scope": scope_name,
                "method": m,
                "observations_total": n,
                "detection_success_count": len(ok),
                "height_valid_count": len(he_abs),
                "height_coverage_rate": round(len(he_abs) / n, 3) if n else 0.0,
                "top_err_mean_px": round(statistics.mean(te), 2) if te else "",
                "top_err_median_px": round(statistics.median(te), 2) if te else "",
                "base_err_mean_px": round(statistics.mean(be), 2) if be else "",
                "base_err_median_px": round(statistics.median(be), 2) if be else "",
                "norm_top_mean_pct": round(100.0 * statistics.mean(nt), 2) if nt else "",
                "norm_base_mean_pct": round(100.0 * statistics.mean(nb), 2) if nb else "",
                "pck_2pct_top": round(100.0 * sum(1 for v in nt if v <= 0.02) / n, 1) if n else 0.0,
                "pck_2pct_base": round(100.0 * sum(1 for v in nb if v <= 0.02) / n, 1) if n else 0.0,
                "pck_2pct_both": round(100.0 * sum(1 for r in ok if r["pck_2pct_both"]) / n, 1) if n else 0.0,
                "pck_5pct_top": round(100.0 * sum(1 for v in nt if v <= 0.05) / n, 1) if n else 0.0,
                "pck_5pct_base": round(100.0 * sum(1 for v in nb if v <= 0.05) / n, 1) if n else 0.0,
                "pck_5pct_both": round(100.0 * sum(1 for r in ok if r["pck_5pct_both"]) / n, 1) if n else 0.0,
                "pck_10pct_top": round(100.0 * sum(1 for v in nt if v <= 0.10) / n, 1) if n else 0.0,
                "pck_10pct_base": round(100.0 * sum(1 for v in nb if v <= 0.10) / n, 1) if n else 0.0,
                "pck_10pct_both": round(100.0 * sum(1 for r in ok if r["pck_10pct_both"]) / n, 1) if n else 0.0,
                "proxy_height_mae_m": round(statistics.mean(he_abs), 3) if he_abs else "",
                "proxy_height_rmse_m": round(math.sqrt(sum(e * e for e in he_abs) / len(he_abs)), 3) if he_abs else "",
                "proxy_height_bias_m": round(statistics.mean(he_signed), 3) if he_signed else "",
                "mean_processing_time_ms": round(statistics.mean(r["processing_time_ms"] for r in sub), 2),
            }
        )
    return summaries


def _render_phase3_contact_sheet(
    bench_rows: list[dict[str, Any]],
    quality_rows: list[dict[str, Any]],
    method_comp_rows: list[dict[str, Any]],
    asset_meta: dict[tuple[str, str], dict[str, Any]],
    out_html: Path,
) -> None:
    by_obs: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in bench_rows:
        by_obs[r["observation_id"]][r["method"]] = r

    cards_by_asset: dict[tuple[str, str], list[str]] = defaultdict(list)
    for oid, md in by_obs.items():
        r_m3 = md["mask_v3"]
        r_c2 = md["contour_v2"]
        r_h1 = md["hough_v1"]
        key = (r_m3["survey_name"], r_m3["asset_code"])
        ov_rel = f"phase3_overlays/{oid}_overlay.jpg"
        occ_badge = (
            f"<span class='tag warn'>{html.escape(r_m3['occlusion_flags'])}</span>"
            if r_m3["occlusion_flags"]
            else "<span class='tag ok'>unoccluded</span>"
        )
        cards_by_asset[key].append(
            f"""
            <div class="obs-card">
              <img src="{html.escape(ov_rel)}" loading="lazy" alt="{html.escape(oid)}" />
              <div class="obs-body">
                <div><strong>{html.escape(oid)}</strong> {occ_badge}</div>
                <div class="mono">Manual H_B={r_m3['manual_method_b_m'] or '—'} m | span={r_m3['manual_span_px']} px | tilt={r_m3['tilt_from_plumb_deg'] or '—'}°</div>
                <table class="mini">
                  <tr><th>Method</th><th>Top Err</th><th>Base Err</th><th>Auto H_B</th><th>ms</th></tr>
                  <tr><td>hough_v1</td><td>{r_h1['top_error_px']} px</td><td>{r_h1['base_error_px']} px</td><td>{r_h1['auto_method_b_m'] or 'FAIL'}</td><td>{r_h1['processing_time_ms']}</td></tr>
                  <tr><td>contour_v2</td><td>{r_c2['top_error_px']} px</td><td>{r_c2['base_error_px']} px</td><td>{r_c2['auto_method_b_m'] or 'FAIL'}</td><td>{r_c2['processing_time_ms']}</td></tr>
                  <tr><td><b>mask_v3</b></td><td><b>{r_m3['top_error_px']} px</b></td><td><b>{r_m3['base_error_px']} px</b></td><td><b>{r_m3['auto_method_b_m'] or 'FAIL'}</b></td><td>{r_m3['processing_time_ms']}</td></tr>
                </table>
              </div>
            </div>
            """
        )

    asset_sections: list[str] = []
    q_by_key_mode = {(q["survey_name"], q["asset_code"], q["endpoint_pipeline"]): q for q in quality_rows}
    for key, obs_cards in cards_by_asset.items():
        meta = asset_meta[key]
        qm = q_by_key_mode[(key[0], key[1], "manual_annotation")]
        qa = q_by_key_mode[(key[0], key[1], "mask_v3_automatic")]
        dup_badge = "<span class='tag warn'>CROSS-SURVEY DUPLICATE CLUSTER</span>" if meta["is_cross_survey_duplicate"] else ""
        asset_sections.append(
            f"""
            <section class="asset-group">
              <div class="asset-hdr">
                <div>
                  <h2>{html.escape(meta['physical_cluster_id'])} — {html.escape(key[0])} / {html.escape(key[1])} ({html.escape(qm['pole_category'] or 'uncategorized')})</h2>
                  <div class="mono">Split: {html.escape(meta['capture_group_split'])} {dup_badge}</div>
                </div>
                <div class="asset-stats mono">
                  <div><b>Manual Geometry:</b> H_B={qm['method_b_height_m']} m (shaft={qm['estimated_shaft_length_m']} m, tilt={qm['implied_tilt_deg']}°, skew={qm['median_skew_m']} m) | D={qm['method_d_height_m'] or 'REJ'} m ({qm['method_agreement_status']})</div>
                  <div><b>Auto mask_v3:</b> H_B={qa['method_b_height_m'] or 'REJ'} m | Status: {html.escape(qa['measurement_status'])} | Review: {qa['review_required']} | Reasons: {html.escape(qa['rejection_reasons'] or 'none')}</div>
                </div>
              </div>
              <div class="grid">{''.join(obs_cards)}</div>
            </section>
            """
        )

    comp_rows_html = []
    for cr in method_comp_rows[:12]:
        comp_rows_html.append(
            f"<tr><td>{html.escape(cr['split_scope'])}</td><td>{html.escape(cr['method'])}</td>"
            f"<td>{cr['top_err_mean_px']} / {cr['top_err_median_px']}</td>"
            f"<td>{cr['base_err_mean_px']} / {cr['base_err_median_px']}</td>"
            f"<td>{cr['pck_5pct_both']}% / {cr['pck_10pct_both']}%</td>"
            f"<td>{cr['proxy_height_mae_m']} m (RMSE {cr['proxy_height_rmse_m']} m)</td>"
            f"<td>{cr['mean_processing_time_ms']} ms</td></tr>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Priority 02 Phase 3 — Automatic Endpoint Comparison Contact Sheet</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 20px; }}
  h1, h2 {{ margin: 0 0 8px 0; }}
  .legend {{ background: #1e293b; border: 1px solid #334155; padding: 12px 16px; border-radius: 8px; margin-bottom: 16px; font-size: 13px; }}
  .mono {{ font-family: ui-monospace, monospace; font-size: 12px; color: #cbd5e1; }}
  table.summary {{ width: 100%; border-collapse: collapse; margin-bottom: 20px; background: #1e293b; font-size: 12px; }}
  table.summary th, table.summary td {{ border: 1px solid #334155; padding: 6px 8px; text-align: left; }}
  table.summary th {{ background: #0b1220; }}
  .asset-group {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 14px; margin-bottom: 18px; }}
  .asset-hdr {{ display: flex; flex-wrap: wrap; justify-content: space-between; gap: 12px; margin-bottom: 12px; border-bottom: 1px solid #334155; padding-bottom: 10px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 12px; }}
  .obs-card {{ background: #0f172a; border: 1px solid #334155; border-radius: 6px; overflow: hidden; display: flex; flex-direction: column; }}
  .obs-card img {{ width: 100%; max-height: 320px; object-fit: contain; background: #020617; }}
  .obs-body {{ padding: 10px; font-size: 12px; display: flex; flex-direction: column; gap: 6px; }}
  table.mini {{ width: 100%; border-collapse: collapse; font-size: 11px; }}
  table.mini th, table.mini td {{ border: 1px solid #334155; padding: 3px 5px; }}
  .tag {{ display: inline-block; padding: 1px 6px; border-radius: 999px; font-size: 10px; font-weight: 600; }}
  .tag.ok {{ background: #064e3b; color: #6ee7b7; }}
  .tag.warn {{ background: #78350f; color: #fcd34d; }}
</style>
</head>
<body>
  <h1>Priority 02 — Phase 3: Endpoint Detection &amp; Quality Contact Sheet</h1>
  <div class="legend">
    <strong>Overlay Legend:</strong>
    <span style="color:#4ade80;">&#9679; Green Solid Line/Dots = Manual Endpoints</span> |
    <span style="color:#38bdf8;">&#9675; Cyan Line/Circles + Fill = GrabCut <code>mask_v3</code> Mask &amp; Endpoints</span> |
    <span style="color:#fb923c;">&#9633; Orange Squares = <code>contour_v2</code> Endpoints</span> |
    <span style="color:#facc15;">Yellow Box = RT-DETR Search ROI</span><br/>
    <span class="mono">Proxy errors compare auto geometry vs manual-endpoint geometry (approx calibration; physical ground truth still pending).</span>
  </div>
  <table class="summary">
    <tr><th>Split Scope</th><th>Method</th><th>Top Err (Mean/Med)</th><th>Base Err (Mean/Med)</th><th>PCK Both (@5%/@10%)</th><th>Proxy Height MAE/RMSE</th><th>Latency</th></tr>
    {''.join(comp_rows_html)}
  </table>
  {''.join(asset_sections)}
</body>
</html>
"""
    out_html.write_text(doc, encoding="utf-8")


def run_phase3_benchmark(
    *,
    selection_csv: Path = Path("reports/height_estimation/selected_measurement_observations.csv"),
    annotations_csv: Path = Path("reports/height_estimation/pole_endpoint_annotations.csv"),
    out_dir: Path = Path("reports/height_estimation"),
    db_path: Path | None = Path("data/msedcl.db"),
    render_overlays: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    with selection_csv.open("r", encoding="utf-8", newline="") as fh:
        selected_rows = list(csv.DictReader(fh))
    with annotations_csv.open("r", encoding="utf-8", newline="") as fh:
        annotations = {r["observation_id"]: r for r in csv.DictReader(fh) if r.get("observation_id")}

    asset_meta, cluster_summary = _discover_physical_clusters(selected_rows, annotations)
    bench_rows: list[dict[str, Any]] = []

    per_asset_manual_res: dict[tuple[str, str], list[Any]] = defaultdict(list)
    per_asset_auto_res: dict[tuple[str, str], list[Any]] = defaultdict(list)
    per_asset_mv_manual: dict[tuple[str, str], list[MultiViewObservationInput]] = defaultdict(list)
    per_asset_mv_auto: dict[tuple[str, str], list[MultiViewObservationInput]] = defaultdict(list)
    per_asset_rows: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    per_asset_occ: dict[tuple[str, str], list[str]] = defaultdict(list)
    rejected_rows: list[dict[str, Any]] = []

    overlay_dir = out_dir / "phase3_overlays"

    for row in selected_rows:
        oid = row["observation_id"]
        key = (row["survey_name"], row["asset_code"])
        per_asset_rows[key].append(row)
        meta = asset_meta[key]
        ann = annotations.get(oid, {})

        tu_m, tv_m = _sf(ann.get("top_u_px")), _sf(ann.get("top_v_px"))
        bu_m, bv_m = _sf(ann.get("base_u_px")), _sf(ann.get("base_v_px"))
        has_man = (tu_m is not None and tv_m is not None and bu_m is not None and bv_m is not None)
        man_span = math.hypot(tu_m - bu_m, tv_m - bv_m) if has_man else None

        iw, ih = int(row["image_width"]), int(row["image_height"])
        fl = float(row["focal_length_35mm_equiv"])
        dz = float(row["dzoom_ratio"])
        rel_alt = float(row["relative_altitude_m"])
        yaw = float(row["gimbal_yaw_deg"])
        pitch = float(row["gimbal_pitch_deg"])
        roll = float(_sf(row.get("gimbal_roll_deg")) or 0.0)
        dlat, dlon = float(row["drone_latitude"]), float(row["drone_longitude"])

        k_int = build_intrinsics_from_dji_srt(
            srt_focal_length_mm=fl, dzoom_ratio=dz, image_width=iw, image_height=ih, allow_approximate=True
        )
        bbox = [float(row["bbox_x1"]), float(row["bbox_y1"]), float(row["bbox_x2"]), float(row["bbox_y2"])]
        plumb = project_plumb_direction_in_pixel_space(
            0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3]), k_int,
            gimbal_yaw_deg=yaw, gimbal_pitch_deg=pitch, gimbal_roll_deg=roll,
        )

        # Manual baseline Method B
        man_b = None
        if has_man:
            man_b = estimate_height_single_view_ground_plane(
                intrinsics=k_int,
                camera_height_above_ground_m=rel_alt,
                gimbal_yaw_deg=yaw,
                gimbal_pitch_deg=pitch,
                gimbal_roll_deg=roll,
                base_pixel=(bu_m, bv_m),
                top_pixel=(tu_m, tv_m),
                require_verified_calibration=False,
            )
            per_asset_manual_res[key].append(man_b)
            if man_b.valid:
                per_asset_mv_manual[key].append(
                    MultiViewObservationInput(
                        observation_id=oid, intrinsics=k_int, latitude=dlat, longitude=dlon,
                        altitude_m=rel_alt, gimbal_yaw_deg=yaw, gimbal_pitch_deg=pitch, gimbal_roll_deg=roll,
                        base_pixel=(bu_m, bv_m), top_pixel=(tu_m, tv_m),
                    )
                )
            else:
                rejected_rows.append(
                    {
                        "scope": "observation_manual_method_b",
                        "survey_name": key[0],
                        "asset_code": key[1],
                        "observation_id": oid,
                        "method": "manual_ground_plane",
                        "rejection_reasons": ";".join(man_b.rejection_reasons),
                    }
                )

        img_path = Path(row["extracted_frame_path"])
        img_bgr = cv2.imread(str(img_path)) if img_path.is_file() else None
        method_results: dict[str, Any] = {}
        mask_v3_u8 = None
        mask_v3_roi = None

        for m in METHODS:
            res, m_u8, m_roi = extract_pole_endpoints_with_mask(
                img_bgr, bbox, method=m, plumb_direction_xy=plumb
            ) if img_bgr is not None else (None, None, None)
            method_results[m] = res
            if m == "mask_v3":
                mask_v3_u8, mask_v3_roi = m_u8, m_roi
                if res and res.occlusion_flags:
                    per_asset_occ[key].extend(res.occlusion_flags)

            auto_b = None
            if res and res.success and res.top_pixel and res.base_pixel:
                auto_b = estimate_height_single_view_ground_plane(
                    intrinsics=k_int,
                    camera_height_above_ground_m=rel_alt,
                    gimbal_yaw_deg=yaw,
                    gimbal_pitch_deg=pitch,
                    gimbal_roll_deg=roll,
                    base_pixel=res.base_pixel,
                    top_pixel=res.top_pixel,
                    require_verified_calibration=False,
                )
                if m == "mask_v3":
                    per_asset_auto_res[key].append(auto_b)
                    if auto_b.valid:
                        per_asset_mv_auto[key].append(
                            MultiViewObservationInput(
                                observation_id=oid, intrinsics=k_int, latitude=dlat, longitude=dlon,
                                altitude_m=rel_alt, gimbal_yaw_deg=yaw, gimbal_pitch_deg=pitch, gimbal_roll_deg=roll,
                                base_pixel=res.base_pixel, top_pixel=res.top_pixel,
                            )
                        )
                    else:
                        rejected_rows.append(
                            {
                                "scope": "observation_auto_method_b",
                                "survey_name": key[0],
                                "asset_code": key[1],
                                "observation_id": oid,
                                "method": "mask_v3",
                                "rejection_reasons": ";".join(auto_b.rejection_reasons),
                            }
                        )
            elif m == "mask_v3":
                if auto_b is None:
                    rejected_rows.append(
                        {
                            "scope": "observation_endpoint_detection",
                            "survey_name": key[0],
                            "asset_code": key[1],
                            "observation_id": oid,
                            "method": "mask_v3",
                            "rejection_reasons": res.failure_reason if res else "missing_frame",
                        }
                    )

            te = math.hypot(res.top_pixel[0] - tu_m, res.top_pixel[1] - tv_m) if (res and res.success and res.top_pixel and has_man) else None
            be = math.hypot(res.base_pixel[0] - bu_m, res.base_pixel[1] - bv_m) if (res and res.success and res.base_pixel and has_man) else None
            nt = (te / man_span) if (te is not None and man_span and man_span > 1.0) else None
            nb = (be / man_span) if (be is not None and man_span and man_span > 1.0) else None

            h_man = man_b.estimated_height_m if (man_b and man_b.valid) else None
            h_auto = auto_b.estimated_height_m if (auto_b and auto_b.valid) else None
            h_err = round(h_auto - h_man, 3) if (h_auto is not None and h_man is not None) else None

            bench_rows.append(
                {
                    "observation_id": oid,
                    "survey_name": key[0],
                    "asset_code": key[1],
                    "pole_category": row.get("pole_category") or "uncategorized",
                    "physical_cluster_id": meta["physical_cluster_id"],
                    "is_cluster_representative": meta["is_cluster_representative"],
                    "capture_group_split": meta["capture_group_split"],
                    "method": m,
                    "success": bool(res and res.success),
                    "failure_reason": (res.failure_reason or "") if res else "missing_frame",
                    "shaft_angle_deg": res.shaft_angle_deg if (res and res.shaft_angle_deg is not None) else "",
                    "tilt_from_plumb_deg": res.tilt_from_plumb_deg if (res and res.tilt_from_plumb_deg is not None) else "",
                    "occlusion_flags": ";".join(res.occlusion_flags) if res else "",
                    "processing_time_ms": res.processing_time_ms if res else 0.0,
                    "auto_top_u_px": res.top_pixel[0] if (res and res.top_pixel) else "",
                    "auto_top_v_px": res.top_pixel[1] if (res and res.top_pixel) else "",
                    "auto_base_u_px": res.base_pixel[0] if (res and res.base_pixel) else "",
                    "auto_base_v_px": res.base_pixel[1] if (res and res.base_pixel) else "",
                    "manual_top_u_px": tu_m if has_man else "",
                    "manual_top_v_px": tv_m if has_man else "",
                    "manual_base_u_px": bu_m if has_man else "",
                    "manual_base_v_px": bv_m if has_man else "",
                    "manual_span_px": round(man_span, 2) if man_span else "",
                    "top_error_px": round(te, 2) if te is not None else None,
                    "base_error_px": round(be, 2) if be is not None else None,
                    "norm_top_error": round(nt, 4) if nt is not None else None,
                    "norm_base_error": round(nb, 4) if nb is not None else None,
                    "pck_2pct_both": bool(nt is not None and nb is not None and nt <= 0.02 and nb <= 0.02),
                    "pck_5pct_both": bool(nt is not None and nb is not None and nt <= 0.05 and nb <= 0.05),
                    "pck_10pct_both": bool(nt is not None and nb is not None and nt <= 0.10 and nb <= 0.10),
                    "auto_method_b_m": h_auto,
                    "manual_method_b_m": h_man,
                    "proxy_height_error_m": h_err,
                    "proxy_abs_height_error_m": round(abs(h_err), 3) if h_err is not None else None,
                }
            )

        if render_overlays and img_bgr is not None:
            _render_overlay_crop(
                img_bgr,
                bbox,
                (tu_m, tv_m) if has_man else None,
                (bu_m, bv_m) if has_man else None,
                method_results.get("contour_v2"),
                method_results.get("mask_v3"),
                mask_v3_u8,
                mask_v3_roi,
                overlay_dir / f"{oid}_overlay.jpg",
            )

    # Summarize method comparisons by split, deduplicated clusters, and pole category
    comp_summary: list[dict[str, Any]] = []
    comp_summary.extend(_summarize_benchmark_group(bench_rows, "all_42_observations"))
    comp_summary.extend(_summarize_benchmark_group([r for r in bench_rows if r["is_cluster_representative"]], "deduplicated_10_physical_poles"))
    comp_summary.extend(_summarize_benchmark_group([r for r in bench_rows if r["capture_group_split"] == "Site1_Dev_ZP"], "site1_dev_ZP_30obs"))
    comp_summary.extend(_summarize_benchmark_group([r for r in bench_rows if r["capture_group_split"] == "Site2_Eval_AgrasenHT"], "site2_unseen_eval_last6_12obs"))
    for cat in sorted({r["pole_category"] for r in bench_rows}):
        comp_summary.extend(_summarize_benchmark_group([r for r in bench_rows if r["pole_category"] == cat], f"category:{cat}"))

    # Diversity audit
    div_rows = _compute_full_track_diverse_comparison(selected_rows, db_path)
    div_by_key = {(d["survey_name"], d["asset_code"]): d for d in div_rows}

    # Phase 3.4/3.5 Asset Quality Aggregation (manual vs automatic mask_v3)
    quality_rows: list[dict[str, Any]] = []
    for key, rs in per_asset_rows.items():
        meta = asset_meta[key]
        div_info = div_by_key[key]
        refs = [
            {
                "observation_id": r["observation_id"],
                "survey_name": key[0],
                "source_video": Path(r["source_video"]).name,
                "source_frame_index": int(r["source_frame_index"]),
                "frame_index": int(r["frame_index"]),
                "frame_timestamp": r.get("recording_timestamp") or r.get("playback_timestamp"),
            }
            for r in rs
        ]
        wts = [float(_sf(r.get("suitability_score")) or 1.0) for r in rs]

        for mode_label, res_list, mv_list, ep_src in (
            ("manual_annotation", per_asset_manual_res[key], per_asset_mv_manual[key], "manual_annotation"),
            ("mask_v3_automatic", per_asset_auto_res[key], per_asset_mv_auto[key], "automatic_mask_grabcut_v3"),
        ):
            mv_res = None
            if len(mv_list) >= 2:
                mv_res = estimate_height_multi_view_triangulation(
                    mv_list, require_verified_calibration=False, min_baseline_m=5.0, min_convergence_angle_deg=8.0
                )
            agg = aggregate_pole_height_measurement(
                physical_asset_id=rs[0]["asset_id"],
                observation_results=res_list,
                observation_weights=wts,
                method_d_result=mv_res,
                endpoint_source=ep_src,
                calibration_status="approximate_from_35mm_equiv",
                source_frame_references=refs,
                diversity_metrics=div_info,
                occlusion_flags=per_asset_occ[key] if mode_label == "mask_v3_automatic" else [],
                has_local_dem=False,
            )
            qm = agg.geometric_quality_metrics
            quality_rows.append(
                {
                    "physical_cluster_id": meta["physical_cluster_id"],
                    "capture_group_split": meta["capture_group_split"],
                    "is_cross_survey_duplicate": meta["is_cross_survey_duplicate"],
                    "survey_name": key[0],
                    "asset_code": key[1],
                    "physical_asset_id": agg.physical_asset_id,
                    "pole_category": rs[0].get("pole_category") or "",
                    "endpoint_pipeline": mode_label,
                    "measurement_status": agg.measurement_status,
                    "measurement_method": agg.measurement_method,
                    "endpoint_source": agg.endpoint_source,
                    "calibration_status": agg.calibration_status,
                    "estimated_vertical_height_m": agg.estimated_vertical_height_m or "",
                    "estimated_shaft_length_m": agg.estimated_shaft_length_m or "",
                    "uncertainty_m": agg.uncertainty_m or "",
                    "observation_count": agg.observation_count,
                    "accepted_observation_count": agg.accepted_observation_count,
                    "method_b_height_m": agg.method_b_height_m or "",
                    "method_d_height_m": agg.method_d_height_m or "",
                    "method_agreement_m": agg.method_agreement_m if agg.method_agreement_m is not None else "",
                    "method_agreement_status": agg.method_agreement_status,
                    "method_b_std_m": qm.get("method_b_std_m", ""),
                    "median_skew_m": qm.get("median_skew_residual_m", ""),
                    "max_skew_m": qm.get("max_skew_residual_m", ""),
                    "implied_tilt_deg": qm.get("implied_tilt_deg", ""),
                    "diversity_status": div_info["selected_diversity_status"],
                    "occlusion_flags": ";".join(qm.get("occlusion_flags") or []),
                    "review_required": agg.review_required,
                    "rejection_reasons": ";".join(agg.rejection_reasons),
                    "ground_truth_height_m": "PENDING_FIELD_GROUND_TRUTH",
                }
            )
            if agg.rejection_reasons:
                rejected_rows.append(
                    {
                        "scope": f"asset_aggregate_{mode_label}",
                        "survey_name": key[0],
                        "asset_code": key[1],
                        "observation_id": ";".join(r["observation_id"] for r in rs),
                        "method": mode_label,
                        "rejection_reasons": ";".join(agg.rejection_reasons),
                    }
                )

    def _write_csv(path: Path, data: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
        cols = fieldnames or (list(data[0].keys()) if data else [])
        if not cols:
            return
        with path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            if data:
                w.writerows(data)

    # Convert None -> "" for clean CSV serialization after numeric aggregations
    bench_csv_rows = [{k: ("" if v is None else v) for k, v in r.items()} for r in bench_rows]
    _write_csv(out_dir / "endpoint_detection_benchmark.csv", bench_csv_rows)
    _write_csv(out_dir / "endpoint_method_comparison.csv", comp_summary)
    _write_csv(out_dir / "height_quality_analysis.csv", quality_rows)
    _write_csv(out_dir / "observation_diversity_report.csv", div_rows)
    _write_csv(
        out_dir / "rejected_measurements.csv",
        rejected_rows,
        fieldnames=["scope", "survey_name", "asset_code", "observation_id", "method", "rejection_reasons"],
    )

    _render_phase3_contact_sheet(
        bench_csv_rows,
        quality_rows,
        comp_summary,
        asset_meta,
        out_dir / "endpoint_comparison_contact_sheet.html",
    )

    summary_payload = {
        "phase": "Priority 02 — Phase 3: Automatic Pole Endpoint Detection & Reliable Height Estimation",
        "sam_local_availability": {
            "available": False,
            "checked_locations": ["models/", ".venv packages", "backend/", "configs/"],
            "reason": "No SAM/MobileSAM/FastSAM weights or authorized local service exist; no unauthorized downloads or external calls made.",
        },
        "physical_pole_deduplication": {
            "selected_asset_records": len(per_asset_rows),
            "unique_physical_clusters": len(cluster_summary),
            "cross_survey_duplicate_clusters": [c for c in cluster_summary if c["is_repeated_across_surveys_or_tracks"]],
            "clusters": cluster_summary,
        },
        "method_comparison_summary": comp_summary,
        "manual_vs_auto_asset_quality_count": {
            "assets_total": len(per_asset_rows),
            "manual_valid_count": sum(1 for q in quality_rows if q["endpoint_pipeline"] == "manual_annotation" and q["method_b_height_m"] != ""),
            "mask_v3_valid_count": sum(1 for q in quality_rows if q["endpoint_pipeline"] == "mask_v3_automatic" and q["method_b_height_m"] != ""),
            "mask_v3_agree_with_method_d": sum(1 for q in quality_rows if q["endpoint_pipeline"] == "mask_v3_automatic" and q["method_agreement_status"] == "methods_agree"),
            "manual_agree_with_method_d": sum(1 for q in quality_rows if q["endpoint_pipeline"] == "manual_annotation" and q["method_agreement_status"] == "methods_agree"),
            "clusters_flagged_consecutive_frames": sum(1 for d in div_rows if d["is_nearly_consecutive_cluster"]),
        },
        "field_ground_truth_status": "PENDING_FIELD_GROUND_TRUTH (proxy height error measures agreement with manual-endpoint geometry only, NOT real-world accuracy)",
        "calibration_status": "approximate_from_35mm_equiv",
    }
    (out_dir / "phase_03_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return summary_payload
