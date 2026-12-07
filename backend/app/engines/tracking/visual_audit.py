"""Visual audit contact sheets and manual ground-truth CSV templates for physical asset candidates."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.engines.geolocation.geo_utils import haversine_meters, is_valid_coordinate


AUDIT_CSV_COLUMNS = [
    "asset_id",
    # Editable manual ground-truth columns (strictly blank by default)
    "is_genuine_pole",
    "ground_truth_pole_id",
    "ground_truth_class",
    "duplicate_of",
    "false_positive_type",
    "coordinate_correct",
    "reference_latitude",
    "reference_longitude",
    "reviewer_notes",
    # Diagnostic context columns (for reviewer convenience)
    "predicted_class",
    "detection_confidence",
    "classification_confidence",
    "track_ids",
    "observation_count",
    "track_duration_ms",
    "source_video",
    "source_frame_index",
    "global_frame_index",
    "latitude",
    "longitude",
    "coordinate_status",
    "possible_duplicate_candidates",
    "review_reasons",
]

GROUND_TRUTH_MISSED_TEMPLATE_COLUMNS = [
    "ground_truth_pole_id",
    "source_video",
    "source_frame_index",
    "global_frame_index",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "ground_truth_class",
    "reference_latitude",
    "reference_longitude",
    "occlusion_or_reason_missed",
    "reviewer_notes",
]


def _find_possible_duplicates(rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Identify possible duplicate candidate IDs using same-video temporal/spatial proximity."""
    out: dict[str, list[str]] = {str(r["asset_id"]): [] for r in rows}
    for i in range(len(rows)):
        a = rows[i]
        aid = str(a["asset_id"])
        for j in range(i + 1, len(rows)):
            b = rows[j]
            bid = str(b["asset_id"])
            vid_a = Path(str(a.get("source_video") or "")).name
            vid_b = Path(str(b.get("source_video") or "")).name
            f_a = a.get("global_frame_index")
            f_b = b.get("global_frame_index")
            same_clip_close = (
                bool(vid_a and vid_b and vid_a == vid_b)
                and f_a is not None
                and f_b is not None
                and abs(int(f_a) - int(f_b)) <= 150
            )
            gps_close = False
            if is_valid_coordinate(a.get("latitude"), a.get("longitude")) and is_valid_coordinate(
                b.get("latitude"), b.get("longitude")
            ):
                dist_m = haversine_meters(
                    float(a["latitude"]),
                    float(a["longitude"]),
                    float(b["latitude"]),
                    float(b["longitude"]),
                )
                gps_close = dist_m <= 8.0
            if same_clip_close or gps_close:
                if bid not in out[aid]:
                    out[aid].append(bid)
                if aid not in out[bid]:
                    out[bid].append(aid)
    return out


def generate_asset_visual_audit(
    asset_records: list[dict[str, Any]],
    output_dir: Path,
    *,
    survey_id: str,
    survey_name: str = "",
    contact_sheet_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Generate:
    - `asset_accuracy_audit.csv`: editable manual review spreadsheet (manual fields strictly blank)
    - `ground_truth_review_template.csv`: template for genuine poles missed entirely by detector
    - `asset_contact_sheet.html`: standalone HTML visual audit gallery
    - Optional PNG contact sheets (`contact_sheet_*.png`) for offline visual review
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    dup_map = _find_possible_duplicates(asset_records)

    audit_csv_path = output_dir / "asset_accuracy_audit.csv"
    with audit_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_CSV_COLUMNS)
        writer.writeheader()
        for r in asset_records:
            aid = str(r["asset_id"])
            poss_dups = dup_map.get(aid) or []
            explicit_dups = list(r.get("possible_duplicate_candidates") or [])
            merged_dups = list(dict.fromkeys([*explicit_dups, *poss_dups]))
            lat = r.get("latitude")
            lon = r.get("longitude")
            writer.writerow(
                {
                    "asset_id": aid,
                    "is_genuine_pole": "",
                    "ground_truth_pole_id": "",
                    "ground_truth_class": "",
                    "duplicate_of": "",
                    "false_positive_type": "",
                    "coordinate_correct": "",
                    "reference_latitude": "",
                    "reference_longitude": "",
                    "reviewer_notes": "",
                    "predicted_class": r.get("predicted_class") or "",
                    "detection_confidence": (
                        f"{float(r['detection_confidence']):.4f}"
                        if r.get("detection_confidence") is not None
                        else ""
                    ),
                    "classification_confidence": (
                        f"{float(r['classification_confidence']):.4f}"
                        if r.get("classification_confidence") is not None
                        else ""
                    ),
                    "track_ids": json.dumps(r.get("track_ids") or []),
                    "observation_count": int(r.get("observation_count") or 0),
                    "track_duration_ms": round(float(r.get("track_duration_ms") or 0.0), 1),
                    "source_video": Path(str(r.get("source_video") or "")).name,
                    "source_frame_index": r.get("source_frame_index") if r.get("source_frame_index") is not None else "",
                    "global_frame_index": r.get("global_frame_index") if r.get("global_frame_index") is not None else "",
                    "latitude": f"{float(lat):.8f}" if lat is not None else "",
                    "longitude": f"{float(lon):.8f}" if lon is not None else "",
                    "coordinate_status": r.get("coordinate_status") or "unavailable",
                    "possible_duplicate_candidates": "; ".join(merged_dups),
                    "review_reasons": "; ".join(str(x) for x in (r.get("review_reasons") or []) if x),
                }
            )

    gt_missed_path = output_dir / "ground_truth_review_template.csv"
    with gt_missed_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=GROUND_TRUTH_MISSED_TEMPLATE_COLUMNS)
        writer.writeheader()

    # HTML visual report using relative or file:// URIs so it renders directly in browser
    html_path = output_dir / "asset_contact_sheet.html"
    cards_html: list[str] = []
    for r in asset_records:
        aid = str(r["asset_id"])
        img_path = r.get("full_view_image_path") or r.get("classification_image_path")
        img_uri = Path(img_path).resolve().as_uri() if img_path and Path(img_path).is_file() else ""
        alt_obs = list(r.get("alternative_observations") or [])
        alt_thumbs = []
        for ao in alt_obs[:4]:
            cp = ao.get("crop_path")
            auri = Path(cp).resolve().as_uri() if cp and Path(cp).is_file() else ""
            if auri:
                alt_thumbs.append(
                    f'<div class="alt-item"><img src="{html.escape(auri)}" alt="f{ao.get("frame_index")}" />'
                    f'<span>f#{ao.get("frame_index")} ({float(ao.get("confidence", 0.0)):.2f})</span></div>'
                )
        lat = r.get("latitude")
        lon = r.get("longitude")
        coord_txt = f"{float(lat):.8f}, {float(lon):.8f}" if (lat is not None and lon is not None) else "Unavailable"
        dups = list(dict.fromkeys([*(r.get("possible_duplicate_candidates") or []), *(dup_map.get(aid) or [])]))
        det_c = f"{float(r['detection_confidence']):.3f}" if r.get("detection_confidence") is not None else "—"
        cls_c = f"{float(r['classification_confidence']):.3f}" if r.get("classification_confidence") is not None else "—"
        reasons = "; ".join(str(x) for x in (r.get("review_reasons") or []) if x) or "None"

        cards_html.append(
            f"""
            <div class="card" data-asset="{html.escape(aid)}">
              <div class="card-head">
                <strong>{html.escape(aid)}</strong>
                <span class="badge">{html.escape(str(r.get("predicted_class") or "unclassified"))} ({cls_c})</span>
              </div>
              <div class="img-wrap">
                {f'<img src="{html.escape(img_uri)}" alt="{html.escape(aid)}" />' if img_uri else '<div class="no-img">No Full-Pole Image</div>'}
              </div>
              <div class="meta">
                <div><b>Det Conf:</b> {det_c} | <b>Obs:</b> {int(r.get("observation_count") or 0)} | <b>Dur:</b> {float(r.get("track_duration_ms") or 0):.0f}ms</div>
                <div><b>Tracks:</b> {html.escape(str(r.get("track_ids") or []))} | <b>Clip:</b> {html.escape(Path(str(r.get("source_video") or "")).name)}</div>
                <div><b>Frames:</b> Src #{r.get("source_frame_index") if r.get("source_frame_index") is not None else "—"} / Global #{r.get("global_frame_index") if r.get("global_frame_index") is not None else "—"}</div>
                <div><b>Coords:</b> {html.escape(coord_txt)} ({html.escape(str(r.get("coordinate_status") or "unavailable"))})</div>
                <div><b>Possible Dups:</b> {html.escape(", ".join(dups[:8]) or "None")}</div>
                <div class="reasons"><b>Review:</b> {html.escape(reasons)}</div>
              </div>
              {f'<div class="alts">{"".join(alt_thumbs)}</div>' if alt_thumbs else ''}
            </div>
            """
        )

    doc_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Visual Asset Audit — {html.escape(survey_name or survey_id)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 20px; background: #f8fafc; color: #0f172a; }}
  h1 {{ font-size: 20px; margin-bottom: 4px; }}
  .sub {{ font-size: 13px; color: #475569; margin-bottom: 16px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 14px; }}
  .card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px; display: flex; flex-direction: column; gap: 8px; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; font-size: 14px; }}
  .badge {{ background: #e0f2fe; color: #0369a1; border-radius: 4px; padding: 2px 6px; font-size: 11px; font-family: monospace; }}
  .img-wrap {{ height: 220px; background: #f1f5f9; border-radius: 4px; display: flex; align-items: center; justify-content: center; overflow: hidden; }}
  .img-wrap img {{ max-width: 100%; max-height: 100%; object-fit: contain; }}
  .meta {{ font-size: 11px; line-height: 1.45; color: #334155; }}
  .reasons {{ color: #92400e; background: #fef3c7; padding: 4px 6px; border-radius: 4px; margin-top: 4px; max-height: 64px; overflow-y: auto; }}
  .alts {{ display: flex; gap: 6px; border-top: 1px solid #e2e8f0; padding-top: 6px; overflow-x: auto; }}
  .alt-item {{ display: flex; flex-direction: column; align-items: center; font-size: 10px; font-family: monospace; }}
  .alt-item img {{ width: 48px; height: 48px; object-fit: cover; border-radius: 3px; border: 1px solid #cbd5e1; }}
</style>
</head>
<body>
  <h1>Visual Asset Accuracy Audit — {html.escape(survey_name or survey_id)} ({len(asset_records)} Candidates)</h1>
  <div class="sub">Survey ID: <code>{html.escape(survey_id)}</code> | Edit ground-truth labels in <code>asset_accuracy_audit.csv</code> (manual fields blank until reviewed).</div>
  <div class="grid">
    {''.join(cards_html)}
  </div>
</body>
</html>
"""
    html_path.write_text(doc_html, encoding="utf-8")

    # Optional tiled PNG contact sheets for offline inspection (12 assets per sheet)
    sheet_paths: list[str] = []
    if contact_sheet_dir is not None:
        contact_sheet_dir.mkdir(parents=True, exist_ok=True)
        cols, rows_per_sheet = 4, 3
        per_sheet = cols * rows_per_sheet
        cell_w, cell_h = 340, 290
        for page_idx in range(0, len(asset_records), per_sheet):
            chunk = asset_records[page_idx : page_idx + per_sheet]
            canvas = np.full((rows_per_sheet * cell_h, cols * cell_w, 3), 245, dtype=np.uint8)
            for k, r in enumerate(chunk):
                gx, gy = k % cols, k // cols
                x0, y0 = gx * cell_w, gy * cell_h
                cv2.rectangle(canvas, (x0 + 4, y0 + 4), (x0 + cell_w - 4, y0 + cell_h - 4), (190, 200, 210), 1)
                img_path = r.get("full_view_image_path") or r.get("classification_image_path")
                if img_path and Path(img_path).is_file():
                    crop = cv2.imread(str(img_path))
                    if crop is not None and crop.size > 0:
                        ih, iw = crop.shape[:2]
                        scale = min((cell_w - 20) / max(1, iw), (cell_h - 90) / max(1, ih))
                        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
                        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
                        px = x0 + (cell_w - nw) // 2
                        py = y0 + 10 + (cell_h - 90 - nh) // 2
                        canvas[py : py + nh, px : px + nw] = resized
                det_c = f"{float(r['detection_confidence']):.2f}" if r.get("detection_confidence") is not None else "-"
                cls_c = f"{float(r['classification_confidence']):.2f}" if r.get("classification_confidence") is not None else "-"
                vid = Path(str(r.get("source_video") or "")).name.replace("_W.MP4", "")
                line1 = f"{r['asset_id']} | det={det_c} obs={int(r.get('observation_count') or 0)}"
                line2 = f"{r.get('predicted_class') or '-'} ({cls_c}) | {vid} f{r.get('global_frame_index')}"
                line3 = f"tids={r.get('track_ids')} dur={float(r.get('track_duration_ms') or 0):.0f}ms"
                cv2.putText(canvas, line1, (x0 + 10, y0 + cell_h - 58), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 23, 42), 1, cv2.LINE_AA)
                cv2.putText(canvas, line2, (x0 + 10, y0 + cell_h - 36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (3, 105, 161), 1, cv2.LINE_AA)
                cv2.putText(canvas, line3, (x0 + 10, y0 + cell_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (71, 85, 105), 1, cv2.LINE_AA)
            out_png = contact_sheet_dir / f"contact_sheet_{(page_idx // per_sheet) + 1:02d}.png"
            cv2.imwrite(str(out_png), canvas)
            sheet_paths.append(str(out_png))

    return {
        "asset_accuracy_audit_csv": str(audit_csv_path),
        "ground_truth_review_template_csv": str(gt_missed_path),
        "asset_contact_sheet_html": str(html_path),
        "contact_sheet_pngs": sheet_paths,
        "total_assets": len(asset_records),
    }
