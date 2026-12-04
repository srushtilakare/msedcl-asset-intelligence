"""OpenPyXL Excel asset inventory workbook generator with thumbnail embedding."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import openpyxl
import yaml
from openpyxl.drawing.image import Image as OpenpyxlImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from PIL import Image as PILImage

from backend.app.core.config import settings


DEFAULT_COLUMNS = [
    {"key": "asset_id", "header": "Asset ID", "width": 16},
    {"key": "substation_name", "header": "Substation Name", "width": 22},
    {"key": "substation_code", "header": "Substation Code", "width": 16},
    {"key": "feeder_name", "header": "Feeder Name", "width": 22},
    {"key": "feeder_code", "header": "Feeder Code", "width": 16},
    {"key": "predicted_asset_class", "header": "Predicted Class", "width": 20},
    {"key": "detection_confidence", "header": "Detection Confidence", "width": 20, "number_format": "0.00%"},
    {"key": "classification_confidence", "header": "Classification Confidence", "width": 22, "number_format": "0.00%"},
    {"key": "pole_material", "header": "Pole Material", "width": 16},
    {"key": "material_confidence", "header": "Material Confidence", "width": 20, "number_format": "0.00%"},
    {"key": "latitude", "header": "Latitude", "width": 16, "number_format": "0.00000000"},
    {"key": "longitude", "header": "Longitude", "width": 16, "number_format": "0.00000000"},
    {"key": "coordinate_quality_score", "header": "Coordinate Quality Score", "width": 22, "number_format": "0.000"},
    {"key": "pole_image", "header": "Pole Image", "width": 24, "is_image": True},
    {"key": "top_view_image", "header": "Top View Image", "width": 24, "is_image": True},
    {"key": "source_video", "header": "Source Video", "width": 28},
    {"key": "source_srt", "header": "Source SRT", "width": 28},
    {"key": "source_frame_index", "header": "Source Frame Index", "width": 18},
    {"key": "global_frame_index", "header": "Global Frame Index", "width": 18},
    {"key": "recording_timestamp", "header": "Recording Timestamp", "width": 24},
    {"key": "review_required", "header": "Review Required", "width": 16},
    {"key": "review_reason", "header": "Review Reason", "width": 42},
]


def load_excel_column_mapping(mapping_path: str | Path | None = None) -> list[dict[str, Any]]:
    path = Path(mapping_path or settings.excel_column_mapping_path)
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        cols = raw.get("columns")
        if isinstance(cols, list) and cols:
            return cols
    return DEFAULT_COLUMNS


def _create_thumbnail_image(
    image_path: str | None,
    width_px: int,
    height_px: int,
) -> OpenpyxlImage | None:
    if not image_path:
        return None
    p = Path(image_path)
    if not p.is_file():
        return None
    try:
        with PILImage.open(p) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((width_px, height_px), PILImage.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=85)
            buf.seek(0)
            xl_img = OpenpyxlImage(buf)
            xl_img.width = rgb.width
            xl_img.height = rgb.height
            return xl_img
    except Exception:
        return None


def _style_header_row(ws, num_cols: int) -> None:
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF", size=11)
    for col_idx in range(1, num_cols + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 28
    ws.freeze_panes = "A2"


def sanitize_spreadsheet_text(value: Any) -> Any:
    """Neutralize spreadsheet formula injection prefixes on untrusted string values."""
    if isinstance(value, str) and value and value[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def _resolve_row_value(row_data: dict[str, Any], key: str) -> Any:
    if key == "pole_image":
        return (
            row_data.get("pole_image")
            or row_data.get("classification_image")
            or row_data.get("full_view_image")
        )
    if key == "top_view_image":
        if row_data.get("is_valid_top_view") is False:
            return None
        return row_data.get("top_view_image")
    if key == "predicted_asset_class":
        val = row_data.get("predicted_asset_class")
        return val if val is not None else row_data.get("predicted_class")
    return row_data.get(key)


def _populate_asset_sheet(
    ws,
    rows: list[dict[str, Any]],
    columns: list[dict[str, Any]],
    embed_thumbnails: bool,
    thumb_width: int,
    thumb_height: int,
) -> None:
    headers = [col["header"] for col in columns]
    ws.append(headers)
    _style_header_row(ws, len(columns))

    for col_idx, col in enumerate(columns, start=1):
        col_letter = get_column_letter(col_idx)
        base_width = col.get("width", 18)
        if col.get("is_image") and embed_thumbnails:
            base_width = max(base_width, int(thumb_width / 7.0) + 3)
        ws.column_dimensions[col_letter].width = base_width

    numeric_keys = {
        "latitude",
        "longitude",
        "detection_confidence",
        "classification_confidence",
        "material_confidence",
        "coordinate_quality_score",
        "gps_dispersion_meters",
    }

    for row_idx, row_data in enumerate(rows, start=2):
        max_img_height_px = 0
        for col_idx, col in enumerate(columns, start=1):
            key = col["key"]
            val = _resolve_row_value(row_data, key)
            cell = ws.cell(row=row_idx, column=col_idx)

            if col.get("is_image"):
                if embed_thumbnails and val:
                    xl_img = _create_thumbnail_image(str(val), thumb_width, thumb_height)
                    if xl_img is not None:
                        anchor = f"{get_column_letter(col_idx)}{row_idx}"
                        ws.add_image(xl_img, anchor)
                        max_img_height_px = max(max_img_height_px, int(xl_img.height or thumb_height))
                    else:
                        cell.value = sanitize_spreadsheet_text(str(val))
                elif not embed_thumbnails and val:
                    cell.value = sanitize_spreadsheet_text(str(val))
                else:
                    cell.value = None
                continue

            if isinstance(val, (dict, list)):
                cell.value = sanitize_spreadsheet_text(json.dumps(val, ensure_ascii=False))
            elif key in numeric_keys:
                cell.value = float(val) if val is not None else None
            elif key in {"source_frame_index", "global_frame_index"}:
                cell.value = int(val) if val is not None else None
            elif key == "review_required":
                cell.value = "Yes" if bool(val) else "No"
            else:
                cell.value = sanitize_spreadsheet_text(val)

            if col.get("number_format") and cell.value is not None:
                cell.number_format = col["number_format"]
            cell.alignment = Alignment(
                vertical="center",
                wrap_text=(key in {"review_reason", "additional_attributes"}),
            )

        if max_img_height_px > 0:
            ws.row_dimensions[row_idx].height = max(24, int(max_img_height_px * 0.78) + 6)
        else:
            ws.row_dimensions[row_idx].height = 22

    last_col = get_column_letter(max(1, len(columns)))
    last_row = max(1, len(rows) + 1)
    ws.auto_filter.ref = f"A1:{last_col}{last_row}"


def _populate_kv_table(ws, title_headers: list[str], rows: list[list[Any]]) -> None:
    ws.append(title_headers)
    _style_header_row(ws, len(title_headers))
    for r in rows:
        ws.append(
            [json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for v in r]
        )
    for col_idx in range(1, len(title_headers) + 1):
        max_len = max(
            [len(str(ws.cell(row=r_i, column=col_idx).value or "")) for r_i in range(1, len(rows) + 2)],
            default=15,
        )
        ws.column_dimensions[get_column_letter(col_idx)].width = min(65, max(16, max_len + 4))


def export_excel_workbook(
    output_path: str | Path,
    asset_rows: list[dict[str, Any]],
    processing_summary: dict[str, Any],
    source_files_rows: list[dict[str, Any]],
    quality_issues: list[dict[str, Any]],
    column_mapping_path: str | Path | None = None,
    embed_thumbnails: bool | None = None,
    thumbnail_width: int | None = None,
    thumbnail_height: int | None = None,
) -> Path:
    """Generate the simplified single-worksheet MSEDCL operational asset inventory workbook."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    columns = load_excel_column_mapping(column_mapping_path)
    do_embed = (
        embed_thumbnails
        if embed_thumbnails is not None
        else settings.excel_embed_thumbnails
    )
    t_w = thumbnail_width or settings.excel_thumbnail_width
    t_h = thumbnail_height or settings.excel_thumbnail_height

    wb = openpyxl.Workbook()

    # Single operational worksheet: Asset Inventory
    ws_assets = wb.active
    ws_assets.title = "Asset Inventory"
    _populate_asset_sheet(ws_assets, asset_rows, columns, do_embed, t_w, t_h)

    wb.save(str(out))
    return out


def export_technical_excel_workbook(
    output_path: str | Path,
    asset_rows: list[dict[str, Any]],
    processing_summary: dict[str, Any],
    source_files_rows: list[dict[str, Any]],
    quality_issues: list[dict[str, Any]],
    column_mapping_path: str | Path | None = None,
    embed_thumbnails: bool | None = None,
    thumbnail_width: int | None = None,
    thumbnail_height: int | None = None,
) -> Path:
    """Generate the supplementary multi-sheet technical diagnostics Excel workbook."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    columns = load_excel_column_mapping(column_mapping_path)
    do_embed = (
        embed_thumbnails
        if embed_thumbnails is not None
        else settings.excel_embed_thumbnails
    )
    t_w = thumbnail_width or settings.excel_thumbnail_width
    t_h = thumbnail_height or settings.excel_thumbnail_height

    wb = openpyxl.Workbook()

    # Sheet 1: Review Required
    ws_review = wb.active
    ws_review.title = "Review Required"
    review_rows = [r for r in asset_rows if r.get("review_required")]
    _populate_asset_sheet(ws_review, review_rows, columns, do_embed, t_w, t_h)

    # Sheet 2: Processing Summary
    ws_summary = wb.create_sheet("Processing Summary")
    summary_rows: list[list[Any]] = []
    for k, v in processing_summary.items():
        if k == "stages" and isinstance(v, list):
            continue
        summary_rows.append(["Survey Metric", str(k), v])
    for st in processing_summary.get("stages") or []:
        summary_rows.append(
            [
                f"Stage: {st.get('stage_name')}",
                st.get("status"),
                json.dumps(
                    {
                        "started_at": st.get("started_at"),
                        "completed_at": st.get("completed_at"),
                        "stats": st.get("stats"),
                        "error_details": st.get("error_details"),
                    },
                    ensure_ascii=False,
                ),
            ]
        )
    _populate_kv_table(ws_summary, ["Category", "Metric / Status", "Value / Details"], summary_rows)

    # Sheet 4: Source Files
    ws_sources = wb.create_sheet("Source Files")
    source_table_rows = [
        [
            s.get("session_id"),
            s.get("pair_id"),
            s.get("filename"),
            s.get("video_path"),
            s.get("srt_path"),
            s.get("recording_timestamp"),
            s.get("duration_seconds"),
            s.get("frame_count"),
            s.get("r_frame_rate"),
            s.get("resolution"),
            s.get("status"),
        ]
        for s in source_files_rows
    ]
    _populate_kv_table(
        ws_sources,
        [
            "Session ID",
            "Pair ID",
            "Filename",
            "Video Path",
            "SRT Path",
            "Recording Timestamp",
            "Duration (s)",
            "Frames",
            "FPS",
            "Resolution",
            "Status",
        ],
        source_table_rows,
    )

    # Sheet 5: Quality Report
    ws_quality = wb.create_sheet("Quality Report")
    quality_rows = [
        [
            q.get("category"),
            q.get("severity"),
            q.get("source"),
            q.get("message"),
            q.get("details"),
        ]
        for q in quality_issues
    ]
    _populate_kv_table(
        ws_quality,
        ["Category", "Severity", "Source", "Message", "Details"],
        quality_rows,
    )

    wb.save(str(out))
    return out
