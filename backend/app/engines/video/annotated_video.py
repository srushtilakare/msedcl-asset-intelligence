"""Progressive H.264 annotated inference video generator, segmenter, and reconstructor."""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.core.config import settings
from backend.app.engines.video.metadata import VideoMetadata, extract_video_metadata

logger = logging.getLogger(__name__)


CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "11kv_pole": (34, 197, 94),       # Green (#22c55e)
    "11kv": (34, 197, 94),
    "33kv_pole": (8, 205, 245),       # Yellow (#f5cd08)
    "33kv": (8, 205, 245),
    "lt_pole": (246, 130, 59),        # Blue (#3b82f6)
    "lt": (246, 130, 59),
    "dtc": (247, 85, 168),            # Purple (#a855f7)
    "pending": (160, 160, 160),       # Grey (#a0a0a0)
    "unclassified": (160, 160, 160),  # Grey (#a0a0a0)
    "electrical_pole": (160, 160, 160),
}

PENDING_COLOR_BGR: tuple[int, int, int] = (160, 160, 160)

CATEGORY_COLOR_LEGEND: list[dict[str, str]] = [
    {"key": "11kv_pole", "label": "11kV", "color_name": "Green", "hex": "#22c55e"},
    {"key": "33kv_pole", "label": "33kV", "color_name": "Yellow", "hex": "#f5cd08"},
    {"key": "lt_pole", "label": "LT", "color_name": "Blue", "hex": "#3b82f6"},
    {"key": "dtc", "label": "DTC", "color_name": "Purple", "hex": "#a855f7"},
    {"key": "pending", "label": "Pending / Unclassified", "color_name": "Grey", "hex": "#a0a0a0"},
]

_ELEC_DISPLAY_NAMES: dict[str, str] = {
    "11kv_pole": "11kV",
    "11kv": "11kV",
    "33kv_pole": "33kV",
    "33kv": "33kV",
    "lt_pole": "LT",
    "lt": "LT",
    "dtc": "DTC",
}

_MAT_DISPLAY_NAMES: dict[str, str] = {
    "rsj": "RSJ",
    "psc": "PSC",
    "rail_pole": "Rail",
    "tubular": "Tubular",
    "wood": "Wood",
}


def format_electrical_category(raw_cls: str | None) -> str:
    """Format canonical electrical pole class into concise readable category text."""
    if not raw_cls:
        return "Pending"
    norm = str(raw_cls).strip().lower()
    if norm in _ELEC_DISPLAY_NAMES:
        return _ELEC_DISPLAY_NAMES[norm]
    if norm in {"pending", "unclassified", "unknown", "electrical_pole"}:
        return "Pending"
    if norm == "unavailable":
        return "Unavailable"
    return str(raw_cls).upper()


def format_material_label(raw_mat: str | None) -> str:
    """Format canonical pole material into concise readable material text."""
    if not raw_mat:
        return "Pending"
    norm = str(raw_mat).strip().lower()
    if norm in _MAT_DISPLAY_NAMES:
        return _MAT_DISPLAY_NAMES[norm]
    if norm in {"pending", "unclassified", "unknown"}:
        return "Pending"
    if norm == "unavailable":
        return "Unavailable"
    return str(raw_mat).upper()


def resolve_category_color_bgr(predicted_class: str | None) -> tuple[int, int, int]:
    """Return consistent category-based BGR color, or Grey when pending/unclassified."""
    if not predicted_class:
        return PENDING_COLOR_BGR
    norm = str(predicted_class).strip().lower()
    return CLASS_COLORS_BGR.get(norm, PENDING_COLOR_BGR)


def resolve_pole_annotation_fields(
    det: dict[str, Any],
    track_to_asset: dict[int, dict[str, Any]] | None = None,
    *,
    is_finalized: bool = False,
) -> dict[str, Any]:
    """Resolve unified per-pole detection, electrical, and material fields without conflating scores."""
    tid_raw = det.get("track_id")
    try:
        tid = int(tid_raw) if tid_raw is not None else None
    except (TypeError, ValueError):
        tid = None

    asset_info = (track_to_asset or {}).get(tid) if (tid is not None and track_to_asset) else None

    if is_finalized and asset_info:
        asset_code = asset_info.get("asset_code") or det.get("asset_id")
        pred_cls = asset_info.get("predicted_class") or det.get("predicted_class")
        cls_conf = asset_info.get("classification_confidence")
        if cls_conf is None:
            cls_conf = det.get("classification_confidence")
        cls_status = str(asset_info.get("classification_status") or det.get("classification_status") or ("finalized" if pred_cls else "unavailable"))
        pole_mat = asset_info.get("pole_material")
        if pole_mat is None and asset_info.get("material_status") is None:
            pole_mat = det.get("pole_material")
        mat_conf = asset_info.get("material_confidence")
        mat_status = str(asset_info.get("material_status") or det.get("material_status") or ("finalized" if pole_mat else "unavailable"))
        mat_verified = asset_info.get("material_mapping_verified")
        if mat_verified is None:
            mat_verified = det.get("material_mapping_verified", True)
        review_required = bool(asset_info.get("review_required", det.get("review_required", False)))
    else:
        asset_code = det.get("asset_id") or (asset_info.get("asset_code") if asset_info else None)
        pred_cls = det.get("predicted_class") or (asset_info.get("predicted_class") if asset_info else None)
        cls_conf = det.get("classification_confidence")
        if cls_conf is None and asset_info is not None:
            cls_conf = asset_info.get("classification_confidence")
        cls_status = str(
            det.get("classification_status")
            or (asset_info.get("classification_status") if asset_info else None)
            or ("live_cached" if pred_cls else "pending")
        )
        pole_mat = det.get("pole_material") if det.get("pole_material") is not None else (asset_info.get("pole_material") if asset_info else None)
        mat_conf = det.get("material_confidence")
        if mat_conf is None and asset_info is not None:
            mat_conf = asset_info.get("material_confidence")
        mat_status = str(
            det.get("material_status")
            or (asset_info.get("material_status") if asset_info else None)
            or ("live_cached" if pole_mat else "pending")
        )
        mat_verified = det.get("material_mapping_verified")
        if mat_verified is None and asset_info is not None:
            mat_verified = asset_info.get("material_mapping_verified")
        if mat_verified is None:
            mat_verified = True
        review_required = bool(det.get("review_required", asset_info.get("review_required", False) if asset_info else False))

    det_conf_raw = det.get("detection_confidence")
    det_conf = float(det_conf_raw) if det_conf_raw is not None else None
    cls_conf_f = float(cls_conf) if cls_conf is not None else None
    mat_conf_f = float(mat_conf) if mat_conf is not None else None

    if pred_cls and str(pred_cls).strip().lower() in {"pending", "unclassified", "unknown", "unavailable", "electrical_pole"}:
        if str(pred_cls).strip().lower() == "unavailable":
            cls_status = "unavailable"
        pred_cls = None
    if pole_mat and str(pole_mat).strip().lower() in {"pending", "unclassified", "unknown", "unavailable"}:
        if str(pole_mat).strip().lower() == "unavailable":
            mat_status = "unavailable"
        pole_mat = None

    return {
        "track_id": tid,
        "asset_id": str(asset_code) if asset_code else None,
        "detection_confidence": det_conf,
        "predicted_class": pred_cls,
        "category_label": (
            "Unavailable"
            if (pred_cls is None and cls_status == "unavailable")
            else format_electrical_category(pred_cls)
        ),
        "classification_confidence": cls_conf_f,
        "classification_status": cls_status,
        "pole_material": pole_mat,
        "material_label": (
            "Unavailable"
            if (pole_mat is None and mat_status == "unavailable")
            else format_material_label(pole_mat)
        ),
        "material_confidence": mat_conf_f,
        "material_status": mat_status,
        "material_mapping_verified": bool(mat_verified),
        "review_required": review_required,
        "is_finalized": bool(is_finalized),
        "color_bgr": resolve_category_color_bgr(pred_cls),
    }


def build_pole_annotation_lines(
    info: dict[str, Any],
    layers: dict[str, bool] | None = None,
) -> list[str]:
    """Build multi-line annotation text for a pole from resolved fields."""
    show_ids = True if layers is None else bool(layers.get("ids", True))
    show_det = True if layers is None else bool(layers.get("detection_confidence", True))
    show_elec = True if layers is None else bool(layers.get("electrical", True))
    show_mat = True if layers is None else bool(layers.get("material", True))

    tid = info.get("track_id")
    asset_id = info.get("asset_id")
    det_conf = info.get("detection_confidence")

    header_parts: list[str] = []
    if show_ids:
        if info.get("is_finalized") and asset_id:
            if tid is not None:
                header_parts.append(f"{asset_id} (T{int(tid):03d})")
            else:
                header_parts.append(str(asset_id))
        elif tid is not None:
            header_parts.append(f"Pole #{int(tid):03d}")
        elif asset_id:
            header_parts.append(str(asset_id))
        else:
            header_parts.append("Pole")
    if show_det and det_conf is not None:
        header_parts.append(f"Det: {float(det_conf) * 100.0:.1f}%")

    lines: list[str] = []
    if header_parts:
        lines.append(" | ".join(header_parts))

    if show_elec:
        cat = str(info.get("category_label") or "Pending")
        cls_conf = info.get("classification_confidence")
        cls_status = str(info.get("classification_status") or "")
        review_flag = bool(info.get("review_required"))
        if info.get("predicted_class"):
            txt = f"Category: {cat}"
            if cls_conf is not None:
                txt += f" | {float(cls_conf) * 100.0:.1f}%"
            if review_flag or cls_status == "needs_review":
                txt += " (Needs Review)"
            lines.append(txt)
        elif cls_status in {"unavailable", "error"}:
            lines.append("Category: Unavailable")
        elif cls_status == "needs_review" or review_flag:
            lines.append("Category: Needs Review")
        else:
            lines.append("Category: Pending")

    if show_mat:
        mat = str(info.get("material_label") or "Pending")
        mat_conf = info.get("material_confidence")
        mat_status = str(info.get("material_status") or "")
        mat_verified = bool(info.get("material_mapping_verified", True))
        if info.get("pole_material"):
            txt = f"Material: {mat}"
            if mat_conf is not None:
                txt += f" | {float(mat_conf) * 100.0:.1f}%"
            if not mat_verified or mat_status == "unverified":
                txt += " (Unverified)"
            lines.append(txt)
        elif mat_status == "unavailable":
            lines.append("Material: Unavailable")
        elif mat_status == "needs_review":
            lines.append("Material: Needs Review")
        else:
            lines.append("Material: Pending")

    return lines


def _rect_intersection_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0
    return (ix2 - ix1) * (iy2 - iy1)


def _choose_non_overlapping_label_rect(
    box: tuple[int, int, int, int],
    card_w: int,
    card_h: int,
    bounds: tuple[int, int, int, int],
    occupied: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    """Select the cleanest clamped rectangle for a multi-line label without overlapping siblings."""
    x1, y1, x2, y2 = box
    bx1, by1, bx2, by2 = bounds
    max_w = max(20, bx2 - bx1)
    max_h = max(20, by2 - by1)
    cw = min(card_w, max_w)
    ch = min(card_h, max_h)

    gap = 6
    candidates: list[tuple[int, int]] = [
        (x1, y1 - ch - gap),         # above box
        (x1, y2 + gap),              # below box
        (x1 + 4, y1 + 4),            # top inside box
        (x2 + gap, y1),              # right of box
        (x1 - cw - gap, y1),         # left of box
        (x1, y1 - (ch + gap) * 2),   # stacked higher above
        (x1, y2 + gap + ch + gap),   # stacked lower below
        (x2 + gap, y1 + ch + gap),
        (x1 - cw - gap, y1 + ch + gap),
    ]

    best_rect: tuple[int, int, int, int] | None = None
    best_overlap = 1 << 60
    for cx, cy in candidates:
        rx1 = max(bx1, min(bx2 - cw, int(cx)))
        ry1 = max(by1, min(by2 - ch, int(cy)))
        rect = (rx1, ry1, rx1 + cw, ry1 + ch)
        overlap = sum(_rect_intersection_area(rect, occ) for occ in occupied)
        if overlap == 0:
            return rect
        if overlap < best_overlap:
            best_overlap = overlap
            best_rect = rect

    assert best_rect is not None
    return best_rect


def resolve_output_dimensions(
    orig_w: int,
    orig_h: int,
    resolution_preset: str = "720p",
) -> tuple[int, int]:
    """Resolve even (width, height) dimensions for H.264 yuv420p output."""
    preset = (resolution_preset or "720p").strip().lower()
    if preset == "1080p":
        max_w, max_h = 1920, 1080
    elif preset == "source":
        max_w, max_h = orig_w, orig_h
    else:
        max_w, max_h = 1280, 720

    scale = min(1.0, max_w / float(max(1, orig_w)), max_h / float(max(1, orig_h)))
    w = max(2, int(round(orig_w * scale)))
    h = max(2, int(round(orig_h * scale)))
    # H.264 yuv420p requires even width and height
    if w % 2 != 0:
        w = max(2, w - 1)
    if h % 2 != 0:
        h = max(2, h - 1)
    return w, h


def resolve_playback_timing(
    sampling_mode: str,
    target_sampling_fps: float | None,
    sample_interval: int,
    source_fps: float,
    timing_mode: str = "source_duration",
    accelerated_fps: float = 10.0,
) -> dict[str, Any]:
    """Compute encoder FPS and per-frame repeat count preserving source timing or accelerated playback."""
    src_fps = max(1.0, float(source_fps or 30.0))
    if sampling_mode == "all_frames":
        eff_sampling_fps = src_fps
    elif sampling_mode in {"fixed_fps", "adaptive_fps"} and target_sampling_fps and target_sampling_fps > 0:
        eff_sampling_fps = float(target_sampling_fps)
    else:
        eff_sampling_fps = src_fps / float(max(1, sample_interval or 1))

    if (timing_mode or "source_duration").lower() == "accelerated":
        enc_fps = max(2.0, min(30.0, float(accelerated_fps or 10.0)))
        repeat = 1
        preserves_duration = False
    else:
        # Ensure encoder FPS >= 2.0 for reliable browser MP4 seeking while preserving exact duration
        repeat = max(1, int(math.ceil(2.0 / max(0.1, eff_sampling_fps))))
        enc_fps = round(eff_sampling_fps * repeat, 4)
        preserves_duration = True

    return {
        "effective_sampling_fps": round(eff_sampling_fps, 4),
        "encoder_fps": enc_fps,
        "frame_repeat": repeat,
        "preserves_source_duration": preserves_duration,
        "timing_mode": "source_duration" if preserves_duration else "accelerated",
    }


def render_annotated_frame(
    frame_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    out_w: int,
    out_h: int,
    global_frame_index: int,
    source_frame_index: int,
    source_clip_index: int,
    playback_timestamp: str,
    pts_ms: float,
    model_label: str = "RT-DETR + ConvNeXt-Tiny + ConvNeXtV2-L",
    sampling_label: str = "SAMPLED INFERENCE",
    is_interpolated_overlay: bool = False,
    track_to_asset: dict[int, dict[str, Any]] | None = None,
    active_tracks_count: int | None = None,
    is_finalized: bool = False,
    annotation_layers: dict[str, bool] | None = None,
    resolved_out: list[dict[str, Any]] | None = None,
) -> np.ndarray:
    """Render unified multi-model bounding boxes, multi-line labels, and HUD onto an isolated resized frame copy."""
    orig_h, orig_w = frame_bgr.shape[:2]
    if orig_w == out_w and orig_h == out_h:
        canvas = frame_bgr.copy()
    else:
        interp = cv2.INTER_AREA if (out_w < orig_w or out_h < orig_h) else cv2.INTER_LINEAR
        canvas = cv2.resize(frame_bgr, (out_w, out_h), interpolation=interp)

    sx = out_w / float(max(1, orig_w))
    sy = out_h / float(max(1, orig_h))

    # Top & bottom translucent HUD bars
    hud_h = max(30, int(round(out_h * 0.048)))
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (out_w, hud_h), (15, 23, 42), -1)
    cv2.rectangle(overlay, (0, out_h - hud_h), (out_w, out_h), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.76, canvas, 0.24, 0.0, canvas)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.42, min(0.68, out_w / 1920.0 * 0.72))
    thickness = 1 if out_w < 1000 else 2

    if is_finalized:
        mode_text = f"FINALIZED MULTI-MODEL VIDEO | {sampling_label}"
        mode_color = (74, 222, 128)
    elif is_interpolated_overlay:
        mode_text = f"LIVE TRACKED OVERLAY (PRELIMINARY) | {sampling_label}"
        mode_color = (56, 189, 248)
    else:
        mode_text = f"LIVE INFERENCE (PRELIMINARY) | {sampling_label}"
        mode_color = (56, 189, 248)

    cv2.putText(canvas, mode_text, (10, int(hud_h * 0.68)), font, font_scale, mode_color, thickness, cv2.LINE_AA)

    model_txt = f"{model_label}"
    (mw, _), _ = cv2.getTextSize(model_txt, font, font_scale * 0.9, 1)
    cv2.putText(
        canvas,
        model_txt,
        (max(10, out_w - mw - 12), int(hud_h * 0.68)),
        font,
        font_scale * 0.9,
        (226, 232, 240),
        1,
        cv2.LINE_AA,
    )

    bottom_left = (
        f"Time: {playback_timestamp} ({pts_ms:.0f}ms) | "
        f"Global #{global_frame_index} | Clip {source_clip_index} #{source_frame_index}"
    )
    cv2.putText(
        canvas,
        bottom_left,
        (10, out_h - int(hud_h * 0.3)),
        font,
        font_scale * 0.92,
        (248, 250, 252),
        1,
        cv2.LINE_AA,
    )

    tr_txt = f" | Tracks: {active_tracks_count}" if active_tracks_count is not None else ""
    bottom_right = f"Detections: {len(detections)}{tr_txt}"
    (rw, _), _ = cv2.getTextSize(bottom_right, font, font_scale * 0.92, 1)
    cv2.putText(
        canvas,
        bottom_right,
        (max(10, out_w - rw - 12), out_h - int(hud_h * 0.3)),
        font,
        font_scale * 0.92,
        (248, 250, 252),
        1,
        cv2.LINE_AA,
    )

    show_boxes = True if annotation_layers is None else bool(annotation_layers.get("boxes", True))
    lbl_scale = max(0.38, min(0.58, out_w / 1280.0 * 0.44))
    lbl_thick = 1

    # Prepare scaled items sorted deterministically top-to-bottom then left-to-right for clean non-overlapping stacking
    prepared: list[tuple[int, int, int, int, dict[str, Any], dict[str, Any]]] = []
    for det in detections:
        bbox = det.get("bounding_box") or []
        if len(bbox) != 4:
            continue
        x1 = max(0, min(out_w - 2, int(round(float(bbox[0]) * sx))))
        y1 = max(0, min(out_h - 2, int(round(float(bbox[1]) * sy))))
        x2 = max(x1 + 1, min(out_w - 1, int(round(float(bbox[2]) * sx))))
        y2 = max(y1 + 1, min(out_h - 1, int(round(float(bbox[3]) * sy))))
        info = resolve_pole_annotation_fields(det, track_to_asset=track_to_asset, is_finalized=is_finalized)
        prepared.append((y1, x1, x2, y2, det, info))

    prepared.sort(key=lambda item: (item[0], item[1]))
    occupied_rects: list[tuple[int, int, int, int]] = []
    safe_bounds = (4, hud_h + 4, out_w - 4, out_h - hud_h - 4)

    for y1, x1, x2, y2, det, info in prepared:
        color = info["color_bgr"]
        box_thick = 2 if out_w <= 1280 else 3
        if is_interpolated_overlay:
            box_thick = 1
        if show_boxes:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, box_thick)
            # Reserve interior top corner lightly only via occupied label tracking
        lines = build_pole_annotation_lines(info, layers=annotation_layers)
        if resolved_out is not None:
            resolved_out.append({
                "bbox_out": [x1, y1, x2, y2],
                "bbox_norm": [
                    round(x1 / float(max(1, out_w)), 5),
                    round(y1 / float(max(1, out_h)), 5),
                    round(x2 / float(max(1, out_w)), 5),
                    round(y2 / float(max(1, out_h)), 5),
                ],
                "track_id": info["track_id"],
                "asset_id": info["asset_id"],
                "detection_confidence": info["detection_confidence"],
                "predicted_class": info["predicted_class"],
                "category_label": info["category_label"],
                "classification_confidence": info["classification_confidence"],
                "classification_status": info["classification_status"],
                "pole_material": info["pole_material"],
                "material_label": info["material_label"],
                "material_confidence": info["material_confidence"],
                "material_status": info["material_status"],
                "material_mapping_verified": info["material_mapping_verified"],
                "review_required": info["review_required"],
                "is_finalized": info["is_finalized"],
                "lines": lines,
            })

        if not lines:
            continue

        line_heights: list[int] = []
        max_line_w = 0
        for line in lines:
            (tw, th), _ = cv2.getTextSize(line, font, lbl_scale, lbl_thick)
            max_line_w = max(max_line_w, tw)
            line_heights.append(th)

        line_gap = max(4, int(round(lbl_scale * 11)))
        pad_x = 8
        pad_y = 6
        card_w = max_line_w + pad_x * 2 + 4
        card_h = sum(line_heights) + line_gap * max(0, len(lines) - 1) + pad_y * 2

        rx1, ry1, rx2, ry2 = _choose_non_overlapping_label_rect(
            (x1, y1, x2, y2),
            card_w=card_w,
            card_h=card_h,
            bounds=safe_bounds,
            occupied=occupied_rects,
        )
        occupied_rects.append((rx1, ry1, rx2, ry2))

        card_roi = canvas[ry1:ry2, rx1:rx2]
        if card_roi.size > 0:
            bg_block = np.full_like(card_roi, (15, 23, 42))
            cv2.addWeighted(bg_block, 0.84, card_roi, 0.16, 0.0, card_roi)
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), color, 1)
        # Left category color accent strip for instant readability
        accent_x2 = min(rx2, rx1 + 3)
        cv2.rectangle(canvas, (rx1, ry1), (accent_x2, ry2), color, -1)

        cursor_y = ry1 + pad_y
        for idx_l, (line, th) in enumerate(zip(lines, line_heights)):
            cursor_y += th
            if cursor_y <= ry2 - 2:
                txt_color = (255, 255, 255) if idx_l == 0 else (226, 232, 240)
                if "Unavailable" in line or "Pending" in line:
                    txt_color = (203, 213, 225)
                elif "Unverified" in line or "Needs Review" in line:
                    txt_color = (147, 197, 253)
                cv2.putText(
                    canvas,
                    line,
                    (rx1 + pad_x + 2, cursor_y),
                    font,
                    lbl_scale,
                    txt_color,
                    lbl_thick,
                    cv2.LINE_AA,
                )
            cursor_y += line_gap

    return canvas


def validate_mp4_with_ffprobe(
    video_path: Path,
    ffprobe_path: str | None = None,
) -> tuple[bool, VideoMetadata | None, str | None]:
    """Verify MP4 file integrity, H.264 codec, and non-zero duration/frame count via FFprobe."""
    if not video_path.is_file() or video_path.stat().st_size <= 0:
        return False, None, "Output MP4 file missing or empty."
    try:
        meta = extract_video_metadata(video_path, ffprobe_path=ffprobe_path)
    except Exception as exc:
        return False, None, f"FFprobe validation failed: {exc}"

    if not meta.codec_name or "264" not in meta.codec_name.lower():
        return False, meta, f"Unexpected codec '{meta.codec_name}' (expected h264)."
    if (meta.duration_seconds or 0.0) <= 0.0:
        return False, meta, "Video duration is <= 0."
    if (meta.frame_count or 0) <= 0:
        return False, meta, "Video frame_count is <= 0."
    return True, meta, None


def _concat_mp4_segments_lossless(
    segment_paths: list[Path],
    output_path: Path,
    ffmpeg_path: str | None = None,
) -> Path:
    """Losslessly concatenate finalized H.264 segments with +faststart for browser seeking."""
    if not segment_paths:
        raise RuntimeError("No finalized video segments available to concatenate.")

    ffmpeg_bin = ffmpeg_path or settings.ffmpeg_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_suffix(".tmp.mp4")
    list_file = output_path.parent / f".{output_path.stem}_concat_list.txt"

    lines = []
    for sp in segment_paths:
        posix_p = sp.resolve().as_posix().replace("'", "'\\''")
        lines.append(f"file '{posix_p}'")
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(tmp_out),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not tmp_out.is_file() or tmp_out.stat().st_size == 0:
            raise RuntimeError(
                f"FFmpeg segment concatenation failed: {proc.stderr.strip()[:400]}"
            )
        ok, _meta, err = validate_mp4_with_ffprobe(tmp_out)
        if not ok:
            raise RuntimeError(f"Concatenated MP4 failed FFprobe validation: {err}")
        for attempt in range(4):
            try:
                os.replace(tmp_out, output_path)
                break
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.25 * (attempt + 1))
        return output_path
    finally:
        if list_file.exists():
            try:
                list_file.unlink()
            except OSError:
                pass
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass


class ProgressiveAnnotatedVideoWriter:
    """
    Bounded-memory progressive H.264 video writer that finalizes playable MP4 segments
    during detection and atomically builds the complete annotated_inference.mp4 immediately
    after detection_and_tracking completes.
    """

    def __init__(
        self,
        survey_run_id: str,
        segments_dir: Path,
        output_path: Path,
        out_w: int,
        out_h: int,
        encoder_fps: float,
        frame_repeat: int = 1,
        effective_sampling_fps: float = 2.0,
        preserves_source_duration: bool = True,
        sampling_mode: str = "fixed_fps",
        sampling_label: str = "2.0 FPS",
        model_label: str = "RT-DETR + ConvNeXt-Tiny + ConvNeXtV2-L",
        resolution_preset: str = "720p",
        segment_size_frames: int = 20,
        ffmpeg_path: str | None = None,
        ffprobe_path: str | None = None,
        is_finalized: bool = False,
        model_statuses: dict[str, Any] | None = None,
        performance_metrics: dict[str, Any] | None = None,
        overlays_path: Path | None = None,
    ) -> None:
        self.survey_run_id = survey_run_id
        self.segments_dir = Path(segments_dir)
        self.output_path = Path(output_path)
        self.partial_path = self.segments_dir / "partial_annotated_inference.mp4"
        self.manifest_path = self.segments_dir / "segments_manifest.json"
        self.meta_path = self.output_path.parent / "annotated_inference_meta.json"
        self.overlays_path = Path(overlays_path) if overlays_path is not None else (self.output_path.parent / "annotated_inference_overlays.json")

        self.out_w = int(out_w)
        self.out_h = int(out_h)
        self.encoder_fps = max(1.0, float(encoder_fps))
        self.frame_repeat = max(1, int(frame_repeat))
        self.effective_sampling_fps = float(effective_sampling_fps)
        self.preserves_source_duration = bool(preserves_source_duration)
        self.sampling_mode = sampling_mode
        self.sampling_label = sampling_label
        self.model_label = model_label
        self.resolution_preset = resolution_preset
        self.segment_size_frames = max(5, int(segment_size_frames))
        self.ffmpeg_bin = ffmpeg_path or settings.ffmpeg_path
        self.ffprobe_bin = ffprobe_path or settings.ffprobe_path
        self.is_finalized = bool(is_finalized)
        self.model_statuses = dict(model_statuses) if model_statuses else {}
        self.performance_metrics = dict(performance_metrics) if performance_metrics else {}

        self.segments_dir.mkdir(parents=True, exist_ok=True)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._current_tmp_path: Path | None = None
        self._current_seg_path: Path | None = None
        self._current_seg_index: int = 0
        self._current_seg_frames: int = 0
        self._current_start_frame: int | None = None
        self._current_end_frame: int | None = None
        self._current_start_ts: str | None = None
        self._current_end_ts: str | None = None

        self.finalized_segments: list[dict[str, Any]] = []
        self._overlay_frames: list[dict[str, Any]] = []
        self.total_frames_written: int = 0
        self.total_encoding_seconds: float = 0.0
        self.status: str = "recording"
        self.error_message: str | None = None

        self._write_manifest()

    def _start_segment(self) -> None:
        self._current_seg_index += 1
        seg_name = f"segment_{self._current_seg_index:04d}.mp4"
        self._current_seg_path = self.segments_dir / seg_name
        self._current_tmp_path = self.segments_dir / f".{seg_name}.tmp.mp4"
        self._current_seg_frames = 0
        self._current_start_frame = None
        self._current_end_frame = None
        self._current_start_ts = None
        self._current_end_ts = None

        gop = max(1, min(10, int(round(self.encoder_fps))))
        cmd = [
            self.ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{self.out_w}x{self.out_h}",
            "-r",
            f"{self.encoder_fps:.4f}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-g",
            str(gop),
            "-threads",
            "2",
            "-video_track_timescale",
            "90000",
            "-movflags",
            "+faststart",
            str(self._current_tmp_path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write_frame(
        self,
        frame_bgr: np.ndarray,
        detections: list[dict[str, Any]],
        global_frame_index: int,
        source_frame_index: int,
        source_clip_index: int,
        playback_timestamp: str,
        pts_ms: float,
        active_tracks_count: int | None = None,
        is_interpolated_overlay: bool = False,
        track_to_asset: dict[int, dict[str, Any]] | None = None,
    ) -> None:
        """Render and write a single annotated frame into the active progressive MP4 segment."""
        t0 = time.perf_counter()
        resolved_items: list[dict[str, Any]] = []
        annotated = render_annotated_frame(
            frame_bgr=frame_bgr,
            detections=detections,
            out_w=self.out_w,
            out_h=self.out_h,
            global_frame_index=global_frame_index,
            source_frame_index=source_frame_index,
            source_clip_index=source_clip_index,
            playback_timestamp=playback_timestamp,
            pts_ms=pts_ms,
            model_label=self.model_label,
            sampling_label=self.sampling_label,
            is_interpolated_overlay=is_interpolated_overlay,
            track_to_asset=track_to_asset,
            active_tracks_count=active_tracks_count,
            is_finalized=self.is_finalized,
            resolved_out=resolved_items,
        )
        raw_bytes = np.ascontiguousarray(annotated, dtype=np.uint8).tobytes()

        with self._lock:
            if self._proc is None:
                self._start_segment()

            if self._current_start_frame is None:
                self._current_start_frame = global_frame_index
                self._current_start_ts = playback_timestamp
            self._current_end_frame = global_frame_index
            self._current_end_ts = playback_timestamp

            assert self._proc is not None and self._proc.stdin is not None
            try:
                for _ in range(self.frame_repeat):
                    self._proc.stdin.write(raw_bytes)
                self._proc.stdin.flush()
            except BrokenPipeError as exc:
                err_txt = ""
                if self._proc.stderr:
                    err_txt = self._proc.stderr.read().decode("utf-8", errors="replace")[:300]
                self.error_message = f"FFmpeg stdin pipe broken: {err_txt or exc}"
                self._cleanup_current_tmp()
                raise RuntimeError(self.error_message) from exc

            frame_slot_sec = float(self.frame_repeat) / max(1.0, float(self.encoder_fps))
            vid_start_s = round(self.total_frames_written * frame_slot_sec, 4)
            vid_end_s = round((self.total_frames_written + 1) * frame_slot_sec, 4)
            self._overlay_frames.append({
                "sampled_index": self.total_frames_written,
                "global_frame_index": int(global_frame_index),
                "source_frame_index": int(source_frame_index),
                "source_clip_index": int(source_clip_index),
                "playback_timestamp": playback_timestamp,
                "pts_ms": round(float(pts_ms), 2),
                "video_start_seconds": vid_start_s,
                "video_end_seconds": vid_end_s,
                "is_interpolated_overlay": bool(is_interpolated_overlay),
                "detections": resolved_items,
            })

            self._current_seg_frames += 1
            self.total_frames_written += 1

            should_flush = self._current_seg_frames >= self.segment_size_frames

        if should_flush:
            self.flush_segment()

        self.total_encoding_seconds += time.perf_counter() - t0

    def _cleanup_current_tmp(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.kill()
                proc.wait(timeout=3)
            except Exception:
                pass
        if self._current_tmp_path and self._current_tmp_path.exists():
            try:
                self._current_tmp_path.unlink()
            except OSError:
                pass
        self._current_tmp_path = None
        self._current_seg_path = None
        self._current_seg_frames = 0

    def flush_segment(self) -> dict[str, Any] | None:
        """Close the active FFmpeg segment process, validate the MP4 segment, and publish it."""
        with self._lock:
            proc = self._proc
            tmp_path = self._current_tmp_path
            seg_path = self._current_seg_path
            seg_idx = self._current_seg_index
            seg_frames = self._current_seg_frames
            start_f = self._current_start_frame
            end_f = self._current_end_frame
            start_ts = self._current_start_ts
            end_ts = self._current_end_ts

            self._proc = None
            self._current_tmp_path = None
            self._current_seg_path = None
            self._current_seg_frames = 0

        if proc is None or tmp_path is None or seg_path is None:
            return None

        if seg_frames <= 0:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            return None

        stderr_txt = ""
        try:
            if proc.stdin:
                proc.stdin.close()
            rc = proc.wait(timeout=30)
            if proc.stderr:
                stderr_txt = proc.stderr.read().decode("utf-8", errors="replace").strip()
        except Exception as exc:
            self.error_message = f"Failed waiting for FFmpeg segment close: {exc}"
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise RuntimeError(self.error_message) from exc

        if rc != 0 or not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            self.error_message = f"Segment {seg_idx} encoding failed (rc={rc}): {stderr_txt[:300]}"
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise RuntimeError(self.error_message)

        ok, meta, err = validate_mp4_with_ffprobe(tmp_path, ffprobe_path=self.ffprobe_bin)
        if not ok:
            self.error_message = f"Segment {seg_idx} failed FFprobe validation: {err}"
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(self.error_message)

        os.replace(tmp_path, seg_path)
        seg_info = {
            "segment_index": seg_idx,
            "filename": seg_path.name,
            "file_path": str(seg_path),
            "sampled_frames": seg_frames,
            "encoded_frames": meta.frame_count if meta else seg_frames * self.frame_repeat,
            "duration_seconds": round(float(meta.duration_seconds or 0.0), 3) if meta else 0.0,
            "size_bytes": seg_path.stat().st_size,
            "start_frame": start_f,
            "end_frame": end_f,
            "start_timestamp": start_ts,
            "end_timestamp": end_ts,
            "status": "finalized",
        }
        self.finalized_segments.append(seg_info)
        self._write_manifest()
        return seg_info

    def build_partial_video(self) -> Path | None:
        """Build or refresh partial_annotated_inference.mp4 from all finalized segments via lossless copy."""
        seg_paths = [
            Path(s["file_path"])
            for s in self.finalized_segments
            if Path(s["file_path"]).is_file()
        ]
        if not seg_paths:
            return None
        _concat_mp4_segments_lossless(seg_paths, self.partial_path, ffmpeg_path=self.ffmpeg_bin)
        return self.partial_path

    def cancel_and_preserve(self) -> dict[str, Any]:
        """Safely flush any already-piped frames and preserve all finalized segments on cancellation."""
        try:
            self.flush_segment()
        except Exception as exc:
            logger.warning("Cleanup of active segment on cancel: %s", exc)
            self._cleanup_current_tmp()

        self.status = "partial_cancelled" if self.finalized_segments else "cancelled"
        partial_file = None
        if self.finalized_segments:
            try:
                partial_file = self.build_partial_video()
            except Exception as exc:
                logger.warning("Could not assemble partial video on cancel: %s", exc)
        self._write_manifest()
        return {
            "status": self.status,
            "finalized_segments_count": len(self.finalized_segments),
            "partial_video_path": str(partial_file) if partial_file else None,
            "sampled_frames_written": self.total_frames_written,
        }

    def finalize(
        self,
        *,
        write_meta: bool = True,
        performance_metrics: dict[str, Any] | None = None,
        model_statuses: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Flush final segment, concatenate safely via staging file, and FFprobe-verify without risking prior valid exports."""
        t0 = time.perf_counter()
        self.flush_segment()

        if performance_metrics is not None:
            self.performance_metrics = dict(performance_metrics)
        if model_statuses is not None:
            self.model_statuses = dict(model_statuses)

        seg_paths = [
            Path(s["file_path"])
            for s in self.finalized_segments
            if Path(s["file_path"]).is_file()
        ]
        if not seg_paths:
            self.status = "failed"
            self.error_message = "No annotated video segments were finalized."
            self._write_manifest()
            raise RuntimeError(self.error_message)

        staged_output = self.output_path.with_name(f".{self.output_path.stem}.staging.mp4")
        staged_output.unlink(missing_ok=True)
        try:
            _concat_mp4_segments_lossless(seg_paths, staged_output, ffmpeg_path=self.ffmpeg_bin)
            ok, meta, err = validate_mp4_with_ffprobe(staged_output, ffprobe_path=self.ffprobe_bin)
            if not ok or meta is None:
                self.status = "failed"
                self.error_message = f"Final annotated video invalid: {err}"
                staged_output.unlink(missing_ok=True)
                self._write_manifest()
                raise RuntimeError(self.error_message)
            os.replace(staged_output, self.output_path)
        except Exception:
            staged_output.unlink(missing_ok=True)
            raise

        self.total_encoding_seconds += time.perf_counter() - t0
        self.status = "completed"
        overlays_payload = {
            "survey_run_id": self.survey_run_id,
            "is_finalized": self.is_finalized,
            "width": self.out_w,
            "height": self.out_h,
            "encoder_fps": self.encoder_fps,
            "preserves_source_duration": self.preserves_source_duration,
            "duration_seconds": round(float(meta.duration_seconds or 0.0), 3),
            "category_color_legend": CATEGORY_COLOR_LEGEND,
            "model_statuses": self.model_statuses,
            "frames": self._overlay_frames,
        }
        tmp_ov = self.overlays_path.with_suffix(".json.tmp")
        tmp_ov.write_text(json.dumps(overlays_payload), encoding="utf-8")
        os.replace(tmp_ov, self.overlays_path)

        perf_block = dict(self.performance_metrics)
        perf_block["rendering_seconds"] = round(self.total_encoding_seconds, 4)

        metadata = {
            "survey_run_id": self.survey_run_id,
            "status": "completed",
            "is_finalized": self.is_finalized,
            "stage": "finalized" if self.is_finalized else "live_preliminary",
            "file_path": str(self.output_path),
            "file_size_bytes": self.output_path.stat().st_size,
            "duration_seconds": round(float(meta.duration_seconds or 0.0), 3),
            "encoded_frame_count": int(meta.frame_count or 0),
            "sampled_frame_count": self.total_frames_written,
            "codec_name": meta.codec_name,
            "pixel_format": meta.pixel_format,
            "resolution": f"{meta.width}x{meta.height}",
            "resolution_preset": self.resolution_preset,
            "output_mode": "sampled_inference",
            "sampling_mode": self.sampling_mode,
            "sampling_label": self.sampling_label,
            "effective_sampling_fps": self.effective_sampling_fps,
            "encoder_fps": self.encoder_fps,
            "preserves_source_duration": self.preserves_source_duration,
            "model_label": self.model_label,
            "model_statuses": self.model_statuses,
            "category_color_legend": CATEGORY_COLOR_LEGEND,
            "overlays_path": str(self.overlays_path),
            "performance_metrics": perf_block,
            "segments_count": len(self.finalized_segments),
            "encoding_overhead_seconds": round(self.total_encoding_seconds, 4),
            "note": (
                "Finalized multi-model annotated video using authoritative track-to-asset predictions over cached detections."
                if self.is_finalized
                else "Live preliminary sampled-inference video; final asset IDs and multi-observation consensus apply after classification."
            ),
        }
        if write_meta:
            tmp_meta = self.meta_path.with_suffix(".json.tmp")
            tmp_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            os.replace(tmp_meta, self.meta_path)
        self._write_manifest()
        return metadata

    def _write_manifest(self) -> None:
        payload = {
            "survey_run_id": self.survey_run_id,
            "status": self.status,
            "is_finalized": self.is_finalized,
            "output_mode": "sampled_inference",
            "sampling_mode": self.sampling_mode,
            "sampling_label": self.sampling_label,
            "effective_sampling_fps": self.effective_sampling_fps,
            "encoder_fps": self.encoder_fps,
            "preserves_source_duration": self.preserves_source_duration,
            "resolution": f"{self.out_w}x{self.out_h}",
            "resolution_preset": self.resolution_preset,
            "model_label": self.model_label,
            "model_statuses": self.model_statuses,
            "total_frames_written": self.total_frames_written,
            "finalized_segments_count": len(self.finalized_segments),
            "total_duration_seconds": round(
                sum(float(s.get("duration_seconds") or 0.0) for s in self.finalized_segments), 3
            ),
            "partial_video_available": self.partial_path.is_file() and self.partial_path.stat().st_size > 0,
            "final_video_available": self.output_path.is_file() and self.output_path.stat().st_size > 0,
            "error_message": self.error_message,
            "segments": self.finalized_segments,
        }
        tmp_manifest = self.manifest_path.with_suffix(".json.tmp")
        tmp_manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_manifest, self.manifest_path)


def inspect_survey_reconstruction_readiness(
    survey_run_id: str,
    processed_root: Path | None = None,
    outputs_root: Path | None = None,
) -> dict[str, Any]:
    """
    Inspect whether an existing survey has sufficient persisted detections, timestamps,
    and source/merged frames to reconstruct annotated_inference.mp4 without rerunning detection.
    """
    proc_dir = (processed_root or settings.processed_data_dir) / survey_run_id
    out_dir = (outputs_root or settings.output_dir) / survey_run_id
    det_dir = proc_dir / "detections"
    sessions_dir = proc_dir / "sessions"
    sm_path = proc_dir / "manifests" / "session_manifest.json"
    rep_path = out_dir / "processing_report.json"

    det_files = sorted(det_dir.glob("*_detections.jsonl")) if det_dir.is_dir() else []
    sampled_files = sorted(det_dir.glob("*_sampled_frames.jsonl")) if det_dir.is_dir() else []
    ev_dirs = sorted(det_dir.glob("*_evidence")) if det_dir.is_dir() else []
    ev_count = sum(len(list(d.glob("*.jpg"))) for d in ev_dirs if d.is_dir())

    if not det_files:
        return {
            "can_reconstruct": False,
            "mode": "unavailable",
            "reason": "No persisted detection JSONL records found for this survey run.",
            "detections_count": 0,
            "evidence_frames_count": ev_count,
        }

    det_count = 0
    for df in det_files:
        with df.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    det_count += 1

    # Check if merged video or source clips + frame_mapping exist
    has_video_sources = False
    missing_sources: list[str] = []
    if sm_path.is_file():
        sm = json.loads(sm_path.read_text(encoding="utf-8"))
        for sess in sm.get("sessions") or []:
            sid = sess["session_id"]
            merged = sessions_dir / sid / "video" / "merged_video.mp4"
            fmap = sessions_dir / sid / "synchronization" / "frame_mapping.jsonl"
            if merged.is_file():
                has_video_sources = True
            elif fmap.is_file():
                clips = sess.get("clips") or []
                if clips and all(Path(c["video_path"]).is_file() for c in clips):
                    has_video_sources = True
                else:
                    missing_sources.append(sid)
            else:
                missing_sources.append(sid)

    if has_video_sources and not missing_sources:
        return {
            "can_reconstruct": True,
            "mode": "full_sampled_reconstruction",
            "reason": (
                "Full sampled-frame reconstruction available from persisted detections, "
                "frame synchronization mapping, and video frames without repeating inference."
            ),
            "detections_count": det_count,
            "has_sampled_manifest": bool(sampled_files),
            "has_processing_report": rep_path.is_file(),
            "evidence_frames_count": ev_count,
        }

    return {
        "can_reconstruct": False,
        "mode": "insufficient_frames",
        "reason": (
            f"Retained evidence is incomplete: original/merged video frames unavailable for session(s) {missing_sources}; "
            f"only {ev_count} detection-positive evidence frame JPEGs exist (non-detection sampled frames were not retained)."
        ),
        "detections_count": det_count,
        "evidence_frames_count": ev_count,
    }


def _estimate_sampled_fps_from_timestamps(
    timestamps_ms: list[float],
    sessions_count: int = 1,
) -> float | None:
    """Estimate actual sampling rate (FPS) from chronologically ordered sampled timestamps."""
    if len(timestamps_ms) < 2:
        return None
    # Sum positive forward deltas within continuous streams; treat negative/large gaps as session splits
    positive_deltas: list[float] = []
    for i in range(1, len(timestamps_ms)):
        dt = float(timestamps_ms[i]) - float(timestamps_ms[i - 1])
        if 0.0 < dt <= 60_000.0:
            positive_deltas.append(dt)
    if not positive_deltas:
        return None
    total_span_s = sum(positive_deltas) / 1000.0
    if total_span_s <= 0.1:
        return None
    return round(len(positive_deltas) / total_span_s, 4)


def reconstruct_annotated_video_from_artifacts(
    survey_run_id: str,
    track_to_asset: dict[int, dict[str, Any]] | None = None,
    resolution_preset: str = "720p",
    timing_mode: str = "source_duration",
    processed_root: Path | None = None,
    outputs_root: Path | None = None,
    sample_interval_fallback: int = 1,
    segment_size_frames: int | None = None,
    sampling_mode: str | None = None,
    target_sampling_fps: float | None = None,
    sample_interval: int | None = None,
    is_finalized: bool = True,
    model_statuses: dict[str, Any] | None = None,
    performance_metrics: dict[str, Any] | None = None,
    cancel_check: Any = None,
) -> dict[str, Any]:
    """
    Reconstruct annotated_inference.mp4 from existing persisted detections, tracks,
    frame_mapping, and source/merged video without repeating model inference.
    """
    readiness = inspect_survey_reconstruction_readiness(
        survey_run_id, processed_root=processed_root, outputs_root=outputs_root
    )
    if not readiness.get("can_reconstruct"):
        raise RuntimeError(readiness.get("reason") or "Insufficient artifacts to reconstruct video.")

    proc_dir = (processed_root or settings.processed_data_dir) / survey_run_id
    out_dir = (outputs_root or settings.output_dir) / survey_run_id
    det_dir = proc_dir / "detections"
    sessions_dir = proc_dir / "sessions"
    sm = json.loads((proc_dir / "manifests" / "session_manifest.json").read_text(encoding="utf-8"))

    rep_data: dict[str, Any] = {}
    rep_path = out_dir / "processing_report.json"
    if rep_path.is_file():
        rep_data = json.loads(rep_path.read_text(encoding="utf-8"))

    eff_cfg = rep_data.get("effective_config") or {}
    eff_sample_interval = int(
        sample_interval
        if sample_interval is not None
        else (rep_data.get("sample_interval") or eff_cfg.get("sample_interval") or sample_interval_fallback or 1)
    )
    eff_sampling_mode = str(sampling_mode or eff_cfg.get("sampling_mode") or "legacy_interval")
    eff_target_fps = (
        target_sampling_fps
        if target_sampling_fps is not None
        else eff_cfg.get("target_sampling_fps")
    )
    imgsz = eff_cfg.get("detection_image_size") or 1280

    # Determine output dims from first session clip
    first_sess = (sm.get("sessions") or [{}])[0]
    first_clip = (first_sess.get("clips") or [{}])[0]
    res_str = str(first_clip.get("resolution") or "1920x1080")
    try:
        orig_w, orig_h = [int(x) for x in res_str.lower().split("x", 1)]
    except Exception:
        orig_w, orig_h = 1920, 1080

    from backend.app.engines.video.frame_processor import (
        compute_sampled_indices_from_timestamps,
        resolve_session_source_fps,
    )

    # Collect per-session detection records, frame mappings, and sampled indices up front
    # so actual sampled timestamp spacing can verify/repair playback speed before encoding.
    session_plans: list[dict[str, Any]] = []
    all_sampled_timestamps_ms: list[float] = []
    for sess in sm.get("sessions") or []:
        sid = sess["session_id"]
        det_file = det_dir / f"{sid}_detections.jsonl"
        dets_by_frame: dict[int, list[dict[str, Any]]] = {}
        if det_file.is_file():
            with det_file.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        rec = json.loads(line)
                        fi = int(rec["frame_index"])
                        dets_by_frame.setdefault(fi, []).append(rec)

        fmap_path = sessions_dir / sid / "synchronization" / "frame_mapping.jsonl"
        fmap_records = [
            json.loads(line)
            for line in fmap_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        fmap_by_idx = {int(r["global_frame_index"]): r for r in fmap_records}

        sampled_file = det_dir / f"{sid}_sampled_frames.jsonl"
        if sampled_file.is_file():
            sampled_entries = [
                json.loads(line)
                for line in sampled_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            sampled_indices = [int(e["global_frame_index"]) for e in sampled_entries]
            for e in sampled_entries:
                ts_val = e.get("timestamp_ms")
                if ts_val is None:
                    frec = fmap_by_idx.get(int(e["global_frame_index"]))
                    ts_val = frec.get("global_pts_ms") if frec else None
                if ts_val is not None:
                    all_sampled_timestamps_ms.append(float(ts_val))
        else:
            sampled_set_init = set(
                compute_sampled_indices_from_timestamps(
                    fmap_records,
                    target_sampling_fps=float(eff_target_fps) if eff_target_fps is not None else None,
                    sampling_mode=eff_sampling_mode,
                    sample_interval=eff_sample_interval,
                )
            )
            sampled_set_init.update(dets_by_frame.keys())
            sampled_indices = sorted(sampled_set_init)
            for gi in sampled_indices:
                frec = fmap_by_idx.get(gi)
                if frec and frec.get("global_pts_ms") is not None:
                    all_sampled_timestamps_ms.append(float(frec["global_pts_ms"]))

        session_plans.append(
            {
                "sess": sess,
                "sid": sid,
                "dets_by_frame": dets_by_frame,
                "fmap_records": fmap_records,
                "fmap_by_idx": fmap_by_idx,
                "sampled_set": set(sampled_indices),
            }
        )

    source_fps = resolve_session_source_fps(first_sess)
    timing = resolve_playback_timing(
        sampling_mode=eff_sampling_mode,
        target_sampling_fps=float(eff_target_fps) if eff_target_fps is not None else None,
        sample_interval=eff_sample_interval,
        source_fps=source_fps,
        timing_mode=timing_mode,
    )

    measured_fps = _estimate_sampled_fps_from_timestamps(
        all_sampled_timestamps_ms, sessions_count=max(1, len(session_plans))
    )
    resolved_sampling_label = (
        f"{eff_target_fps} FPS" if eff_target_fps else (f"1/{eff_sample_interval} frames")
    )
    if (
        (timing_mode or "source_duration").lower() != "accelerated"
        and measured_fps is not None
        and measured_fps > 0.05
    ):
        cfg_fps = float(timing["effective_sampling_fps"] or 0.0)
        # Detect missing/stale metadata fallback (e.g. legacy_interval 1/1 @ 59.94 FPS when actually sampled at 2 FPS)
        # or adaptive/recovery frame additions where constant target FPS would skew real-time duration.
        ratio_off = abs(cfg_fps - measured_fps) / max(0.05, measured_fps)
        if ratio_off > 0.20:
            timing = resolve_playback_timing(
                sampling_mode="fixed_fps",
                target_sampling_fps=measured_fps,
                sample_interval=eff_sample_interval,
                source_fps=source_fps,
                timing_mode=timing_mode,
            )
            eff_sampling_mode = eff_sampling_mode if eff_target_fps else "measured_timestamp_fps"
            resolved_sampling_label = f"{measured_fps:.2f} FPS (timestamp-matched)"

    out_w, out_h = resolve_output_dimensions(orig_w, orig_h, resolution_preset)

    final_seg_dir = proc_dir / "annotated_segments"
    seg_staging_dir = proc_dir / "annotated_segments_staging"
    if seg_staging_dir.exists():
        shutil.rmtree(seg_staging_dir, ignore_errors=True)
    seg_staging_dir.mkdir(parents=True, exist_ok=True)

    seg_frames = int(
        segment_size_frames
        if segment_size_frames is not None
        else (eff_cfg.get("annotated_video_segment_frames") or 20)
    )
    eff_model_statuses = dict(model_statuses or rep_data.get("model_statuses") or {})
    writer = ProgressiveAnnotatedVideoWriter(
        survey_run_id=survey_run_id,
        segments_dir=seg_staging_dir,
        output_path=out_dir / "annotated_inference.mp4",
        out_w=out_w,
        out_h=out_h,
        encoder_fps=timing["encoder_fps"],
        frame_repeat=timing["frame_repeat"],
        effective_sampling_fps=timing["effective_sampling_fps"],
        preserves_source_duration=timing["preserves_source_duration"],
        sampling_mode=eff_sampling_mode,
        sampling_label=resolved_sampling_label,
        model_label=(
            f"RT-DETR (@ {imgsz}px) + ConvNeXt-Tiny + ConvNeXtV2-L"
            if is_finalized
            else f"RT-DETR-X (@ {imgsz}px, Reconstructed)"
        ),
        resolution_preset=resolution_preset,
        segment_size_frames=seg_frames,
        is_finalized=is_finalized,
        model_statuses=eff_model_statuses,
        performance_metrics=performance_metrics,
    )

    try:
        for plan in session_plans:
            if cancel_check is not None and cancel_check():
                raise InterruptedError("Final annotated video rendering cancelled.")
            sess = plan["sess"]
            sid = plan["sid"]
            dets_by_frame = plan["dets_by_frame"]
            fmap_records = plan["fmap_records"]
            fmap_by_idx = plan["fmap_by_idx"]
            sampled_set = plan["sampled_set"]

            def _seek_and_read(cap_obj: cv2.VideoCapture, cur_pos: int, target_pos: int) -> tuple[np.ndarray | None, int]:
                if target_pos > cur_pos + 15:
                    cap_obj.set(cv2.CAP_PROP_POS_FRAMES, float(target_pos))
                    cur_pos = target_pos
                while cur_pos < target_pos:
                    if not cap_obj.grab():
                        return None, cur_pos
                    cur_pos += 1
                ok_read, frm = cap_obj.read()
                if not ok_read or frm is None:
                    return None, cur_pos
                return frm, target_pos + 1

            ev_dir = det_dir / f"{sid}_evidence"
            merged_mp4 = sessions_dir / sid / "video" / "merged_video.mp4"

            def _try_load_evidence(g_idx: int) -> np.ndarray | None:
                ev_p = ev_dir / f"frame_{g_idx:07d}.jpg"
                if ev_p.is_file():
                    img = cv2.imread(str(ev_p))
                    if img is not None and img.size > 0:
                        return img
                return None

            if merged_mp4.is_file():
                cap: cv2.VideoCapture | None = None
                try:
                    cur_idx = 0
                    for g_idx in sorted(sampled_set):
                        if cancel_check is not None and cancel_check():
                            raise InterruptedError("Final annotated video rendering cancelled.")
                        frec = fmap_by_idx.get(g_idx, {})
                        frame = _try_load_evidence(g_idx)
                        if frame is None:
                            if cap is None:
                                cap = cv2.VideoCapture(str(merged_mp4))
                            frame, cur_idx = _seek_and_read(cap, cur_idx, g_idx)
                            if frame is None:
                                break
                        writer.write_frame(
                            frame_bgr=frame,
                            detections=dets_by_frame.get(g_idx, []),
                            global_frame_index=g_idx,
                            source_frame_index=int(frec.get("source_frame_index", g_idx)),
                            source_clip_index=int(frec.get("source_clip_index", 1)),
                            playback_timestamp=str(frec.get("global_playback_timestamp", "00:00:00.000")),
                            pts_ms=float(frec.get("global_pts_ms", 0.0)),
                            track_to_asset=track_to_asset,
                        )
                finally:
                    if cap is not None:
                        cap.release()
            else:
                # Read chronologically from evidence frames or source clips
                by_clip: dict[str, list[dict]] = {}
                for r in fmap_records:
                    if int(r["global_frame_index"]) in sampled_set:
                        by_clip.setdefault(str(Path(r["source_video"]).resolve()), []).append(r)
                for clip in sess.get("clips") or []:
                    vp = str(Path(clip["video_path"]).resolve())
                    clip_targets = {int(r["source_frame_index"]): r for r in by_clip.get(vp, [])}
                    if not clip_targets:
                        continue
                    cap = None
                    try:
                        cur_sf = 0
                        for sf in sorted(clip_targets.keys()):
                            if cancel_check is not None and cancel_check():
                                raise InterruptedError("Final annotated video rendering cancelled.")
                            frec = clip_targets[sf]
                            g_idx = int(frec["global_frame_index"])
                            frame = _try_load_evidence(g_idx)
                            if frame is None:
                                if cap is None:
                                    cap = cv2.VideoCapture(vp)
                                frame, cur_sf = _seek_and_read(cap, cur_sf, sf)
                                if frame is None:
                                    break
                            writer.write_frame(
                                frame_bgr=frame,
                                detections=dets_by_frame.get(g_idx, []),
                                global_frame_index=g_idx,
                                source_frame_index=sf,
                                source_clip_index=int(frec.get("source_clip_index", 1)),
                                playback_timestamp=str(frec.get("global_playback_timestamp", "00:00:00.000")),
                                pts_ms=float(frec.get("global_pts_ms", 0.0)),
                                track_to_asset=track_to_asset,
                            )
                    finally:
                        if cap is not None:
                            cap.release()

        meta = writer.finalize(performance_metrics=performance_metrics, model_statuses=eff_model_statuses)
        # Swap staging segments into final_seg_dir only after FFprobe validation succeeds
        if final_seg_dir.exists():
            shutil.rmtree(final_seg_dir, ignore_errors=True)
        shutil.move(str(seg_staging_dir), str(final_seg_dir))
        # Update segment file_path references inside segments_manifest.json to final_seg_dir
        manifest_in_final = final_seg_dir / "segments_manifest.json"
        if manifest_in_final.is_file():
            try:
                man = json.loads(manifest_in_final.read_text(encoding="utf-8"))
                for seg in man.get("segments") or []:
                    if seg.get("file_name"):
                        seg["file_path"] = str(final_seg_dir / seg["file_name"])
                tmp_m = manifest_in_final.with_suffix(".json.tmp")
                tmp_m.write_text(json.dumps(man, indent=2), encoding="utf-8")
                os.replace(tmp_m, manifest_in_final)
            except Exception:
                pass
        return meta
    except Exception:
        writer._cleanup_current_tmp()
        if seg_staging_dir.exists():
            shutil.rmtree(seg_staging_dir, ignore_errors=True)
        raise
