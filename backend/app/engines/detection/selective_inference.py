"""Selective high-resolution full-frame inference, SAHI-style overlapping tiling, and safe same-frame reconciliation."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from backend.app.core.config import settings
from backend.app.engines.detection.pole_detector import compute_iou, diagnose_and_clip_bbox


def resolve_secondary_inference_config(
    *,
    detector_capabilities: dict[str, Any],
    source_width: int = 1920,
    source_height: int = 1080,
    primary_imgsz: int = 1280,
    high_res_recovery_enabled: bool | None = None,
    secondary_high_res_imgsz: int | None = None,
    tiled_inference_enabled: bool | None = None,
    tile_width: int | None = None,
    tile_height: int | None = None,
    tile_overlap_x: float | None = None,
    tile_overlap_y: float | None = None,
    secondary_max_frames: int | None = None,
    secondary_max_model_calls: int | None = None,
    secondary_max_tiles_per_frame: int | None = None,
    tile_confidence_threshold: float | None = None,
    acceptance_confidence_threshold: float | None = None,
    exploration_budget_ratio: float | None = None,
    low_conf_threshold: float | None = None,
    small_bbox_area_ratio: float | None = None,
    empty_interval_seconds: float | None = None,
) -> dict[str, Any]:
    """Resolve and validate Phase 3C high-res & tiled inference config against model capabilities and frame dims."""
    eff_high_res = (
        bool(high_res_recovery_enabled)
        if high_res_recovery_enabled is not None
        else bool(settings.high_res_recovery_enabled)
    )
    eff_tiled = (
        bool(tiled_inference_enabled)
        if tiled_inference_enabled is not None
        else bool(settings.tiled_inference_enabled)
    )
    eff_hr_imgsz = (
        int(secondary_high_res_imgsz)
        if secondary_high_res_imgsz is not None
        else int(settings.secondary_high_res_imgsz or max(primary_imgsz, 1280))
    )
    eff_tw = int(tile_width) if tile_width is not None else int(settings.tile_width)
    eff_th = int(tile_height) if tile_height is not None else int(settings.tile_height)
    eff_ovx = float(tile_overlap_x) if tile_overlap_x is not None else float(settings.tile_overlap_x)
    eff_ovy = float(tile_overlap_y) if tile_overlap_y is not None else float(settings.tile_overlap_y)
    eff_max_frames = (
        int(secondary_max_frames)
        if secondary_max_frames is not None
        else int(settings.secondary_max_frames)
    )
    eff_max_calls = (
        int(secondary_max_model_calls)
        if secondary_max_model_calls is not None
        else int(settings.secondary_max_model_calls)
    )
    eff_max_tiles = (
        int(secondary_max_tiles_per_frame)
        if secondary_max_tiles_per_frame is not None
        else int(settings.secondary_max_tiles_per_frame)
    )
    eff_accept_conf = (
        float(acceptance_confidence_threshold)
        if acceptance_confidence_threshold is not None
        else float(settings.detection_confidence_threshold)
    )
    eff_tile_conf = (
        float(tile_confidence_threshold)
        if tile_confidence_threshold is not None
        else (
            float(settings.tile_confidence_threshold)
            if settings.tile_confidence_threshold is not None
            else eff_accept_conf
        )
    )
    eff_explore_ratio = (
        float(exploration_budget_ratio)
        if exploration_budget_ratio is not None
        else float(settings.secondary_exploration_budget_ratio)
    )
    eff_low_conf = (
        float(low_conf_threshold)
        if low_conf_threshold is not None
        else float(settings.secondary_low_conf_threshold)
    )
    eff_small_area = (
        float(small_bbox_area_ratio)
        if small_bbox_area_ratio is not None
        else float(settings.secondary_small_bbox_area_ratio)
    )
    eff_empty_s = (
        float(empty_interval_seconds)
        if empty_interval_seconds is not None
        else float(settings.secondary_empty_interval_seconds)
    )

    # Hard parameter bounds validation
    if eff_hr_imgsz < 128 or eff_hr_imgsz > 4096:
        raise ValueError(f"secondary_high_res_imgsz must be within [128, 4096], got {eff_hr_imgsz}")
    if eff_tw < 64 or eff_th < 64:
        raise ValueError(f"tile_width and tile_height must be >= 64, got {eff_tw}x{eff_th}")
    if not (0.0 <= eff_ovx < 1.0) or not (0.0 <= eff_ovy < 1.0):
        raise ValueError(f"tile_overlap_x and tile_overlap_y must be in [0.0, 1.0), got ({eff_ovx}, {eff_ovy})")
    if eff_max_frames < 0:
        raise ValueError(f"secondary_max_frames must be >= 0, got {eff_max_frames}")
    if eff_max_calls < 0:
        raise ValueError(f"secondary_max_model_calls must be >= 0, got {eff_max_calls}")
    if eff_max_tiles < 1:
        raise ValueError(f"secondary_max_tiles_per_frame must be >= 1, got {eff_max_tiles}")
    if not (0.0 <= eff_tile_conf <= 1.0):
        raise ValueError(f"tile_confidence_threshold must be within [0.0, 1.0], got {eff_tile_conf}")
    if not (0.0 <= eff_explore_ratio <= 1.0):
        raise ValueError(f"secondary_exploration_budget_ratio must be within [0.0, 1.0], got {eff_explore_ratio}")
    if not (0.0 <= eff_low_conf <= 1.0):
        raise ValueError(f"secondary_low_conf_threshold must be within [0.0, 1.0], got {eff_low_conf}")
    if eff_small_area <= 0.0 or eff_small_area > 0.5:
        raise ValueError(f"secondary_small_bbox_area_ratio must be in (0.0, 0.5], got {eff_small_area}")

    unsupported_options: list[dict[str, Any]] = []
    warnings: list[str] = []

    src_w = max(1, int(source_width or 1920))
    src_h = max(1, int(source_height or 1080))
    supports_imgsz = bool(detector_capabilities.get("supports_imgsz", False))
    allowed_imgsz_values = detector_capabilities.get("supported_imgsz_values")
    min_imgsz = detector_capabilities.get("min_imgsz")
    max_imgsz = detector_capabilities.get("max_imgsz")

    if eff_high_res:
        res_unsupported_reason: str | None = None
        if not supports_imgsz:
            res_unsupported_reason = "Active detector adapter does not accept dynamic secondary imgsz."
        elif allowed_imgsz_values is not None and eff_hr_imgsz not in set(allowed_imgsz_values):
            res_unsupported_reason = (
                f"secondary_high_res_imgsz={eff_hr_imgsz} is not in adapter supported_imgsz_values={allowed_imgsz_values}."
            )
        elif min_imgsz is not None and eff_hr_imgsz < int(min_imgsz):
            res_unsupported_reason = f"secondary_high_res_imgsz={eff_hr_imgsz} is below adapter min_imgsz={min_imgsz}."
        elif max_imgsz is not None and eff_hr_imgsz > int(max_imgsz):
            res_unsupported_reason = f"secondary_high_res_imgsz={eff_hr_imgsz} exceeds adapter max_imgsz={max_imgsz}."

        if res_unsupported_reason is not None:
            unsupported_options.append(
                {
                    "option": "secondary_high_res_imgsz",
                    "requested_value": eff_hr_imgsz,
                    "reason": res_unsupported_reason,
                }
            )
            warnings.append(f"High-resolution recovery disabled: {res_unsupported_reason}")
            eff_high_res = False
        else:
            if eff_hr_imgsz <= primary_imgsz:
                warnings.append(
                    f"secondary_high_res_imgsz ({eff_hr_imgsz}) is <= primary imgsz ({primary_imgsz}); "
                    "higher-resolution pass will not increase effective resolution over primary."
                )
            if eff_hr_imgsz > max(src_w, src_h):
                warnings.append(
                    f"secondary_high_res_imgsz ({eff_hr_imgsz}) exceeds source frame dimension ({src_w}x{src_h}); "
                    "upscaling beyond native pixels cannot recover additional physical detail."
                )

    if eff_tiled:
        if eff_tw > src_w or eff_th > src_h:
            warnings.append(
                f"Configured tile size ({eff_tw}x{eff_th}) exceeds source frame ({src_w}x{src_h}); "
                "tiles will clamp to source dimensions without upscaling."
            )

    return {
        "enabled": eff_high_res or eff_tiled,
        "high_res_recovery_enabled": eff_high_res,
        "secondary_high_res_imgsz": eff_hr_imgsz,
        "tiled_inference_enabled": eff_tiled,
        "tile_width": eff_tw,
        "tile_height": eff_th,
        "tile_overlap_x": round(eff_ovx, 4),
        "tile_overlap_y": round(eff_ovy, 4),
        "secondary_max_frames": eff_max_frames,
        "secondary_max_model_calls": eff_max_calls,
        "secondary_max_tiles_per_frame": eff_max_tiles,
        "tile_confidence_threshold": round(eff_tile_conf, 4),
        "exploration_budget_ratio": round(eff_explore_ratio, 4),
        "low_conf_threshold": round(eff_low_conf, 4),
        "small_bbox_area_ratio": round(eff_small_area, 6),
        "empty_interval_seconds": round(eff_empty_s, 3),
        "source_width": src_w,
        "source_height": src_h,
        "experimental_settings_note": (
            "Secondary resolution (e.g. 960/1280) and tile geometry (e.g. 1280px with 20% overlap) "
            "are experimental configuration defaults pending annotated field accuracy benchmarking."
        ),
        "unsupported_options": unsupported_options,
        "warnings": warnings,
    }


def _axis_starts(total_len: int, tile_len: int, overlap: float) -> list[int]:
    """Compute sorted tile start coordinates covering [0, total_len) completely without missing border pixels."""
    if total_len <= tile_len:
        return [0]
    step = max(1, int(math.floor(tile_len * (1.0 - overlap))))
    starts: list[int] = []
    pos = 0
    while pos + tile_len < total_len:
        starts.append(pos)
        pos += step
    last_start = max(0, total_len - tile_len)
    if not starts or starts[-1] != last_start:
        starts.append(last_start)
    return starts


def generate_tile_grid(
    frame_width: int,
    frame_height: int,
    tile_width: int = 1280,
    tile_height: int = 1280,
    overlap_x: float = 0.20,
    overlap_y: float = 0.20,
) -> list[dict[str, Any]]:
    """
    Generate a deterministic overlapping tile grid over `(frame_width, frame_height)`.

    Frames smaller than the configured tile dimensions yield a single full-coverage tile
    without upscaling or padding. Edge tiles clamp cleanly to frame boundaries.
    """
    w = max(1, int(frame_width))
    h = max(1, int(frame_height))
    eff_tw = min(w, max(1, int(tile_width)))
    eff_th = min(h, max(1, int(tile_height)))

    x_starts = _axis_starts(w, eff_tw, overlap_x)
    y_starts = _axis_starts(h, eff_th, overlap_y)

    tiles: list[dict[str, Any]] = []
    for r, y0 in enumerate(y_starts):
        y1 = min(h, y0 + eff_th)
        for c, x0 in enumerate(x_starts):
            x1 = min(w, x0 + eff_tw)
            tiles.append(
                {
                    "tile_id": f"tile_r{r}_c{c}",
                    "row": r,
                    "col": c,
                    "x1": int(x0),
                    "y1": int(y0),
                    "x2": int(x1),
                    "y2": int(y1),
                    "width": int(x1 - x0),
                    "height": int(y1 - y0),
                    "touches_frame_left": x0 == 0,
                    "touches_frame_top": y0 == 0,
                    "touches_frame_right": x1 == w,
                    "touches_frame_bottom": y1 == h,
                }
            )
    return tiles


def select_tiles_for_frame(
    tile_grid: list[dict[str, Any]],
    max_tiles: int | None = None,
    priority_boxes: list[list[float]] | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """
    Select tiles from `tile_grid` respecting `max_tiles`.

    Returns `(selected_tiles, complete_grid_covered)`. When `max_tiles` is unset or
    `>= len(tile_grid)`, returns the full tile grid (complete frame coverage).
    """
    if not tile_grid:
        return [], True
    if max_tiles is None or max_tiles >= len(tile_grid):
        return list(tile_grid), True

    cap = max(1, int(max_tiles))
    pboxes = [b for b in (priority_boxes or []) if len(b) == 4]

    def _tile_overlap_score(tile: dict[str, Any]) -> float:
        score = 0.0
        tx1, ty1, tx2, ty2 = tile["x1"], tile["y1"], tile["x2"], tile["y2"]
        for bx1, by1, bx2, by2 in pboxes:
            ix1 = max(tx1, bx1)
            iy1 = max(ty1, by1)
            ix2 = min(tx2, bx2)
            iy2 = min(ty2, by2)
            if ix2 > ix1 and iy2 > iy1:
                score += (ix2 - ix1) * (iy2 - iy1)
        return score

    if pboxes:
        prioritized = [t for t in tile_grid if _tile_overlap_score(t) > 0.0]
        prioritized.sort(key=lambda t: (-_tile_overlap_score(t), t["row"], t["col"]))
        selected_ids = {t["tile_id"] for t in prioritized[:cap]}
        if len(selected_ids) < cap:
            remaining = [t for t in tile_grid if t["tile_id"] not in selected_ids]
            need = cap - len(selected_ids)
            stride = max(1.0, len(remaining) / float(need))
            for k in range(need):
                idx = min(len(remaining) - 1, int(k * stride))
                selected_ids.add(remaining[idx]["tile_id"])
        selected = [t for t in tile_grid if t["tile_id"] in selected_ids]
        return selected, len(selected) >= len(tile_grid)

    stride = max(1.0, len(tile_grid) / float(cap))
    chosen_indices: list[int] = []
    seen: set[int] = set()
    for k in range(cap):
        idx = min(len(tile_grid) - 1, int(k * stride))
        if idx not in seen:
            seen.add(idx)
            chosen_indices.append(idx)
    selected = [tile_grid[i] for i in sorted(chosen_indices)]
    return selected, len(selected) >= len(tile_grid)


def map_tile_box_to_original_frame(
    tile_local_bbox: list[float] | tuple[float, float, float, float],
    tile: dict[str, Any],
    frame_width: int,
    frame_height: int,
    edge_tolerance_px: float = 4.0,
    min_size_px: float = 2.0,
) -> dict[str, Any]:
    """
    Convert tile-local pixel coordinates to original frame coordinates with ZERO double scaling,
    clip strictly inside both tile and frame boundaries, and detect internal tile-edge truncation.
    """
    if len(tile_local_bbox) != 4:
        return {"valid": False, "reason": "invalid_bbox_length", "bounding_box": None}

    clipped_local, local_reason = diagnose_and_clip_bbox(
        tile_local_bbox,
        int(tile["width"]),
        int(tile["height"]),
        min_size_px=min_size_px,
    )
    if clipped_local is None:
        return {"valid": False, "reason": local_reason or "invalid_tile_bbox", "bounding_box": None}

    lx1, ly1, lx2, ly2 = clipped_local
    truncated_edges: list[str] = []
    if lx1 <= edge_tolerance_px and not tile.get("touches_frame_left", True):
        truncated_edges.append("left")
    if ly1 <= edge_tolerance_px and not tile.get("touches_frame_top", True):
        truncated_edges.append("top")
    if lx2 >= float(tile["width"]) - edge_tolerance_px and not tile.get("touches_frame_right", True):
        truncated_edges.append("right")
    if ly2 >= float(tile["height"]) - edge_tolerance_px and not tile.get("touches_frame_bottom", True):
        truncated_edges.append("bottom")

    x0 = float(tile["x1"])
    y0 = float(tile["y1"])
    orig_candidate = [lx1 + x0, ly1 + y0, lx2 + x0, ly2 + y0]
    clipped_orig, orig_reason = diagnose_and_clip_bbox(
        orig_candidate,
        int(frame_width),
        int(frame_height),
        min_size_px=min_size_px,
    )
    if clipped_orig is None:
        return {"valid": False, "reason": orig_reason or "invalid_orig_bbox", "bounding_box": None}

    return {
        "valid": True,
        "reason": None,
        "bounding_box": clipped_orig,
        "tile_local_bounding_box": clipped_local,
        "truncated_at_tile_edge": bool(truncated_edges),
        "truncated_edges": truncated_edges,
    }


def plan_secondary_inference_targets(
    sampled_frames: list[dict[str, Any]],
    raw_detections_by_frame: dict[int, list[dict[str, Any]]],
    config: dict[str, Any],
    tile_grid_size: int = 1,
    edge_margin_ratio: float = 0.03,
) -> dict[str, Any]:
    """
    Plan selective secondary inference targets (high-res full-frame & tiled inference)
    with explicit frame-level budget, model-call budget, and reserved exploration quota.
    """
    if not config.get("enabled") or not sampled_frames:
        return {
            "selected_targets": [],
            "diagnostics": {
                "enabled": False,
                "max_frames_budget": int(config.get("secondary_max_frames") or 0),
                "max_calls_budget": int(config.get("secondary_max_model_calls") or 0),
                "exploration_reserved_frames": 0,
                "exploration_reserved_calls": 0,
                "selected_frames_count": 0,
                "planned_model_calls": 0,
                "trigger_selected_frames": 0,
                "exploration_selected_frames": 0,
                "trigger_distribution": {},
            },
        }

    ordered_frames = sorted(
        (f for f in sampled_frames if f.get("status", "processed") == "processed"),
        key=lambda f: int(f["global_frame_index"]),
    )
    if not ordered_frames:
        return {
            "selected_targets": [],
            "diagnostics": {
                "enabled": True,
                "max_frames_budget": int(config["secondary_max_frames"]),
                "max_calls_budget": int(config["secondary_max_model_calls"]),
                "exploration_reserved_frames": 0,
                "exploration_reserved_calls": 0,
                "selected_frames_count": 0,
                "planned_model_calls": 0,
                "trigger_selected_frames": 0,
                "exploration_selected_frames": 0,
                "trigger_distribution": {},
            },
        }

    low_conf_thresh = float(config.get("low_conf_threshold", 0.50))
    strong_conf_thresh = float(config.get("strong_conf_threshold", 0.70))
    small_area_thresh = float(config.get("small_bbox_area_ratio", 0.004))
    empty_interval_ms = float(config.get("empty_interval_seconds", 4.0)) * 1000.0
    max_frames_budget = int(config["secondary_max_frames"])
    max_calls_budget = int(config["secondary_max_model_calls"])
    explore_ratio = float(config.get("exploration_budget_ratio", 0.25))
    max_tiles_per_frame = int(config.get("secondary_max_tiles_per_frame", 12))
    run_high_res = bool(config.get("high_res_recovery_enabled"))
    run_tiled = bool(config.get("tiled_inference_enabled"))

    calls_per_tiled_frame = min(max(1, int(tile_grid_size)), max_tiles_per_frame) if run_tiled else 0
    base_calls_per_frame = (1 if run_high_res else 0) + calls_per_tiled_frame

    # Identify frames inside long empty intervals
    long_empty_frames: set[int] = set()
    empty_run: list[dict[str, Any]] = []
    for pf in ordered_frames:
        gidx = int(pf["global_frame_index"])
        if len(raw_detections_by_frame.get(gidx, [])) == 0:
            empty_run.append(pf)
        else:
            if len(empty_run) >= 2:
                span_ms = float(empty_run[-1].get("timestamp_ms") or 0.0) - float(empty_run[0].get("timestamp_ms") or 0.0)
                if span_ms >= empty_interval_ms:
                    mid_i = len(empty_run) // 2
                    long_empty_frames.add(int(empty_run[0]["global_frame_index"]))
                    long_empty_frames.add(int(empty_run[mid_i]["global_frame_index"]))
                    long_empty_frames.add(int(empty_run[-1]["global_frame_index"]))
            empty_run = []
    if len(empty_run) >= 2:
        span_ms = float(empty_run[-1].get("timestamp_ms") or 0.0) - float(empty_run[0].get("timestamp_ms") or 0.0)
        if span_ms >= empty_interval_ms:
            mid_i = len(empty_run) // 2
            long_empty_frames.add(int(empty_run[0]["global_frame_index"]))
            long_empty_frames.add(int(empty_run[mid_i]["global_frame_index"]))
            long_empty_frames.add(int(empty_run[-1]["global_frame_index"]))

    trigger_candidates: list[dict[str, Any]] = []
    exploration_candidates: list[dict[str, Any]] = []

    for idx_pf, pf in enumerate(ordered_frames):
        gidx = int(pf["global_frame_index"])
        pts_ms = float(pf.get("timestamp_ms") or 0.0)
        dets = raw_detections_by_frame.get(gidx, [])
        reasons: list[str] = []
        priorities: list[int] = []
        priority_boxes: list[list[float]] = []

        if len(dets) >= 2:
            reasons.append("multiple_closely_spaced_poles")
            priorities.append(78)

        if len(dets) >= 1:
            prev_gidx = int(ordered_frames[idx_pf - 1]["global_frame_index"]) if idx_pf > 0 else None
            next_gidx = int(ordered_frames[idx_pf + 1]["global_frame_index"]) if idx_pf + 1 < len(ordered_frames) else None
            prev_empty = prev_gidx is not None and len(raw_detections_by_frame.get(prev_gidx, [])) == 0
            next_empty = next_gidx is not None and len(raw_detections_by_frame.get(next_gidx, [])) == 0
            if prev_empty and next_empty:
                reasons.append("isolated_or_fragmented_pole")
                priorities.append(82)

        for det in dets:
            conf = float(det.get("detection_confidence") or det.get("confidence") or 0.0)
            box = det.get("bounding_box") or []
            img_w = max(1, int(det.get("image_width") or config.get("source_width") or 1920))
            img_h = max(1, int(det.get("image_height") or config.get("source_height") or 1080))
            if conf < low_conf_thresh:
                reasons.append("low_confidence_detection")
                priorities.append(85)
                if len(box) == 4:
                    priority_boxes.append([float(v) for v in box])
            elif conf < strong_conf_thresh:
                reasons.append("moderate_confidence_detection")
                priorities.append(76)
                if len(box) == 4:
                    priority_boxes.append([float(v) for v in box])
            if len(box) == 4:
                x1, y1, x2, y2 = (float(v) for v in box)
                bw = max(0.0, x2 - x1)
                bh = max(0.0, y2 - y1)
                area_ratio = (bw * bh) / float(img_w * img_h)
                if area_ratio < small_area_thresh or bw < 32.0 or bh < 64.0:
                    reasons.append("small_or_distant_pole")
                    priorities.append(90)
                    priority_boxes.append([x1, y1, x2, y2])
                if (
                    x1 <= edge_margin_ratio * img_w
                    or x2 >= (1.0 - edge_margin_ratio) * img_w
                    or y1 <= edge_margin_ratio * img_h
                    or y2 >= (1.0 - edge_margin_ratio) * img_h
                ):
                    reasons.append("partial_pole_boundary")
                    priorities.append(80)
                    priority_boxes.append([x1, y1, x2, y2])

        if gidx in long_empty_frames:
            reasons.append("empty_detection_interval")
            priorities.append(70)

        if str(pf.get("inference_pass") or "primary") in {"recovery", "retry"}:
            reasons.append("adaptive_recovery_frame")
            priorities.append(65)

        if reasons:
            uniq_reasons = sorted(set(reasons))
            trigger_candidates.append(
                {
                    "global_frame_index": gidx,
                    "timestamp_ms": pts_ms,
                    "priority": max(priorities),
                    "trigger_reasons": uniq_reasons,
                    "primary_reason": uniq_reasons[0],
                    "priority_boxes": priority_boxes,
                    "pool": "trigger",
                }
            )
        elif len(dets) == 0:
            exploration_candidates.append(
                {
                    "global_frame_index": gidx,
                    "timestamp_ms": pts_ms,
                    "priority": 40,
                    "trigger_reasons": ["bounded_exploration_zero_det"],
                    "primary_reason": "bounded_exploration_zero_det",
                    "priority_boxes": [],
                    "pool": "exploration",
                }
            )

    # Space exploration candidates evenly across the timeline instead of crowding start
    if len(exploration_candidates) > 1:
        spread_order: list[dict[str, Any]] = []
        used_pos: set[int] = set()
        n_exp = len(exploration_candidates)
        # Interleave stride selection deterministically (center, 1/4, 3/4, then linear)
        for frac in (0.5, 0.25, 0.75, 0.125, 0.375, 0.625, 0.875):
            idx = min(n_exp - 1, int(frac * n_exp))
            if idx not in used_pos:
                used_pos.add(idx)
                spread_order.append(exploration_candidates[idx])
        for idx, item in enumerate(exploration_candidates):
            if idx not in used_pos:
                spread_order.append(item)
        exploration_candidates = spread_order

    # Reserve exploration portion so high-priority triggers cannot consume 100% when empty frames exist
    reserve_frames = 0
    reserve_calls = 0
    if exploration_candidates and explore_ratio > 0.0 and max_frames_budget > 0 and max_calls_budget > 0:
        reserve_frames = min(
            len(exploration_candidates),
            max_frames_budget,
            max(1, int(round(max_frames_budget * explore_ratio))) if max_frames_budget >= 2 else int(math.floor(max_frames_budget * explore_ratio)),
        )
        reserve_calls = min(
            max_calls_budget,
            max(base_calls_per_frame if max_calls_budget >= base_calls_per_frame else 0, int(round(max_calls_budget * explore_ratio))),
        )
        if reserve_frames == 0 and reserve_calls >= base_calls_per_frame and max_frames_budget >= 2:
            reserve_frames = 1

    trigger_frame_cap = max(0, max_frames_budget - reserve_frames)
    trigger_call_cap = max(0, max_calls_budget - reserve_calls)

    trigger_candidates.sort(key=lambda c: (-int(c["priority"]), float(c["timestamp_ms"]), int(c["global_frame_index"])))

    selected_by_idx: dict[int, dict[str, Any]] = {}
    calls_planned = 0
    trig_frames_used = 0
    exp_frames_used = 0

    for cand in trigger_candidates:
        if trig_frames_used >= trigger_frame_cap or calls_planned >= trigger_call_cap:
            break
        remaining_calls = trigger_call_cap - calls_planned
        if remaining_calls <= 0 or base_calls_per_frame <= 0:
            break
        allow_hr = run_high_res and remaining_calls >= 1
        rem_after_hr = remaining_calls - (1 if allow_hr else 0)
        allow_tiles = min(calls_per_tiled_frame, rem_after_hr) if run_tiled else 0
        if not allow_hr and allow_tiles <= 0:
            continue
        frame_calls = (1 if allow_hr else 0) + allow_tiles
        selected_by_idx[cand["global_frame_index"]] = {
            **cand,
            "run_high_res": allow_hr,
            "max_tiles_allowed": allow_tiles,
            "planned_calls": frame_calls,
        }
        trig_frames_used += 1
        calls_planned += frame_calls

    # Exploration pool (guaranteed reservation + any remaining global budget)
    for cand in exploration_candidates:
        if len(selected_by_idx) >= max_frames_budget or calls_planned >= max_calls_budget:
            break
        remaining_calls = max_calls_budget - calls_planned
        if remaining_calls <= 0 or base_calls_per_frame <= 0:
            break
        allow_hr = run_high_res and remaining_calls >= 1
        rem_after_hr = remaining_calls - (1 if allow_hr else 0)
        allow_tiles = min(calls_per_tiled_frame, rem_after_hr) if run_tiled else 0
        if not allow_hr and allow_tiles <= 0:
            continue
        frame_calls = (1 if allow_hr else 0) + allow_tiles
        selected_by_idx[cand["global_frame_index"]] = {
            **cand,
            "run_high_res": allow_hr,
            "max_tiles_allowed": allow_tiles,
            "planned_calls": frame_calls,
        }
        exp_frames_used += 1
        calls_planned += frame_calls

    selected_targets = [selected_by_idx[k] for k in sorted(selected_by_idx.keys())]
    trig_dist: Counter[str] = Counter()
    for item in selected_targets:
        for reason in item["trigger_reasons"]:
            trig_dist[reason] += 1

    return {
        "selected_targets": selected_targets,
        "diagnostics": {
            "enabled": True,
            "max_frames_budget": max_frames_budget,
            "max_calls_budget": max_calls_budget,
            "exploration_reserved_frames": reserve_frames,
            "exploration_reserved_calls": reserve_calls,
            "selected_frames_count": len(selected_targets),
            "planned_model_calls": calls_planned,
            "trigger_selected_frames": trig_frames_used,
            "exploration_selected_frames": exp_frames_used,
            "trigger_distribution": dict(trig_dist),
        },
    }


def _box_metrics(box: list[float]) -> tuple[float, float, float, float, float]:
    x1, y1, x2, y2 = (float(v) for v in box)
    w = max(1e-6, x2 - x1)
    h = max(1e-6, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    return cx, cy, w, h, w * h


def _intersection_over_smaller(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / min(area_a, area_b)


def reconcile_same_frame_detections(
    raw_candidates: list[dict[str, Any]],
    *,
    min_confidence: float | None = None,
    allowed_classes: set[str] | None = None,
) -> dict[str, Any]:
    """
    Conservatively reconcile same-frame raw detections across standard full-frame,
    high-resolution full-frame, and tiled inference passes.

    - Distinguishes duplicate predictions of one visible pole from separate nearby poles.
    - Never applies aggressive global IoU NMS to collapse distinct nearby poles.
    - Prefers complete non-truncated detections over internal tile-edge fragments.
    - Preserves ambiguous overlap pairs (`ambiguous_candidate`) for downstream review.
    """
    if not raw_candidates:
        return {
            "consolidated_candidates": [],
            "raw_decisions": [],
            "diagnostics": {
                "raw_count": 0,
                "reconciled_count": 0,
                "suppressed_duplicate_count": 0,
                "ambiguous_candidate_count": 0,
                "tile_boundary_truncation_count": 0,
                "suppressed_truncated_fragments_count": 0,
                "filtered_invalid_or_rejected_count": 0,
            },
        }

    indexed: list[dict[str, Any]] = []
    filtered_out = 0
    for idx, cand in enumerate(raw_candidates):
        conf_raw = cand.get("confidence", cand.get("detection_confidence", 0.0))
        try:
            conf_f = float(conf_raw)
        except (TypeError, ValueError):
            filtered_out += 1
            continue
        if not math.isfinite(conf_f) or conf_f < 0.0 or conf_f > 1.0:
            filtered_out += 1
            continue
        if min_confidence is not None and conf_f < float(min_confidence):
            filtered_out += 1
            continue
        cname = str(cand.get("class_name", cand.get("detected_class", "electrical_pole"))).strip().lower()
        if allowed_classes is not None and cname not in allowed_classes:
            filtered_out += 1
            continue
        box = [float(v) for v in cand["bounding_box"]]
        if len(box) != 4 or not all(math.isfinite(v) for v in box) or box[2] <= box[0] or box[3] <= box[1]:
            filtered_out += 1
            continue
        _, _, _, _, area = _box_metrics(box)
        item = dict(cand)
        item["raw_id"] = cand.get("raw_id") or f"raw_{idx:04d}"
        item["bounding_box"] = box
        item["confidence"] = conf_f
        item["truncated_at_tile_edge"] = bool(cand.get("truncated_at_tile_edge", False))
        item["_area"] = area
        indexed.append(item)

    if not indexed:
        return {
            "consolidated_candidates": [],
            "raw_decisions": [],
            "diagnostics": {
                "raw_count": len(raw_candidates),
                "reconciled_count": 0,
                "suppressed_duplicate_count": 0,
                "ambiguous_candidate_count": 0,
                "tile_boundary_truncation_count": 0,
                "suppressed_truncated_fragments_count": 0,
                "filtered_invalid_or_rejected_count": filtered_out,
            },
        }

    trunc_total = sum(1 for c in indexed if c["truncated_at_tile_edge"])

    # Rank complete (non-truncated) observations over truncated tile fragments, then confidence, then area
    ordered = sorted(
        indexed,
        key=lambda c: (
            0 if c["truncated_at_tile_edge"] else 1,
            round(c["confidence"], 5),
            round(c["_area"], 2),
        ),
        reverse=True,
    )

    kept_groups: list[dict[str, Any]] = []
    raw_decisions: list[dict[str, Any]] = []

    for cand in ordered:
        cbox = cand["bounding_box"]
        ccx, ccy, cw, ch, _ = _box_metrics(cbox)
        merged_target: dict[str, Any] | None = None
        merged_reason = ""
        ambiguous_partners: list[dict[str, Any]] = []

        for grp in kept_groups:
            k = grp["canonical"]
            kbox = k["bounding_box"]
            kcx, kcy, kw, kh, _ = _box_metrics(kbox)
            min_w = max(1.0, min(cw, kw))
            min_h = max(1.0, min(ch, kh))
            norm_dx = abs(ccx - kcx) / min_w
            norm_dy = abs(ccy - kcy) / min_h
            iou = compute_iou(cbox, kbox)
            ios = _intersection_over_smaller(cbox, kbox)

            same_call = (
                cand.get("inference_call_id") is not None
                and cand.get("inference_call_id") == k.get("inference_call_id")
            )
            if same_call:
                # End-to-end single-pass detections on the same image/tile are separate nearby poles
                # unless essentially identical degenerate overlaps.
                if iou >= 0.90 and norm_dx <= 0.15 and norm_dy <= 0.15:
                    merged_target = grp
                    merged_reason = "near_identical_same_call_duplicate"
                    break
                continue

            both_or_one_truncated = cand["truncated_at_tile_edge"] or k["truncated_at_tile_edge"]

            if iou >= 0.55 and norm_dx <= 0.45 and norm_dy <= 0.55:
                merged_target = grp
                merged_reason = "high_iou_center_aligned_duplicate"
                break
            if both_or_one_truncated and ios >= 0.70 and norm_dx <= 0.45:
                merged_target = grp
                merged_reason = "truncated_tile_fragment_merged_into_complete_pole"
                break
            if (
                cand.get("source_pass_type") == "tiled"
                and k.get("source_pass_type") == "tiled"
                and cand.get("tile_id") != k.get("tile_id")
                and ios >= 0.75
                and norm_dx <= 0.35
            ):
                merged_target = grp
                merged_reason = "overlapping_tile_seam_duplicate"
                break

            # Distinct nearby poles vs ambiguous grey zone
            if norm_dx >= 0.58 or (iou < 0.25 and ios < 0.45):
                continue

            ambiguous_partners.append(
                {
                    "partner_raw_id": k["raw_id"],
                    "iou": round(iou, 4),
                    "ios": round(ios, 4),
                    "norm_dx": round(norm_dx, 4),
                }
            )

        if merged_target is not None:
            canon = merged_target["canonical"]
            if cand.get("source_pass_type") and cand["source_pass_type"] not in merged_target["source_pass_types"]:
                merged_target["source_pass_types"].append(cand["source_pass_type"])
            merged_target["merged_raw_ids"].append(cand["raw_id"])
            raw_decisions.append(
                {
                    "raw_id": cand["raw_id"],
                    "bounding_box": cbox,
                    "confidence": round(cand["confidence"], 5),
                    "source_pass_type": cand.get("source_pass_type"),
                    "tile_id": cand.get("tile_id"),
                    "truncated_at_tile_edge": cand["truncated_at_tile_edge"],
                    "decision": "suppressed_duplicate",
                    "reason": merged_reason,
                    "merged_into_raw_id": canon["raw_id"],
                }
            )
            continue

        new_grp = {
            "canonical": cand,
            "source_pass_types": [cand.get("source_pass_type")] if cand.get("source_pass_type") else [],
            "merged_raw_ids": [cand["raw_id"]],
            "ambiguous_partners": list(ambiguous_partners),
        }
        if ambiguous_partners:
            partner_ids = {p["partner_raw_id"] for p in ambiguous_partners}
            for grp in kept_groups:
                if grp["canonical"]["raw_id"] in partner_ids:
                    grp["ambiguous_partners"].append(
                        {"partner_raw_id": cand["raw_id"]}
                    )
        kept_groups.append(new_grp)

    consolidated: list[dict[str, Any]] = []
    ambiguous_count = 0
    for grp in kept_groups:
        canon = dict(grp["canonical"])
        canon.pop("_area", None)
        is_ambig = bool(grp["ambiguous_partners"])
        if is_ambig:
            ambiguous_count += 1
            rec_status = "ambiguous_candidate"
        elif len(grp["merged_raw_ids"]) > 1:
            rec_status = "merged_canonical"
        else:
            rec_status = "single_source"

        canon["reconciliation_status"] = rec_status
        canon["source_pass_types"] = sorted(set(s for s in grp["source_pass_types"] if s))
        canon["raw_candidate_count"] = len(grp["merged_raw_ids"])
        canon["ambiguous_partners"] = [p["partner_raw_id"] for p in grp["ambiguous_partners"]]
        consolidated.append(canon)
        raw_decisions.append(
            {
                "raw_id": canon["raw_id"],
                "bounding_box": canon["bounding_box"],
                "confidence": round(canon["confidence"], 5),
                "source_pass_type": canon.get("source_pass_type"),
                "tile_id": canon.get("tile_id"),
                "truncated_at_tile_edge": canon["truncated_at_tile_edge"],
                "decision": rec_status,
                "reason": (
                    "preserved_ambiguous_overlap"
                    if is_ambig
                    else ("canonical_after_reconciliation" if len(grp["merged_raw_ids"]) > 1 else "distinct_candidate")
                ),
                "merged_raw_ids": grp["merged_raw_ids"],
                "ambiguous_partners": canon["ambiguous_partners"],
            }
        )

    suppressed_count = sum(1 for d in raw_decisions if d["decision"] == "suppressed_duplicate")
    suppressed_trunc = sum(
        1 for d in raw_decisions if d["decision"] == "suppressed_duplicate" and d.get("truncated_at_tile_edge")
    )

    return {
        "consolidated_candidates": consolidated,
        "raw_decisions": raw_decisions,
        "diagnostics": {
            "raw_count": len(indexed),
            "reconciled_count": len(consolidated),
            "suppressed_duplicate_count": suppressed_count,
            "ambiguous_candidate_count": ambiguous_count,
            "tile_boundary_truncation_count": trunc_total,
            "suppressed_truncated_fragments_count": suppressed_trunc,
            "filtered_invalid_or_rejected_count": filtered_out,
        },
    }
