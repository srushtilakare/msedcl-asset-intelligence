"""Deterministic adaptive frame sampling triggers, window consolidation, and budgeted recovery selection."""

from __future__ import annotations

import bisect
import math
from collections import Counter
from typing import Any

from backend.app.core.config import settings
from backend.app.engines.geolocation.geo_utils import haversine_meters, is_valid_coordinate


ADAPTIVE_SAMPLING_PROFILES: dict[str, dict[str, Any]] = {
    "fast_testing": {
        "primary_fps": 1.0,
        "recovery_fps": 3.0,
        "max_additional_budget_ratio": 0.20,
        "experimental": True,
        "description": "Fast testing profile (experimental starting defaults).",
    },
    "balanced": {
        "primary_fps": 2.0,
        "recovery_fps": 6.0,
        "max_additional_budget_ratio": 0.50,
        "experimental": True,
        "description": "Balanced coverage profile (experimental starting defaults).",
    },
    "high_coverage": {
        "primary_fps": 4.0,
        "recovery_fps": 10.0,
        "max_additional_budget_ratio": 1.00,
        "experimental": True,
        "description": "High coverage profile (experimental starting defaults).",
    },
}


def resolve_adaptive_recovery_config(
    *,
    enabled: bool | None = None,
    sampling_mode: str = "fixed_fps",
    profile: str | None = None,
    primary_fps: float | None = None,
    recovery_fps: float | None = None,
    max_additional_budget_ratio: float | None = None,
    max_recovery_window_seconds: float | None = None,
    low_conf_threshold: float | None = None,
    empty_interval_seconds: float | None = None,
    boundary_recovery: bool | None = None,
    max_retries: int | None = None,
    source_fps: float = 30.0,
    small_bbox_area_ratio: float = 0.004,
    edge_margin_ratio: float = 0.03,
) -> dict[str, Any]:
    """Resolve and validate adaptive sampling & recovery settings against source FPS."""
    warnings: list[str] = []
    prof_key = profile.strip().lower() if profile else None
    prof_defaults = ADAPTIVE_SAMPLING_PROFILES.get(prof_key or "", {})
    if prof_key and prof_key not in ADAPTIVE_SAMPLING_PROFILES:
        raise ValueError(
            f"Unknown adaptive_sampling_profile '{profile}'. Expected one of {sorted(ADAPTIVE_SAMPLING_PROFILES)}."
        )

    eff_enabled = (
        bool(enabled)
        if enabled is not None
        else (sampling_mode == "adaptive_fps" or bool(settings.adaptive_recovery_enabled))
    )

    src_fps = max(0.5, float(source_fps or 30.0))
    eff_primary_fps = (
        float(primary_fps)
        if primary_fps is not None
        else float(prof_defaults.get("primary_fps", settings.default_target_sampling_fps))
    )
    eff_recovery_fps = (
        float(recovery_fps)
        if recovery_fps is not None
        else float(prof_defaults.get("recovery_fps", settings.adaptive_recovery_fps))
    )
    eff_budget_ratio = (
        float(max_additional_budget_ratio)
        if max_additional_budget_ratio is not None
        else float(prof_defaults.get("max_additional_budget_ratio", settings.adaptive_max_additional_budget_ratio))
    )
    eff_max_win_s = (
        float(max_recovery_window_seconds)
        if max_recovery_window_seconds is not None
        else float(settings.adaptive_max_recovery_window_seconds)
    )
    eff_low_conf = (
        float(low_conf_threshold)
        if low_conf_threshold is not None
        else float(settings.adaptive_low_conf_threshold)
    )
    eff_empty_s = (
        float(empty_interval_seconds)
        if empty_interval_seconds is not None
        else float(settings.adaptive_empty_interval_seconds)
    )
    eff_boundary = (
        bool(boundary_recovery)
        if boundary_recovery is not None
        else bool(settings.adaptive_boundary_recovery_enabled)
    )
    eff_retries = (
        int(max_retries)
        if max_retries is not None
        else int(settings.adaptive_max_inference_retries)
    )

    if eff_budget_ratio < 0.0:
        raise ValueError("adaptive_max_additional_budget_ratio must be >= 0.0.")
    if eff_max_win_s <= 0.0:
        raise ValueError("adaptive_max_recovery_window_seconds must be > 0.0.")
    if not (0.0 <= eff_low_conf <= 1.0):
        raise ValueError("adaptive_low_conf_threshold must be within [0.0, 1.0].")
    if eff_retries < 0:
        raise ValueError("adaptive_max_inference_retries must be >= 0.")

    if sampling_mode == "all_frames" and eff_enabled:
        eff_enabled = False
        warnings.append("Adaptive recovery disabled because sampling_mode='all_frames' already inspects every frame.")

    if eff_primary_fps > src_fps:
        warnings.append(
            f"Requested primary FPS ({eff_primary_fps:.2f}) exceeds source FPS ({src_fps:.2f}); clamped to {src_fps:.2f}."
        )
        eff_primary_fps = src_fps

    if eff_recovery_fps > src_fps:
        warnings.append(
            f"Requested recovery FPS ({eff_recovery_fps:.2f}) exceeds source FPS ({src_fps:.2f}); clamped to {src_fps:.2f}."
        )
        eff_recovery_fps = src_fps

    if eff_enabled and eff_recovery_fps <= eff_primary_fps:
        warnings.append(
            f"Recovery FPS ({eff_recovery_fps:.2f}) is not higher than primary FPS ({eff_primary_fps:.2f}); "
            "only unsampled sub-intervals or failed-frame retries can yield additional frames."
        )

    return {
        "enabled": eff_enabled,
        "profile": prof_key,
        "profile_experimental": bool(prof_defaults.get("experimental", False)) if prof_key else False,
        "primary_fps": round(eff_primary_fps, 4),
        "recovery_fps": round(eff_recovery_fps, 4),
        "max_additional_budget_ratio": round(eff_budget_ratio, 4),
        "max_recovery_window_seconds": round(eff_max_win_s, 3),
        "low_conf_threshold": round(eff_low_conf, 4),
        "empty_interval_seconds": round(eff_empty_s, 3),
        "boundary_recovery": eff_boundary,
        "max_retries": eff_retries,
        "small_bbox_area_ratio": float(small_bbox_area_ratio),
        "edge_margin_ratio": float(edge_margin_ratio),
        "source_fps": round(src_fps, 4),
        "warnings": warnings,
    }


def detect_recovery_windows(
    session_id: str,
    frame_mapping_records: list[dict[str, Any]],
    primary_sampled_frames: list[dict[str, Any]],
    primary_detections: list[dict[str, Any]],
    clip_offsets: list[dict[str, Any]],
    config: dict[str, Any],
    motion_indicators: dict[int, float] | None = None,
) -> list[dict[str, Any]]:
    """
    Identify and consolidate deterministic recovery candidate windows within a single session.

    Never crosses unrelated recording sessions; clamps candidate windows within source clips.
    """
    if not config.get("enabled") or not frame_mapping_records:
        return []

    # Filter strictly to current session
    session_frames = [
        r for r in frame_mapping_records
        if r.get("session_id") in (None, session_id)
    ]
    if not session_frames:
        return []

    clip_bounds: dict[int, tuple[float, float]] = {}
    for off in clip_offsets:
        cidx = int(off["clip_index"])
        c_start = float(off["start_offset_ms"])
        c_end = float(off.get("end_offset_ms", c_start + float(off.get("duration_ms", 0.0))))
        clip_bounds[cidx] = (c_start, c_end)

    fmap_by_idx = {int(r["global_frame_index"]): r for r in session_frames}
    max_win_ms = float(config["max_recovery_window_seconds"]) * 1000.0
    half_win_ms = min(max_win_ms * 0.5, 750.0)
    empty_thresh_ms = float(config["empty_interval_seconds"]) * 1000.0
    low_conf = float(config["low_conf_threshold"])
    strong_conf = float(config.get("strong_conf_threshold", 0.70))
    small_area_ratio = float(config.get("small_bbox_area_ratio", 0.004))
    edge_margin = float(config.get("edge_margin_ratio", 0.03))
    max_retries = int(config.get("max_retries", 1))

    raw_windows: list[dict[str, Any]] = []

    def _add_win(
        clip_idx: int,
        s_ms: float,
        e_ms: float,
        priority: int,
        reason: str,
        trigger_frame: int | None = None,
        is_retry: bool = False,
    ) -> None:
        c_start, c_end = clip_bounds.get(clip_idx, (0.0, float(session_frames[-1]["global_pts_ms"])))
        cs = max(c_start, s_ms)
        ce = min(c_end, e_ms)
        if ce < cs:
            return
        if ce - cs > max_win_ms:
            ce = cs + max_win_ms
        raw_windows.append(
            {
                "clip_index": clip_idx,
                "start_pts_ms": round(cs, 3),
                "end_pts_ms": round(ce, 3),
                "priority": int(priority),
                "reason": reason,
                "trigger_frame": trigger_frame,
                "is_retry": is_retry,
            }
        )

    # 1. Failed primary frames (eligible for retry)
    sorted_primary = sorted(primary_sampled_frames, key=lambda x: int(x["global_frame_index"]))
    for pf in sorted_primary:
        if pf.get("status") == "failed" and max_retries > 0:
            gidx = int(pf["global_frame_index"])
            cidx = int(pf.get("source_clip_index", 1))
            pts = float(pf.get("timestamp_ms", 0.0))
            _add_win(cidx, pts - 100.0, pts + 100.0, 95, "failed_primary_inference", gidx, is_retry=True)

    # 2. Long intervals without detections (even when 0 detections exist in the entire interval)
    empty_run: list[dict[str, Any]] = []
    def _flush_empty_run(run: list[dict[str, Any]]) -> None:
        if not run:
            return
        s_pts = float(run[0].get("timestamp_ms", 0.0))
        e_pts = float(run[-1].get("timestamp_ms", s_pts))
        if len(run) == 1:
            return
        if (e_pts - s_pts) >= empty_thresh_ms:
            # Split into bounded sub-windows across each clip spanned by the empty run
            cur_s = s_pts
            while cur_s < e_pts:
                cur_e = min(e_pts, cur_s + max_win_ms)
                mid_pts = 0.5 * (cur_s + cur_e)
                # Find clip for mid_pts
                cidx = int(run[0].get("source_clip_index", 1))
                for ci, (cs, ce) in clip_bounds.items():
                    if cs <= mid_pts <= ce:
                        cidx = ci
                        break
                _add_win(cidx, cur_s, cur_e, 90, "empty_detection_interval", int(run[0]["global_frame_index"]))
                cur_s = cur_e

    for pf in sorted_primary:
        if pf.get("status", "processed") == "processed" and int(pf.get("detections_count") or 0) == 0:
            empty_run.append(pf)
        else:
            _flush_empty_run(empty_run)
            empty_run = []
    _flush_empty_run(empty_run)

    # 3. Detection-based triggers (low/moderate confidence, isolated/fragmented duration, small box, boundary, multi-pole)
    dets_by_frame: dict[int, list[dict[str, Any]]] = {}
    for det in primary_detections:
        dets_by_frame.setdefault(int(det["frame_index"]), []).append(det)

    for idx_pf, pf in enumerate(sorted_primary):
        gidx = int(pf["global_frame_index"])
        dets = dets_by_frame.get(gidx)
        if not dets:
            continue
        f_rec = fmap_by_idx.get(gidx)
        cidx = int(dets[0].get("source_clip_index") or (f_rec["source_clip_index"] if f_rec else 1))
        pts = float(dets[0].get("timestamp_ms") if dets[0].get("timestamp_ms") is not None else (f_rec["global_pts_ms"] if f_rec else 0.0))

        prev_cnt = int(sorted_primary[idx_pf - 1].get("detections_count") or 0) if idx_pf > 0 else 0
        next_cnt = int(sorted_primary[idx_pf + 1].get("detections_count") or 0) if idx_pf + 1 < len(sorted_primary) else 0
        if prev_cnt == 0 and next_cnt == 0:
            _add_win(cidx, pts - half_win_ms, pts + half_win_ms, 82, "fragmented_or_short_duration_detection", gidx)

        if len(dets) >= 2:
            _add_win(cidx, pts - half_win_ms, pts + half_win_ms, 70, "multiple_nearby_detections", gidx)

        for det in dets:
            conf = float(det.get("detection_confidence") or 0.0)
            if conf < low_conf:
                _add_win(cidx, pts - half_win_ms, pts + half_win_ms, 85, "low_confidence_detection", gidx)
            elif conf < strong_conf:
                _add_win(cidx, pts - half_win_ms, pts + half_win_ms, 78, "moderate_confidence_detection", gidx)

            box = det.get("bounding_box") or []
            img_w = max(1, int(det.get("image_width") or 1920))
            img_h = max(1, int(det.get("image_height") or 1080))
            if len(box) == 4:
                x1, y1, x2, y2 = (float(v) for v in box)
                bw = max(0.0, x2 - x1)
                bh = max(0.0, y2 - y1)
                area_ratio = (bw * bh) / float(img_w * img_h)
                if area_ratio < small_area_ratio or bw < 24.0 or bh < 48.0:
                    _add_win(cidx, pts - half_win_ms, pts + half_win_ms, 80, "small_bounding_box", gidx)

                if (
                    x1 <= edge_margin * img_w
                    or x2 >= (1.0 - edge_margin) * img_w
                    or y1 <= edge_margin * img_h
                    or y2 >= (1.0 - edge_margin) * img_h
                ):
                    _add_win(cidx, pts - half_win_ms, pts + half_win_ms, 75, "image_boundary_box", gidx)

    # 4. Recording clip boundaries
    if config.get("boundary_recovery", True):
        bound_span = min(max_win_ms, 1200.0)
        for off in clip_offsets:
            cidx = int(off["clip_index"])
            c_start = float(off["start_offset_ms"])
            c_end = float(off.get("end_offset_ms", c_start + float(off.get("duration_ms", 0.0))))
            if c_end > c_start:
                _add_win(cidx, c_start, min(c_end, c_start + bound_span), 65, "clip_boundary")
                _add_win(cidx, max(c_start, c_end - bound_span), c_end, 65, "clip_boundary")

    # 5. Lightweight camera-motion / GPS jump / explicit motion indicators
    if motion_indicators:
        for gidx, score in motion_indicators.items():
            if score >= 0.5 and gidx in fmap_by_idx:
                fr = fmap_by_idx[gidx]
                pts = float(fr["global_pts_ms"])
                _add_win(int(fr["source_clip_index"]), pts - half_win_ms, pts + half_win_ms, 60, "camera_motion_indicator", gidx)
    else:
        for prev_pf, next_pf in zip(sorted_primary, sorted_primary[1:]):
            p_rec = fmap_by_idx.get(int(prev_pf["global_frame_index"]))
            n_rec = fmap_by_idx.get(int(next_pf["global_frame_index"]))
            if not p_rec or not n_rec:
                continue
            if int(p_rec["source_clip_index"]) != int(n_rec["source_clip_index"]):
                continue
            if is_valid_coordinate(p_rec.get("latitude"), p_rec.get("longitude")) and is_valid_coordinate(n_rec.get("latitude"), n_rec.get("longitude")):
                dist = haversine_meters(
                    float(p_rec["latitude"]),
                    float(p_rec["longitude"]),
                    float(n_rec["latitude"]),
                    float(n_rec["longitude"]),
                )
                if dist >= 12.0:
                    s_pts = float(p_rec["global_pts_ms"])
                    e_pts = float(n_rec["global_pts_ms"])
                    _add_win(int(p_rec["source_clip_index"]), s_pts, e_pts, 60, "gps_motion_jump", int(p_rec["global_frame_index"]))

    # 6. Bounded deterministic exploration of unsampled intervals
    explore_step_ms = max(empty_thresh_ms * 1.5, max_win_ms * 2.0)
    explore_dur_ms = min(max_win_ms, 1000.0)
    for cidx, (c_start, c_end) in sorted(clip_bounds.items()):
        if c_end - c_start <= 0:
            continue
        cursor = c_start + 0.5 * explore_step_ms
        while cursor < c_end:
            w_s = max(c_start, cursor - 0.5 * explore_dur_ms)
            w_e = min(c_end, w_s + explore_dur_ms)
            # Only add if no existing higher-priority window overlaps this exploration window
            overlaps_existing = any(
                w["clip_index"] == cidx and not (w["end_pts_ms"] < w_s or w["start_pts_ms"] > w_e)
                for w in raw_windows
            )
            if not overlaps_existing:
                _add_win(cidx, w_s, w_e, 40, "bounded_unsampled_exploration")
            cursor += explore_step_ms

    if not raw_windows:
        return []

    # Consolidate overlapping or near-adjacent windows within the same clip while respecting max_win_ms
    raw_windows.sort(key=lambda w: (w["clip_index"], w["start_pts_ms"], -w["priority"]))
    consolidated: list[dict[str, Any]] = []
    for w in raw_windows:
        if not consolidated:
            consolidated.append(
                {
                    "clip_index": w["clip_index"],
                    "start_pts_ms": w["start_pts_ms"],
                    "end_pts_ms": w["end_pts_ms"],
                    "priority": w["priority"],
                    "trigger_reasons": [w["reason"]],
                    "trigger_frames": [w["trigger_frame"]] if w["trigger_frame"] is not None else [],
                    "has_retry_target": w["is_retry"],
                }
            )
            continue

        last = consolidated[-1]
        can_merge = (
            last["clip_index"] == w["clip_index"]
            and w["start_pts_ms"] <= last["end_pts_ms"] + 150.0
            and (max(last["end_pts_ms"], w["end_pts_ms"]) - last["start_pts_ms"]) <= max_win_ms
        )
        if can_merge:
            last["end_pts_ms"] = round(max(last["end_pts_ms"], w["end_pts_ms"]), 3)
            last["priority"] = max(last["priority"], w["priority"])
            if w["reason"] not in last["trigger_reasons"]:
                last["trigger_reasons"].append(w["reason"])
            if w["trigger_frame"] is not None and w["trigger_frame"] not in last["trigger_frames"]:
                last["trigger_frames"].append(w["trigger_frame"])
            last["has_retry_target"] = last["has_retry_target"] or w["is_retry"]
        else:
            consolidated.append(
                {
                    "clip_index": w["clip_index"],
                    "start_pts_ms": w["start_pts_ms"],
                    "end_pts_ms": w["end_pts_ms"],
                    "priority": w["priority"],
                    "trigger_reasons": [w["reason"]],
                    "trigger_frames": [w["trigger_frame"]] if w["trigger_frame"] is not None else [],
                    "has_retry_target": w["is_retry"],
                }
            )

    consolidated.sort(key=lambda w: (w["start_pts_ms"], w["clip_index"]))
    for idx, win in enumerate(consolidated, start=1):
        win["window_id"] = f"rw_{idx:04d}"
        win["trigger_reasons"] = sorted(win["trigger_reasons"])
    return consolidated


def select_recovery_frames(
    session_id: str,
    frame_mapping_records: list[dict[str, Any]],
    primary_sampled_frames: list[dict[str, Any]],
    recovery_windows: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    """
    Deterministically select unsampled source frames (and eligible retries) within prioritized
    recovery windows up to the configured additional inference budget.
    """
    primary_processed_set = {
        int(f["global_frame_index"])
        for f in primary_sampled_frames
        if f.get("status", "processed") == "processed"
    }
    primary_failed_set = {
        int(f["global_frame_index"])
        for f in primary_sampled_frames
        if f.get("status") == "failed"
    }
    primary_count = len(primary_sampled_frames)
    budget_limit = int(math.floor(primary_count * float(config.get("max_additional_budget_ratio", 0.5))))

    session_frames = sorted(
        (r for r in frame_mapping_records if r.get("session_id") in (None, session_id)),
        key=lambda r: int(r["global_frame_index"]),
    )
    frames_by_clip: dict[int, list[dict[str, Any]]] = {}
    clip_pts_by_clip: dict[int, list[float]] = {}
    for r in session_frames:
        cidx = int(r["source_clip_index"])
        frames_by_clip.setdefault(cidx, []).append(r)
        clip_pts_by_clip.setdefault(cidx, []).append(float(r["global_pts_ms"]))

    recovery_fps = max(0.1, float(config.get("recovery_fps", 6.0)))
    period_ms = 1000.0 / recovery_fps
    max_retries = int(config.get("max_retries", 1))

    # Prioritize windows deterministically: highest priority, earliest timestamp, window_id
    prioritized_windows = sorted(
        recovery_windows,
        key=lambda w: (-int(w["priority"]), float(w["start_pts_ms"]), w["window_id"]),
    )

    selected_by_idx: dict[int, dict[str, Any]] = {}
    previously_processed_skipped = 0
    candidate_frames_considered = 0
    trigger_counter: Counter[str] = Counter()

    for win in prioritized_windows:
        if len(selected_by_idx) >= budget_limit:
            break
        cidx = int(win["clip_index"])
        c_frames = frames_by_clip.get(cidx, [])
        c_pts = clip_pts_by_clip.get(cidx, [])
        if not c_frames:
            continue

        w_start = float(win["start_pts_ms"])
        w_end = float(win["end_pts_ms"])
        lo = bisect.bisect_left(c_pts, w_start - 1e-3)
        hi = bisect.bisect_right(c_pts, w_end + 1e-3)

        base_pts = w_start
        step_k = 0
        next_target = base_pts

        for rec in c_frames[lo:hi]:
            if len(selected_by_idx) >= budget_limit:
                break
            gidx = int(rec["global_frame_index"])
            pts = float(rec["global_pts_ms"])
            is_retry_target = gidx in primary_failed_set and max_retries > 0

            if not is_retry_target and pts + 1e-3 < next_target:
                continue

            candidate_frames_considered += 1
            if gidx in primary_processed_set:
                previously_processed_skipped += 1
                while base_pts + step_k * period_ms <= pts + 1e-3:
                    step_k += 1
                next_target = base_pts + step_k * period_ms
                continue
            if gidx in selected_by_idx:
                while base_pts + step_k * period_ms <= pts + 1e-3:
                    step_k += 1
                next_target = base_pts + step_k * period_ms
                continue

            selected_by_idx[gidx] = {
                "global_frame_index": gidx,
                "source_frame_index": int(rec["source_frame_index"]),
                "source_clip_index": cidx,
                "global_pts_ms": pts,
                "recovery_window_id": win["window_id"],
                "recovery_trigger_reasons": list(win["trigger_reasons"]),
                "primary_trigger_reason": win["trigger_reasons"][0] if win["trigger_reasons"] else "recovery",
                "is_retry": is_retry_target,
                "priority": int(win["priority"]),
            }
            for tr in win["trigger_reasons"]:
                trigger_counter[tr] += 1

            while base_pts + step_k * period_ms <= pts + 1e-3:
                step_k += 1
            next_target = base_pts + step_k * period_ms

    selected_chronological = [selected_by_idx[k] for k in sorted(selected_by_idx.keys())]
    utilization = (
        round(len(selected_chronological) / float(budget_limit), 4)
        if budget_limit > 0
        else 0.0
    )

    return {
        "selected_frames": selected_chronological,
        "diagnostics": {
            "primary_sampled_count": primary_count,
            "budget_limit": budget_limit,
            "selected_count": len(selected_chronological),
            "budget_utilization": utilization,
            "candidate_frames_considered": candidate_frames_considered,
            "previously_processed_skipped": previously_processed_skipped,
            "consolidated_windows_count": len(recovery_windows),
            "trigger_distribution": dict(trigger_counter),
        },
    }
