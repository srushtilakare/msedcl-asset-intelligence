"""Frame-to-telemetry synchronization engine using presentation timestamps."""

from __future__ import annotations

import bisect
import json
import logging
import math
from datetime import datetime
from fractions import Fraction
from pathlib import Path

from backend.app.core.config import settings
from backend.app.engines.geolocation.geo_utils import is_valid_coordinate
from backend.app.engines.video.metadata import VideoMetadata, extract_frame_timestamps

logger = logging.getLogger(__name__)


INDEX_CONVENTIONS = {
    "global_frame_index": "0-based",
    "source_frame_index": "0-based",
    "source_subtitle_index": "1-based",
    "global_subtitle_index": "1-based",
    "source_frame_count": "1-based (DJI FrameCnt)",
    "matched_telemetry_index": "0-based (line index in master_telemetry.jsonl)",
}


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 3)
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(sorted_vals[int(k)], 3)
    val = sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])
    return round(val, 3)


def _compute_stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "median": None, "p95": None, "max": None}
    s = sorted(values)
    return {
        "mean": round(sum(s) / len(s), 3),
        "median": _percentile(s, 50.0),
        "p95": _percentile(s, 95.0),
        "max": round(s[-1], 3),
    }


def _parse_iso_naive(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.strip().rstrip("Z")).replace(tzinfo=None)
    except ValueError:
        return None


def _format_playback_ts(ms: float) -> str:
    clamped = max(0, int(round(ms)))
    hours, rem = divmod(clamped, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def _build_frame_timeline_with_info(
    clip_info: dict,
    meta: VideoMetadata,
    ffprobe_path: str | None = None,
    probe_packets: bool = True,
) -> tuple[list[dict], str, dict]:
    """
    Build per-frame PTS timeline for a clip along with timing diagnostics.

    Prefers exact FFprobe packet PTS timestamps; falls back to exact rational FPS
    if packet timestamps are unavailable.
    """
    v_path = clip_info["video_path"]
    if probe_packets:
        try:
            packets = extract_frame_timestamps(
                v_path,
                ffprobe_path=ffprobe_path,
                video_stream_index=meta.video_stream_index,
            )
            if packets:
                base_pts = float(packets[0]["pts_ms"])
                frames = [
                    {
                        "source_frame_index": pkt["frame_index"],
                        "raw_pts_ms": float(pkt["pts_ms"]),
                        "source_pts_ms": float(pkt["pts_ms"]) - base_pts,
                    }
                    for pkt in packets
                ]
                return frames, "ffprobe_packet_pts", {
                    "initial_pts_ms": round(base_pts, 3),
                    "non_zero_initial_pts": abs(base_pts) > 1.0,
                    "is_vfr": bool(meta.is_vfr),
                    "packet_count": len(frames),
                    "probe_error": None,
                }
        except Exception as exc:
            logger.warning("Packet PTS probing failed for %s: %s", v_path, exc)
            probe_err = str(exc)
    else:
        probe_err = "probe_packets=False"

    frame_count = meta.frame_count or 0
    if frame_count <= 0 and meta.duration_seconds and meta.r_frame_rate_float:
        frame_count = int(round(meta.duration_seconds * meta.r_frame_rate_float))

    fps_frac = None
    if meta.r_frame_rate and meta.r_frame_rate != "0/0":
        try:
            fps_frac = Fraction(meta.r_frame_rate)
        except (ValueError, ZeroDivisionError):
            fps_frac = None

    if fps_frac is not None and fps_frac > 0:
        step_frac = Fraction(1000) / fps_frac
        frames = [
            {
                "source_frame_index": idx,
                "raw_pts_ms": None,
                "source_pts_ms": float(idx * step_frac),
            }
            for idx in range(frame_count)
        ]
    else:
        if meta.avg_frame_rate_float and meta.avg_frame_rate_float > 0:
            step_ms = 1000.0 / meta.avg_frame_rate_float
        else:
            step_ms = 1000.0 / 30.0
        frames = [
            {
                "source_frame_index": idx,
                "raw_pts_ms": None,
                "source_pts_ms": idx * step_ms,
            }
            for idx in range(frame_count)
        ]

    return frames, "rational_fps_fallback", {
        "initial_pts_ms": None,
        "non_zero_initial_pts": False,
        "is_vfr": bool(meta.is_vfr),
        "packet_count": None,
        "probe_error": probe_err,
    }


def _build_frame_timeline_for_clip(
    clip_info: dict,
    meta: VideoMetadata,
    ffprobe_path: str | None = None,
    probe_packets: bool = True,
) -> tuple[list[dict], str]:
    """Backward-compatible wrapper returning (frames, timing_source)."""
    frames, timing_src, _ = _build_frame_timeline_with_info(
        clip_info,
        meta,
        ffprobe_path=ffprobe_path,
        probe_packets=probe_packets,
    )
    return frames, timing_src


def _load_master_telemetry(master_telemetry_path: Path) -> list[dict]:
    records: list[dict] = []
    with master_telemetry_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                rec = json.loads(text)
                rec["_telemetry_index"] = len(records)
                records.append(rec)
    records.sort(key=lambda r: (r["global_start_ms"], r["global_subtitle_index"]))
    # Re-index sorted order if needed, preserving original file line index if already sorted
    for idx, r in enumerate(records):
        r["_telemetry_index"] = idx
    return records


def _validate_clip_frame_cnt(
    clip_records: list[dict],
    frames: list[dict],
    tolerance_ms: float,
) -> tuple[str, dict[int, dict], str | None]:
    """
    Validate explicit FrameCnt indexing against video frames and timestamps.

    Returns (status, by_src_frame_idx_map, warning_message).
    """
    if not clip_records:
        return "no_telemetry", {}, "No telemetry entries found for clip."

    with_fc = [r for r in clip_records if r.get("source_frame_count") is not None]
    if not with_fc:
        return "absent_timestamp_only", {}, None

    if len(with_fc) < len(clip_records):
        return (
            "partial_frame_cnt_fallback_to_timestamp",
            {},
            f"Only {len(with_fc)}/{len(clip_records)} SRT entries carry FrameCnt; using timestamp matching.",
        )

    # Check if this is 1:1 or sparse-with-FrameCnt vs invalid/duplicate FrameCnt
    seen: set[int] = set()
    prev_fc = 0
    frame_pts_by_idx = {f["source_frame_index"]: float(f["source_pts_ms"]) for f in frames}
    consistency_tol = max(150.0, tolerance_ms * 2.0)
    by_src_idx: dict[int, dict] = {}

    for r in clip_records:
        fc = int(r["source_frame_count"])
        if fc <= 0:
            return (
                "invalid_frame_cnt_fallback_to_timestamp",
                {},
                f"Non-positive FrameCnt ({fc}) detected; falling back to timestamp matching.",
            )
        if fc in seen:
            return (
                "duplicate_frame_cnt_fallback_to_timestamp",
                {},
                f"Duplicate FrameCnt ({fc}) detected; falling back to timestamp matching.",
            )
        if fc < prev_fc:
            return (
                "non_monotonic_frame_cnt_fallback_to_timestamp",
                {},
                f"Non-monotonic FrameCnt ({fc} < {prev_fc}) detected; falling back to timestamp matching.",
            )
        src_idx = fc - 1
        if frames and src_idx >= len(frames):
            return (
                "out_of_range_frame_cnt_fallback_to_timestamp",
                {},
                f"FrameCnt ({fc}) exceeds available video frame count ({len(frames)}); falling back to timestamp matching.",
            )
        if src_idx in frame_pts_by_idx:
            f_pts = frame_pts_by_idx[src_idx]
            s_ms = float(r.get("source_start_ms", 0.0))
            e_ms = float(r.get("source_end_ms", s_ms))
            if f_pts < s_ms - consistency_tol or f_pts > e_ms + consistency_tol:
                return (
                    "timestamp_inconsistent_frame_cnt_fallback_to_timestamp",
                    {},
                    (
                        f"FrameCnt {fc} timestamp [{s_ms:.1f}, {e_ms:.1f}]ms disagrees with "
                        f"frame {src_idx} PTS ({f_pts:.1f}ms); falling back to timestamp matching."
                    ),
                )
        seen.add(fc)
        prev_fc = fc
        by_src_idx[src_idx] = r

    return "valid_exact_reference", by_src_idx, None


def _interpolate_coordinates(
    pts_ms: float,
    valid_records: list[dict],
    valid_midpoints: list[float],
) -> tuple[float | None, float | None]:
    if not valid_records:
        return None, None
    pos = bisect.bisect_left(valid_midpoints, pts_ms)
    if pos == 0 or pos >= len(valid_records):
        return None, None
    before = valid_records[pos - 1]
    after = valid_records[pos]
    t0 = valid_midpoints[pos - 1]
    t1 = valid_midpoints[pos]
    if t1 <= t0:
        return before["latitude"], before["longitude"]
    alpha = (pts_ms - t0) / (t1 - t0)
    lat = before["latitude"] + alpha * (after["latitude"] - before["latitude"])
    lon = before["longitude"] + alpha * (after["longitude"] - before["longitude"])
    return round(lat, 7), round(lon, 7)


def synchronize_session(
    session: dict,
    video_metadata_map: dict[str, VideoMetadata],
    merge_report: dict,
    master_telemetry_path: str | Path,
    output_dir: str | Path,
    ffprobe_path: str | None = None,
    sync_tolerance_ms: float | None = None,
    allow_interpolation: bool | None = None,
    probe_packets: bool = True,
) -> dict:
    """
    Synchronize video frames with unified master telemetry using packet PTS and validated FrameCnt.

    Restricts matching strictly to the same source clip and recording session, avoids silent
    interpolation, measures independent frame-vs-telemetry timestamp differences, and emits
    frame_mapping.jsonl + sync_report.json.
    """
    out_path = Path(output_dir).resolve()
    sync_dir = out_path / "synchronization"
    sync_dir.mkdir(parents=True, exist_ok=True)
    frame_mapping_path = sync_dir / "frame_mapping.jsonl"
    sync_report_path = sync_dir / "sync_report.json"

    session_id = session["session_id"]
    tolerance_ms = (
        sync_tolerance_ms
        if sync_tolerance_ms is not None
        else settings.sync_tolerance_ms
    )
    interp_enabled = (
        allow_interpolation
        if allow_interpolation is not None
        else settings.sync_allow_interpolation
    )

    all_telemetry_records = _load_master_telemetry(Path(master_telemetry_path))
    telemetry_records: list[dict] = []
    cross_session_excluded = 0
    for rec in all_telemetry_records:
        rec_sid = rec.get("session_id")
        if rec_sid is not None and rec_sid != session_id:
            cross_session_excluded += 1
            continue
        telemetry_records.append(rec)

    warnings: list[str] = []
    blocking_errors: list[dict] = []
    limitations: list[str] = []

    if cross_session_excluded > 0:
        msg = f"Excluded {cross_session_excluded} telemetry record(s) belonging to other recording sessions."
        warnings.append(msg)

    records_by_clip: dict[int, list[dict]] = {}
    for rec in telemetry_records:
        c_idx = int(rec.get("source_clip_index", 0))
        records_by_clip.setdefault(c_idx, []).append(rec)

    valid_coord_records = [
        r for r in telemetry_records if is_valid_coordinate(r.get("latitude"), r.get("longitude"))
    ]
    valid_coord_midpoints = [
        0.5 * (float(r["global_start_ms"]) + float(r["global_end_ms"]))
        for r in valid_coord_records
    ]

    clip_offsets = merge_report.get("clip_offsets") or []
    global_frame_index = 0
    matched_frames = 0
    tolerance_matched_frames = 0
    exact_frame_ref_matches = 0
    timestamp_interval_matches = 0
    nearest_entry_matches = 0
    fallback_matches = 0
    ambiguous_matches = 0
    unmatched_frames = 0
    missing_coord_frames = 0
    invalid_coord_frames = 0
    interpolated_frames = 0

    sync_errors: list[float] = []
    verified_sync_errors: list[float] = []
    start_deltas: list[float] = []
    midpoint_deltas: list[float] = []
    timing_sources: dict[str, str] = {}
    clip_boundary_checks: list[dict] = []
    per_clip_statistics: list[dict] = []
    used_fallback_timing = False
    invalid_frame_cnt_detected = False

    with frame_mapping_path.open("w", encoding="utf-8") as mapping_out:
        for clip_info in clip_offsets:
            v_path = str(Path(clip_info["video_path"]).resolve())
            s_path = str(Path(clip_info["srt_path"]).resolve())
            clip_idx = int(clip_info["clip_index"])
            meta = video_metadata_map[v_path]
            offset_ms = float(clip_info["start_offset_ms"])
            frames, timing_src, timing_info = _build_frame_timeline_with_info(
                clip_info,
                meta,
                ffprobe_path=ffprobe_path,
                probe_packets=probe_packets,
            )
            timing_sources[clip_info["filename"]] = timing_src

            if timing_src != "ffprobe_packet_pts":
                used_fallback_timing = True
                limitations.append(
                    f"Clip '{clip_info['filename']}' used rational FPS fallback ({timing_info.get('probe_error')}); "
                    f"frame timestamps are estimated rather than packet-PTS verified."
                )
                if timing_info.get("is_vfr"):
                    msg = (
                        f"Clip '{clip_info['filename']}' is VFR but synchronized with nominal FPS fallback; "
                        f"frame timing accuracy may drift."
                    )
                    warnings.append(msg)

            if timing_info.get("non_zero_initial_pts"):
                warnings.append(
                    f"Clip '{clip_info['filename']}' had non-zero initial packet PTS "
                    f"({timing_info['initial_pts_ms']}ms); normalized frame 0 to 0.0ms."
                )

            clip_records = records_by_clip.get(clip_idx, [])
            clip_starts = [float(r["global_start_ms"]) for r in clip_records]
            same_clip_tele_range = (
                [clip_records[0]["_telemetry_index"], clip_records[-1]["_telemetry_index"]]
                if clip_records
                else None
            )

            fc_status, fc_map, fc_warn = _validate_clip_frame_cnt(
                clip_records,
                frames,
                tolerance_ms=tolerance_ms,
            )
            if fc_warn:
                warnings.append(f"{clip_info['filename']}: {fc_warn}")
                if "invalid" in fc_status or "duplicate" in fc_status or "inconsistent" in fc_status or "out_of_range" in fc_status or "non_monotonic" in fc_status:
                    invalid_frame_cnt_detected = True

            clip_first_global: int | None = None
            clip_last_global: int | None = None
            clip_first_matched: int | None = None
            clip_last_matched: int | None = None
            clip_matched = 0
            clip_unmatched = 0
            clip_ambiguous = 0
            clip_missing_coords = 0
            clip_exact_ref = 0
            clip_interval_match = 0
            clip_nearest_match = 0
            clip_diffs: list[float] = []

            for frame in frames:
                src_frame_idx = int(frame["source_frame_index"])
                src_pts_ms = float(frame["source_pts_ms"])
                raw_pts_ms = frame.get("raw_pts_ms")
                global_pts_ms = offset_ms + src_pts_ms

                if clip_first_global is None:
                    clip_first_global = global_frame_index
                clip_last_global = global_frame_index

                matched_rec: dict | None = None
                matching_method = "unmatched"
                match_status = "unmatched"
                ambiguous_match = False
                ambiguous_candidates: list[int] = []
                interpolated = False

                # 1. Exact FrameCnt reference when validated & consistent
                if fc_status == "valid_exact_reference" and src_frame_idx in fc_map:
                    matched_rec = fc_map[src_frame_idx]
                    matching_method = "exact_frame_reference"
                    match_status = "matched"
                elif clip_records:
                    # 2. Timestamp-based interval containment & nearest-within-tolerance restricted to same clip
                    pos = bisect.bisect_right(clip_starts, global_pts_ms)
                    # Scan local neighborhood plus any earlier long-duration intervals covering global_pts_ms
                    cand_indices = range(max(0, pos - 4), min(len(clip_records), pos + 3))
                    candidates = [clip_records[ci] for ci in cand_indices]
                    containing = [
                        c
                        for c in candidates
                        if float(c["global_start_ms"]) <= global_pts_ms <= float(c["global_end_ms"])
                    ]
                    if containing:
                        if len(containing) > 1:
                            ambiguous_match = True
                            ambiguous_candidates = [int(c["global_subtitle_index"]) for c in containing]
                            ambiguous_matches += 1
                            clip_ambiguous += 1
                        matched_rec = min(
                            containing,
                            key=lambda c: abs(
                                global_pts_ms
                                - 0.5 * (float(c["global_start_ms"]) + float(c["global_end_ms"]))
                            ),
                        )
                        matching_method = "timestamp_interval"
                        match_status = "matched"
                    else:
                        best_cand = None
                        best_dist = float("inf")
                        cand_dists: list[tuple[float, dict]] = []
                        for c in candidates:
                            c_start = float(c["global_start_ms"])
                            c_end = float(c["global_end_ms"])
                            if global_pts_ms < c_start:
                                dist = c_start - global_pts_ms
                            elif global_pts_ms > c_end:
                                dist = global_pts_ms - c_end
                            else:
                                dist = 0.0
                            cand_dists.append((dist, c))
                            if dist < best_dist:
                                best_dist = dist
                                best_cand = c

                        if best_cand is not None and best_dist <= tolerance_ms:
                            tied = [c for d, c in cand_dists if abs(d - best_dist) <= 1e-3]
                            if len(tied) > 1:
                                ambiguous_match = True
                                ambiguous_candidates = [int(c["global_subtitle_index"]) for c in tied]
                                ambiguous_matches += 1
                                clip_ambiguous += 1
                            matched_rec = best_cand
                            matching_method = "nearest_within_tolerance"
                            match_status = "tolerance_matched"

                timestamp_diff_ms: float | None = None
                start_delta_ms: float | None = None
                midpoint_delta_ms: float | None = None
                interval_edge_dist_ms: float | None = None

                if matched_rec is not None:
                    c_start = float(matched_rec["global_start_ms"])
                    c_end = float(matched_rec["global_end_ms"])
                    c_mid = 0.5 * (c_start + c_end)
                    start_delta_ms = abs(global_pts_ms - c_start)
                    midpoint_delta_ms = abs(global_pts_ms - c_mid)
                    if c_start <= global_pts_ms <= c_end:
                        interval_edge_dist_ms = 0.0
                    elif global_pts_ms < c_start:
                        interval_edge_dist_ms = c_start - global_pts_ms
                    else:
                        interval_edge_dist_ms = global_pts_ms - c_end

                    if matching_method == "exact_frame_reference":
                        timestamp_diff_ms = start_delta_ms
                    elif matching_method == "timestamp_interval":
                        # Measure difference from independent frame PTS to SRT entry start/midpoint
                        timestamp_diff_ms = start_delta_ms if (c_end - c_start) <= 60.0 else midpoint_delta_ms
                    else:
                        timestamp_diff_ms = interval_edge_dist_ms

                lat = matched_rec.get("latitude") if matched_rec else None
                lon = matched_rec.get("longitude") if matched_rec else None
                has_any_coord = lat is not None and lon is not None
                coord_ok = is_valid_coordinate(lat, lon)

                if matched_rec is not None:
                    if not coord_ok:
                        if interp_enabled:
                            ilat, ilon = _interpolate_coordinates(
                                global_pts_ms,
                                valid_coord_records,
                                valid_coord_midpoints,
                            )
                            if ilat is not None and ilon is not None:
                                lat, lon = ilat, ilon
                                interpolated = True
                                match_status = "interpolated"
                                interpolated_frames += 1
                            else:
                                match_status = "invalid_coordinates" if has_any_coord else "missing_coordinates"
                                missing_coord_frames += 1
                                clip_missing_coords += 1
                                if has_any_coord:
                                    invalid_coord_frames += 1
                        else:
                            match_status = "invalid_coordinates" if has_any_coord else "missing_coordinates"
                            missing_coord_frames += 1
                            clip_missing_coords += 1
                            if has_any_coord:
                                invalid_coord_frames += 1
                    else:
                        clip_matched += 1
                        if match_status == "matched":
                            matched_frames += 1
                        else:
                            tolerance_matched_frames += 1

                        if matching_method == "exact_frame_reference":
                            exact_frame_ref_matches += 1
                            clip_exact_ref += 1
                        elif matching_method == "timestamp_interval":
                            timestamp_interval_matches += 1
                            clip_interval_match += 1
                        elif matching_method == "nearest_within_tolerance":
                            nearest_entry_matches += 1
                            clip_nearest_match += 1

                        if timing_src != "ffprobe_packet_pts":
                            fallback_matches += 1

                    if timestamp_diff_ms is not None:
                        sync_errors.append(timestamp_diff_ms)
                        clip_diffs.append(timestamp_diff_ms)
                        if timing_src == "ffprobe_packet_pts":
                            verified_sync_errors.append(timestamp_diff_ms)
                    if start_delta_ms is not None:
                        start_deltas.append(start_delta_ms)
                    if midpoint_delta_ms is not None:
                        midpoint_deltas.append(midpoint_delta_ms)
                    if clip_first_matched is None:
                        clip_first_matched = global_frame_index
                    clip_last_matched = global_frame_index
                else:
                    if interp_enabled:
                        ilat, ilon = _interpolate_coordinates(
                            global_pts_ms,
                            valid_coord_records,
                            valid_coord_midpoints,
                        )
                        if ilat is not None and ilon is not None:
                            lat, lon = ilat, ilon
                            interpolated = True
                            match_status = "interpolated"
                            interpolated_frames += 1
                        else:
                            unmatched_frames += 1
                            clip_unmatched += 1
                    else:
                        unmatched_frames += 1
                        clip_unmatched += 1

                record = {
                    "session_id": session_id,
                    "global_frame_index": global_frame_index,
                    "source_frame_index": src_frame_idx,
                    "source_clip_index": clip_idx,
                    "source_video": v_path,
                    "source_video_filename": Path(v_path).name,
                    "source_srt": s_path,
                    "source_srt_filename": Path(s_path).name,
                    "raw_pts_ms": round(raw_pts_ms, 3) if raw_pts_ms is not None else None,
                    "source_pts_ms": round(src_pts_ms, 3),
                    "global_pts_ms": round(global_pts_ms, 3),
                    "source_playback_timestamp": _format_playback_ts(src_pts_ms),
                    "global_playback_timestamp": _format_playback_ts(global_pts_ms),
                    "original_recording_timestamp": (
                        matched_rec.get("original_recording_timestamp") if matched_rec else None
                    ),
                    "source_subtitle_index": (
                        matched_rec.get("source_subtitle_index") if matched_rec else None
                    ),
                    "global_subtitle_index": (
                        matched_rec.get("global_subtitle_index") if matched_rec else None
                    ),
                    "matched_telemetry_index": (
                        matched_rec.get("_telemetry_index") if matched_rec else None
                    ),
                    "same_clip_telemetry_range": same_clip_tele_range,
                    "matching_method": matching_method,
                    "timing_source": timing_src,
                    "telemetry_match_status": match_status,
                    "ambiguous_match": ambiguous_match,
                    "ambiguous_candidate_indices": ambiguous_candidates,
                    "timestamp_difference_ms": round(timestamp_diff_ms, 3) if timestamp_diff_ms is not None else None,
                    "sync_error_ms": round(timestamp_diff_ms, 3) if timestamp_diff_ms is not None else None,
                    "interval_edge_distance_ms": (
                        round(interval_edge_dist_ms, 3) if interval_edge_dist_ms is not None else None
                    ),
                    "start_edge_delta_ms": round(start_delta_ms, 3) if start_delta_ms is not None else None,
                    "midpoint_delta_ms": round(midpoint_delta_ms, 3) if midpoint_delta_ms is not None else None,
                    "interpolated": interpolated,
                    "latitude": lat,
                    "longitude": lon,
                    "coordinate_valid": is_valid_coordinate(lat, lon),
                    "relative_altitude": matched_rec.get("relative_altitude") if matched_rec else None,
                    "absolute_altitude": matched_rec.get("absolute_altitude") if matched_rec else None,
                    "focal_length": matched_rec.get("focal_length") if matched_rec else None,
                    "iso": matched_rec.get("iso") if matched_rec else None,
                    "shutter_speed": matched_rec.get("shutter_speed") if matched_rec else None,
                    "aperture": matched_rec.get("aperture") if matched_rec else None,
                    "exposure_value": matched_rec.get("exposure_value") if matched_rec else None,
                    "camera_orientation": matched_rec.get("camera_orientation") if matched_rec else None,
                }
                mapping_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                global_frame_index += 1

            clip_diff_stats = _compute_stats(clip_diffs)
            per_clip_statistics.append(
                {
                    "clip_index": clip_idx,
                    "filename": clip_info["filename"],
                    "source_video": v_path,
                    "source_srt": s_path,
                    "frames_count": len(frames),
                    "srt_entries_count": len(clip_records),
                    "timing_source": timing_src,
                    "initial_pts_ms": timing_info.get("initial_pts_ms"),
                    "frame_cnt_validation_status": fc_status,
                    "matched_frames": clip_matched,
                    "unmatched_frames": clip_unmatched,
                    "ambiguous_matches": clip_ambiguous,
                    "missing_coordinate_frames": clip_missing_coords,
                    "exact_frame_reference_matches": clip_exact_ref,
                    "timestamp_interval_matches": clip_interval_match,
                    "nearest_entry_matches": clip_nearest_match,
                    "mean_timestamp_diff_ms": clip_diff_stats["mean"],
                    "max_timestamp_diff_ms": clip_diff_stats["max"],
                }
            )

            clip_boundary_checks.append(
                {
                    "clip_index": clip_idx,
                    "filename": clip_info["filename"],
                    "source_video": v_path,
                    "source_srt": s_path,
                    "frames_count": len(frames),
                    "start_offset_ms": round(offset_ms, 3),
                    "end_offset_ms": round(float(clip_info.get("end_offset_ms", offset_ms)), 3),
                    "timing_source": timing_src,
                    "initial_pts_ms": timing_info.get("initial_pts_ms"),
                    "first_global_frame_index": clip_first_global,
                    "last_global_frame_index": clip_last_global,
                    "first_source_frame_index": frames[0]["source_frame_index"] if frames else None,
                    "last_source_frame_index": frames[-1]["source_frame_index"] if frames else None,
                    "first_matched_global_frame": clip_first_matched,
                    "last_matched_global_frame": clip_last_matched,
                    "unmatched_frames": clip_unmatched,
                    "first_recording_timestamp": clip_records[0].get("original_recording_timestamp") if clip_records else None,
                    "last_recording_timestamp": clip_records[-1].get("original_recording_timestamp") if clip_records else None,
                }
            )

    # Seam continuity checks across consecutive clips
    seam_checks: list[dict] = []
    for prev_b, next_b in zip(clip_boundary_checks, clip_boundary_checks[1:]):
        prev_last_g = prev_b.get("last_global_frame_index")
        next_first_g = next_b.get("first_global_frame_index")
        global_contiguous = (
            prev_last_g is not None and next_first_g is not None and next_first_g == prev_last_g + 1
        )
        source_reset_ok = next_b.get("first_source_frame_index") == 0
        prev_rec = _parse_iso_naive(prev_b.get("last_recording_timestamp"))
        next_rec = _parse_iso_naive(next_b.get("first_recording_timestamp"))
        rec_gap_ms = round((next_rec - prev_rec).total_seconds() * 1000.0, 3) if prev_rec and next_rec else None
        seam_checks.append(
            {
                "previous_clip": prev_b["filename"],
                "next_clip": next_b["filename"],
                "previous_last_global_frame": prev_last_g,
                "next_first_global_frame": next_first_g,
                "global_frame_index_contiguous": global_contiguous,
                "next_source_frame_reset_to_zero": source_reset_ok,
                "previous_srt": prev_b["source_srt"],
                "next_srt": next_b["source_srt"],
                "next_playback_offset_ms": next_b["start_offset_ms"],
                "recording_gap_ms": rec_gap_ms,
            }
        )

    merge_mode = merge_report.get("mode") or merge_report.get("merge_method")
    reencoded = bool(merge_report.get("reencoded", False))
    reencode_affected = bool(merge_report.get("reencode_mapping_affected", False))
    expected_total_frames = int(merge_report.get("expected_total_frames") or global_frame_index)
    physical_vs_logical = {
        "merge_mode": merge_mode,
        "reencoded": reencoded,
        "reencode_mapping_affected": reencode_affected,
        "expected_source_frames": expected_total_frames,
        "synchronized_frames": global_frame_index,
        "frame_count_matches_expected": global_frame_index == expected_total_frames,
        "equivalent_mapping_guaranteed": (not reencode_affected) and (global_frame_index == expected_total_frames),
    }
    if reencode_affected:
        warnings.append(
            "Video merge re-encoding altered output frame count relative to source frames; "
            "frame-to-telemetry mapping reflects source clip timelines."
        )

    total_matched = matched_frames + tolerance_matched_frames
    if global_frame_index == 0 or total_matched == 0:
        status = "failed"
        verification_status = "failed"
        if global_frame_index == 0:
            blocking_errors.append({"code": "no_video_frames", "message": "Session contains 0 video frames."})
        elif total_matched == 0:
            blocking_errors.append({"code": "no_matched_frames", "message": "Zero video frames matched telemetry."})
    elif (
        unmatched_frames > 0
        or missing_coord_frames > 0
        or ambiguous_matches > 0
        or reencode_affected
        or invalid_frame_cnt_detected
    ):
        status = "requires_review"
        verification_status = "requires_review"
    elif used_fallback_timing:
        status = "completed"
        verification_status = "estimated"
    else:
        status = "completed"
        verification_status = "verified"

    overall_diff_stats = _compute_stats(sync_errors)
    verified_diff_stats = _compute_stats(verified_sync_errors)
    start_stats = _compute_stats(start_deltas)
    midpoint_stats = _compute_stats(midpoint_deltas)

    report = {
        "session_id": session_id,
        "status": status,
        "verification_status": verification_status,
        "synchronization_verified": verification_status == "verified",
        "frame_mapping_path": str(frame_mapping_path),
        "index_conventions": INDEX_CONVENTIONS,
        "total_source_frames": global_frame_index,
        "total_video_frames": global_frame_index,
        "total_processed_frames": global_frame_index,
        "total_srt_entries": len(telemetry_records),
        "matched_frames": total_matched,
        "exact_frame_reference_matches": exact_frame_ref_matches,
        "timestamp_interval_matches": timestamp_interval_matches,
        "exact_interval_matched_frames": matched_frames,
        "nearest_entry_matches": nearest_entry_matches,
        "tolerance_matched_frames": tolerance_matched_frames,
        "fallback_matches": fallback_matches,
        "ambiguous_matches": ambiguous_matches,
        "unmatched_frames": unmatched_frames,
        "missing_coordinate_frames": missing_coord_frames,
        "invalid_coordinate_frames": invalid_coord_frames,
        "interpolated_frames": interpolated_frames,
        "sync_tolerance_ms": tolerance_ms,
        "allow_interpolation": interp_enabled,
        "sync_error_measurable": len(verified_sync_errors) > 0,
        "sync_error_definition": (
            "Independent frame PTS vs matched SRT entry timestamp difference in ms "
            "(start_edge_delta_ms for exact_frame_reference or per-frame SRT; "
            "midpoint_delta_ms for multi-frame interval SRT; edge distance for tolerance matches)."
        ),
        "mean_sync_error_ms": overall_diff_stats["mean"],
        "median_sync_error_ms": overall_diff_stats["median"],
        "p95_sync_error_ms": overall_diff_stats["p95"],
        "max_sync_error_ms": overall_diff_stats["max"],
        "verified_mean_sync_error_ms": verified_diff_stats["mean"],
        "verified_median_sync_error_ms": verified_diff_stats["median"],
        "verified_p95_sync_error_ms": verified_diff_stats["p95"],
        "verified_max_sync_error_ms": verified_diff_stats["max"],
        "mean_start_delta_ms": start_stats["mean"],
        "max_start_delta_ms": start_stats["max"],
        "mean_midpoint_delta_ms": midpoint_stats["mean"],
        "max_midpoint_delta_ms": midpoint_stats["max"],
        "timing_sources": timing_sources,
        "per_clip_statistics": per_clip_statistics,
        "clip_boundary_checks": clip_boundary_checks,
        "seam_boundary_checks": seam_checks,
        "physical_vs_logical_verification": physical_vs_logical,
        "blocking_errors": blocking_errors,
        "warnings": list(dict.fromkeys(warnings)),
        "limitations": list(dict.fromkeys(limitations)),
    }
    sync_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
