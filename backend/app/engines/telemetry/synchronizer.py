"""Frame-to-telemetry synchronization engine using presentation timestamps."""

from __future__ import annotations

import bisect
import json
import logging
from fractions import Fraction
from pathlib import Path

from backend.app.core.config import settings
from backend.app.engines.geolocation.geo_utils import is_valid_coordinate
from backend.app.engines.video.metadata import VideoMetadata, extract_frame_timestamps

logger = logging.getLogger(__name__)


def _format_playback_ts(ms: float) -> str:
    clamped = max(0, int(round(ms)))
    hours, rem = divmod(clamped, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def _build_frame_timeline_for_clip(
    clip_info: dict,
    meta: VideoMetadata,
    ffprobe_path: str | None = None,
    probe_packets: bool = True,
) -> tuple[list[dict], str]:
    """
    Build per-frame PTS timeline for a clip.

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
                base_pts = packets[0]["pts_ms"]
                return [
                    {
                        "source_frame_index": pkt["frame_index"],
                        "source_pts_ms": pkt["pts_ms"] - base_pts,
                    }
                    for pkt in packets
                ], "ffprobe_packet_pts"
        except Exception as exc:
            logger.warning("Packet PTS probing failed for %s: %s", v_path, exc)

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
        step_ms = float(1000 / fps_frac)
    elif meta.avg_frame_rate_float and meta.avg_frame_rate_float > 0:
        step_ms = 1000.0 / meta.avg_frame_rate_float
    else:
        step_ms = 1000.0 / 30.0

    return [
        {
            "source_frame_index": idx,
            "source_pts_ms": idx * step_ms,
        }
        for idx in range(frame_count)
    ], "rational_fps_fallback"


def _load_master_telemetry(master_telemetry_path: Path) -> list[dict]:
    records: list[dict] = []
    with master_telemetry_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                records.append(json.loads(text))
    records.sort(key=lambda r: (r["global_start_ms"], r["global_subtitle_index"]))
    return records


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
    Synchronize video frames with unified master telemetry using PTS intervals.

    Streams frame_mapping.jsonl and returns synchronization diagnostics.
    """
    out_path = Path(output_dir).resolve()
    sync_dir = out_path / "synchronization"
    sync_dir.mkdir(parents=True, exist_ok=True)
    frame_mapping_path = sync_dir / "frame_mapping.jsonl"
    sync_report_path = sync_dir / "sync_report.json"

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

    telemetry_records = _load_master_telemetry(Path(master_telemetry_path))
    starts = [float(r["global_start_ms"]) for r in telemetry_records]
    midpoints = [
        0.5 * (float(r["global_start_ms"]) + float(r["global_end_ms"]))
        for r in telemetry_records
    ]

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
    unmatched_frames = 0
    missing_coord_frames = 0
    interpolated_frames = 0
    sync_errors: list[float] = []
    start_deltas: list[float] = []
    midpoint_deltas: list[float] = []
    timing_sources: dict[str, str] = {}
    clip_boundary_checks: list[dict] = []

    with frame_mapping_path.open("w", encoding="utf-8") as mapping_out:
        for clip_info in clip_offsets:
            v_path = str(Path(clip_info["video_path"]).resolve())
            meta = video_metadata_map[v_path]
            offset_ms = float(clip_info["start_offset_ms"])
            frames, timing_src = _build_frame_timeline_for_clip(
                clip_info,
                meta,
                ffprobe_path=ffprobe_path,
                probe_packets=probe_packets,
            )
            timing_sources[clip_info["filename"]] = timing_src

            clip_first_matched: int | None = None
            clip_last_matched: int | None = None
            clip_unmatched = 0

            for frame in frames:
                src_frame_idx = frame["source_frame_index"]
                src_pts_ms = float(frame["source_pts_ms"])
                global_pts_ms = offset_ms + src_pts_ms

                matched_rec: dict | None = None
                match_status = "unmatched"
                sync_error_ms: float | None = None
                start_delta_ms: float | None = None
                midpoint_delta_ms: float | None = None
                interpolated = False

                if telemetry_records:
                    idx = bisect.bisect_right(starts, global_pts_ms)
                    candidates: list[dict] = []
                    for cand_i in range(max(0, idx - 3), min(len(telemetry_records), idx + 2)):
                        candidates.append(telemetry_records[cand_i])

                    # First check exact interval containment [start_ms, end_ms]
                    containing = [
                        c
                        for c in candidates
                        if float(c["global_start_ms"]) <= global_pts_ms <= float(c["global_end_ms"])
                    ]
                    if containing:
                        matched_rec = min(
                            containing,
                            key=lambda c: abs(
                                global_pts_ms
                                - 0.5 * (float(c["global_start_ms"]) + float(c["global_end_ms"]))
                            ),
                        )
                        sync_error_ms = 0.0
                        start_delta_ms = abs(global_pts_ms - float(matched_rec["global_start_ms"]))
                        midpoint_delta_ms = abs(
                            global_pts_ms
                            - 0.5 * (float(matched_rec["global_start_ms"]) + float(matched_rec["global_end_ms"]))
                        )
                        match_status = "matched"
                    else:
                        # Check closest interval edge within tolerance
                        best_cand = None
                        best_dist = float("inf")
                        for c in candidates:
                            c_start = float(c["global_start_ms"])
                            c_end = float(c["global_end_ms"])
                            if global_pts_ms < c_start:
                                dist = c_start - global_pts_ms
                            elif global_pts_ms > c_end:
                                dist = global_pts_ms - c_end
                            else:
                                dist = 0.0
                            if dist < best_dist:
                                best_dist = dist
                                best_cand = c

                        if best_cand is not None and best_dist <= tolerance_ms:
                            matched_rec = best_cand
                            sync_error_ms = best_dist
                            start_delta_ms = abs(global_pts_ms - float(best_cand["global_start_ms"]))
                            midpoint_delta_ms = abs(
                                global_pts_ms
                                - 0.5 * (float(best_cand["global_start_ms"]) + float(best_cand["global_end_ms"]))
                            )
                            match_status = "tolerance_matched"

                lat = matched_rec.get("latitude") if matched_rec else None
                lon = matched_rec.get("longitude") if matched_rec else None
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
                                match_status = "missing_coordinates"
                                missing_coord_frames += 1
                        else:
                            match_status = "missing_coordinates"
                            missing_coord_frames += 1
                    else:
                        if match_status == "matched":
                            matched_frames += 1
                        else:
                            tolerance_matched_frames += 1

                    if sync_error_ms is not None:
                        sync_errors.append(sync_error_ms)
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
                    "global_frame_index": global_frame_index,
                    "global_pts_ms": round(global_pts_ms, 3),
                    "global_playback_timestamp": _format_playback_ts(global_pts_ms),
                    "source_video": v_path,
                    "source_srt": clip_info["srt_path"],
                    "source_clip_index": clip_info["clip_index"],
                    "source_frame_index": src_frame_idx,
                    "source_playback_timestamp": _format_playback_ts(src_pts_ms),
                    "original_recording_timestamp": (
                        matched_rec.get("original_recording_timestamp") if matched_rec else None
                    ),
                    "source_subtitle_index": (
                        matched_rec.get("source_subtitle_index") if matched_rec else None
                    ),
                    "global_subtitle_index": (
                        matched_rec.get("global_subtitle_index") if matched_rec else None
                    ),
                    "latitude": lat,
                    "longitude": lon,
                    "relative_altitude": (
                        matched_rec.get("relative_altitude") if matched_rec else None
                    ),
                    "absolute_altitude": (
                        matched_rec.get("absolute_altitude") if matched_rec else None
                    ),
                    "focal_length": (
                        matched_rec.get("focal_length") if matched_rec else None
                    ),
                    "camera_orientation": (
                        matched_rec.get("camera_orientation") if matched_rec else None
                    ),
                    "telemetry_match_status": match_status,
                    "sync_error_ms": round(sync_error_ms, 3) if sync_error_ms is not None else None,
                    "start_edge_delta_ms": round(start_delta_ms, 3) if start_delta_ms is not None else None,
                    "midpoint_delta_ms": round(midpoint_delta_ms, 3) if midpoint_delta_ms is not None else None,
                    "interpolated": interpolated,
                }
                mapping_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                global_frame_index += 1

            clip_boundary_checks.append(
                {
                    "clip_index": clip_info["clip_index"],
                    "filename": clip_info["filename"],
                    "frames_count": len(frames),
                    "timing_source": timing_src,
                    "first_matched_global_frame": clip_first_matched,
                    "last_matched_global_frame": clip_last_matched,
                    "unmatched_frames": clip_unmatched,
                }
            )

    total_matched = matched_frames + tolerance_matched_frames
    if global_frame_index == 0:
        status = "failed"
    elif unmatched_frames > 0 or missing_coord_frames > 0:
        status = "requires_review" if total_matched > 0 else "failed"
    else:
        status = "completed"

    report = {
        "session_id": session["session_id"],
        "status": status,
        "frame_mapping_path": str(frame_mapping_path),
        "total_video_frames": global_frame_index,
        "total_srt_entries": len(telemetry_records),
        "matched_frames": total_matched,
        "exact_interval_matched_frames": matched_frames,
        "tolerance_matched_frames": tolerance_matched_frames,
        "unmatched_frames": unmatched_frames,
        "missing_coordinate_frames": missing_coord_frames,
        "interpolated_frames": interpolated_frames,
        "sync_tolerance_ms": tolerance_ms,
        "allow_interpolation": interp_enabled,
        "sync_error_definition": (
            "interval_containment_distance_ms (0.0 when frame PTS falls within SRT [start_ms, end_ms]; "
            "start_edge_delta_ms and midpoint_delta_ms measure sub-interval PTS offset)."
        ),
        "mean_sync_error_ms": (
            round(sum(sync_errors) / len(sync_errors), 3) if sync_errors else None
        ),
        "max_sync_error_ms": round(max(sync_errors), 3) if sync_errors else None,
        "mean_start_delta_ms": (
            round(sum(start_deltas) / len(start_deltas), 3) if start_deltas else None
        ),
        "max_start_delta_ms": round(max(start_deltas), 3) if start_deltas else None,
        "mean_midpoint_delta_ms": (
            round(sum(midpoint_deltas) / len(midpoint_deltas), 3) if midpoint_deltas else None
        ),
        "max_midpoint_delta_ms": round(max(midpoint_deltas), 3) if midpoint_deltas else None,
        "timing_sources": timing_sources,
        "clip_boundary_checks": clip_boundary_checks,
    }
    sync_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
