"""Master SRT and unified telemetry JSONL generator."""

from __future__ import annotations

import json
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from backend.app.engines.telemetry.srt_parser import SrtEntry, SrtParseReport, format_srt_timestamp


def _build_master_srt_body(entry: SrtEntry, global_frame_index: int | None) -> str:
    """Reconstruct a clean SRT body preserving original telemetry and provenance."""
    lines: list[str] = []
    frame_part = (
        f"FrameCnt: {global_frame_index}"
        if global_frame_index is not None
        else "FrameCnt: N/A"
    )
    if entry.diff_time_ms is not None:
        diff_str = f"{int(entry.diff_time_ms) if entry.diff_time_ms.is_integer() else entry.diff_time_ms}ms"
        lines.append(f"{frame_part}, DiffTime: {diff_str}")
    else:
        lines.append(frame_part)

    if entry.recording_timestamp:
        lines.append(entry.recording_timestamp.replace("T", " "))

    brackets: list[str] = []
    if entry.iso is not None:
        brackets.append(f"[iso: {entry.iso}]")
    if entry.shutter_speed is not None:
        brackets.append(f"[shutter: {entry.shutter_speed}]")
    if entry.aperture is not None:
        brackets.append(f"[fnum: {entry.aperture}]")
    if entry.exposure_value is not None:
        ev_str = str(int(entry.exposure_value)) if float(entry.exposure_value).is_integer() else str(entry.exposure_value)
        brackets.append(f"[ev: {ev_str}]")
    if entry.focal_length is not None:
        brackets.append(f"[focal_len: {entry.focal_length}]")
    if entry.latitude is not None:
        brackets.append(f"[latitude: {entry.latitude}]")
    if entry.longitude is not None:
        brackets.append(f"[longitude: {entry.longitude}]")
    if entry.relative_altitude is not None or entry.absolute_altitude is not None:
        alt_parts: list[str] = []
        if entry.relative_altitude is not None:
            alt_parts.append(f"rel_alt: {entry.relative_altitude}")
        if entry.absolute_altitude is not None:
            alt_parts.append(f"abs_alt: {entry.absolute_altitude}")
        brackets.append(f"[{' '.join(alt_parts)}]")
    if entry.camera_orientation:
        for k, v in entry.camera_orientation.items():
            brackets.append(f"[{k}: {v}]")
    for k, v in entry.extra_telemetry.items():
        brackets.append(f"[{k}: {v}]")

    if brackets:
        lines.append(" ".join(brackets))

    return "\n".join(lines)


def _parse_iso_naive(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.strip().rstrip("Z")).replace(tzinfo=None)
    except ValueError:
        return None


def generate_master_srt(
    session: dict,
    srt_entries_map: dict[str, list[SrtEntry]],
    merge_report: dict,
    output_dir: str | Path,
    srt_reports_map: dict[str, SrtParseReport] | None = None,
) -> dict:
    """
    Generate master.srt, master_telemetry.jsonl, and srt_merge_report.json
    using verified clip timeline offsets (never rounded durations or assumed FPS).
    """
    if merge_report.get("status") == "failed" or merge_report.get("blocking_errors"):
        raise RuntimeError(
            f"Cannot generate master SRT for session {session.get('session_id')} because video merge failed verification."
        )

    out_path = Path(output_dir).resolve()
    telemetry_dir = out_path / "telemetry"
    telemetry_dir.mkdir(parents=True, exist_ok=True)

    master_srt_path = telemetry_dir / "master.srt"
    master_jsonl_path = telemetry_dir / "master_telemetry.jsonl"
    report_path = telemetry_dir / "srt_merge_report.json"

    clip_offsets = merge_report.get("clip_offsets") or []
    global_sub_idx = 0
    clip_summaries: list[dict] = []
    warnings: list[str] = []
    boundary_adjustments: list[dict] = []
    missing_gps_entries = 0
    invalid_coord_entries = 0
    malformed_entries_in_sources = 0
    repeated_gps_preserved = 0
    prev_valid_coord: tuple[float, float] | None = None
    prev_clip_last_rec_dt: datetime | None = None

    with (
        master_srt_path.open("w", encoding="utf-8") as srt_out,
        master_jsonl_path.open("w", encoding="utf-8") as jsonl_out,
    ):
        for clip_pos, clip_info in enumerate(clip_offsets):
            srt_path = str(Path(clip_info["srt_path"]).resolve())
            video_path = str(Path(clip_info["video_path"]).resolve())
            entries = srt_entries_map.get(srt_path, [])
            src_report = (srt_reports_map or {}).get(srt_path)
            if src_report is not None and src_report.malformed_entries > 0:
                malformed_entries_in_sources += src_report.malformed_entries
                warnings.append(
                    f"Source SRT {Path(srt_path).name} had {src_report.malformed_entries} malformed block(s) omitted from master SRT."
                )

            offset_ms_dec = Decimal(str(clip_info["start_offset_ms"]))
            offset_ms = float(offset_ms_dec)
            frame_offset = int(clip_info["start_frame_index"])
            clip_duration_ms = float(clip_info["duration_ms"])
            clip_end_ms = offset_ms + clip_duration_ms
            has_next_clip = clip_pos < len(clip_offsets) - 1

            frame_step_ms = 33.4
            r_fps_raw = clip_info.get("r_frame_rate")
            if r_fps_raw and r_fps_raw not in {"0/0", "N/A"}:
                try:
                    fps_frac = Fraction(r_fps_raw)
                    if fps_frac > 0:
                        frame_step_ms = float(1000 / fps_frac)
                except (ValueError, ZeroDivisionError):
                    pass
            precision_tol_ms = max(50.0, 1.5 * frame_step_ms)

            if not entries:
                warnings.append(f"No SRT entries found for clip {clip_info['filename']}.")

            first_clip_entry_ts = next((e.recording_timestamp for e in entries if e.recording_timestamp), None)
            first_rec_dt = _parse_iso_naive(first_clip_entry_ts)
            rec_gap_from_prev_ms: float | None = None
            if prev_clip_last_rec_dt is not None and first_rec_dt is not None:
                rec_gap_from_prev_ms = round((first_rec_dt - prev_clip_last_rec_dt).total_seconds() * 1000.0, 3)

            clip_count = 0
            clip_first_rec: dict | None = None
            clip_last_rec: dict | None = None
            clip_last_rec_ts: str | None = None

            for entry in entries:
                global_sub_idx += 1
                clip_count += 1

                global_start_ms = float(offset_ms_dec + Decimal(str(entry.start_ms)))
                unadjusted_global_end_ms = float(offset_ms_dec + Decimal(str(entry.end_ms)))
                global_end_ms = unadjusted_global_end_ms
                boundary_adjustment_ms = 0.0
                boundary_overflow_type: str | None = None

                if global_end_ms < global_start_ms:
                    global_end_ms = global_start_ms
                    boundary_adjustment_ms = round(global_end_ms - unadjusted_global_end_ms, 3)
                    boundary_overflow_type = "inverted_entry_timecode"
                    warnings.append(
                        f"Clip {clip_info['filename']} SRT entry {entry.subtitle_index} had end < start; clamped."
                    )

                if entry.start_ms > clip_duration_ms + precision_tol_ms:
                    overflow_ms = entry.start_ms - clip_duration_ms
                    boundary_overflow_type = "timeline_discrepancy"
                    msg = (
                        f"Clip {clip_info['filename']} SRT entry {entry.subtitle_index} "
                        f"starts {overflow_ms:.1f}ms past video duration ({clip_duration_ms:.1f}ms)."
                    )
                    warnings.append(msg)
                    boundary_adjustments.append({
                        "clip_index": clip_info["clip_index"],
                        "filename": clip_info["filename"],
                        "global_subtitle_index": global_sub_idx,
                        "source_subtitle_index": entry.subtitle_index,
                        "classification": boundary_overflow_type,
                        "overflow_ms": round(overflow_ms, 3),
                        "adjustment_ms": 0.0,
                        "clamped": False,
                        "message": msg,
                    })
                elif has_next_clip and global_start_ms < clip_end_ms and global_end_ms > clip_end_ms:
                    overflow_ms = global_end_ms - clip_end_ms
                    if overflow_ms <= precision_tol_ms:
                        boundary_overflow_type = "precision_or_frame_rounding"
                        global_end_ms = clip_end_ms
                        boundary_adjustment_ms = round(clip_end_ms - unadjusted_global_end_ms, 3)
                        msg = (
                            f"Clip {clip_info['filename']} SRT entry {entry.subtitle_index} exceeded clip boundary "
                            f"by {overflow_ms:.2f}ms (precision/frame rounding); adjusted by {boundary_adjustment_ms:.2f}ms "
                            f"while preserving unadjusted_global_end_ms."
                        )
                        warnings.append(msg)
                        boundary_adjustments.append({
                            "clip_index": clip_info["clip_index"],
                            "filename": clip_info["filename"],
                            "global_subtitle_index": global_sub_idx,
                            "source_subtitle_index": entry.subtitle_index,
                            "classification": boundary_overflow_type,
                            "overflow_ms": round(overflow_ms, 3),
                            "adjustment_ms": boundary_adjustment_ms,
                            "clamped": True,
                            "message": msg,
                        })
                    else:
                        entry_dur_ms = max(0, entry.end_ms - entry.start_ms)
                        boundary_overflow_type = (
                            "subtitle_duration_overflow"
                            if overflow_ms <= 250.0 and entry_dur_ms > precision_tol_ms
                            else "timeline_discrepancy"
                        )
                        msg = (
                            f"Clip {clip_info['filename']} SRT entry {entry.subtitle_index} extends "
                            f"{overflow_ms:.1f}ms past clip boundary ({boundary_overflow_type}); "
                            f"original timestamp preserved without silent clamping."
                        )
                        warnings.append(msg)
                        boundary_adjustments.append({
                            "clip_index": clip_info["clip_index"],
                            "filename": clip_info["filename"],
                            "global_subtitle_index": global_sub_idx,
                            "source_subtitle_index": entry.subtitle_index,
                            "classification": boundary_overflow_type,
                            "overflow_ms": round(overflow_ms, 3),
                            "adjustment_ms": 0.0,
                            "clamped": False,
                            "message": msg,
                        })

                if entry.frame_count is not None and entry.frame_count > 0:
                    source_frame_idx: int | None = entry.frame_count - 1
                    global_frame_idx: int | None = frame_offset + source_frame_idx
                    global_frame_cnt_1based: int | None = global_frame_idx + 1
                    frame_ref_source = "srt_frame_cnt"
                else:
                    source_frame_idx = None
                    global_frame_idx = None
                    global_frame_cnt_1based = None
                    frame_ref_source = "subtitle_playback_time"

                if entry.latitude is None or entry.longitude is None:
                    missing_gps_entries += 1
                elif not entry.coordinate_valid:
                    invalid_coord_entries += 1
                else:
                    cur_coord = (entry.latitude, entry.longitude)
                    if prev_valid_coord is not None and cur_coord == prev_valid_coord:
                        repeated_gps_preserved += 1
                    prev_valid_coord = cur_coord

                global_start_ts = format_srt_timestamp(int(round(global_start_ms)))
                global_end_ts = format_srt_timestamp(int(round(global_end_ms)))

                body = _build_master_srt_body(entry, global_frame_cnt_1based)
                srt_out.write(
                    f"{global_sub_idx}\n"
                    f"{global_start_ts} --> {global_end_ts}\n"
                    f"{body}\n\n"
                )

                record = {
                    "global_subtitle_index": global_sub_idx,
                    "global_frame_index": global_frame_idx,
                    "global_frame_count": global_frame_cnt_1based,
                    "frame_reference_source": frame_ref_source,
                    "global_start_ms": round(global_start_ms, 3),
                    "global_end_ms": round(global_end_ms, 3),
                    "unadjusted_global_end_ms": round(unadjusted_global_end_ms, 3),
                    "boundary_adjustment_ms": boundary_adjustment_ms,
                    "boundary_overflow_type": boundary_overflow_type,
                    "global_start_timestamp": global_start_ts,
                    "global_end_timestamp": global_end_ts,
                    "playback_timeline_offset_ms": round(offset_ms, 3),
                    "recording_gap_from_previous_clip_ms": rec_gap_from_prev_ms if clip_count == 1 else None,
                    "session_id": session["session_id"],
                    "source_video": video_path,
                    "source_video_filename": Path(video_path).name,
                    "source_srt": srt_path,
                    "source_srt_filename": Path(srt_path).name,
                    "source_clip_index": clip_info["clip_index"],
                    "source_subtitle_index": entry.subtitle_index,
                    "source_frame_count": entry.frame_count,
                    "source_frame_index": source_frame_idx,
                    "source_start_ms": entry.start_ms,
                    "source_end_ms": entry.end_ms,
                    "source_playback_timestamp": entry.start_timestamp,
                    "original_recording_timestamp": entry.recording_timestamp,
                    "latitude": entry.latitude,
                    "longitude": entry.longitude,
                    "coordinate_valid": entry.coordinate_valid,
                    "relative_altitude": entry.relative_altitude,
                    "absolute_altitude": entry.absolute_altitude,
                    "focal_length": entry.focal_length,
                    "iso": entry.iso,
                    "shutter_speed": entry.shutter_speed,
                    "aperture": entry.aperture,
                    "exposure_value": entry.exposure_value,
                    "camera_orientation": entry.camera_orientation,
                    "extra_telemetry": entry.extra_telemetry,
                }
                jsonl_out.write(json.dumps(record, ensure_ascii=False) + "\n")

                if clip_first_rec is None:
                    clip_first_rec = record
                clip_last_rec = record
                if entry.recording_timestamp:
                    clip_last_rec_ts = entry.recording_timestamp

            if clip_last_rec_ts:
                prev_clip_last_rec_dt = _parse_iso_naive(clip_last_rec_ts)
            else:
                prev_clip_last_rec_dt = None

            clip_summaries.append(
                {
                    "clip_index": clip_info["clip_index"],
                    "filename": clip_info["filename"],
                    "source_video": video_path,
                    "source_srt": srt_path,
                    "source_srt_filename": Path(srt_path).name,
                    "entries_merged": clip_count,
                    "timeline_offset_ms": round(offset_ms, 3),
                    "frame_offset": frame_offset,
                    "first_global_subtitle_index": clip_first_rec["global_subtitle_index"] if clip_first_rec else None,
                    "last_global_subtitle_index": clip_last_rec["global_subtitle_index"] if clip_last_rec else None,
                    "first_source_subtitle_index": clip_first_rec["source_subtitle_index"] if clip_first_rec else None,
                    "last_source_subtitle_index": clip_last_rec["source_subtitle_index"] if clip_last_rec else None,
                    "first_global_frame_index": clip_first_rec["global_frame_index"] if clip_first_rec else None,
                    "last_global_frame_index": clip_last_rec["global_frame_index"] if clip_last_rec else None,
                    "first_global_start_ms": clip_first_rec["global_start_ms"] if clip_first_rec else None,
                    "last_global_end_ms": clip_last_rec["global_end_ms"] if clip_last_rec else None,
                    "first_recording_timestamp": first_clip_entry_ts,
                    "last_recording_timestamp": clip_last_rec_ts,
                }
            )

    if missing_gps_entries > 0:
        warnings.append(f"{missing_gps_entries} SRT entry/entries had missing GPS coordinates (kept blank without interpolation).")
    if invalid_coord_entries > 0:
        warnings.append(f"{invalid_coord_entries} SRT entry/entries had out-of-range/invalid GPS coordinates (preserved with coordinate_valid=false).")

    boundary_validations: list[dict] = []
    for prev_sum, next_sum in zip(clip_summaries, clip_summaries[1:]):
        prev_sub = prev_sum.get("last_global_subtitle_index")
        next_sub = next_sum.get("first_global_subtitle_index")
        sub_contiguous = (
            prev_sub is not None and next_sub is not None and next_sub == prev_sub + 1
        )
        prev_end_ms = prev_sum.get("last_global_end_ms")
        next_start_ms = next_sum.get("first_global_start_ms")
        pb_gap_ms = (
            round(float(next_start_ms) - float(prev_end_ms), 3)
            if prev_end_ms is not None and next_start_ms is not None
            else None
        )
        pb_overlap = pb_gap_ms is not None and pb_gap_ms < -1.0

        prev_rec = _parse_iso_naive(prev_sum.get("last_recording_timestamp"))
        next_rec = _parse_iso_naive(next_sum.get("first_recording_timestamp"))
        rec_gap_ms: float | None = None
        rec_continuity = "unavailable"
        if prev_rec is not None and next_rec is not None:
            rec_gap_ms = round((next_rec - prev_rec).total_seconds() * 1000.0, 3)
            if rec_gap_ms < -250.0:
                rec_continuity = "overlap"
            elif rec_gap_ms > 1000.0:
                rec_continuity = "gap"
            else:
                rec_continuity = "continuous"

        b_warns: list[str] = []
        if not sub_contiguous:
            b_warns.append("Subtitle index discontinuity or empty clip SRT at boundary.")
        if pb_overlap:
            msg = (
                f"Master SRT playback overlap ({pb_gap_ms}ms) between {prev_sum['filename']} "
                f"and {next_sum['filename']}."
            )
            b_warns.append(msg)
            warnings.append(msg)

        boundary_validations.append(
            {
                "previous_clip": {
                    "clip_index": prev_sum["clip_index"],
                    "filename": prev_sum["filename"],
                    "source_srt_filename": prev_sum["source_srt_filename"],
                    "last_global_subtitle_index": prev_sub,
                    "last_source_subtitle_index": prev_sum.get("last_source_subtitle_index"),
                    "last_global_frame_index": prev_sum.get("last_global_frame_index"),
                    "last_global_end_ms": prev_end_ms,
                    "last_recording_timestamp": prev_sum.get("last_recording_timestamp"),
                },
                "next_clip": {
                    "clip_index": next_sum["clip_index"],
                    "filename": next_sum["filename"],
                    "source_srt_filename": next_sum["source_srt_filename"],
                    "first_global_subtitle_index": next_sub,
                    "first_source_subtitle_index": next_sum.get("first_source_subtitle_index"),
                    "first_global_frame_index": next_sum.get("first_global_frame_index"),
                    "first_global_start_ms": next_start_ms,
                    "first_recording_timestamp": next_sum.get("first_recording_timestamp"),
                },
                "subtitle_index_contiguous": sub_contiguous,
                "playback_gap_ms": pb_gap_ms,
                "playback_overlap_detected": pb_overlap,
                "recording_gap_ms": rec_gap_ms,
                "recording_continuity": rec_continuity,
                "checks_passed": len(b_warns) == 0,
                "warnings": b_warns,
            }
        )

    dedup_warnings = list(dict.fromkeys(warnings))
    report = {
        "session_id": session["session_id"],
        "status": "completed" if global_sub_idx > 0 else "failed",
        "total_entries": global_sub_idx,
        "master_srt_entry_count": global_sub_idx,
        "master_srt_path": str(master_srt_path),
        "master_telemetry_path": str(master_jsonl_path),
        "missing_gps_entries": missing_gps_entries,
        "invalid_coordinate_entries": invalid_coord_entries,
        "malformed_entries_in_sources": malformed_entries_in_sources,
        "repeated_gps_entries_preserved": repeated_gps_preserved,
        "clips": clip_summaries,
        "boundary_validations": boundary_validations,
        "boundary_adjustments": boundary_adjustments,
        "warnings": dedup_warnings[:100],
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
