"""Master SRT and unified telemetry JSONL generator."""

from __future__ import annotations

import json
from pathlib import Path

from backend.app.engines.telemetry.srt_parser import SrtEntry, format_srt_timestamp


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
        brackets.append(f"[focal_len: {entry.focal_length:.2f}]")
    if entry.latitude is not None:
        brackets.append(f"[latitude: {entry.latitude:.6f}]")
    if entry.longitude is not None:
        brackets.append(f"[longitude: {entry.longitude:.6f}]")
    if entry.relative_altitude is not None or entry.absolute_altitude is not None:
        alt_parts: list[str] = []
        if entry.relative_altitude is not None:
            alt_parts.append(f"rel_alt: {entry.relative_altitude:.3f}")
        if entry.absolute_altitude is not None:
            alt_parts.append(f"abs_alt: {entry.absolute_altitude:.3f}")
        brackets.append(f"[{' '.join(alt_parts)}]")
    if entry.camera_orientation:
        for k, v in entry.camera_orientation.items():
            brackets.append(f"[{k}: {v}]")
    for k, v in entry.extra_telemetry.items():
        brackets.append(f"[{k}: {v}]")

    if brackets:
        lines.append(" ".join(brackets))

    return "\n".join(lines)


def generate_master_srt(
    session: dict,
    srt_entries_map: dict[str, list[SrtEntry]],
    merge_report: dict,
    output_dir: str | Path,
) -> dict:
    """
    Generate master.srt, master_telemetry.jsonl, and srt_merge_report.json
    using verified clip timeline offsets (never rounded durations or assumed FPS).
    """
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

    with (
        master_srt_path.open("w", encoding="utf-8") as srt_out,
        master_jsonl_path.open("w", encoding="utf-8") as jsonl_out,
    ):
        for clip_info in clip_offsets:
            srt_path = str(Path(clip_info["srt_path"]).resolve())
            video_path = str(Path(clip_info["video_path"]).resolve())
            entries = srt_entries_map.get(srt_path, [])
            offset_ms = float(clip_info["start_offset_ms"])
            frame_offset = int(clip_info["start_frame_index"])
            clip_duration_ms = float(clip_info["duration_ms"])

            if not entries:
                warnings.append(f"No SRT entries found for clip {clip_info['filename']}.")

            clip_count = 0
            for entry in entries:
                global_sub_idx += 1
                clip_count += 1

                global_start_ms = offset_ms + float(entry.start_ms)
                global_end_ms = offset_ms + float(entry.end_ms)
                if global_end_ms < global_start_ms:
                    global_end_ms = global_start_ms

                if entry.start_ms > clip_duration_ms + 500.0:
                    warnings.append(
                        f"Clip {clip_info['filename']} SRT entry {entry.subtitle_index} "
                        f"({entry.start_ms}ms) exceeds video duration ({clip_duration_ms:.1f}ms)."
                    )

                source_frame_idx = (
                    entry.frame_count - 1
                    if entry.frame_count is not None and entry.frame_count > 0
                    else entry.subtitle_index - 1
                )
                global_frame_idx = frame_offset + max(0, source_frame_idx)
                global_frame_cnt_1based = global_frame_idx + 1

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
                    "global_start_ms": round(global_start_ms, 3),
                    "global_end_ms": round(global_end_ms, 3),
                    "global_start_timestamp": global_start_ts,
                    "global_end_timestamp": global_end_ts,
                    "source_video": video_path,
                    "source_srt": srt_path,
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

            clip_summaries.append(
                {
                    "clip_index": clip_info["clip_index"],
                    "filename": clip_info["filename"],
                    "source_srt": srt_path,
                    "entries_merged": clip_count,
                    "timeline_offset_ms": round(offset_ms, 3),
                    "frame_offset": frame_offset,
                }
            )

    report = {
        "session_id": session["session_id"],
        "status": "completed" if global_sub_idx > 0 else "failed",
        "total_entries": global_sub_idx,
        "master_srt_path": str(master_srt_path),
        "master_telemetry_path": str(master_jsonl_path),
        "clips": clip_summaries,
        "warnings": warnings[:100],
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
