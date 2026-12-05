"""FFmpeg-based video concatenation and logical timeline builder."""

from __future__ import annotations

import json
import logging
import subprocess
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from backend.app.core.config import settings
from backend.app.engines.video.metadata import (
    VideoMetadata,
    VideoMetadataError,
    extract_frame_timestamps,
    extract_video_metadata,
)

logger = logging.getLogger(__name__)


class VideoMergeError(RuntimeError):
    """Raised when video merging or post-merge FFprobe validation fails."""


def _escape_concat_path(path: Path) -> str:
    """Format a path safely for FFmpeg concat demuxer list files."""
    posix_path = path.resolve().as_posix()
    escaped = posix_path.replace("'", "'\\''")
    return f"file '{escaped}'"


def _parse_iso_naive(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.strip().rstrip("Z")).replace(tzinfo=None)
    except ValueError:
        return None


def _compute_logical_clip_offsets(
    clips: list[dict],
    video_metadata_map: dict[str, VideoMetadata],
) -> tuple[list[dict], float, int, list[dict]]:
    """Compute cumulative duration offsets and frame offsets across clips without rounding drift."""
    offsets: list[dict] = []
    discrepancies: list[dict] = []
    cumulative_ms = Decimal("0")
    cumulative_frames = 0

    for idx, clip in enumerate(clips, start=1):
        v_path = str(Path(clip["video_path"]).resolve())
        if v_path not in video_metadata_map:
            raise VideoMergeError(f"Video metadata missing for clip: {v_path}")
        meta = video_metadata_map[v_path]
        if not getattr(meta, "is_readable", True):
            raise VideoMergeError(f"Video file is unreadable: {meta.filename}")
        duration_sec = meta.duration_seconds
        if duration_sec is None or duration_sec <= 0:
            raise VideoMergeError(
                f"Cannot determine valid duration for clip {meta.filename}; cannot compute exact timeline offset."
            )
        frame_count = meta.frame_count or 0
        if frame_count <= 0:
            raise VideoMergeError(
                f"Clip {meta.filename} has zero/unavailable frame count; cannot build frame timeline."
            )

        duration_ms_dec = Decimal(str(duration_sec)) * Decimal("1000")
        end_ms_dec = cumulative_ms + duration_ms_dec
        start_ms_f = float(round(cumulative_ms, 6))
        end_ms_f = float(round(end_ms_dec, 6))
        duration_ms_f = float(round(duration_ms_dec, 6))

        # Compare container duration against frame_count / r_frame_rate when fractional FPS is known
        nominal_fps = None
        if meta.r_frame_rate and meta.r_frame_rate not in {"0/0", "N/A"}:
            try:
                nominal_fps = Fraction(meta.r_frame_rate)
            except (ValueError, ZeroDivisionError):
                nominal_fps = None
        if nominal_fps and nominal_fps > 0 and frame_count > 0:
            expected_from_frames_ms = float((Fraction(frame_count) / nominal_fps) * 1000)
            fps_dur_diff = abs(duration_ms_f - expected_from_frames_ms)
            if fps_dur_diff > max(120.0, 0.05 * duration_ms_f):
                discrepancies.append(
                    {
                        "code": "clip_duration_vs_fps_mismatch",
                        "clip": meta.filename,
                        "container_duration_ms": round(duration_ms_f, 3),
                        "frame_rate_duration_ms": round(expected_from_frames_ms, 3),
                        "difference_ms": round(fps_dur_diff, 3),
                        "message": (
                            f"Clip {meta.filename} container duration ({duration_ms_f:.2f}ms) differs from "
                            f"frame_count/r_frame_rate ({expected_from_frames_ms:.2f}ms)."
                        ),
                    }
                )

        offsets.append(
            {
                "clip_index": clip.get("clip_index", idx),
                "filename": meta.filename,
                "video_path": v_path,
                "srt_path": str(Path(clip["srt_path"]).resolve()),
                "start_offset_ms": start_ms_f,
                "end_offset_ms": end_ms_f,
                "duration_ms": duration_ms_f,
                "start_frame_index": cumulative_frames,
                "end_frame_index": cumulative_frames + frame_count,
                "first_global_frame_index": cumulative_frames,
                "last_global_frame_index": cumulative_frames + frame_count - 1,
                "frame_count": frame_count,
                "r_frame_rate": meta.r_frame_rate,
                "avg_frame_rate": meta.avg_frame_rate,
                "time_base": meta.time_base,
                "start_recording_timestamp": clip.get("start_timestamp"),
                "end_recording_timestamp": clip.get("end_timestamp"),
                "timestamp_source": clip.get("timestamp_source"),
            }
        )
        cumulative_ms = end_ms_dec
        cumulative_frames += frame_count

    return offsets, float(round(cumulative_ms, 6)), cumulative_frames, discrepancies


def _validate_video_boundaries(clip_offsets: list[dict]) -> tuple[list[dict], list[str]]:
    """Validate frame indices, timeline offsets, and recording continuity across clip seams."""
    boundaries: list[dict] = []
    warnings: list[str] = []

    for prev_off, next_off in zip(clip_offsets, clip_offsets[1:]):
        offset_gap_ms = round(float(next_off["start_offset_ms"]) - float(prev_off["end_offset_ms"]), 3)
        prev_last_global = prev_off.get("last_global_frame_index")
        next_first_global = next_off.get("first_global_frame_index")
        frame_contiguous = (
            prev_last_global is not None
            and next_first_global is not None
            and next_first_global == prev_last_global + 1
        )

        prev_rec_end = _parse_iso_naive(prev_off.get("end_recording_timestamp"))
        next_rec_start = _parse_iso_naive(next_off.get("start_recording_timestamp"))
        rec_gap_ms: float | None = None
        rec_continuity = "unavailable"
        if prev_rec_end is not None and next_rec_start is not None:
            rec_gap_ms = round((next_rec_start - prev_rec_end).total_seconds() * 1000.0, 3)
            if rec_gap_ms < -250.0:
                rec_continuity = "overlap"
            elif rec_gap_ms > 1000.0:
                rec_continuity = "gap"
            else:
                rec_continuity = "continuous"

        b_warnings: list[str] = []
        if abs(offset_gap_ms) > 1e-3:
            msg = (
                f"Timeline offset gap ({offset_gap_ms}ms) between {prev_off['filename']} "
                f"and {next_off['filename']}."
            )
            b_warnings.append(msg)
            warnings.append(msg)
        if not frame_contiguous:
            msg = (
                f"Frame index discontinuity between {prev_off['filename']} "
                f"(last={prev_last_global}) and {next_off['filename']} (first={next_first_global})."
            )
            b_warnings.append(msg)
            warnings.append(msg)

        boundaries.append(
            {
                "previous_clip": {
                    "clip_index": prev_off["clip_index"],
                    "filename": prev_off["filename"],
                    "video_path": prev_off["video_path"],
                    "srt_path": prev_off["srt_path"],
                    "last_source_frame_index": (prev_off["frame_count"] - 1) if prev_off["frame_count"] > 0 else None,
                    "last_global_frame_index": prev_last_global,
                    "start_offset_ms": prev_off["start_offset_ms"],
                    "end_offset_ms": prev_off["end_offset_ms"],
                    "frame_count": prev_off["frame_count"],
                    "duration_ms": prev_off["duration_ms"],
                    "recording_end_timestamp": prev_off.get("end_recording_timestamp"),
                },
                "next_clip": {
                    "clip_index": next_off["clip_index"],
                    "filename": next_off["filename"],
                    "video_path": next_off["video_path"],
                    "srt_path": next_off["srt_path"],
                    "first_source_frame_index": 0 if next_off["frame_count"] > 0 else None,
                    "first_global_frame_index": next_first_global,
                    "start_offset_ms": next_off["start_offset_ms"],
                    "end_offset_ms": next_off["end_offset_ms"],
                    "frame_count": next_off["frame_count"],
                    "duration_ms": next_off["duration_ms"],
                    "recording_start_timestamp": next_off.get("start_recording_timestamp"),
                },
                "master_timeline_offset_gap_ms": offset_gap_ms,
                "frame_index_contiguous": frame_contiguous,
                "recording_gap_ms": rec_gap_ms,
                "recording_continuity": rec_continuity,
                "checks_passed": len(b_warnings) == 0,
                "warnings": b_warnings,
            }
        )

    return boundaries, warnings


def _verify_merged_output(
    merged_video_path: Path,
    expected_total_duration_ms: float,
    expected_total_frames: int,
    clips: list[dict],
    reencoded: bool,
    ffprobe_bin: str,
    verify_packets: bool = True,
) -> tuple[VideoMetadata, dict]:
    """Verify merged video streams, frame counts, duration, and packet PTS continuity via FFprobe."""
    verified_meta = extract_video_metadata(merged_video_path, ffprobe_path=ffprobe_bin)
    if verified_meta.duration_seconds is None or verified_meta.duration_seconds <= 0:
        raise VideoMergeError("Merged video verification failed: invalid duration.")

    discrepancies: list[dict] = []
    warnings: list[str] = []
    blocking_errors: list[dict] = []
    limitations: list[str] = []

    verified_duration_ms = verified_meta.duration_seconds * 1000.0
    duration_diff_ms = abs(verified_duration_ms - expected_total_duration_ms)
    duration_tol_ms = max(250.0, 0.03 * expected_total_duration_ms)
    if duration_diff_ms > duration_tol_ms:
        msg = (
            f"Merged duration ({verified_duration_ms:.2f}ms) differs from sum of source clips "
            f"({expected_total_duration_ms:.2f}ms) by {duration_diff_ms:.2f}ms."
        )
        discrepancies.append(
            {
                "code": "duration_discrepancy",
                "expected_ms": round(expected_total_duration_ms, 3),
                "verified_ms": round(verified_duration_ms, 3),
                "difference_ms": round(duration_diff_ms, 3),
                "message": msg,
            }
        )
        warnings.append(msg)
        if expected_total_duration_ms > 2000.0 and verified_duration_ms < expected_total_duration_ms * 0.5:
            blocking_errors.append({"code": "severe_duration_truncation", "message": msg})

    reencode_mapping_affected = False
    if verified_meta.frame_count is not None and expected_total_frames > 0:
        frame_diff = verified_meta.frame_count - expected_total_frames
        if abs(frame_diff) > len(clips):
            code = "frame_duplication_detected" if frame_diff > 0 else "frame_drop_detected"
            msg = (
                f"Merged frame count ({verified_meta.frame_count}) differs from sum of source clips "
                f"({expected_total_frames}) by {frame_diff:+d} frame(s)."
            )
            discrepancies.append(
                {
                    "code": code,
                    "expected_frames": expected_total_frames,
                    "verified_frames": verified_meta.frame_count,
                    "difference_frames": frame_diff,
                    "message": msg,
                }
            )
            warnings.append(msg)
        if reencoded and frame_diff != 0:
            reencode_mapping_affected = True
            msg = (
                f"Re-encoding changed total frame count from {expected_total_frames} to "
                f"{verified_meta.frame_count}; frame-to-telemetry mapping requires timestamp alignment."
            )
            discrepancies.append(
                {
                    "code": "reencode_frame_count_changed",
                    "expected_frames": expected_total_frames,
                    "verified_frames": verified_meta.frame_count,
                    "difference_frames": frame_diff,
                    "message": msg,
                }
            )
            warnings.append(msg)
    elif verified_meta.frame_count is None:
        limitations.append("Merged output frame_count unavailable in FFprobe stream metadata.")

    packet_check: dict = {"checked": False, "packet_count": None, "duplicate_pts_count": 0, "pts_discontinuities": []}
    if verify_packets:
        try:
            packets = extract_frame_timestamps(
                merged_video_path,
                ffprobe_path=ffprobe_bin,
                video_stream_index=verified_meta.video_stream_index,
            )
            packet_check["checked"] = True
            packet_check["packet_count"] = len(packets)
            if packets:
                fps_val = verified_meta.r_frame_rate_float or verified_meta.avg_frame_rate_float or 30.0
                expected_step_ms = 1000.0 / max(1.0, fps_val)
                dup_pts = 0
                disconts: list[dict] = []
                for idx in range(1, len(packets)):
                    dt_ms = packets[idx]["pts_ms"] - packets[idx - 1]["pts_ms"]
                    if abs(dt_ms) < 1e-3:
                        dup_pts += 1
                    elif dt_ms > max(500.0, expected_step_ms * 4.0):
                        disconts.append(
                            {
                                "frame_index": idx,
                                "previous_pts_ms": round(packets[idx - 1]["pts_ms"], 3),
                                "current_pts_ms": round(packets[idx]["pts_ms"], 3),
                                "gap_ms": round(dt_ms, 3),
                            }
                        )
                packet_check["duplicate_pts_count"] = dup_pts
                packet_check["pts_discontinuities"] = disconts[:20]
                if dup_pts > 0:
                    msg = f"Detected {dup_pts} duplicate presentation timestamp(s) in merged video."
                    discrepancies.append({"code": "duplicate_pts", "count": dup_pts, "message": msg})
                    warnings.append(msg)
                if disconts:
                    msg = f"Detected {len(disconts)} presentation timestamp gap(s)/discontinuity(ies) in merged video."
                    discrepancies.append({"code": "pts_discontinuity", "count": len(disconts), "message": msg})
                    warnings.append(msg)
                if expected_total_frames > 0 and abs(len(packets) - expected_total_frames) > len(clips):
                    msg = (
                        f"Merged packet count ({len(packets)}) differs from expected source frame sum "
                        f"({expected_total_frames})."
                    )
                    if not any(d["code"] in {"frame_drop_detected", "frame_duplication_detected"} for d in discrepancies):
                        discrepancies.append(
                            {
                                "code": "packet_count_mismatch",
                                "expected_frames": expected_total_frames,
                                "verified_packets": len(packets),
                                "message": msg,
                            }
                        )
                        warnings.append(msg)
        except VideoMetadataError as exc:
            limitations.append(f"Packet PTS continuity check skipped: {exc}")

    return verified_meta, {
        "discrepancies": discrepancies,
        "warnings": warnings,
        "blocking_errors": blocking_errors,
        "limitations": limitations,
        "packet_check": packet_check,
        "reencode_mapping_affected": reencode_mapping_affected,
    }


def merge_session_videos(
    session: dict,
    video_metadata_map: dict[str, VideoMetadata],
    output_dir: str | Path,
    ffmpeg_path: str | None = None,
    ffprobe_path: str | None = None,
    fallback_strategy: str | None = None,
    logical_merge_only: bool | None = None,
    verify_packets: bool = True,
) -> dict:
    """
    Merge clips in a recording session into a continuous timeline and video artifact.

    Uses lossless FFmpeg stream-copy concatenation by default. Supports
    logical_merge_only=True to avoid duplicating large multi-GB files when only
    timeline metadata is required, and validates any created MP4 via FFprobe.
    """
    if session.get("status") == "invalid" or session.get("blocking_errors"):
        raise VideoMergeError(
            f"Session {session.get('session_id')} has blocking validation errors and cannot be merged."
        )

    clips = session.get("clips") or []
    if not clips:
        raise VideoMergeError(f"Session {session.get('session_id')} has no clips to merge.")

    ordered_clips = sorted(clips, key=lambda c: int(c.get("clip_index", 0)))
    for clip in ordered_clips:
        vp = Path(clip["video_path"]).resolve()
        if not vp.is_file() or vp.stat().st_size == 0:
            raise VideoMergeError(f"Source video file missing or empty: {vp}")

    out_path = Path(output_dir).resolve()
    video_dir = out_path / "video"
    video_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = ffmpeg_path or settings.ffmpeg_path
    ffprobe_bin = ffprobe_path or settings.ffprobe_path
    fallback = (
        fallback_strategy
        if fallback_strategy is not None
        else settings.video_merge_fallback_strategy
    )
    logical_only = (
        logical_merge_only
        if logical_merge_only is not None
        else settings.logical_merge_only
    )

    clip_offsets, total_duration_ms, total_frames, offset_discrepancies = _compute_logical_clip_offsets(
        ordered_clips,
        video_metadata_map,
    )
    boundary_validations, boundary_warnings = _validate_video_boundaries(clip_offsets)

    ordered_source_clips = [
        {
            "clip_index": off["clip_index"],
            "filename": off["filename"],
            "video_path": off["video_path"],
            "srt_path": off["srt_path"],
        }
        for off in clip_offsets
    ]
    source_frame_counts = {off["filename"]: off["frame_count"] for off in clip_offsets}
    source_durations_ms = {off["filename"]: off["duration_ms"] for off in clip_offsets}
    source_rec_ranges = [
        {
            "clip_index": off["clip_index"],
            "filename": off["filename"],
            "start_recording_timestamp": off.get("start_recording_timestamp"),
            "end_recording_timestamp": off.get("end_recording_timestamp"),
            "timestamp_source": off.get("timestamp_source"),
        }
        for off in clip_offsets
    ]

    merged_video_path = video_dir / "merged_video.mp4"
    concat_list_path = video_dir / "concat_list.txt"
    report_path = video_dir / "video_merge_report.json"

    if logical_only:
        warnings = [
            "logical_merge_only=True; physical merged_video.mp4 was not written.",
            *boundary_warnings,
            *[d["message"] for d in offset_discrepancies],
        ]
        limitations = [
            "Physical merged_video.mp4 was not created (logical_merge_only=True); downstream reading uses source clips via clip_offsets."
        ]
        verification_status = (
            "verified_with_warnings" if (offset_discrepancies or boundary_warnings) else "verified"
        )
        report = {
            "session_id": session["session_id"],
            "status": "completed",
            "mode": "logical_timeline",
            "merge_method": "logical_timeline",
            "reencoded": False,
            "reencode_mapping_affected": False,
            "merged_video_path": None,
            "source_clips_count": len(ordered_clips),
            "ordered_source_clips": ordered_source_clips,
            "source_frame_counts": source_frame_counts,
            "output_frame_count": total_frames,
            "source_durations_ms": source_durations_ms,
            "output_duration_ms": total_duration_ms,
            "expected_total_duration_ms": total_duration_ms,
            "expected_total_frames": total_frames,
            "clip_offsets": clip_offsets,
            "per_clip_playback_offsets": clip_offsets,
            "source_recording_timestamp_ranges": source_rec_ranges,
            "boundary_validations": boundary_validations,
            "discrepancies": offset_discrepancies,
            "blocking_errors": [],
            "verification_status": verification_status,
            "limitations": limitations,
            "verified_metadata": None,
            "ffmpeg_command": None,
            "warnings": warnings,
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    stream_copy_compatible = bool(session.get("stream_copy_compatible", True))
    if not stream_copy_compatible and fallback != "reencode":
        raise VideoMergeError(
            f"Session {session['session_id']} clips are incompatible for stream-copy merge "
            f"and fallback_strategy='{fallback}'."
        )

    concat_lines = [
        _escape_concat_path(Path(clip["video_path"]))
        for clip in ordered_clips
    ]
    concat_list_path.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

    reencoded = False
    warnings: list[str] = [*boundary_warnings, *[d["message"] for d in offset_discrepancies]]

    if stream_copy_compatible:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list_path),
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(merged_video_path),
        ]
        proc = _run_ffmpeg(cmd)
        if proc.returncode != 0:
            if fallback != "reencode":
                raise VideoMergeError(
                    f"FFmpeg stream-copy concat failed (exit {proc.returncode}): {proc.stderr.strip()}"
                )
            warnings.append(
                f"Stream-copy concat failed ({proc.stderr.strip()[:200]}); falling back to reencode."
            )
            reencoded = True
    else:
        reencoded = True

    if reencoded:
        fps_values = {
            video_metadata_map[str(Path(c["video_path"]).resolve())].r_frame_rate
            for c in ordered_clips
        }
        first_meta = video_metadata_map[str(Path(ordered_clips[0]["video_path"]).resolve())]
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list_path),
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "medium",
        ]
        # Preserve original frames when clip frame rates differ to avoid silent frame drops/duplication
        if len(fps_values) == 1 and first_meta.r_frame_rate:
            cmd.extend(["-r", first_meta.r_frame_rate])
        else:
            cmd.extend(["-vsync", "vfr"])
        cmd.extend(["-c:a", "aac", "-movflags", "+faststart", str(merged_video_path)])
        proc = _run_ffmpeg(cmd)
        if proc.returncode != 0:
            raise VideoMergeError(
                f"FFmpeg re-encode concat failed (exit {proc.returncode}): {proc.stderr.strip()}"
            )

    if not merged_video_path.exists() or merged_video_path.stat().st_size == 0:
        raise VideoMergeError(f"Merged video was not created or is empty: {merged_video_path}")

    verified_meta, ver = _verify_merged_output(
        merged_video_path=merged_video_path,
        expected_total_duration_ms=total_duration_ms,
        expected_total_frames=total_frames,
        clips=ordered_clips,
        reencoded=reencoded,
        ffprobe_bin=ffprobe_bin,
        verify_packets=verify_packets,
    )

    discrepancies = [*offset_discrepancies, *ver["discrepancies"]]
    blocking_errors = ver["blocking_errors"]
    warnings.extend(ver["warnings"])
    limitations = list(ver["limitations"])
    if reencoded:
        limitations.append("Merged output was re-encoded rather than stream-copied.")

    if blocking_errors:
        verification_status = "failed"
    elif discrepancies or warnings:
        verification_status = "verified_with_warnings"
    else:
        verification_status = "verified"

    verified_duration_ms = (verified_meta.duration_seconds or 0.0) * 1000.0
    merge_method = "reencode" if reencoded else "stream_copy"

    report = {
        "session_id": session["session_id"],
        "status": "failed" if blocking_errors else "completed",
        "mode": merge_method,
        "merge_method": merge_method,
        "reencoded": reencoded,
        "reencode_mapping_affected": ver["reencode_mapping_affected"],
        "merged_video_path": str(merged_video_path),
        "concat_list_path": str(concat_list_path),
        "source_clips_count": len(ordered_clips),
        "ordered_source_clips": ordered_source_clips,
        "source_frame_counts": source_frame_counts,
        "output_frame_count": verified_meta.frame_count,
        "source_durations_ms": source_durations_ms,
        "output_duration_ms": round(verified_duration_ms, 3),
        "expected_total_duration_ms": total_duration_ms,
        "verified_duration_ms": verified_duration_ms,
        "expected_total_frames": total_frames,
        "verified_frame_count": verified_meta.frame_count,
        "clip_offsets": clip_offsets,
        "per_clip_playback_offsets": clip_offsets,
        "source_recording_timestamp_ranges": source_rec_ranges,
        "boundary_validations": boundary_validations,
        "discrepancies": discrepancies,
        "blocking_errors": blocking_errors,
        "packet_verification": ver["packet_check"],
        "verification_status": verification_status,
        "limitations": limitations,
        "verified_metadata": verified_meta.to_dict(),
        "ffmpeg_command": cmd,
        "warnings": list(dict.fromkeys(warnings)),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if blocking_errors:
        raise VideoMergeError(
            "Post-merge FFprobe verification failed: "
            + "; ".join(e["message"] for e in blocking_errors)
        )
    return report


def _run_ffmpeg(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as exc:
        raise VideoMergeError(f"FFmpeg executable not found: {cmd[0]}") from exc
