"""FFmpeg-based video concatenation and logical timeline builder."""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

from backend.app.core.config import settings
from backend.app.engines.video.metadata import VideoMetadata, extract_video_metadata

logger = logging.getLogger(__name__)


class VideoMergeError(RuntimeError):
    """Raised when video merging or post-merge FFprobe validation fails."""


def _escape_concat_path(path: Path) -> str:
    """Format a path safely for FFmpeg concat demuxer list files."""
    posix_path = path.resolve().as_posix()
    escaped = posix_path.replace("'", "'\\''")
    return f"file '{escaped}'"


def _compute_logical_clip_offsets(
    clips: list[dict],
    video_metadata_map: dict[str, VideoMetadata],
) -> tuple[list[dict], float, int]:
    """Compute exact cumulative duration offsets and frame offsets across clips."""
    offsets: list[dict] = []
    cumulative_ms = 0.0
    cumulative_frames = 0

    for clip in clips:
        v_path = str(Path(clip["video_path"]).resolve())
        meta = video_metadata_map[v_path]
        duration_sec = meta.duration_seconds
        if duration_sec is None:
            raise VideoMergeError(
                f"Cannot determine duration for clip {meta.filename}; cannot compute exact timeline offset."
            )
        frame_count = meta.frame_count or 0
        duration_ms = duration_sec * 1000.0
        offsets.append(
            {
                "clip_index": clip["clip_index"],
                "filename": meta.filename,
                "video_path": v_path,
                "srt_path": str(Path(clip["srt_path"]).resolve()),
                "start_offset_ms": cumulative_ms,
                "end_offset_ms": cumulative_ms + duration_ms,
                "duration_ms": duration_ms,
                "start_frame_index": cumulative_frames,
                "end_frame_index": cumulative_frames + frame_count,
                "frame_count": frame_count,
                "r_frame_rate": meta.r_frame_rate,
                "time_base": meta.time_base,
            }
        )
        cumulative_ms += duration_ms
        cumulative_frames += frame_count

    return offsets, cumulative_ms, cumulative_frames


def merge_session_videos(
    session: dict,
    video_metadata_map: dict[str, VideoMetadata],
    output_dir: str | Path,
    ffmpeg_path: str | None = None,
    ffprobe_path: str | None = None,
    fallback_strategy: str | None = None,
    logical_merge_only: bool | None = None,
) -> dict:
    """
    Merge clips in a recording session into a continuous timeline and video artifact.

    Uses lossless FFmpeg stream-copy concatenation by default. Supports
    logical_merge_only=True to avoid duplicating large multi-GB files when only
    timeline metadata is required, and validates any created MP4 via FFprobe.
    """
    clips = session.get("clips") or []
    if not clips:
        raise VideoMergeError(f"Session {session.get('session_id')} has no clips to merge.")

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

    clip_offsets, total_duration_ms, total_frames = _compute_logical_clip_offsets(
        clips,
        video_metadata_map,
    )

    merged_video_path = video_dir / "merged_video.mp4"
    concat_list_path = video_dir / "concat_list.txt"
    report_path = video_dir / "video_merge_report.json"

    if logical_only:
        report = {
            "session_id": session["session_id"],
            "status": "completed",
            "mode": "logical_timeline",
            "reencoded": False,
            "merged_video_path": None,
            "source_clips_count": len(clips),
            "expected_total_duration_ms": total_duration_ms,
            "expected_total_frames": total_frames,
            "clip_offsets": clip_offsets,
            "verified_metadata": None,
            "ffmpeg_command": None,
            "warnings": [
                "logical_merge_only=True; physical merged_video.mp4 was not written."
            ],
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
        for clip in clips
    ]
    concat_list_path.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

    reencoded = False
    warnings: list[str] = []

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
        first_meta = video_metadata_map[str(Path(clips[0]["video_path"]).resolve())]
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
        if first_meta.r_frame_rate:
            cmd.extend(["-r", first_meta.r_frame_rate])
        cmd.extend(["-c:a", "aac", "-movflags", "+faststart", str(merged_video_path)])
        proc = _run_ffmpeg(cmd)
        if proc.returncode != 0:
            raise VideoMergeError(
                f"FFmpeg re-encode concat failed (exit {proc.returncode}): {proc.stderr.strip()}"
            )

    if not merged_video_path.exists() or merged_video_path.stat().st_size == 0:
        raise VideoMergeError(f"Merged video was not created or is empty: {merged_video_path}")

    verified_meta = extract_video_metadata(merged_video_path, ffprobe_path=ffprobe_bin)
    if verified_meta.duration_seconds is None or verified_meta.duration_seconds <= 0:
        raise VideoMergeError("Merged video verification failed: invalid duration.")

    if verified_meta.frame_count is not None and total_frames > 0:
        frame_diff = abs(verified_meta.frame_count - total_frames)
        if frame_diff > len(clips):
            warnings.append(
                f"Merged frame count ({verified_meta.frame_count}) differs from sum of source clips ({total_frames}) by {frame_diff}."
            )

    report = {
        "session_id": session["session_id"],
        "status": "completed",
        "mode": "reencode" if reencoded else "stream_copy",
        "reencoded": reencoded,
        "merged_video_path": str(merged_video_path),
        "concat_list_path": str(concat_list_path),
        "source_clips_count": len(clips),
        "expected_total_duration_ms": total_duration_ms,
        "verified_duration_ms": verified_meta.duration_seconds * 1000.0,
        "expected_total_frames": total_frames,
        "verified_frame_count": verified_meta.frame_count,
        "clip_offsets": clip_offsets,
        "verified_metadata": verified_meta.to_dict(),
        "ffmpeg_command": cmd,
        "warnings": warnings,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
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
