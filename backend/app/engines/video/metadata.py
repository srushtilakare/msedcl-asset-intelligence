"""Video metadata extraction and compatibility validation via FFprobe."""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path

from backend.app.core.config import settings

logger = logging.getLogger(__name__)


class VideoMetadataError(RuntimeError):
    """Raised when FFprobe fails to inspect a video file."""


@dataclass
class VideoMetadata:
    """Structured technical metadata extracted from a video file."""

    filename: str
    source_path: str
    file_size_bytes: int
    duration_seconds: float | None = None
    frame_count: int | None = None
    frame_count_estimated: bool = False
    r_frame_rate: str | None = None
    r_frame_rate_float: float | None = None
    avg_frame_rate: str | None = None
    avg_frame_rate_float: float | None = None
    width: int | None = None
    height: int | None = None
    resolution: str | None = None
    codec_name: str | None = None
    codec_long_name: str | None = None
    codec_profile: str | None = None
    pixel_format: str | None = None
    time_base: str | None = None
    start_pts: int | None = None
    start_time: float | None = None
    creation_time: str | None = None
    rotation: int | None = None
    video_stream_index: int | None = None
    stream_count: int = 0
    has_attached_pic: bool = False
    has_dji_metadata_streams: bool = False
    dji_metadata_streams: list[dict] = field(default_factory=list)
    is_vfr: bool = False
    encoder: str | None = None
    warnings: list[str] = field(default_factory=list)
    is_readable: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def parse_rational(value: str | None) -> float | None:
    """Parse an FFprobe rational string (e.g. '60000/1001') into a float."""
    if not value or value in {"0/0", "N/A"}:
        return None
    try:
        frac = Fraction(value)
        if frac.denominator == 0:
            return None
        return float(frac)
    except (ValueError, ZeroDivisionError):
        try:
            return float(value)
        except ValueError:
            return None


def _safe_int(value: object) -> int | None:
    if value is None or value == "N/A" or value == "":
        return None
    try:
        return int(value)  # type: ignore[arg-type]
    except (ValueError, TypeError):
        return None


def _safe_float(value: object) -> float | None:
    if value is None or value == "N/A" or value == "":
        return None
    try:
        return float(value)  # type: ignore[arg-type]
    except (ValueError, TypeError):
        return None


def _extract_rotation(stream: dict) -> int | None:
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        rot = _safe_int(tags["rotate"])
        if rot is not None:
            return rot
    for side_data in stream.get("side_data_list") or []:
        if "rotation" in side_data:
            rot = _safe_int(side_data["rotation"])
            if rot is not None:
                return rot
    return None


def _run_ffprobe(args: list[str], ffprobe_path: str) -> dict:
    try:
        proc = subprocess.run(
            [ffprobe_path, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as exc:
        raise VideoMetadataError(
            f"FFprobe executable not found: {ffprobe_path}"
        ) from exc

    if proc.returncode != 0:
        raise VideoMetadataError(
            f"FFprobe failed with exit code {proc.returncode}: {proc.stderr.strip()}"
        )

    try:
        return json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise VideoMetadataError(
            f"Failed to parse FFprobe JSON output: {exc}"
        ) from exc


def extract_video_metadata(
    video_path: str | Path,
    ffprobe_path: str | None = None,
) -> VideoMetadata:
    """Extract video technical metadata using FFprobe without decoding frames."""
    path = Path(video_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    probe_bin = ffprobe_path or settings.ffprobe_path
    payload = _run_ffprobe(
        [
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        probe_bin,
    )

    streams = payload.get("streams") or []
    fmt = payload.get("format") or {}
    fmt_tags = fmt.get("tags") or {}

    primary_video: dict | None = None
    has_attached_pic = False
    dji_metadata_streams: list[dict] = []

    for stream in streams:
        codec_type = stream.get("codec_type")
        disposition = stream.get("disposition") or {}
        if codec_type == "video":
            if disposition.get("attached_pic") == 1:
                has_attached_pic = True
            elif primary_video is None:
                primary_video = stream
        elif codec_type == "data":
            tag_str = (stream.get("codec_tag_string") or "").lower()
            handler = ((stream.get("tags") or {}).get("handler_name") or "").lower()
            if tag_str in {"djmd", "dbgi"} or "cam" in handler or "dji" in handler:
                dji_metadata_streams.append(
                    {
                        "index": stream.get("index"),
                        "codec_tag_string": stream.get("codec_tag_string"),
                        "handler_name": (stream.get("tags") or {}).get("handler_name"),
                        "nb_frames": _safe_int(stream.get("nb_frames")),
                    }
                )

    if primary_video is None:
        raise VideoMetadataError(f"No primary video stream found in {path}")

    warnings: list[str] = []
    video_tags = primary_video.get("tags") or {}

    width = _safe_int(primary_video.get("width"))
    height = _safe_int(primary_video.get("height"))
    resolution = f"{width}x{height}" if width and height else None

    r_fps_str = primary_video.get("r_frame_rate")
    avg_fps_str = primary_video.get("avg_frame_rate")
    r_fps = parse_rational(r_fps_str)
    avg_fps = parse_rational(avg_fps_str)

    if (r_fps is None or r_fps <= 0) and (avg_fps is None or avg_fps <= 0):
        warnings.append("Video frame rate (FPS) is missing or non-positive.")

    is_vfr = False
    if r_fps is not None and avg_fps is not None and abs(r_fps - avg_fps) > 0.05:
        is_vfr = True
        warnings.append(
            f"Variable frame rate detected (r_frame_rate={r_fps_str}, avg_frame_rate={avg_fps_str})."
        )

    duration = _safe_float(primary_video.get("duration"))
    if duration is None:
        duration = _safe_float(fmt.get("duration"))
    if duration is None:
        warnings.append("Video duration missing from FFprobe metadata.")
    elif duration <= 0:
        warnings.append(f"Video duration is non-positive ({duration}s).")

    nb_frames = _safe_int(primary_video.get("nb_frames"))
    frame_count_estimated = False
    if nb_frames is None:
        fps_for_est = avg_fps or r_fps
        if duration is not None and fps_for_est is not None:
            nb_frames = max(0, int(round(duration * fps_for_est)))
            frame_count_estimated = True
            warnings.append("Frame count estimated from duration and frame rate.")
        else:
            warnings.append("Frame count unavailable in metadata.")
    elif nb_frames <= 0:
        warnings.append("Video frame count is zero.")

    creation_time = video_tags.get("creation_time") or fmt_tags.get("creation_time")
    if creation_time is None:
        warnings.append("Creation time missing from container metadata.")

    start_time = _safe_float(primary_video.get("start_time"))
    if start_time is None:
        start_time = _safe_float(fmt.get("start_time"))

    return VideoMetadata(
        filename=path.name,
        source_path=str(path),
        file_size_bytes=path.stat().st_size,
        duration_seconds=duration,
        frame_count=nb_frames,
        frame_count_estimated=frame_count_estimated,
        r_frame_rate=r_fps_str,
        r_frame_rate_float=r_fps,
        avg_frame_rate=avg_fps_str,
        avg_frame_rate_float=avg_fps,
        width=width,
        height=height,
        resolution=resolution,
        codec_name=primary_video.get("codec_name"),
        codec_long_name=primary_video.get("codec_long_name"),
        codec_profile=primary_video.get("profile"),
        pixel_format=primary_video.get("pix_fmt"),
        time_base=primary_video.get("time_base"),
        start_pts=_safe_int(primary_video.get("start_pts")),
        start_time=start_time,
        creation_time=creation_time,
        rotation=_extract_rotation(primary_video),
        video_stream_index=_safe_int(primary_video.get("index")),
        stream_count=len(streams),
        has_attached_pic=has_attached_pic,
        has_dji_metadata_streams=bool(dji_metadata_streams),
        dji_metadata_streams=dji_metadata_streams,
        is_vfr=is_vfr,
        encoder=fmt_tags.get("encoder"),
        warnings=warnings,
    )


def extract_frame_timestamps(
    video_path: str | Path,
    ffprobe_path: str | None = None,
    video_stream_index: int | None = None,
) -> list[dict]:
    """
    Extract packet presentation timestamps without decoding video frames.

    Returns a list of dicts sorted by PTS order:
    [{"frame_index": int, "pts_time": float, "pts_ms": float, "duration_time": float | None}]
    """
    path = Path(video_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    probe_bin = ffprobe_path or settings.ffprobe_path
    stream_spec = str(video_stream_index) if video_stream_index is not None else "v:0"

    payload = _run_ffprobe(
        [
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-select_streams",
            stream_spec,
            "-show_packets",
            "-show_entries",
            "packet=pts_time,dts_time,duration_time",
            str(path),
        ],
        probe_bin,
    )

    packets = payload.get("packets") or []
    records: list[dict] = []
    for pkt in packets:
        pts_time = _safe_float(pkt.get("pts_time"))
        if pts_time is None:
            pts_time = _safe_float(pkt.get("dts_time"))
        if pts_time is None:
            continue
        dur = _safe_float(pkt.get("duration_time"))
        records.append(
            {
                "pts_time": pts_time,
                "pts_ms": pts_time * 1000.0,
                "duration_time": dur,
            }
        )

    # Video codecs with B-frames emit packets in decode order; sort by PTS for presentation order
    records.sort(key=lambda item: item["pts_time"])
    for idx, item in enumerate(records):
        item["frame_index"] = idx

    return records


def check_video_compatibility(
    meta_a: VideoMetadata,
    meta_b: VideoMetadata,
) -> tuple[bool, list[str]]:
    """Check whether two clips are stream-copy concatenation compatible."""
    reasons: list[str] = []

    if meta_a.codec_name != meta_b.codec_name:
        reasons.append(
            f"Codec mismatch: {meta_a.codec_name} vs {meta_b.codec_name}"
        )
    if meta_a.codec_profile != meta_b.codec_profile:
        reasons.append(
            f"Codec profile mismatch: {meta_a.codec_profile} vs {meta_b.codec_profile}"
        )
    if meta_a.width != meta_b.width or meta_a.height != meta_b.height:
        reasons.append(
            f"Resolution mismatch: {meta_a.resolution} vs {meta_b.resolution}"
        )
    if meta_a.pixel_format != meta_b.pixel_format:
        reasons.append(
            f"Pixel format mismatch: {meta_a.pixel_format} vs {meta_b.pixel_format}"
        )
    if meta_a.r_frame_rate != meta_b.r_frame_rate:
        reasons.append(
            f"Frame rate mismatch: {meta_a.r_frame_rate} vs {meta_b.r_frame_rate}"
        )
    if meta_a.rotation != meta_b.rotation:
        reasons.append(
            f"Rotation mismatch: {meta_a.rotation} vs {meta_b.rotation}"
        )
    if meta_a.time_base != meta_b.time_base:
        reasons.append(
            f"Time base mismatch: {meta_a.time_base} vs {meta_b.time_base}"
        )

    return len(reasons) == 0, reasons
