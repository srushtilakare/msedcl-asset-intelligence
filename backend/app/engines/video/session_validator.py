"""Recording session validation and chronological clip grouping."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from backend.app.core.config import settings
from backend.app.engines.geolocation.geo_utils import haversine_meters, is_valid_coordinate
from backend.app.engines.telemetry.srt_parser import SrtParseReport
from backend.app.engines.video.metadata import VideoMetadata, check_video_compatibility


@dataclass
class RecordingSession:
    """A continuous, technically compatible group of drone video-SRT clips."""

    session_id: str
    session_index: int
    clips: list[dict]
    start_time: str | None
    end_time: str | None
    total_duration_seconds: float
    total_frames: int
    stream_copy_compatible: bool
    compatibility_issues: list[str] = field(default_factory=list)
    grouping_decisions: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_iso_naive(ts: str | None) -> datetime | None:
    if not ts:
        return None
    cleaned = ts.rstrip("Z")
    try:
        dt = datetime.fromisoformat(cleaned)
        return dt.replace(tzinfo=None)
    except ValueError:
        return None


def _clip_start_dt(
    pair: dict,
    meta: VideoMetadata,
    srt_report: SrtParseReport,
) -> tuple[datetime | None, str]:
    """Resolve the best available local/consistent start datetime for a clip."""
    if srt_report.start_recording_timestamp:
        dt = _parse_iso_naive(srt_report.start_recording_timestamp)
        if dt is not None:
            return dt, "srt_recording_timestamp"
    if pair.get("recording_timestamp"):
        dt = _parse_iso_naive(pair["recording_timestamp"])
        if dt is not None:
            return dt, "filename_timestamp"
    if meta.creation_time:
        dt = _parse_iso_naive(meta.creation_time)
        if dt is not None:
            return dt, "container_creation_time"
    return None, "unavailable"


def _clip_end_dt(
    start_dt: datetime | None,
    meta: VideoMetadata,
    srt_report: SrtParseReport,
) -> datetime | None:
    if srt_report.end_recording_timestamp:
        dt = _parse_iso_naive(srt_report.end_recording_timestamp)
        if dt is not None:
            return dt
    if start_dt is not None and meta.duration_seconds is not None:
        from datetime import timedelta

        return start_dt + timedelta(seconds=meta.duration_seconds)
    return None


def validate_and_group_sessions(
    pairs: list[dict],
    video_metadata_map: dict[str, VideoMetadata],
    srt_reports_map: dict[str, SrtParseReport],
    max_temporal_gap_seconds: float | None = None,
    max_spatial_gap_meters: float | None = None,
    require_same_date: bool | None = None,
    fallback_strategy: str | None = None,
) -> dict:
    """
    Validate clip continuity and group matched Video-SRT pairs into sessions.

    Returns a serializable session manifest explaining every grouping/splitting decision.
    """
    if not pairs:
        return {
            "status": "invalid",
            "session_count": 0,
            "sessions": [],
            "decisions": [],
            "warnings": ["No matched video-SRT pairs provided for session validation."],
        }

    temporal_limit = (
        max_temporal_gap_seconds
        if max_temporal_gap_seconds is not None
        else settings.session_max_temporal_gap_seconds
    )
    spatial_limit = (
        max_spatial_gap_meters
        if max_spatial_gap_meters is not None
        else settings.session_max_spatial_gap_meters
    )
    same_date_req = (
        require_same_date
        if require_same_date is not None
        else settings.session_require_same_date
    )
    merge_fallback = (
        fallback_strategy
        if fallback_strategy is not None
        else settings.video_merge_fallback_strategy
    )

    enriched_clips: list[dict] = []
    for pair in pairs:
        v_path = str(Path(pair["video_path"]).resolve())
        s_path = str(Path(pair["srt_path"]).resolve())
        meta = video_metadata_map[v_path]
        srt_rep = srt_reports_map[s_path]
        start_dt, ts_source = _clip_start_dt(pair, meta, srt_rep)
        end_dt = _clip_end_dt(start_dt, meta, srt_rep)
        enriched_clips.append(
            {
                "pair": pair,
                "video_path": v_path,
                "srt_path": s_path,
                "metadata": meta,
                "srt_report": srt_rep,
                "start_dt": start_dt,
                "end_dt": end_dt,
                "timestamp_source": ts_source,
            }
        )

    # Sort chronologically using resolved timestamps first, then original pair order
    enriched_clips.sort(
        key=lambda c: (
            c["start_dt"] is None,
            c["start_dt"].isoformat() if c["start_dt"] else "",
            c["pair"].get("pair_id", 0),
        )
    )

    sessions: list[RecordingSession] = []
    all_decisions: list[dict] = []
    global_warnings: list[str] = []

    current_group: list[dict] = [enriched_clips[0]]
    current_decisions: list[dict] = [
        {
            "clip": enriched_clips[0]["metadata"].filename,
            "action": "start_session",
            "reasons": ["Initial chronological clip."],
        }
    ]

    for prev_clip, next_clip in zip(enriched_clips, enriched_clips[1:]):
        split_reasons: list[str] = []
        notes: list[str] = []

        prev_meta: VideoMetadata = prev_clip["metadata"]
        next_meta: VideoMetadata = next_clip["metadata"]
        prev_srt: SrtParseReport = prev_clip["srt_report"]
        next_srt: SrtParseReport = next_clip["srt_report"]

        # 1. Calendar date check
        prev_dt: datetime | None = prev_clip["start_dt"]
        next_dt: datetime | None = next_clip["start_dt"]
        if same_date_req and prev_dt and next_dt:
            if prev_dt.date() != next_dt.date():
                split_reasons.append(
                    f"Recording dates differ ({prev_dt.date().isoformat()} vs {next_dt.date().isoformat()})."
                )

        # 2. Temporal continuity check (using consistent timestamp source where possible)
        prev_end_dt: datetime | None = prev_clip["end_dt"]
        if prev_end_dt and next_dt:
            # Guard against mixing UTC container time with local SRT/filename time
            if prev_clip["timestamp_source"] == next_clip["timestamp_source"] or (
                "container" not in prev_clip["timestamp_source"]
                and "container" not in next_clip["timestamp_source"]
            ):
                gap_sec = (next_dt - prev_end_dt).total_seconds()
                if gap_sec > temporal_limit:
                    split_reasons.append(
                        f"Temporal gap {gap_sec:.2f}s exceeds threshold {temporal_limit:.2f}s."
                    )
                elif gap_sec < -5.0:
                    split_reasons.append(
                        f"Overlapping/out-of-order clip timestamps (gap {gap_sec:.2f}s)."
                    )
                else:
                    notes.append(f"Temporal gap {gap_sec:.2f}s within threshold.")
            else:
                notes.append("Timestamp sources differ; skipping strict gap subtraction.")
        else:
            notes.append("Insufficient timestamp evidence to compute inter-clip temporal gap.")

        # 3. Geographic continuity check
        if (
            is_valid_coordinate(prev_srt.end_latitude, prev_srt.end_longitude)
            and is_valid_coordinate(next_srt.start_latitude, next_srt.start_longitude)
        ):
            dist_m = haversine_meters(
                prev_srt.end_latitude,  # type: ignore[arg-type]
                prev_srt.end_longitude,  # type: ignore[arg-type]
                next_srt.start_latitude,  # type: ignore[arg-type]
                next_srt.start_longitude,  # type: ignore[arg-type]
            )
            if dist_m > spatial_limit:
                split_reasons.append(
                    f"Geographic discontinuity {dist_m:.2f}m exceeds threshold {spatial_limit:.2f}m."
                )
            else:
                notes.append(f"Spatial continuity verified ({dist_m:.2f}m).")
        else:
            notes.append("Valid GPS endpoints unavailable for spatial continuity check.")

        # 4. Codec / resolution / FPS compatibility check
        compatible, compat_reasons = check_video_compatibility(prev_meta, next_meta)
        if not compatible:
            if merge_fallback != "reencode":
                split_reasons.extend(
                    [f"Incompatible video streams: {r}" for r in compat_reasons]
                )
            else:
                notes.append(
                    "Stream mismatch detected; kept together under reencode fallback: "
                    + "; ".join(compat_reasons)
                )

        if split_reasons:
            sessions.append(
                _finalize_session(
                    len(sessions) + 1,
                    current_group,
                    current_decisions,
                )
            )
            decision = {
                "clip": next_meta.filename,
                "previous_clip": prev_meta.filename,
                "action": "new_session",
                "reasons": split_reasons,
                "notes": notes,
            }
            all_decisions.append(decision)
            current_group = [next_clip]
            current_decisions = [decision]
        else:
            decision = {
                "clip": next_meta.filename,
                "previous_clip": prev_meta.filename,
                "action": "grouped",
                "reasons": notes or ["Compatible and continuous clip."],
            }
            all_decisions.append(decision)
            current_decisions.append(decision)
            current_group.append(next_clip)

    sessions.append(
        _finalize_session(
            len(sessions) + 1,
            current_group,
            current_decisions,
        )
    )

    if any(not s.stream_copy_compatible for s in sessions):
        global_warnings.append(
            "One or more sessions contain stream-copy incompatibilities."
        )

    return {
        "status": "valid" if sessions else "invalid",
        "session_count": len(sessions),
        "thresholds": {
            "max_temporal_gap_seconds": temporal_limit,
            "max_spatial_gap_meters": spatial_limit,
            "require_same_date": same_date_req,
            "video_merge_fallback_strategy": merge_fallback,
        },
        "sessions": [s.to_dict() for s in sessions],
        "decisions": all_decisions,
        "warnings": global_warnings,
    }


def _finalize_session(
    session_index: int,
    clips: list[dict],
    decisions: list[dict],
) -> RecordingSession:
    session_id = f"session_{session_index:03d}"
    total_duration = 0.0
    total_frames = 0
    compat_issues: list[str] = []
    warnings: list[str] = []

    base_meta: VideoMetadata = clips[0]["metadata"]
    for idx, clip in enumerate(clips):
        meta: VideoMetadata = clip["metadata"]
        srt_rep: SrtParseReport = clip["srt_report"]
        if meta.duration_seconds is not None:
            total_duration += meta.duration_seconds
        if meta.frame_count is not None:
            total_frames += meta.frame_count
        if idx > 0:
            ok, reasons = check_video_compatibility(base_meta, meta)
            if not ok:
                compat_issues.extend(reasons)
        if srt_rep.status != "valid":
            warnings.append(
                f"SRT {Path(clip['srt_path']).name} validation status: {srt_rep.status}"
            )

    start_dt = clips[0]["start_dt"]
    end_dt = clips[-1]["end_dt"]

    serialized_clips = [
        {
            "clip_index": idx + 1,
            "pair_id": c["pair"].get("pair_id"),
            "filename": c["metadata"].filename,
            "video_path": c["video_path"],
            "srt_path": c["srt_path"],
            "duration_seconds": c["metadata"].duration_seconds,
            "frame_count": c["metadata"].frame_count,
            "r_frame_rate": c["metadata"].r_frame_rate,
            "resolution": c["metadata"].resolution,
            "codec_name": c["metadata"].codec_name,
            "start_timestamp": c["start_dt"].isoformat() if c["start_dt"] else None,
            "end_timestamp": c["end_dt"].isoformat() if c["end_dt"] else None,
            "timestamp_source": c["timestamp_source"],
        }
        for idx, c in enumerate(clips)
    ]

    return RecordingSession(
        session_id=session_id,
        session_index=session_index,
        clips=serialized_clips,
        start_time=start_dt.isoformat() if start_dt else None,
        end_time=end_dt.isoformat() if end_dt else None,
        total_duration_seconds=round(total_duration, 6),
        total_frames=total_frames,
        stream_copy_compatible=len(compat_issues) == 0,
        compatibility_issues=sorted(set(compat_issues)),
        grouping_decisions=decisions,
        warnings=warnings,
    )
