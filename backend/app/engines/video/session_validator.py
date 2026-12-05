"""Recording session validation and chronological clip grouping."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from backend.app.core.config import settings
from backend.app.engines.geolocation.geo_utils import haversine_meters, is_valid_coordinate
from backend.app.engines.input.folder_scanner import extract_recording_timestamp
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
    cleaned = ts.strip().rstrip("Z")
    try:
        dt = datetime.fromisoformat(cleaned)
        return dt.replace(tzinfo=None)
    except ValueError:
        return None


def _is_utc_timestamp(ts: str | None) -> bool:
    if not ts:
        return False
    norm = ts.strip().upper()
    return norm.endswith("Z") or norm.endswith("+00:00") or norm.endswith("-00:00")


def _infer_container_utc_offset(
    pairs: list[dict],
    video_metadata_map: dict[str, VideoMetadata | None],
    srt_reports_map: dict[str, SrtParseReport | None],
) -> timedelta | None:
    """Infer consistent local-minus-UTC offset from clips having both SRT and container UTC timestamps."""
    offsets: list[int] = []
    for pair in pairs:
        v_path = str(Path(pair["video_path"]).resolve())
        s_path = str(Path(pair["srt_path"]).resolve())
        meta = video_metadata_map.get(v_path)
        srt_rep = srt_reports_map.get(s_path)
        if not meta or not srt_rep:
            continue
        if not (srt_rep.start_recording_timestamp and meta.creation_time and _is_utc_timestamp(meta.creation_time)):
            continue
        srt_dt = _parse_iso_naive(srt_rep.start_recording_timestamp)
        meta_dt = _parse_iso_naive(meta.creation_time)
        if srt_dt is None or meta_dt is None:
            continue
        diff_sec = (srt_dt - meta_dt).total_seconds()
        # Plausible timezone offsets are multiples of 15 minutes within [-12h, +14h]
        if -12 * 3600 - 120 <= diff_sec <= 14 * 3600 + 120:
            rounded_qtr = round(diff_sec / 900.0) * 900
            if abs(diff_sec - rounded_qtr) <= 120:
                offsets.append(int(rounded_qtr))
    if offsets and len(set(offsets)) == 1:
        return timedelta(seconds=offsets[0])
    return None


def _clip_start_dt(
    pair: dict,
    meta: VideoMetadata | None,
    srt_report: SrtParseReport | None,
    utc_offset: timedelta | None = None,
    prefer_local_over_utc: bool = False,
) -> tuple[datetime | None, str]:
    """
    Resolve the best available recording start datetime using explicit fallback rules:
    1. Original SRT recording timestamp
    2. Video container metadata creation_time (adjusted for UTC offset if established)
    3. Filename recording timestamp
    """
    if srt_report and srt_report.start_recording_timestamp:
        dt = _parse_iso_naive(srt_report.start_recording_timestamp)
        if dt is not None:
            return dt, "srt_recording_timestamp"

    fn_ts = (
        pair.get("filename_timestamp")
        or pair.get("recording_timestamp")
        or extract_recording_timestamp(pair.get("filename", ""))
    )

    if meta and meta.creation_time:
        dt = _parse_iso_naive(meta.creation_time)
        if dt is not None:
            is_utc = _is_utc_timestamp(meta.creation_time)
            if is_utc and utc_offset is not None:
                return dt + utc_offset, "container_creation_time"
            if is_utc and prefer_local_over_utc and fn_ts:
                fn_dt = _parse_iso_naive(fn_ts)
                if fn_dt is not None:
                    return fn_dt, "filename_timestamp"
            return dt, "container_creation_time"

    if fn_ts:
        dt = _parse_iso_naive(fn_ts)
        if dt is not None:
            return dt, "filename_timestamp"
    return None, "unavailable"


def _clip_end_dt(
    start_dt: datetime | None,
    meta: VideoMetadata | None,
    srt_report: SrtParseReport | None,
) -> datetime | None:
    dur_end: datetime | None = None
    if start_dt is not None and meta is not None and meta.duration_seconds is not None and meta.duration_seconds > 0:
        dur_end = start_dt + timedelta(seconds=meta.duration_seconds)

    srt_end: datetime | None = None
    if srt_report and srt_report.end_recording_timestamp:
        dt = _parse_iso_naive(srt_report.end_recording_timestamp)
        if dt is not None:
            if start_dt is not None and srt_report.start_recording_timestamp:
                s_dt = _parse_iso_naive(srt_report.start_recording_timestamp)
                if s_dt is not None and dt >= s_dt:
                    srt_end = dt
            else:
                srt_end = dt

    if dur_end is not None and srt_end is not None:
        return max(dur_end, srt_end)
    return dur_end or srt_end


def validate_video_srt_pair(
    pair: dict,
    meta: VideoMetadata | None,
    srt_report: SrtParseReport | None,
) -> dict:
    """Validate readability, duration, FPS, frame count, and SRT telemetry consistency for one pair."""
    filename = pair.get("filename") or Path(pair.get("video_path", "")).stem
    blocking_errors: list[dict] = []
    warnings: list[dict] = []
    notes: list[str] = []
    timestamp_conflicts: list[dict] = []

    # 1. Video readability & technical checks
    if meta is None or not getattr(meta, "is_readable", True):
        blocking_errors.append({
            "code": "video_unreadable",
            "clip": filename,
            "message": f"Video '{filename}' could not be read or failed FFprobe inspection.",
        })
    else:
        if meta.duration_seconds is None or meta.duration_seconds <= 0:
            blocking_errors.append({
                "code": "video_invalid_duration",
                "clip": filename,
                "message": f"Video '{filename}' has missing or non-positive duration ({meta.duration_seconds}).",
            })
        fps_val = meta.r_frame_rate_float or meta.avg_frame_rate_float
        if fps_val is None or fps_val <= 0:
            blocking_errors.append({
                "code": "video_invalid_fps",
                "clip": filename,
                "message": f"Video '{filename}' has missing or invalid frame rate.",
            })
        if meta.frame_count is None or meta.frame_count <= 0:
            blocking_errors.append({
                "code": "video_no_frames",
                "clip": filename,
                "message": f"Video '{filename}' has zero or unavailable frame count.",
            })
        for w in meta.warnings:
            if "Creation time missing" in w:
                notes.append(w)
            elif "non-positive" not in w and "frame count is zero" not in w:
                warnings.append({"code": "video_metadata_warning", "clip": filename, "message": f"{filename}: {w}"})

    # 2. SRT readability & telemetry validation
    if srt_report is None:
        blocking_errors.append({
            "code": "srt_unreadable",
            "clip": filename,
            "message": f"SRT telemetry for '{filename}' could not be read or parsed.",
        })
    else:
        if srt_report.valid_entries <= 0:
            blocking_errors.append({
                "code": "srt_no_valid_entries",
                "clip": filename,
                "message": f"SRT for '{filename}' contains 0 valid telemetry entries.",
            })
        if srt_report.malformed_entries > 0:
            warnings.append({
                "code": "srt_malformed_entries",
                "clip": filename,
                "message": f"SRT for '{filename}' has {srt_report.malformed_entries} malformed block(s).",
            })
        if srt_report.out_of_order_timestamps:
            warnings.append({
                "code": "srt_playback_out_of_order",
                "clip": filename,
                "message": f"SRT for '{filename}' has {len(srt_report.out_of_order_timestamps)} out-of-order playback timestamp(s).",
            })
        if getattr(srt_report, "inverted_timecode_entries", None):
            warnings.append({
                "code": "srt_inverted_timecodes",
                "clip": filename,
                "message": f"SRT for '{filename}' has {len(srt_report.inverted_timecode_entries)} inverted timecode interval(s).",
            })
        if getattr(srt_report, "out_of_order_recording_timestamps", None):
            warnings.append({
                "code": "srt_recording_ts_out_of_order",
                "clip": filename,
                "message": f"SRT for '{filename}' has {len(srt_report.out_of_order_recording_timestamps)} backwards recording timestamp(s).",
            })
        if srt_report.invalid_coordinate_count > 0:
            warnings.append({
                "code": "srt_invalid_coordinates",
                "clip": filename,
                "message": f"SRT for '{filename}' has {srt_report.invalid_coordinate_count} out-of-range/invalid GPS coordinate(s).",
            })
        if srt_report.missing_telemetry_count > 0:
            warnings.append({
                "code": "srt_missing_telemetry",
                "clip": filename,
                "message": f"SRT for '{filename}' is missing GPS coordinates in {srt_report.missing_telemetry_count} entry/entries.",
            })
        if srt_report.valid_entries > 0 and getattr(srt_report, "valid_coordinate_count", 1) == 0:
            if srt_report.start_latitude is None and srt_report.invalid_coordinate_count == 0 and srt_report.missing_telemetry_count == srt_report.valid_entries:
                pass
            elif srt_report.start_latitude is None:
                warnings.append({
                    "code": "srt_no_valid_gps",
                    "clip": filename,
                    "message": f"SRT for '{filename}' has no valid GPS coordinates.",
                })

    # 3. Cross-check Video & SRT duration / frame-count consistency (without assuming 1:1)
    if meta is not None and srt_report is not None and srt_report.valid_entries > 0:
        srt_dur = getattr(srt_report, "srt_duration_seconds", None)
        if srt_dur is None and srt_report.max_end_ms is not None:
            srt_dur = srt_report.max_end_ms / 1000.0
        if meta.duration_seconds and meta.duration_seconds > 0 and srt_dur is not None:
            dur_diff = abs(srt_dur - meta.duration_seconds)
            dur_tol = max(2.0, 0.15 * meta.duration_seconds)
            if srt_dur > meta.duration_seconds + dur_tol:
                warnings.append({
                    "code": "srt_exceeds_video_duration",
                    "clip": filename,
                    "message": f"SRT playback duration ({srt_dur:.2f}s) exceeds video duration ({meta.duration_seconds:.2f}s).",
                })
            elif meta.duration_seconds > 5.0 and srt_dur < meta.duration_seconds * 0.5:
                warnings.append({
                    "code": "srt_shorter_than_video",
                    "clip": filename,
                    "message": f"SRT playback duration ({srt_dur:.2f}s) covers less than 50% of video duration ({meta.duration_seconds:.2f}s).",
                })
            elif dur_diff > dur_tol:
                warnings.append({
                    "code": "video_srt_duration_mismatch",
                    "clip": filename,
                    "message": f"Video duration ({meta.duration_seconds:.2f}s) and SRT duration ({srt_dur:.2f}s) differ by {dur_diff:.2f}s.",
                })

        if meta.frame_count and meta.frame_count > 0:
            if srt_report.valid_entries > meta.frame_count * 1.15 + 5:
                warnings.append({
                    "code": "srt_entries_exceed_video_frames",
                    "clip": filename,
                    "message": (
                        f"SRT entry count ({srt_report.valid_entries}) significantly exceeds "
                        f"video frame count ({meta.frame_count})."
                    ),
                })
            elif srt_report.valid_entries != meta.frame_count:
                notes.append(
                    f"SRT entry count ({srt_report.valid_entries}) differs from video frame count "
                    f"({meta.frame_count}); non-1:1 telemetry rate is supported during synchronization."
                )
            max_fc = getattr(srt_report, "max_frame_cnt", None)
            if max_fc is not None and max_fc > meta.frame_count + 5:
                warnings.append({
                    "code": "srt_frame_cnt_exceeds_video",
                    "clip": filename,
                    "message": f"SRT FrameCnt ({max_fc}) exceeds video frame count ({meta.frame_count}).",
                })

        # 4. Intra-clip recording timestamp conflict checks
        fn_ts = (
            pair.get("filename_timestamp")
            or pair.get("recording_timestamp")
            or extract_recording_timestamp(filename)
        )
        srt_start_dt = _parse_iso_naive(srt_report.start_recording_timestamp)
        srt_end_dt = _parse_iso_naive(srt_report.end_recording_timestamp)
        fn_dt = _parse_iso_naive(fn_ts)
        meta_dt = _parse_iso_naive(meta.creation_time)

        if srt_start_dt and fn_dt:
            diff_fn = abs((srt_start_dt - fn_dt).total_seconds())
            if diff_fn > 60.0:
                msg = (
                    f"Filename timestamp ({fn_dt.isoformat()}) conflicts with SRT recording "
                    f"timestamp ({srt_start_dt.isoformat()}) by {diff_fn:.1f}s."
                )
                warnings.append({"code": "timestamp_conflict_filename_vs_srt", "clip": filename, "message": msg})
                timestamp_conflicts.append({
                    "clip": filename,
                    "type": "filename_vs_srt",
                    "filename_timestamp": fn_dt.isoformat(),
                    "srt_recording_timestamp": srt_start_dt.isoformat(),
                    "difference_seconds": round(diff_fn, 2),
                    "message": msg,
                })

        if srt_start_dt and meta_dt:
            diff_meta = abs((srt_start_dt - meta_dt).total_seconds())
            # Allow UTC-vs-local timezone offsets up to 14h if aligned to 15-min increments
            is_tz_offset = (
                _is_utc_timestamp(meta.creation_time)
                and diff_meta <= 14 * 3600 + 120
                and abs(diff_meta - round(diff_meta / 900.0) * 900) <= 120
            )
            if not is_tz_offset and diff_meta > 120.0:
                msg = (
                    f"Video metadata creation_time ({meta.creation_time}) conflicts with SRT "
                    f"recording timestamp ({srt_start_dt.isoformat()})."
                )
                warnings.append({"code": "timestamp_conflict_metadata_vs_srt", "clip": filename, "message": msg})
                timestamp_conflicts.append({
                    "clip": filename,
                    "type": "metadata_vs_srt",
                    "metadata_creation_time": meta.creation_time,
                    "srt_recording_timestamp": srt_start_dt.isoformat(),
                    "difference_seconds": round(diff_meta, 2),
                    "message": msg,
                })

        if srt_start_dt and srt_end_dt:
            rec_span = (srt_end_dt - srt_start_dt).total_seconds()
            if rec_span < -1.0:
                msg = (
                    f"SRT end recording timestamp ({srt_end_dt.isoformat()}) precedes "
                    f"start ({srt_start_dt.isoformat()})."
                )
                warnings.append({"code": "timestamp_conflict_srt_inverted", "clip": filename, "message": msg})
                timestamp_conflicts.append({"clip": filename, "type": "srt_inverted_recording_span", "message": msg})
            elif meta.duration_seconds and meta.duration_seconds > 0:
                span_diff = abs(rec_span - meta.duration_seconds)
                if span_diff > max(5.0, 0.25 * meta.duration_seconds):
                    warnings.append({
                        "code": "srt_recording_span_mismatch",
                        "clip": filename,
                        "message": (
                            f"SRT recording timestamp span ({rec_span:.2f}s) differs from "
                            f"video duration ({meta.duration_seconds:.2f}s)."
                        ),
                    })

    pair_status = (
        "invalid"
        if blocking_errors
        else "requires_review"
        if warnings
        else "valid"
    )
    return {
        "pair_id": pair.get("pair_id"),
        "filename": filename,
        "video_path": pair.get("video_path"),
        "srt_path": pair.get("srt_path"),
        "status": pair_status,
        "video_readable": bool(meta is not None and getattr(meta, "is_readable", True)),
        "video_duration_seconds": meta.duration_seconds if meta else None,
        "video_fps": (meta.r_frame_rate_float or meta.avg_frame_rate_float) if meta else None,
        "video_frame_count": meta.frame_count if meta else None,
        "srt_readable": srt_report is not None,
        "srt_valid_entries": srt_report.valid_entries if srt_report else 0,
        "srt_malformed_entries": srt_report.malformed_entries if srt_report else 0,
        "srt_duration_seconds": getattr(srt_report, "srt_duration_seconds", None) if srt_report else None,
        "blocking_errors": blocking_errors,
        "warnings": warnings,
        "notes": notes,
        "timestamp_conflicts": timestamp_conflicts,
    }


def validate_and_group_sessions(
    pairs: list[dict],
    video_metadata_map: dict[str, VideoMetadata | None],
    srt_reports_map: dict[str, SrtParseReport | None],
    max_temporal_gap_seconds: float | None = None,
    max_spatial_gap_meters: float | None = None,
    require_same_date: bool | None = None,
    fallback_strategy: str | None = None,
) -> dict:
    """
    Validate each video-SRT pair, verify chronological ordering, detect conflicts/duplicates,
    and group continuous compatible clips into recording sessions.

    Returns a serializable session manifest explaining every validation and grouping decision.
    """
    if not pairs:
        return {
            "status": "invalid",
            "session_count": 0,
            "sessions": [],
            "decisions": [],
            "warnings": ["No matched video-SRT pairs provided for session validation."],
            "pair_validations": [],
            "ordered_sequence": [],
            "chronology_issues": {
                "incorrect_sequence": False,
                "timestamp_conflicts": [],
                "temporal_gaps": [],
                "temporal_overlaps": [],
                "duplicate_recordings": [],
            },
            "blocking_errors": [
                {
                    "code": "no_pairs",
                    "clip": None,
                    "message": "No matched video-SRT pairs provided for session validation.",
                }
            ],
            "non_blocking_warnings": [],
            "decision_reasons": ["No matched video-SRT pairs provided for session validation."],
            "summary": {
                "total_pairs": 0,
                "valid_pairs": 0,
                "pairs_with_warnings": 0,
                "invalid_pairs": 0,
                "session_count": 0,
                "blocking_errors_count": 1,
                "warnings_count": 1,
            },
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

    utc_offset = _infer_container_utc_offset(pairs, video_metadata_map, srt_reports_map)
    has_local_srt_ts = any(
        (srt_reports_map.get(str(Path(p["srt_path"]).resolve())) is not None
         and srt_reports_map[str(Path(p["srt_path"]).resolve())].start_recording_timestamp is not None)  # type: ignore[index]
        for p in pairs
    )

    pair_validations: list[dict] = []
    blocking_errors: list[dict] = []
    non_blocking_warnings: list[dict] = []
    timestamp_conflicts: list[dict] = []
    temporal_gaps: list[dict] = []
    temporal_overlaps: list[dict] = []
    duplicate_recordings: list[dict] = []
    global_warnings: list[str] = []
    decision_reasons: list[str] = []

    enriched_clips: list[dict] = []
    for input_idx, pair in enumerate(pairs, start=1):
        v_path = str(Path(pair["video_path"]).resolve())
        s_path = str(Path(pair["srt_path"]).resolve())
        meta = video_metadata_map.get(v_path)
        srt_rep = srt_reports_map.get(s_path)

        pv = validate_video_srt_pair(pair, meta, srt_rep)
        pair_validations.append(pv)
        blocking_errors.extend(pv["blocking_errors"])
        non_blocking_warnings.extend(pv["warnings"])
        timestamp_conflicts.extend(pv["timestamp_conflicts"])
        for w in pv["warnings"]:
            global_warnings.append(w["message"])

        start_dt, ts_source = _clip_start_dt(
            pair,
            meta,
            srt_rep,
            utc_offset=utc_offset,
            prefer_local_over_utc=has_local_srt_ts and utc_offset is None,
        )
        end_dt = _clip_end_dt(start_dt, meta, srt_rep)
        if ts_source == "unavailable":
            msg = f"Clip '{pv['filename']}' has no reliable recording timestamp (SRT, metadata, or filename)."
            non_blocking_warnings.append({"code": "missing_recording_timestamp", "clip": pv["filename"], "message": msg})
            global_warnings.append(msg)

        enriched_clips.append(
            {
                "input_index": input_idx,
                "pair": pair,
                "filename": pv["filename"],
                "video_path": v_path,
                "srt_path": s_path,
                "metadata": meta,
                "srt_report": srt_rep,
                "pair_validation": pv,
                "start_dt": start_dt,
                "end_dt": end_dt,
                "timestamp_source": ts_source,
            }
        )

    # Compare alphabetical filename order vs resolved chronological order
    alphabetical_order = [
        c["video_path"]
        for c in sorted(enriched_clips, key=lambda c: (c["filename"].casefold(), c["video_path"]))
    ]
    input_order = [c["video_path"] for c in enriched_clips]

    # Sort chronologically using resolved timestamps first, then original pair order
    enriched_clips.sort(
        key=lambda c: (
            c["start_dt"] is None,
            c["start_dt"].isoformat() if c["start_dt"] else "",
            c["pair"].get("pair_id", 0),
            c["filename"].casefold(),
        )
    )
    chrono_order = [c["video_path"] for c in enriched_clips]
    all_have_ts = all(c["start_dt"] is not None for c in enriched_clips)
    reordered_from_alpha = len(enriched_clips) > 1 and all_have_ts and alphabetical_order != chrono_order
    reordered_from_input = len(enriched_clips) > 1 and all_have_ts and input_order != chrono_order
    incorrect_sequence = reordered_from_alpha or reordered_from_input

    if incorrect_sequence:
        seq_msg = (
            "Chronological recording order differs from alphabetical/input order; "
            "clips were reordered using reliable recording timestamps: "
            + " -> ".join(c["filename"] for c in enriched_clips)
        )
        non_blocking_warnings.append({
            "code": "incorrect_recording_sequence",
            "clip": None,
            "message": seq_msg,
        })
        global_warnings.append(seq_msg)
        decision_reasons.append(seq_msg)

    ordered_sequence = [
        {
            "sequence_index": idx,
            "pair_id": c["pair"].get("pair_id"),
            "filename": c["filename"],
            "video_path": c["video_path"],
            "srt_path": c["srt_path"],
            "start_timestamp": c["start_dt"].isoformat() if c["start_dt"] else None,
            "end_timestamp": c["end_dt"].isoformat() if c["end_dt"] else None,
            "timestamp_source": c["timestamp_source"],
            "input_index": c["input_index"],
            "reordered": c["input_index"] != idx,
        }
        for idx, c in enumerate(enriched_clips, start=1)
    ]

    # If any clip lacks readable metadata, we still report pair_validations & chronology,
    # and guard session grouping against None metadata
    usable_clips = [c for c in enriched_clips if c["metadata"] is not None]
    if not usable_clips:
        return {
            "status": "invalid",
            "session_count": 0,
            "thresholds": {
                "max_temporal_gap_seconds": temporal_limit,
                "max_spatial_gap_meters": spatial_limit,
                "require_same_date": same_date_req,
                "video_merge_fallback_strategy": merge_fallback,
            },
            "sessions": [],
            "decisions": [],
            "warnings": global_warnings,
            "pair_validations": pair_validations,
            "ordered_sequence": ordered_sequence,
            "chronology_issues": {
                "incorrect_sequence": incorrect_sequence,
                "timestamp_conflicts": timestamp_conflicts,
                "temporal_gaps": temporal_gaps,
                "temporal_overlaps": temporal_overlaps,
                "duplicate_recordings": duplicate_recordings,
            },
            "blocking_errors": blocking_errors,
            "non_blocking_warnings": non_blocking_warnings,
            "decision_reasons": decision_reasons or [e["message"] for e in blocking_errors],
            "summary": {
                "total_pairs": len(pairs),
                "valid_pairs": sum(1 for pv in pair_validations if pv["status"] == "valid"),
                "pairs_with_warnings": sum(1 for pv in pair_validations if pv["status"] == "requires_review"),
                "invalid_pairs": sum(1 for pv in pair_validations if pv["status"] == "invalid"),
                "session_count": 0,
                "blocking_errors_count": len(blocking_errors),
                "warnings_count": len(non_blocking_warnings),
            },
        }

    sessions: list[RecordingSession] = []
    all_decisions: list[dict] = []

    current_group: list[dict] = [usable_clips[0]]
    current_decisions: list[dict] = [
        {
            "clip": usable_clips[0]["filename"],
            "action": "start_session",
            "reasons": ["Initial chronological clip."],
        }
    ]

    for prev_clip, next_clip in zip(usable_clips, usable_clips[1:]):
        split_reasons: list[str] = []
        notes: list[str] = []

        prev_meta: VideoMetadata = prev_clip["metadata"]
        next_meta: VideoMetadata = next_clip["metadata"]
        prev_srt: SrtParseReport | None = prev_clip["srt_report"]
        next_srt: SrtParseReport | None = next_clip["srt_report"]

        # 0. Duplicate recording detection across clips
        prev_dt: datetime | None = prev_clip["start_dt"]
        next_dt: datetime | None = next_clip["start_dt"]
        prev_end_dt: datetime | None = prev_clip["end_dt"]
        next_end_dt: datetime | None = next_clip["end_dt"]

        is_dup = False
        if prev_clip["filename"].casefold() == next_clip["filename"].casefold():
            dup_msg = f"Duplicate recording filename stem detected across clips: '{next_clip['filename']}'."
            duplicate_recordings.append({
                "clip_a": prev_clip["video_path"],
                "clip_b": next_clip["video_path"],
                "reason": dup_msg,
            })
            non_blocking_warnings.append({"code": "duplicate_recording", "clip": next_clip["filename"], "message": dup_msg})
            global_warnings.append(dup_msg)
            split_reasons.append(dup_msg)
            is_dup = True
        elif (
            prev_dt
            and next_dt
            and abs((next_dt - prev_dt).total_seconds()) <= 0.5
            and (prev_end_dt is None or next_dt < prev_end_dt)
        ):
            dur_a = prev_meta.duration_seconds or 0.0
            dur_b = next_meta.duration_seconds or 0.0
            if abs(dur_a - dur_b) <= 1.0:
                dup_msg = (
                    f"Duplicate recording suspected: '{prev_clip['filename']}' and '{next_clip['filename']}' "
                    f"share start timestamp ({prev_dt.isoformat()}) and duration ({dur_a:.2f}s vs {dur_b:.2f}s)."
                )
                duplicate_recordings.append({
                    "clip_a": prev_clip["filename"],
                    "clip_b": next_clip["filename"],
                    "start_timestamp": prev_dt.isoformat(),
                    "reason": dup_msg,
                })
                non_blocking_warnings.append({"code": "duplicate_recording", "clip": next_clip["filename"], "message": dup_msg})
                global_warnings.append(dup_msg)
                split_reasons.append(dup_msg)
                is_dup = True

        # 1. Calendar date check
        if same_date_req and prev_dt and next_dt:
            if prev_dt.date() != next_dt.date():
                split_reasons.append(
                    f"Recording dates differ ({prev_dt.date().isoformat()} vs {next_dt.date().isoformat()})."
                )

        # 2. Temporal continuity check (using consistent timestamp source where possible)
        if prev_end_dt and next_dt:
            sources_comparable = (
                prev_clip["timestamp_source"] == next_clip["timestamp_source"]
                or ("container" not in prev_clip["timestamp_source"] and "container" not in next_clip["timestamp_source"])
                or utc_offset is not None
            )
            if sources_comparable:
                gap_sec = (next_dt - prev_end_dt).total_seconds()
                if gap_sec > temporal_limit:
                    gap_msg = f"Temporal gap {gap_sec:.2f}s exceeds threshold {temporal_limit:.2f}s."
                    temporal_gaps.append({
                        "previous_clip": prev_clip["filename"],
                        "next_clip": next_clip["filename"],
                        "gap_seconds": round(gap_sec, 3),
                        "severity": "session_split",
                        "message": gap_msg,
                    })
                    split_reasons.append(gap_msg)
                elif gap_sec > 2.0:
                    gap_msg = f"Intra-session temporal gap of {gap_sec:.2f}s between '{prev_clip['filename']}' and '{next_clip['filename']}'."
                    temporal_gaps.append({
                        "previous_clip": prev_clip["filename"],
                        "next_clip": next_clip["filename"],
                        "gap_seconds": round(gap_sec, 3),
                        "severity": "warning",
                        "message": gap_msg,
                    })
                    non_blocking_warnings.append({"code": "temporal_gap", "clip": next_clip["filename"], "message": gap_msg})
                    global_warnings.append(gap_msg)
                    notes.append(f"Temporal gap {gap_sec:.2f}s within threshold.")
                elif gap_sec < -5.0:
                    ov_msg = f"Overlapping/out-of-order clip timestamps (gap {gap_sec:.2f}s)."
                    temporal_overlaps.append({
                        "previous_clip": prev_clip["filename"],
                        "next_clip": next_clip["filename"],
                        "overlap_seconds": round(abs(gap_sec), 3),
                        "severity": "session_split",
                        "message": ov_msg,
                    })
                    if not is_dup:
                        timestamp_conflicts.append({
                            "clip": next_clip["filename"],
                            "previous_clip": prev_clip["filename"],
                            "type": "inter_clip_overlap",
                            "overlap_seconds": round(abs(gap_sec), 3),
                            "message": ov_msg,
                        })
                    split_reasons.append(ov_msg)
                elif gap_sec < -0.25:
                    ov_msg = (
                        f"Minor temporal overlap of {abs(gap_sec):.2f}s between "
                        f"'{prev_clip['filename']}' and '{next_clip['filename']}'."
                    )
                    temporal_overlaps.append({
                        "previous_clip": prev_clip["filename"],
                        "next_clip": next_clip["filename"],
                        "overlap_seconds": round(abs(gap_sec), 3),
                        "severity": "warning",
                        "message": ov_msg,
                    })
                    if not is_dup:
                        timestamp_conflicts.append({
                            "clip": next_clip["filename"],
                            "previous_clip": prev_clip["filename"],
                            "type": "minor_inter_clip_overlap",
                            "overlap_seconds": round(abs(gap_sec), 3),
                            "message": ov_msg,
                        })
                    non_blocking_warnings.append({"code": "temporal_overlap", "clip": next_clip["filename"], "message": ov_msg})
                    global_warnings.append(ov_msg)
                    notes.append(ov_msg)
                else:
                    notes.append(f"Temporal gap {gap_sec:.2f}s within threshold.")
            else:
                notes.append("Timestamp sources differ (container UTC vs local); skipping strict gap subtraction.")
                non_blocking_warnings.append({
                    "code": "mixed_timestamp_sources",
                    "clip": next_clip["filename"],
                    "message": f"Timestamp sources differ between '{prev_clip['filename']}' ({prev_clip['timestamp_source']}) and '{next_clip['filename']}' ({next_clip['timestamp_source']}).",
                })
        else:
            notes.append("Insufficient timestamp evidence to compute inter-clip temporal gap.")

        # 3. Geographic continuity check
        if (
            prev_srt is not None
            and next_srt is not None
            and is_valid_coordinate(prev_srt.end_latitude, prev_srt.end_longitude)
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
            decision_reasons.append(
                f"Split '{next_meta.filename}' into new session after '{prev_meta.filename}': {'; '.join(split_reasons)}"
            )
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
            decision_reasons.append(
                f"Grouped '{next_meta.filename}' with '{prev_meta.filename}': {'; '.join(decision['reasons'])}"
            )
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
        msg = "One or more sessions contain stream-copy incompatibilities."
        global_warnings.append(msg)
        non_blocking_warnings.append({"code": "stream_copy_incompatible", "clip": None, "message": msg})

    if not decision_reasons:
        decision_reasons.append(
            f"Validated {len(pairs)} pair(s) into {len(sessions)} recording session(s)."
        )

    # Deduplicate global_warnings preserving order
    dedup_warnings = list(dict.fromkeys(global_warnings))

    overall_status = (
        "invalid"
        if blocking_errors or not sessions
        else "requires_review"
        if (non_blocking_warnings or dedup_warnings)
        else "valid"
    )

    return {
        "status": overall_status,
        "session_count": len(sessions),
        "thresholds": {
            "max_temporal_gap_seconds": temporal_limit,
            "max_spatial_gap_meters": spatial_limit,
            "require_same_date": same_date_req,
            "video_merge_fallback_strategy": merge_fallback,
        },
        "summary": {
            "total_pairs": len(pairs),
            "valid_pairs": sum(1 for pv in pair_validations if pv["status"] == "valid"),
            "pairs_with_warnings": sum(1 for pv in pair_validations if pv["status"] == "requires_review"),
            "invalid_pairs": sum(1 for pv in pair_validations if pv["status"] == "invalid"),
            "session_count": len(sessions),
            "blocking_errors_count": len(blocking_errors),
            "warnings_count": len(non_blocking_warnings),
        },
        "sessions": [s.to_dict() for s in sessions],
        "decisions": all_decisions,
        "warnings": dedup_warnings,
        "pair_validations": pair_validations,
        "ordered_sequence": ordered_sequence,
        "chronology_issues": {
            "incorrect_sequence": incorrect_sequence,
            "timestamp_conflicts": timestamp_conflicts,
            "temporal_gaps": temporal_gaps,
            "temporal_overlaps": temporal_overlaps,
            "duplicate_recordings": duplicate_recordings,
        },
        "blocking_errors": blocking_errors,
        "non_blocking_warnings": non_blocking_warnings,
        "decision_reasons": decision_reasons,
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
        if srt_rep is not None and srt_rep.status != "valid":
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
