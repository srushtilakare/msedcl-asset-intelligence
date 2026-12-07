"""Streaming DJI SRT telemetry parser and validator."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterator

from backend.app.core.config import settings
from backend.app.engines.geolocation.geo_utils import is_valid_coordinate


TIMECODE_PATTERN = re.compile(
    r"^\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*$"
)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
FRAME_CNT_PATTERN = re.compile(r"FrameCnt\s*:\s*(\d+)", re.IGNORECASE)
DIFF_TIME_PATTERN = re.compile(r"DiffTime\s*:\s*([0-9.]+)\s*ms", re.IGNORECASE)
TIMESTAMP_PATTERN = re.compile(
    r"\b(\d{4}[-/]\d{2}[-/]\d{2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?)\b"
)
BRACKET_BLOCK_PATTERN = re.compile(r"\[([^\[\]]+)\]")
KEY_VAL_PATTERN = re.compile(r"([a-zA-Z0-9_]+)\s*:\s*([^\s,\]]+(?:\s*/\s*[^\s,\]]+)?)")
LEGACY_GPS_PATTERN = re.compile(
    r"GPS\s*\(\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*(?:,\s*([-+]?\d+(?:\.\d+)?))?\s*\)",
    re.IGNORECASE,
)

ORIENTATION_KEYS = {
    "gb_yaw": "gimbal_yaw",
    "gb_pitch": "gimbal_pitch",
    "gb_roll": "gimbal_roll",
    "gimbal_yaw": "gimbal_yaw",
    "gimbal_pitch": "gimbal_pitch",
    "gimbal_roll": "gimbal_roll",
    "yaw": "drone_yaw",
    "pitch": "drone_pitch",
    "roll": "drone_roll",
    "drone_yaw": "drone_yaw",
    "drone_pitch": "drone_pitch",
    "drone_roll": "drone_roll",
}


@dataclass
class SrtEntry:
    """Single parsed DJI SRT telemetry block."""

    subtitle_index: int
    start_ms: int
    end_ms: int
    start_timestamp: str
    end_timestamp: str
    frame_count: int | None = None
    diff_time_ms: float | None = None
    recording_timestamp: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    relative_altitude: float | None = None
    absolute_altitude: float | None = None
    focal_length: float | None = None
    iso: int | None = None
    shutter_speed: str | None = None
    aperture: float | None = None
    exposure_value: float | None = None
    camera_orientation: dict[str, float] | None = None
    extra_telemetry: dict[str, str] = field(default_factory=dict)
    coordinate_valid: bool = False
    raw_text: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SrtParseReport:
    """Validation and summary report for a parsed SRT file."""

    srt_path: str
    status: str
    total_blocks: int
    valid_entries: int
    malformed_entries: int
    duplicate_subtitle_indices: list[int] = field(default_factory=list)
    duplicate_frame_indices: list[int] = field(default_factory=list)
    out_of_order_timestamps: list[dict] = field(default_factory=list)
    missing_telemetry_count: int = 0
    invalid_coordinate_count: int = 0
    unexpected_timestamp_gaps: list[dict] = field(default_factory=list)
    has_camera_orientation: bool = False
    start_recording_timestamp: str | None = None
    end_recording_timestamp: str | None = None
    start_latitude: float | None = None
    start_longitude: float | None = None
    end_latitude: float | None = None
    end_longitude: float | None = None
    warnings: list[str] = field(default_factory=list)
    inverted_timecode_entries: list[dict] = field(default_factory=list)
    out_of_order_recording_timestamps: list[dict] = field(default_factory=list)
    missing_recording_timestamp_count: int = 0
    valid_coordinate_count: int = 0
    min_start_ms: int | None = None
    max_end_ms: int | None = None
    max_frame_cnt: int | None = None
    srt_duration_seconds: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def format_srt_timestamp(ms: int) -> str:
    """Format non-negative milliseconds as HH:MM:SS,mmm."""
    clamped = max(0, int(round(ms)))
    hours, rem = divmod(clamped, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _timecode_to_ms(groups: tuple[str, ...]) -> tuple[int, int]:
    sh, sm, ss, sms, eh, em, es, ems = (int(g) for g in groups)
    start_ms = ((sh * 3600) + (sm * 60) + ss) * 1000 + sms
    end_ms = ((eh * 3600) + (em * 60) + es) * 1000 + ems
    return start_ms, end_ms


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _parse_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(float(value))
    except ValueError:
        return None


def _parse_recording_timestamp(clean_text: str) -> str | None:
    match = TIMESTAMP_PATTERN.search(clean_text)
    if not match:
        return None
    raw_ts = match.group(1).replace("/", "-")
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            dt = datetime.strptime(raw_ts, fmt)
            return dt.isoformat(timespec="milliseconds")
        except ValueError:
            continue
    return None


def _pop_first_key(fields: dict[str, str], keys: tuple[str, ...]) -> str | None:
    """Return the first non-empty matching alias value while consuming all aliases."""
    found: str | None = None
    for alias in keys:
        val = fields.pop(alias, None)
        if found is None and val is not None and str(val).strip() != "":
            found = val
    return found


def _parse_block(lines: list[str], block_num: int) -> tuple[SrtEntry | None, str | None]:
    raw_text = "\n".join(lines).strip()
    if not raw_text:
        return None, None

    if len(lines) < 2:
        return None, f"Block {block_num}: fewer than 2 lines."

    index_line = lines[0].lstrip("\ufeff").strip()
    try:
        subtitle_index = int(index_line)
    except ValueError:
        return None, f"Block {block_num}: invalid subtitle index '{index_line}'."

    tc_match = TIMECODE_PATTERN.match(lines[1])
    if not tc_match:
        return None, f"Block {block_num} (index {subtitle_index}): malformed timecode '{lines[1]}'."

    start_ms, end_ms = _timecode_to_ms(tc_match.groups())
    body_raw = "\n".join(lines[2:])
    clean_text = HTML_TAG_PATTERN.sub(" ", body_raw)
    clean_text = re.sub(r"[ \t]+", " ", clean_text).strip()

    warnings: list[str] = []
    if end_ms < start_ms:
        warnings.append("End timestamp precedes start timestamp.")

    frame_cnt = None
    fc_match = FRAME_CNT_PATTERN.search(clean_text)
    if fc_match:
        frame_cnt = int(fc_match.group(1))

    diff_time_ms = None
    dt_match = DIFF_TIME_PATTERN.search(clean_text)
    if dt_match:
        diff_time_ms = _parse_float(dt_match.group(1))

    recording_ts = _parse_recording_timestamp(clean_text)

    fields: dict[str, str] = {}
    for block_match in BRACKET_BLOCK_PATTERN.finditer(clean_text):
        segment = block_match.group(1).strip()
        prefix_match = re.match(r"^(drone|gimbal)\s*:\s*(.+)$", segment, re.IGNORECASE)
        if prefix_match:
            prefix = prefix_match.group(1).strip().lower()
            inner_segment = prefix_match.group(2)
            for kv_match in KEY_VAL_PATTERN.finditer(inner_segment):
                sub_key = kv_match.group(1).strip().lower()
                val = kv_match.group(2).strip()
                fields[f"{prefix}_{sub_key}"] = val
            continue
        for kv_match in KEY_VAL_PATTERN.finditer(segment):
            key = kv_match.group(1).strip().lower()
            val = kv_match.group(2).strip()
            fields[key] = val

    latitude = _parse_float(_pop_first_key(fields, ("latitude", "lattitude", "lat")))
    longitude = _parse_float(_pop_first_key(fields, ("longitude", "longtitude", "long", "lon", "lng")))
    rel_alt = _parse_float(fields.pop("rel_alt", None))
    abs_alt = _parse_float(fields.pop("abs_alt", None))

    if latitude is None or longitude is None:
        legacy = LEGACY_GPS_PATTERN.search(clean_text)
        if legacy:
            # Older DJI format: GPS(lon, lat, alt) or GPS(lat, lon, alt) — check range conservatively
            v1 = _parse_float(legacy.group(1))
            v2 = _parse_float(legacy.group(2))
            v3 = _parse_float(legacy.group(3))
            if v1 is not None and v2 is not None:
                if abs(v1) <= 90 and abs(v2) <= 180:
                    latitude, longitude = v1, v2
                elif abs(v2) <= 90 and abs(v1) <= 180:
                    longitude, latitude = v1, v2
            if abs_alt is None and v3 is not None:
                abs_alt = v3

    focal_length = _parse_float(fields.pop("focal_len", None))
    iso = _parse_int(fields.pop("iso", None))
    shutter_speed = fields.pop("shutter", None)
    aperture = _parse_float(fields.pop("fnum", None))
    exposure_value = _parse_float(fields.pop("ev", None))

    orientation: dict[str, float] = {}
    for raw_key, norm_key in ORIENTATION_KEYS.items():
        if raw_key in fields:
            parsed_val = _parse_float(fields.pop(raw_key))
            if parsed_val is not None:
                orientation[norm_key] = parsed_val

    coord_valid = is_valid_coordinate(latitude, longitude)
    if latitude is not None or longitude is not None:
        if not coord_valid:
            warnings.append(f"Invalid GPS coordinates: ({latitude}, {longitude}).")
    else:
        warnings.append("Missing GPS coordinates.")

    entry = SrtEntry(
        subtitle_index=subtitle_index,
        start_ms=start_ms,
        end_ms=end_ms,
        start_timestamp=format_srt_timestamp(start_ms),
        end_timestamp=format_srt_timestamp(end_ms),
        frame_count=frame_cnt,
        diff_time_ms=diff_time_ms,
        recording_timestamp=recording_ts,
        latitude=latitude,
        longitude=longitude,
        relative_altitude=rel_alt,
        absolute_altitude=abs_alt,
        focal_length=focal_length,
        iso=iso,
        shutter_speed=shutter_speed,
        aperture=aperture,
        exposure_value=exposure_value,
        camera_orientation=orientation or None,
        extra_telemetry=fields,
        coordinate_valid=coord_valid,
        raw_text=raw_text,
        warnings=warnings,
    )
    return entry, None


def iter_parse_srt(srt_path: str | Path) -> Iterator[tuple[SrtEntry | None, str | None]]:
    """Stream-parse an SRT file block-by-block without loading the entire file into memory."""
    path = Path(srt_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"SRT file not found: {path}")

    block_lines: list[str] = []
    block_num = 0

    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\r\n")
            if line.strip() == "":
                if block_lines:
                    block_num += 1
                    yield _parse_block(block_lines, block_num)
                    block_lines = []
            else:
                block_lines.append(line)

        if block_lines:
            block_num += 1
            yield _parse_block(block_lines, block_num)


def _parse_iso_datetime(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.rstrip("Z")).replace(tzinfo=None)
    except ValueError:
        return None


def peek_srt_recording_metadata(
    srt_path: str | Path,
    max_blocks: int = 20,
) -> dict:
    """Quickly inspect initial SRT blocks for readability and first recording timestamp."""
    gen = None
    blocks_seen = 0
    has_valid_entry = False
    first_ts: str | None = None
    try:
        gen = iter_parse_srt(srt_path)
        for entry, err in gen:
            if entry is None and err is None:
                continue
            blocks_seen += 1
            if entry is not None:
                has_valid_entry = True
                if entry.recording_timestamp and first_ts is None:
                    first_ts = entry.recording_timestamp
                    break
            if blocks_seen >= max_blocks:
                break
        return {
            "readable": True,
            "error": None,
            "has_valid_entry": has_valid_entry,
            "first_recording_timestamp": first_ts,
        }
    except OSError as exc:
        return {
            "readable": False,
            "error": str(exc),
            "has_valid_entry": False,
            "first_recording_timestamp": None,
        }
    finally:
        if gen is not None:
            gen.close()


def parse_srt_file(
    srt_path: str | Path,
    unexpected_gap_ms: float | None = None,
) -> tuple[list[SrtEntry], SrtParseReport]:
    """Parse and validate a DJI SRT telemetry file."""
    path = Path(srt_path).expanduser().resolve()
    gap_threshold = (
        unexpected_gap_ms
        if unexpected_gap_ms is not None
        else settings.srt_unexpected_gap_ms
    )

    entries: list[SrtEntry] = []
    seen_sub_indices: set[int] = set()
    dup_sub_indices: list[int] = []
    seen_frame_indices: set[int] = set()
    dup_frame_indices: list[int] = []
    out_of_order: list[dict] = []
    inverted_timecodes: list[dict] = []
    out_of_order_rec_ts: list[dict] = []
    unexpected_gaps: list[dict] = []
    warnings: list[str] = []

    total_blocks = 0
    malformed_count = 0
    missing_telemetry_count = 0
    invalid_coord_count = 0
    valid_coord_count = 0
    missing_rec_ts_count = 0
    has_orientation = False
    min_start_ms: int | None = None
    max_end_ms: int | None = None
    max_frame_cnt: int | None = None
    prev_entry: SrtEntry | None = None
    prev_rec_entry: SrtEntry | None = None
    prev_rec_dt: datetime | None = None

    for entry, err in iter_parse_srt(path):
        if entry is None and err is None:
            continue
        total_blocks += 1
        if err is not None:
            malformed_count += 1
            if len(warnings) < 50:
                warnings.append(err)
            continue
        assert entry is not None

        if entry.subtitle_index in seen_sub_indices:
            dup_sub_indices.append(entry.subtitle_index)
        seen_sub_indices.add(entry.subtitle_index)

        if entry.frame_count is not None:
            if entry.frame_count in seen_frame_indices:
                dup_frame_indices.append(entry.frame_count)
            seen_frame_indices.add(entry.frame_count)
            if max_frame_cnt is None or entry.frame_count > max_frame_cnt:
                max_frame_cnt = entry.frame_count

        if entry.end_ms < entry.start_ms:
            inverted_timecodes.append(
                {
                    "subtitle_index": entry.subtitle_index,
                    "start_ms": entry.start_ms,
                    "end_ms": entry.end_ms,
                }
            )

        if min_start_ms is None or entry.start_ms < min_start_ms:
            min_start_ms = entry.start_ms
        if max_end_ms is None or entry.end_ms > max_end_ms:
            max_end_ms = entry.end_ms

        if entry.latitude is None or entry.longitude is None:
            missing_telemetry_count += 1
        elif not entry.coordinate_valid:
            invalid_coord_count += 1
        else:
            valid_coord_count += 1

        if entry.recording_timestamp is None:
            missing_rec_ts_count += 1
        else:
            cur_rec_dt = _parse_iso_datetime(entry.recording_timestamp)
            if cur_rec_dt is not None:
                if prev_rec_dt is not None and prev_rec_entry is not None and cur_rec_dt < prev_rec_dt:
                    out_of_order_rec_ts.append(
                        {
                            "previous_index": prev_rec_entry.subtitle_index,
                            "previous_recording_timestamp": prev_rec_entry.recording_timestamp,
                            "current_index": entry.subtitle_index,
                            "current_recording_timestamp": entry.recording_timestamp,
                        }
                    )
                prev_rec_dt = cur_rec_dt
                prev_rec_entry = entry

        if entry.camera_orientation:
            has_orientation = True

        if prev_entry is not None:
            if entry.start_ms < prev_entry.start_ms:
                out_of_order.append(
                    {
                        "previous_index": prev_entry.subtitle_index,
                        "previous_start_ms": prev_entry.start_ms,
                        "current_index": entry.subtitle_index,
                        "current_start_ms": entry.start_ms,
                    }
                )
            gap = entry.start_ms - prev_entry.end_ms
            if gap > gap_threshold:
                unexpected_gaps.append(
                    {
                        "after_index": prev_entry.subtitle_index,
                        "before_index": entry.subtitle_index,
                        "gap_ms": gap,
                    }
                )

        prev_entry = entry
        entries.append(entry)

    first_valid = next((e for e in entries if e.coordinate_valid), None)
    last_valid = next((e for e in reversed(entries) if e.coordinate_valid), None)
    first_ts = next((e.recording_timestamp for e in entries if e.recording_timestamp), None)
    last_ts = next((e.recording_timestamp for e in reversed(entries) if e.recording_timestamp), None)

    if inverted_timecodes:
        warnings.append(f"{len(inverted_timecodes)} SRT entry/entries have end timestamp before start timestamp.")
    if out_of_order:
        warnings.append(f"{len(out_of_order)} SRT playback timestamp(s) are out of order.")
    if out_of_order_rec_ts:
        warnings.append(f"{len(out_of_order_rec_ts)} SRT recording timestamp(s) move backwards.")
    if dup_sub_indices:
        warnings.append(f"Duplicate subtitle indices detected: {sorted(set(dup_sub_indices))[:10]}.")
    if missing_telemetry_count:
        warnings.append(f"{missing_telemetry_count} SRT entry/entries missing GPS coordinates.")
    if invalid_coord_count:
        warnings.append(f"{invalid_coord_count} SRT entry/entries have out-of-range/invalid GPS coordinates.")
    if entries and valid_coord_count == 0:
        warnings.append("SRT file contains no valid GPS coordinates.")

    if not entries:
        status = "invalid"
        warnings.append("SRT file contains no valid telemetry entries.")
    elif (
        malformed_count
        or out_of_order
        or dup_sub_indices
        or invalid_coord_count
        or inverted_timecodes
        or out_of_order_rec_ts
        or missing_telemetry_count
    ):
        status = "requires_review"
    else:
        status = "valid"

    srt_duration_seconds = round(max_end_ms / 1000.0, 3) if max_end_ms is not None else None

    report = SrtParseReport(
        srt_path=str(path),
        status=status,
        total_blocks=total_blocks,
        valid_entries=len(entries),
        malformed_entries=malformed_count,
        duplicate_subtitle_indices=sorted(set(dup_sub_indices)),
        duplicate_frame_indices=sorted(set(dup_frame_indices)),
        out_of_order_timestamps=out_of_order,
        missing_telemetry_count=missing_telemetry_count,
        invalid_coordinate_count=invalid_coord_count,
        unexpected_timestamp_gaps=unexpected_gaps,
        has_camera_orientation=has_orientation,
        start_recording_timestamp=first_ts,
        end_recording_timestamp=last_ts,
        start_latitude=first_valid.latitude if first_valid else None,
        start_longitude=first_valid.longitude if first_valid else None,
        end_latitude=last_valid.latitude if last_valid else None,
        end_longitude=last_valid.longitude if last_valid else None,
        warnings=warnings,
        inverted_timecode_entries=inverted_timecodes,
        out_of_order_recording_timestamps=out_of_order_rec_ts,
        missing_recording_timestamp_count=missing_rec_ts_count,
        valid_coordinate_count=valid_coord_count,
        min_start_ms=min_start_ms,
        max_end_ms=max_end_ms,
        max_frame_cnt=max_frame_cnt,
        srt_duration_seconds=srt_duration_seconds,
    )
    return entries, report
