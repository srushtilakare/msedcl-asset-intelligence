
import json
import argparse
import re

from pathlib import Path
from datetime import datetime, timezone
from dataclasses import dataclass, asdict, field

from backend.app.engines.telemetry.srt_parser import peek_srt_recording_metadata


VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".m4v",
    ".mts",
    ".ts",
}

SRT_EXTENSIONS = {".srt"}


@dataclass
class VideoSRTPair:

    pair_id: int
    filename: str
    video_path: str
    srt_path: str
    video_size_mb: float
    srt_size_kb: float
    recording_timestamp: str | None
    timestamp_source: str = "unavailable"
    filename_timestamp: str | None = None
    srt_recording_timestamp: str | None = None
    relative_directory: str = "."
    pairing_reason: str = "Matched by case-insensitive stem within the same directory."


_TS_PATTERNS = (
    # Compact 14-digit timestamp (e.g., DJI_20261016111345_0720_D)
    (re.compile(r"(?<!\d)(\d{14})(?!\d)"), "%Y%m%d%H%M%S"),
    # Separated date + compact time (e.g., VID_20261016_111345 or 20261016-111345)
    (re.compile(r"(?<!\d)(20\d{2}\d{2}\d{2})[-_ T](\d{6})(?!\d)"), None),
    # Human-readable date & time (e.g., 2026-10-16 11-13-45 or 2026-10-16_11.13.45)
    (
        re.compile(
            r"(?<!\d)(20\d{2})[-_/](0[1-9]|1[0-2])[-_/](0[1-9]|[12]\d|3[01])[-_ T](\d{2})[:.\-_](\d{2})[:.\-_](\d{2})(?!\d)"
        ),
        None,
    ),
)


def extract_recording_timestamp(filename: str) -> str | None:
    """Extract an ISO recording timestamp from a clip filename if present."""
    for idx, (pattern, fmt) in enumerate(_TS_PATTERNS):
        match = pattern.search(filename)
        if not match:
            continue
        try:
            if fmt is not None:
                dt = datetime.strptime(match.group(1), fmt)
            elif idx == 1:
                dt = datetime.strptime(f"{match.group(1)}{match.group(2)}", "%Y%m%d%H%M%S")
            else:
                y, m, d, hh, mm, ss = (int(g) for g in match.groups())
                dt = datetime(y, m, d, hh, mm, ss)
            return dt.isoformat()
        except ValueError:
            continue
    return None


def _parse_ts_sort_key(ts: str | None) -> tuple[bool, datetime, str]:
    if not ts:
        return (True, datetime.max, "")
    try:
        dt = datetime.fromisoformat(ts.rstrip("Z")).replace(tzinfo=None)
        return (False, dt, ts)
    except ValueError:
        return (True, datetime.max, ts)


def _is_file_readable(path: Path) -> bool:
    """Check whether a non-empty file can be opened and read."""
    try:
        with path.open("rb") as handle:
            handle.read(1)
        return True
    except OSError:
        return False


def scan_input_folder(folder_path: str) -> dict:

    folder = Path(folder_path).expanduser().resolve()

    if not folder.exists():
        raise FileNotFoundError(
            f"Folder not found: {folder}"
        )

    if not folder.is_dir():
        raise NotADirectoryError(
            f"Invalid directory: {folder}"
        )

    videos: dict[tuple[str, str], list[Path]] = {}
    srts: dict[tuple[str, str], list[Path]] = {}
    ignored_files: list[str] = []
    duplicate_files: list[dict] = []
    empty_files: list[str] = []
    unreadable_files: list[str] = []

    # Recursively scan the input directory
    for file in sorted(folder.rglob("*")):

        if not file.is_file():
            continue

        extension = file.suffix.lower()

        # Match filenames within the same directory
        key = (
            file.parent.relative_to(folder).as_posix().casefold(),
            file.stem.casefold(),
        )

        if extension in VIDEO_EXTENSIONS:

            videos.setdefault(key, []).append(file)

        elif extension in SRT_EXTENSIONS:

            srts.setdefault(key, []).append(file)

        else:

            ignored_files.append(str(file))
            continue

        try:
            file_size = file.stat().st_size
        except OSError:
            unreadable_files.append(str(file))
            continue

        if file_size == 0:
            empty_files.append(str(file))
        elif not _is_file_readable(file):
            unreadable_files.append(str(file))

    matched_pairs: list[VideoSRTPair] = []
    missing_srt: list[str] = []
    missing_video: list[str] = []
    ambiguous_matches: list[dict] = []
    empty_set = set(empty_files)
    unreadable_set = set(unreadable_files)

    all_keys = sorted(
        set(videos) | set(srts)
    )

    for key in all_keys:

        video_files = videos.get(key, [])
        srt_files = srts.get(key, [])

        if len(video_files) > 1 or len(srt_files) > 1:
            reasons: list[str] = []
            if len(video_files) > 1:
                reasons.append(f"{len(video_files)} video candidates share stem '{key[1]}'")
            if len(srt_files) > 1:
                reasons.append(f"{len(srt_files)} SRT candidates share stem '{key[1]}'")
            duplicate_files.append({
                "directory": key[0],
                "filename": key[1],
                "videos": [str(p) for p in video_files],
                "srts": [str(p) for p in srt_files],
                "reason": "; ".join(reasons) + "; manual disambiguation required.",
            })

            continue

        if not video_files:

            missing_video.extend(
                str(p) for p in srt_files
            )

            continue

        if not srt_files:

            missing_srt.extend(
                str(p) for p in video_files
            )

            continue

        video = video_files[0]
        srt = srt_files[0]

        if str(video) in empty_set or str(srt) in empty_set:
            continue

        if str(video) in unreadable_set or str(srt) in unreadable_set:
            continue

        fn_ts = extract_recording_timestamp(video.stem)
        srt_peek = peek_srt_recording_metadata(srt)
        if not srt_peek["readable"]:
            unreadable_files.append(str(srt))
            unreadable_set.add(str(srt))
            continue

        srt_ts = srt_peek["first_recording_timestamp"]
        resolved_ts = srt_ts or fn_ts
        ts_source = (
            "srt_recording_timestamp"
            if srt_ts
            else ("filename_timestamp" if fn_ts else "unavailable")
        )

        matched_pairs.append(
            VideoSRTPair(
                pair_id=0,
                filename=video.stem,
                video_path=str(video),
                srt_path=str(srt),
                video_size_mb=round(
                    video.stat().st_size / (1024 ** 2),
                    2,
                ),
                srt_size_kb=round(
                    srt.stat().st_size / 1024,
                    2,
                ),
                recording_timestamp=resolved_ts,
                timestamp_source=ts_source,
                filename_timestamp=fn_ts,
                srt_recording_timestamp=srt_ts,
                relative_directory=key[0],
            )
        )

    # Detect potential ambiguous cross-directory stem matches (never auto-paired)
    missing_srt_by_stem: dict[str, list[str]] = {}
    for vp in missing_srt:
        missing_srt_by_stem.setdefault(Path(vp).stem.casefold(), []).append(vp)
    missing_video_by_stem: dict[str, list[str]] = {}
    for sp in missing_video:
        missing_video_by_stem.setdefault(Path(sp).stem.casefold(), []).append(sp)
    paired_by_stem: dict[str, list[VideoSRTPair]] = {}
    for p in matched_pairs:
        paired_by_stem.setdefault(p.filename.casefold(), []).append(p)

    ambiguous_stems = (
        (set(missing_srt_by_stem) & set(missing_video_by_stem))
        | (set(missing_srt_by_stem) & set(paired_by_stem))
        | (set(missing_video_by_stem) & set(paired_by_stem))
    )
    for stem in sorted(ambiguous_stems):
        v_candidates = missing_srt_by_stem.get(stem, []) + [
            p.video_path for p in paired_by_stem.get(stem, [])
        ]
        s_candidates = missing_video_by_stem.get(stem, []) + [
            p.srt_path for p in paired_by_stem.get(stem, [])
        ]
        ambiguous_matches.append({
            "stem": stem,
            "reason": "Video and SRT share filename stem across different directories; manual confirmation required.",
            "videos": v_candidates,
            "srts": s_candidates,
        })

    # Detect duplicate stems across subdirectories among matched pairs
    duplicate_recording_stems: list[dict] = []
    for stem, stem_pairs in sorted(paired_by_stem.items()):
        if len(stem_pairs) > 1:
            duplicate_recording_stems.append({
                "stem": stem,
                "count": len(stem_pairs),
                "pairs": [
                    {"video_path": p.video_path, "srt_path": p.srt_path}
                    for p in stem_pairs
                ],
                "reason": f"Stem '{stem}' appears as {len(stem_pairs)} separate pairs across subdirectories.",
            })

    # Detect scan-time filename vs SRT timestamp conflicts
    timestamp_conflicts: list[dict] = []
    for p in matched_pairs:
        if p.srt_recording_timestamp and p.filename_timestamp:
            _, dt_srt, _ = _parse_ts_sort_key(p.srt_recording_timestamp)
            _, dt_fn, _ = _parse_ts_sort_key(p.filename_timestamp)
            diff_sec = abs((dt_srt - dt_fn).total_seconds())
            if diff_sec > 60.0:
                timestamp_conflicts.append({
                    "filename": p.filename,
                    "srt_recording_timestamp": p.srt_recording_timestamp,
                    "filename_timestamp": p.filename_timestamp,
                    "difference_seconds": round(diff_sec, 2),
                    "reason": "Filename timestamp disagrees with SRT recording timestamp by more than 60s.",
                })

    # Chronological ordering using resolved timestamps (SRT first, then filename), not alphabetical alone
    alpha_order = [
        p.video_path
        for p in sorted(matched_pairs, key=lambda pair: (pair.filename.casefold(), pair.video_path))
    ]
    matched_pairs.sort(
        key=lambda pair: (
            *_parse_ts_sort_key(pair.recording_timestamp),
            pair.filename.casefold(),
            pair.video_path,
        )
    )
    chrono_order = [p.video_path for p in matched_pairs]
    sequence_reordered = (
        len(matched_pairs) > 1
        and all(p.recording_timestamp is not None for p in matched_pairs)
        and alpha_order != chrono_order
    )

    for index, pair in enumerate(
        matched_pairs,
        start=1,
    ):
        pair.pair_id = index

    unknown_timestamps = [
        pair.filename
        for pair in matched_pairs
        if pair.recording_timestamp is None
    ]

    total_videos = sum(
        len(files) for files in videos.values()
    )

    total_srts = sum(
        len(files) for files in srts.values()
    )

    blocking_errors: list[dict] = []
    warnings: list[dict] = []
    decision_reasons: list[str] = []

    if not matched_pairs and not (
        missing_srt or missing_video or duplicate_files or empty_files or unreadable_files
    ):
        blocking_errors.append({
            "code": "no_input_files",
            "message": "No supported video or SRT files were found in the input folder.",
            "files": [],
        })
    elif not matched_pairs:
        blocking_errors.append({
            "code": "no_matched_pairs",
            "message": "No valid matched video-SRT pairs could be formed.",
            "files": [],
        })

    if missing_srt:
        blocking_errors.append({
            "code": "missing_srt",
            "message": f"{len(missing_srt)} video file(s) are missing a matching SRT file.",
            "files": missing_srt,
        })
    if missing_video:
        blocking_errors.append({
            "code": "missing_video",
            "message": f"{len(missing_video)} SRT file(s) are missing a matching video file.",
            "files": missing_video,
        })
    if duplicate_files:
        blocking_errors.append({
            "code": "duplicate_candidates",
            "message": f"{len(duplicate_files)} filename stem group(s) have multiple video or SRT candidates.",
            "files": [d["filename"] for d in duplicate_files],
        })
    if ambiguous_matches:
        blocking_errors.append({
            "code": "ambiguous_matches",
            "message": f"{len(ambiguous_matches)} cross-directory stem match(es) are ambiguous and require manual resolution.",
            "files": [a["stem"] for a in ambiguous_matches],
        })
    if empty_files:
        blocking_errors.append({
            "code": "empty_files",
            "message": f"{len(empty_files)} input file(s) are 0 bytes.",
            "files": empty_files,
        })
    if unreadable_files:
        blocking_errors.append({
            "code": "unreadable_files",
            "message": f"{len(unreadable_files)} input file(s) could not be read.",
            "files": unreadable_files,
        })

    if unknown_timestamps:
        warnings.append({
            "code": "unknown_timestamps",
            "message": f"{len(unknown_timestamps)} matched pair(s) lack SRT/filename recording timestamps during scan (video metadata check required).",
            "files": unknown_timestamps,
        })
    if duplicate_recording_stems:
        warnings.append({
            "code": "duplicate_recording_stems",
            "message": f"{len(duplicate_recording_stems)} filename stem(s) appear across multiple subdirectories.",
            "files": [d["stem"] for d in duplicate_recording_stems],
        })
    if timestamp_conflicts:
        warnings.append({
            "code": "timestamp_conflicts",
            "message": f"{len(timestamp_conflicts)} pair(s) have conflicting filename and SRT recording timestamps.",
            "files": [c["filename"] for c in timestamp_conflicts],
        })
    if sequence_reordered:
        warnings.append({
            "code": "alphabetical_sequence_differs",
            "message": "Chronological recording order differs from alphabetical filename order; pairs were ordered by recording timestamp.",
            "files": [p.filename for p in matched_pairs],
        })

    has_errors = bool(blocking_errors)

    status = (
        "invalid"
        if has_errors
        else "requires_review"
        if (unknown_timestamps or duplicate_recording_stems or timestamp_conflicts)
        else "valid"
    )

    if status == "invalid":
        decision_reasons.extend(err["message"] for err in blocking_errors)
    elif status == "requires_review":
        decision_reasons.extend(w["message"] for w in warnings)
    else:
        decision_reasons.append(
            f"All {len(matched_pairs)} video-SRT pair(s) matched unambiguously and ordered chronologically."
        )

    ordered_sequence = [
        {
            "sequence_index": pair.pair_id,
            "pair_id": pair.pair_id,
            "filename": pair.filename,
            "video_path": pair.video_path,
            "srt_path": pair.srt_path,
            "recording_timestamp": pair.recording_timestamp,
            "timestamp_source": pair.timestamp_source,
        }
        for pair in matched_pairs
    ]

    return {
        "source_folder": str(folder),
        "scanned_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "summary": {
            "total_videos": total_videos,
            "total_srts": total_srts,
            "matched_pairs": len(matched_pairs),
            "missing_srt": len(missing_srt),
            "missing_video": len(missing_video),
            "duplicate_groups": len(duplicate_files),
            "ambiguous_matches": len(ambiguous_matches),
            "empty_files": len(empty_files),
            "unreadable_files": len(unreadable_files),
            "unknown_timestamps": len(
                unknown_timestamps
            ),
            "duplicate_recording_stems": len(duplicate_recording_stems),
            "timestamp_conflicts": len(timestamp_conflicts),
            "sequence_reordered_from_alphabetical": sequence_reordered,
            "blocking_errors_count": len(blocking_errors),
            "warnings_count": len(warnings),
            "ignored_files": len(ignored_files),
            "total_video_size_mb": round(
                sum(
                    pair.video_size_mb
                    for pair in matched_pairs
                ),
                2,
            ),
        },
        "pairs": [
            asdict(pair)
            for pair in matched_pairs
        ],
        "ordered_sequence": ordered_sequence,
        "unmatched_files": {
            "missing_srt": missing_srt,
            "missing_video": missing_video,
        },
        "issues": {
            "missing_srt": missing_srt,
            "missing_video": missing_video,
            "duplicates": duplicate_files,
            "ambiguous_matches": ambiguous_matches,
            "empty_files": empty_files,
            "unreadable_files": unreadable_files,
            "unknown_timestamps": unknown_timestamps,
            "duplicate_recording_stems": duplicate_recording_stems,
            "timestamp_conflicts": timestamp_conflicts,
            "sequence_reordered_from_alphabetical": sequence_reordered,
        },
        "blocking_errors": blocking_errors,
        "warnings": warnings,
        "decision_reasons": decision_reasons,
        "ignored_files": ignored_files,
    }


def save_input_manifest(report: dict, output_path: str | Path) -> Path:
    """Persist input scan manifest JSON atomically."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )
    return output


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Scan drone video and SRT folder"
    )

    parser.add_argument(
        "folder",
        help="Path to input data folder",
    )

    parser.add_argument(
        "--output",
        default="data/processed/input_manifest.json",
        help="Output manifest path",
    )

    args = parser.parse_args()

    report = scan_input_folder(args.folder)

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("INPUT DATA SCAN REPORT")
    print("=" * 60)

    for key, value in report["summary"].items():

        print(f"{key:25s}: {value}")

    print(f"\nStatus: {report['status']}")

    print("\nMatched pairs:")

    for pair in report["pairs"]:

        print(
            f"[{pair['pair_id']:03d}] "
            f"{pair['filename']}"
        )

    print(f"\nManifest saved: {output.resolve()}")

    if report["status"] == "invalid":
        raise SystemExit(1)
