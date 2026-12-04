
import json
import argparse
import re

from pathlib import Path
from datetime import datetime, timezone
from dataclasses import dataclass, asdict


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


def extract_recording_timestamp(filename: str):

    match = re.search(
        r"(?<!\d)(\d{14})(?!\d)",
        filename,
    )

    if not match:
        return None

    try:
        timestamp = datetime.strptime(
            match.group(1),
            "%Y%m%d%H%M%S",
        )

        return timestamp.isoformat()

    except ValueError:
        return None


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

            duplicate_files.append({
                "directory": key[0],
                "filename": key[1],
                "videos": [str(p) for p in video_files],
                "srts": [str(p) for p in srt_files],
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
                recording_timestamp=(
                    extract_recording_timestamp(
                        video.stem
                    )
                ),
            )
        )

    # Detect potential ambiguous cross-directory stem matches (never auto-paired)
    missing_srt_by_stem: dict[str, list[str]] = {}
    for vp in missing_srt:
        missing_srt_by_stem.setdefault(Path(vp).stem.casefold(), []).append(vp)
    missing_video_by_stem: dict[str, list[str]] = {}
    for sp in missing_video:
        missing_video_by_stem.setdefault(Path(sp).stem.casefold(), []).append(sp)

    for stem in sorted(set(missing_srt_by_stem) & set(missing_video_by_stem)):
        ambiguous_matches.append({
            "stem": stem,
            "reason": "Video and SRT share filename stem across different directories; manual confirmation required.",
            "videos": missing_srt_by_stem[stem],
            "srts": missing_video_by_stem[stem],
        })

    # Chronological ordering using DJI filenames
    matched_pairs.sort(
        key=lambda pair: (
            pair.recording_timestamp is None,
            pair.recording_timestamp or "",
            pair.filename.casefold(),
            pair.video_path,
        )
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

    has_errors = bool(
        missing_srt
        or missing_video
        or duplicate_files
        or empty_files
        or unreadable_files
        or ambiguous_matches
        or not matched_pairs
    )

    status = (
        "invalid"
        if has_errors
        else "requires_review"
        if unknown_timestamps
        else "valid"
    )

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
        "issues": {
            "missing_srt": missing_srt,
            "missing_video": missing_video,
            "duplicates": duplicate_files,
            "ambiguous_matches": ambiguous_matches,
            "empty_files": empty_files,
            "unreadable_files": unreadable_files,
            "unknown_timestamps": unknown_timestamps,
        },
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
