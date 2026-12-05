"""Lightweight Phase 2A tests for input pairing, chronological ordering, and pair/session validation."""

from __future__ import annotations

from pathlib import Path

from backend.app.engines.input.folder_scanner import extract_recording_timestamp, scan_input_folder
from backend.app.engines.telemetry.srt_parser import parse_srt_file
from backend.app.engines.video.metadata import VideoMetadata
from backend.app.engines.video.session_validator import (
    validate_and_group_sessions,
    validate_video_srt_pair,
)


def _write_srt(path: Path, entries: list[tuple[int, str, str, str, float | None, float | None]]) -> None:
    blocks = []
    for idx, start_tc, end_tc, rec_ts, lat, lon in entries:
        gps_part = (
            f"[latitude: {lat:.6f}] [longitude: {lon:.6f}]"
            if lat is not None and lon is not None
            else "[iso: 100]"
        )
        blocks.append(
            f"{idx}\n"
            f"{start_tc} --> {end_tc}\n"
            f"FrameCnt: {idx}, DiffTime: 33ms\n"
            f"{rec_ts}\n"
            f"{gps_part}\n"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(blocks), encoding="utf-8")


def _meta(
    filename: str,
    path: Path,
    duration: float = 10.0,
    frames: int = 300,
    fps_str: str = "30/1",
    fps_float: float = 30.0,
    creation_time: str | None = None,
    is_readable: bool = True,
) -> VideoMetadata:
    return VideoMetadata(
        filename=filename,
        source_path=str(path.resolve()),
        file_size_bytes=1024,
        duration_seconds=duration,
        frame_count=frames,
        r_frame_rate=fps_str,
        r_frame_rate_float=fps_float,
        avg_frame_rate=fps_str,
        avg_frame_rate_float=fps_float,
        width=1920,
        height=1080,
        resolution="1920x1080",
        codec_name="h264",
        pixel_format="yuv420p",
        creation_time=creation_time,
        is_readable=is_readable,
    )


def test_pairing_spaces_special_chars_and_case_insensitive_extensions(tmp_path):
    stem_a = "Survey Flight (1) - [Pole #12] & 100%"
    stem_b = "Survey Flight (2) - [Pole #13] & 100%"
    v_a = tmp_path / f"{stem_a}.Mp4"
    s_a = tmp_path / f"{stem_a}.sRt"
    v_b = tmp_path / "Sub Folder" / f"{stem_b}.MOV"
    s_b = tmp_path / "Sub Folder" / f"{stem_b}.SRT"
    v_a.write_bytes(b"vidA")
    _write_srt(s_a, [(1, "00:00:00,000", "00:00:01,000", "2026-10-16 11:10:00.000", 19.83, 75.86)])
    v_b.parent.mkdir(parents=True, exist_ok=True)
    v_b.write_bytes(b"vidB")
    _write_srt(s_b, [(1, "00:00:00,000", "00:00:01,000", "2026-10-16 11:10:30.000", 19.83, 75.86)])

    report = scan_input_folder(str(tmp_path))
    assert report["status"] == "valid"
    assert report["summary"]["total_videos"] == 2
    assert report["summary"]["total_srts"] == 2
    assert report["summary"]["matched_pairs"] == 2
    assert report["summary"]["blocking_errors_count"] == 0
    assert report["pairs"][0]["filename"] == stem_a
    assert report["pairs"][1]["filename"] == stem_b
    assert len(report["ordered_sequence"]) == 2
    assert report["decision_reasons"]


def test_extract_recording_timestamp_formats():
    assert extract_recording_timestamp("DJI_20261016111345_0720_D") == "2026-10-16T11:13:45"
    assert extract_recording_timestamp("VID_20261016_111345") == "2026-10-16T11:13:45"
    assert extract_recording_timestamp("Flight 2026-10-16 11-13-45") == "2026-10-16T11:13:45"
    assert extract_recording_timestamp("no_ts_clip") is None


def test_missing_counterparts_and_ambiguous_duplicates(tmp_path):
    # Matched pair in dir_a
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "CLIP_01.mp4").write_bytes(b"v1")
    _write_srt(dir_a / "CLIP_01.srt", [(1, "00:00:00,000", "00:00:01,000", "2026-10-16 11:00:00.000", 19.8, 75.8)])
    # Ambiguous extra SRT with same stem in dir_b
    _write_srt(dir_b / "CLIP_01.srt", [(1, "00:00:00,000", "00:00:01,000", "2026-10-16 11:00:00.000", 19.8, 75.8)])

    # Duplicate video candidates in same directory (never selects silently)
    (tmp_path / "DUP_CLIP.mp4").write_bytes(b"va")
    (tmp_path / "DUP_CLIP.mov").write_bytes(b"vb")
    (tmp_path / "DUP_CLIP.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nok\n", encoding="utf-8")

    # Missing SRT and missing video
    (tmp_path / "ONLY_VIDEO.mp4").write_bytes(b"vonly")
    (tmp_path / "ONLY_SRT.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nok\n", encoding="utf-8")

    report = scan_input_folder(str(tmp_path))
    assert report["status"] == "invalid"
    assert report["summary"]["matched_pairs"] == 1
    assert report["summary"]["duplicate_groups"] == 1
    assert report["summary"]["ambiguous_matches"] == 1
    assert report["summary"]["missing_srt"] == 1
    assert report["summary"]["missing_video"] == 2
    assert len(report["blocking_errors"]) >= 4
    assert any("DUP_CLIP" in d["videos"][0] for d in report["issues"]["duplicates"])


def test_incorrect_filename_ordering_resolved_by_srt_and_metadata_fallback(tmp_path):
    # Alphabetically clip_a comes before clip_b, but clip_b was recorded earlier
    v_a = tmp_path / "clip_a.mp4"
    s_a = tmp_path / "clip_a.srt"
    v_b = tmp_path / "clip_b.mp4"
    s_b = tmp_path / "clip_b.srt"
    v_c = tmp_path / "clip_c.mp4"
    s_c = tmp_path / "clip_c.srt"
    for vp in (v_a, v_b, v_c):
        vp.write_bytes(b"video")

    # clip_b: earliest (11:00:00) via SRT timestamp
    _write_srt(s_b, [(1, "00:00:00,000", "00:00:09,000", "2026-10-16 11:00:00.000", 19.8300, 75.8600)])
    # clip_c: middle (11:00:12) via UTC container creation_time (05:30:12Z + 05:30 offset inferred from clip_b)
    _write_srt(s_c, [(1, "00:00:00,000", "00:00:09,000", "no_timestamp_here", 19.8301, 75.8601)])
    # clip_a: latest (11:00:25) via SRT timestamp
    _write_srt(s_a, [(1, "00:00:00,000", "00:00:09,000", "2026-10-16 11:00:25.000", 19.8302, 75.8602)])

    scan_rep = scan_input_folder(str(tmp_path))
    # Scan orders clip_b (11:00:00) -> clip_a (11:00:25) -> clip_c (unavailable at scan time)
    assert [p["filename"] for p in scan_rep["pairs"]][:2] == ["clip_b", "clip_a"]

    v_map = {
        str(v_a.resolve()): _meta("clip_a.mp4", v_a, duration=10.0, creation_time="2026-10-16T05:30:25Z"),
        str(v_b.resolve()): _meta("clip_b.mp4", v_b, duration=10.0, creation_time="2026-10-16T05:30:00Z"),
        str(v_c.resolve()): _meta("clip_c.mp4", v_c, duration=10.0, creation_time="2026-10-16T05:30:12Z"),
    }
    s_reps = {str(sp.resolve()): parse_srt_file(sp)[1] for sp in (s_a, s_b, s_c)}

    sess_rep = validate_and_group_sessions(scan_rep["pairs"], v_map, s_reps)
    assert [c["filename"] for c in sess_rep["ordered_sequence"]] == ["clip_b", "clip_c", "clip_a"]
    assert sess_rep["chronology_issues"]["incorrect_sequence"] is True
    assert sess_rep["ordered_sequence"][1]["timestamp_source"] == "container_creation_time"
    assert sess_rep["session_count"] == 1


def test_multiple_sessions_gaps_overlaps_conflicts_and_duplicates(tmp_path):
    clips = [
        ("c1", "2026-10-16 10:00:00.000", 19.8300, 75.8600, "20261016100000"),
        # Minor 4s intra-session gap (10:00:10 -> 10:00:14) -> same session, gap warning
        ("c2", "2026-10-16 10:00:14.000", 19.8301, 75.8601, "20261016100014"),
        # Minor 1.5s overlap (10:00:24 -> 10:00:22.500) -> overlap warning
        ("c3", "2026-10-16 10:00:22.500", 19.8302, 75.8602, "20261016100022"),
        # Duplicate recording of c3 (same start & duration, different filename) + filename conflict
        ("c3_dup", "2026-10-16 10:00:22.500", 19.8302, 75.8602, "20261016123000"),
        # Different date -> must form separate session
        ("c4", "2026-10-17 10:00:00.000", 19.8303, 75.8603, "20261017100000"),
    ]
    pairs = []
    v_map = {}
    s_reps = {}
    for idx, (name, srt_ts, lat, lon, fn_ts) in enumerate(clips, start=1):
        vp = tmp_path / f"{name}_{fn_ts}.mp4"
        sp = tmp_path / f"{name}_{fn_ts}.srt"
        vp.write_bytes(b"v")
        _write_srt(sp, [(1, "00:00:00,000", "00:00:09,500", srt_ts, lat, lon)])
        pairs.append({
            "pair_id": idx,
            "filename": vp.stem,
            "video_path": str(vp),
            "srt_path": str(sp),
            "recording_timestamp": extract_recording_timestamp(vp.stem),
        })
        v_map[str(vp.resolve())] = _meta(vp.name, vp, duration=10.0, frames=300)
        s_reps[str(sp.resolve())] = parse_srt_file(sp)[1]

    manifest = validate_and_group_sessions(pairs, v_map, s_reps)
    assert manifest["session_count"] >= 3  # c1+c2+c3, c3_dup split, c4 different date
    warning_gaps = [g for g in manifest["chronology_issues"]["temporal_gaps"] if g["severity"] == "warning"]
    split_gaps = [g for g in manifest["chronology_issues"]["temporal_gaps"] if g["severity"] == "session_split"]
    assert len(warning_gaps) == 1
    assert len(split_gaps) == 1
    assert len(manifest["chronology_issues"]["temporal_overlaps"]) >= 1
    assert len(manifest["chronology_issues"]["duplicate_recordings"]) == 1
    assert any(c["type"] == "filename_vs_srt" for c in manifest["chronology_issues"]["timestamp_conflicts"])
    # Ensure 2026-10-16 and 2026-10-17 clips were never merged into the same session
    for sess in manifest["sessions"]:
        dates = {c["start_timestamp"][:10] for c in sess["clips"] if c["start_timestamp"]}
        assert len(dates) <= 1


def test_srt_malformed_repeated_gps_and_non_1to1_frame_counts(tmp_path):
    # 1. Repeated GPS coordinates must all be preserved (valid hovering drone)
    srt_hover = tmp_path / "hover.srt"
    entries_1hz = [
        (i + 1, f"00:00:{i:02d},000", f"00:00:{i + 1:02d},000", f"2026-10-16 11:00:{i:02d}.000", 19.837214, 75.869283)
        for i in range(10)
    ]
    _write_srt(srt_hover, entries_1hz)
    parsed_entries, hover_rep = parse_srt_file(srt_hover)
    assert len(parsed_entries) == 10
    assert hover_rep.status == "valid"
    assert all(e.latitude == 19.837214 and e.longitude == 75.869283 for e in parsed_entries)

    # 2. 10 SRT entries for a 300-frame (30 FPS, 10s) video is valid (does not assume 1:1)
    v_hover = tmp_path / "hover.mp4"
    v_hover.write_bytes(b"v")
    v_meta = _meta("hover.mp4", v_hover, duration=10.0, frames=300, fps_str="30/1", fps_float=30.0)
    pv = validate_video_srt_pair(
        {"pair_id": 1, "filename": "hover", "video_path": str(v_hover), "srt_path": str(srt_hover)},
        v_meta,
        hover_rep,
    )
    assert pv["status"] == "valid"
    assert not pv["blocking_errors"]
    assert not pv["warnings"]
    assert any("non-1:1" in n for n in pv["notes"])

    # 3. Malformed SRT, inverted timecode, backwards recording timestamp, invalid GPS, missing telemetry
    srt_bad = tmp_path / "bad.srt"
    srt_bad.write_text(
        """1
00:00:00,000 --> 00:00:01,000
2026-10-16 11:00:05.000
[latitude: 19.830000] [longitude: 75.860000]

2
00:00:02,000 --> 00:00:01,500
2026-10-16 11:00:03.000
[latitude: 95.000000] [longitude: 200.000000]

3
00:00:01,000 --> 00:00:02,000
2026-10-16 11:00:04.000
[iso: 200]

4
NOT_A_TIMECODE
broken
""",
        encoding="utf-8",
    )
    bad_entries, bad_rep = parse_srt_file(srt_bad)
    assert len(bad_entries) == 3
    assert bad_rep.status == "requires_review"
    assert bad_rep.malformed_entries == 1
    assert len(bad_rep.inverted_timecode_entries) == 1
    assert len(bad_rep.out_of_order_timestamps) == 1
    assert len(bad_rep.out_of_order_recording_timestamps) == 1
    assert bad_rep.invalid_coordinate_count == 1
    assert bad_rep.missing_telemetry_count == 1

    # 4. Unreadable video produces blocking error in pair & session validation
    v_bad = tmp_path / "bad.mp4"
    v_bad.write_bytes(b"v")
    unreadable_meta = _meta("bad.mp4", v_bad, duration=0.0, frames=0, is_readable=False)
    sess_bad = validate_and_group_sessions(
        [{"pair_id": 1, "filename": "bad", "video_path": str(v_bad), "srt_path": str(srt_bad)}],
        {str(v_bad.resolve()): unreadable_meta},
        {str(srt_bad.resolve()): bad_rep},
    )
    assert sess_bad["status"] == "invalid"
    assert any(e["code"] == "video_unreadable" for e in sess_bad["blocking_errors"])
