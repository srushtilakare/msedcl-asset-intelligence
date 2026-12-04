"""Unit tests for DJI SRT parsing, session validation, video merging, master SRT, and sync."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from backend.app.engines.telemetry.master_srt import generate_master_srt
from backend.app.engines.telemetry.srt_parser import parse_srt_file
from backend.app.engines.telemetry.synchronizer import synchronize_session
from backend.app.engines.video.merger import merge_session_videos
from backend.app.engines.video.metadata import extract_video_metadata
from backend.app.engines.video.session_validator import validate_and_group_sessions


def _make_clip(video_path: Path, srt_path: Path, start_ts: str, lat: float, lon: float, frames: int = 15):
    fps = "30/1"
    duration = frames / 30.0
    video_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size=320x240:rate={fps}:duration={duration:.3f}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        pytest.skip(f"FFmpeg unavailable: {proc.stderr}")

    blocks = []
    for i in range(frames):
        s_ms = int(round(i * (1000.0 / 30.0)))
        e_ms = int(round((i + 1) * (1000.0 / 30.0)))
        sh, rem = divmod(s_ms, 3_600_000)
        sm, rem = divmod(rem, 60_000)
        ss, sms = divmod(rem, 1000)
        eh, rem = divmod(e_ms, 3_600_000)
        em, rem = divmod(rem, 60_000)
        es, ems = divmod(rem, 1000)
        blocks.append(
            f"{i + 1}\n"
            f"{sh:02d}:{sm:02d}:{ss:02d},{sms:03d} --> {eh:02d}:{em:02d}:{es:02d},{ems:03d}\n"
            f'<font size="28">FrameCnt: {i + 1}, DiffTime: 33ms\n'
            f"{start_ts}.{sms:03d}\n"
            f"[iso: 100] [shutter: 1/1000] [fnum: 2.8] [ev: 0] [focal_len: 47.40] "
            f"[latitude: {lat:.6f}] [longitude: {lon:.6f}] [rel_alt: 26.043 abs_alt: 466.044]</font>\n"
        )
    srt_path.write_text("\n".join(blocks), encoding="utf-8")


def test_srt_parser_multiline_validation_and_bad_cases(tmp_path):
    srt = tmp_path / "sample.SRT"
    srt.write_text(
        """1
00:00:00,000 --> 00:00:00,033
<font size="28">FrameCnt: 1, DiffTime: 33ms
2026-10-16 11:13:45.100
[iso: 125] [shutter: 1/1600]
[fnum: 2.8] [ev: 0] [focal_len: 70.00]
[latitude: 19.843293]
[longitude: 75.882954]
[rel_alt: 26.043 abs_alt: 466.044]</font>

1
00:00:02,000 --> 00:00:02,033
FrameCnt: 1, DiffTime: 33ms
2026-10-16 11:13:47.100
[latitude: 95.000000] [longitude: 200.000000]

3
00:00:01,000 --> 00:00:01,033
FrameCnt: 3, DiffTime: 33ms
2026-10-16 11:13:46.100
[iso: 125]

4
BAD_TIMECODE
broken
""",
        encoding="utf-8",
    )

    entries, report = parse_srt_file(srt, unexpected_gap_ms=500.0)
    assert len(entries) == 3
    assert report.malformed_entries == 1
    assert report.duplicate_subtitle_indices == [1]
    assert report.duplicate_frame_indices == [1]
    assert report.invalid_coordinate_count == 1
    assert report.missing_telemetry_count == 1
    assert len(report.out_of_order_timestamps) == 1
    assert len(report.unexpected_timestamp_gaps) == 1
    assert entries[0].camera_orientation is None  # Never fabricated
    assert entries[0].focal_length == 70.0
    assert entries[0].relative_altitude == 26.043
    assert entries[0].raw_text.startswith("1\n")


def test_session_grouping_merge_master_srt_and_sync(tmp_path):
    # Include spaces in directory name to verify path-with-spaces handling
    survey_dir = tmp_path / "Drone Survey Input"
    v1 = survey_dir / "DJI_20261016111345_0001_D.MP4"
    s1 = survey_dir / "DJI_20261016111345_0001_D.SRT"
    v2 = survey_dir / "DJI_20261016111346_0002_D.MP4"
    s2 = survey_dir / "DJI_20261016111346_0002_D.SRT"
    # Disconnected day/location clip should form session_002
    v3 = survey_dir / "DJI_20261017111345_0003_D.MP4"
    s3 = survey_dir / "DJI_20261017111345_0003_D.SRT"

    _make_clip(v1, s1, "2026-10-16 11:13:45", 19.837214, 75.869283, frames=15)
    _make_clip(v2, s2, "2026-10-16 11:13:46", 19.837220, 75.869290, frames=15)
    _make_clip(v3, s3, "2026-10-17 11:13:45", 20.100000, 76.100000, frames=10)

    pairs = [
        {"pair_id": 1, "filename": v1.stem, "video_path": str(v1), "srt_path": str(s1), "recording_timestamp": "2026-10-16T11:13:45"},
        {"pair_id": 2, "filename": v2.stem, "video_path": str(v2), "srt_path": str(s2), "recording_timestamp": "2026-10-16T11:13:46"},
        {"pair_id": 3, "filename": v3.stem, "video_path": str(v3), "srt_path": str(s3), "recording_timestamp": "2026-10-17T11:13:45"},
    ]
    v_map = {str(p.resolve()): extract_video_metadata(p) for p in (v1, v2, v3)}
    s_entries = {}
    s_reports = {}
    for sp in (s1, s2, s3):
        ent, rep = parse_srt_file(sp)
        s_entries[str(sp.resolve())] = ent
        s_reports[str(sp.resolve())] = rep

    manifest = validate_and_group_sessions(pairs, v_map, s_reports)
    assert manifest["session_count"] == 2
    sess1 = manifest["sessions"][0]
    assert len(sess1["clips"]) == 2

    out_sess1 = tmp_path / "processed" / "session_001"
    merge_rep = merge_session_videos(sess1, v_map, out_sess1)
    assert Path(merge_rep["merged_video_path"]).is_file()
    assert merge_rep["reencoded"] is False

    srt_rep = generate_master_srt(sess1, s_entries, merge_rep, out_sess1)
    assert srt_rep["total_entries"] == 30
    assert Path(srt_rep["master_srt_path"]).is_file()

    # Check clip 2 offset is >= clip 1 duration (500ms)
    tele_lines = [
        json.loads(line)
        for line in Path(srt_rep["master_telemetry_path"]).read_text(encoding="utf-8").splitlines()
    ]
    assert tele_lines[0]["global_subtitle_index"] == 1
    assert tele_lines[15]["global_subtitle_index"] == 16
    assert tele_lines[15]["global_start_ms"] >= 490.0
    assert tele_lines[15]["source_srt"] == str(s2.resolve())

    sync_rep = synchronize_session(
        sess1,
        v_map,
        merge_rep,
        srt_rep["master_telemetry_path"],
        out_sess1,
    )
    assert sync_rep["total_video_frames"] == 30
    assert sync_rep["matched_frames"] == 30
    assert sync_rep["unmatched_frames"] == 0
    mapping_lines = [
        json.loads(line)
        for line in Path(sync_rep["frame_mapping_path"]).read_text(encoding="utf-8").splitlines()
    ]
    assert mapping_lines[0]["global_frame_index"] == 0
    assert mapping_lines[15]["source_clip_index"] == 2
    assert mapping_lines[15]["source_frame_index"] == 0
    assert mapping_lines[15]["interpolated"] is False
