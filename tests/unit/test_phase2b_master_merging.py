"""Focused Phase 2B tests for master video merging, master SRT generation, and boundary verification."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from backend.app.engines.telemetry.master_srt import generate_master_srt
from backend.app.engines.telemetry.srt_parser import parse_srt_file
from backend.app.engines.video.merger import VideoMergeError, merge_session_videos
from backend.app.engines.video.metadata import VideoMetadata, extract_video_metadata
from backend.app.engines.video.session_validator import validate_and_group_sessions


def _make_synthetic_clip(
    video_path: Path,
    fps: str,
    duration_sec: float,
    size: str = "320x240",
) -> None:
    video_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size={size}:rate={fps}:duration={duration_sec:.4f}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        pytest.skip(f"FFmpeg unavailable for synthetic video generation: {proc.stderr}")


def _write_srt_blocks(srt_path: Path, blocks: list[str]) -> None:
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path.write_text("\n".join(blocks), encoding="utf-8")


def test_real_ffmpeg_three_clips_fractional_fps_spaces_boundaries_and_logical_consistency(tmp_path):
    # Paths with spaces and special characters
    in_dir = tmp_path / "Drone Survey (Batch #1) & Clips"
    clips_spec = [
        ("DJI_20261016110000_0001_D (part 1)", 0.4004, "2026-10-16 11:00:00", 19.8432937, 75.8829541),
        ("DJI_20261016110005_0002_D (part 2)", 0.6006, "2026-10-16 11:00:05", 19.8432937, 75.8829541),  # repeated GPS + 4.6s gap
        ("DJI_20261016110006_0003_D (part 3)", 0.3003, "2026-10-16 11:00:06", 19.8434001, 75.8830102),
    ]

    pairs = []
    v_map = {}
    s_entries = {}
    s_reports = {}
    orig_sizes = {}

    for idx, (stem, dur, rec_base, lat, lon) in enumerate(clips_spec, start=1):
        vp = in_dir / f"{stem}.MP4"
        sp = in_dir / f"{stem}.SRT"
        _make_synthetic_clip(vp, fps="30000/1001", duration_sec=dur)
        orig_sizes[str(vp)] = vp.stat().st_size

        meta = extract_video_metadata(vp)
        assert meta.r_frame_rate == "30000/1001"
        v_map[str(vp.resolve())] = meta

        # Build 1-to-1 or slightly sparser SRT entries preserving precision, orientation & repeated GPS
        n_ent = max(3, (meta.frame_count or 6) // 2)
        blocks = []
        step_ms = int(round((meta.duration_seconds or dur) * 1000.0 / n_ent))
        for j in range(n_ent):
            s_ms = j * step_ms
            e_ms = (j + 1) * step_ms
            blocks.append(
                f"{j + 1}\n"
                f"00:00:00,{s_ms:03d} --> 00:00:00,{e_ms:03d}\n"
                f"FrameCnt: {j + 1}, DiffTime: {step_ms}ms\n"
                f"{rec_base}.{s_ms:03d}\n"
                f"[iso: 200] [shutter: 1/1000] [fnum: 2.8] [ev: 0] [focal_len: 47.4] "
                f"[gb_yaw: -15.5] [gb_pitch: -89.2] [gb_roll: 0.1] "
                f"[latitude: {lat}] [longitude: {lon}] [rel_alt: 26.125 abs_alt: 466.875]\n"
            )
        _write_srt_blocks(sp, blocks)
        ent, rep = parse_srt_file(sp)
        s_entries[str(sp.resolve())] = ent
        s_reports[str(sp.resolve())] = rep

        pairs.append(
            {
                "pair_id": idx,
                "filename": stem,
                "video_path": str(vp),
                "srt_path": str(sp),
                "recording_timestamp": rec_base.replace(" ", "T"),
            }
        )

    sess_manifest = validate_and_group_sessions(pairs, v_map, s_reports)
    assert sess_manifest["session_count"] == 1
    sess = sess_manifest["sessions"][0]

    # 1. Logical merge
    logical_dir = tmp_path / "out_logical"
    logical_rep = merge_session_videos(sess, v_map, logical_dir, logical_merge_only=True)
    assert logical_rep["merge_method"] == "logical_timeline"
    assert logical_rep["verification_status"] == "verified"
    assert len(logical_rep["boundary_validations"]) == 2
    assert all(b["checks_passed"] for b in logical_rep["boundary_validations"])
    # Clip 1 -> Clip 2 real-world gap (~4.6s) is visible in boundary validation even though playback offset is continuous
    assert logical_rep["boundary_validations"][0]["recording_continuity"] == "gap"
    assert logical_rep["boundary_validations"][0]["master_timeline_offset_gap_ms"] == 0.0

    # 2. Physical FFmpeg stream-copy merge
    phys_dir = tmp_path / "out_physical"
    phys_rep = merge_session_videos(sess, v_map, phys_dir, logical_merge_only=False, verify_packets=True)
    assert phys_rep["merge_method"] == "stream_copy"
    assert phys_rep["reencoded"] is False
    assert Path(phys_rep["merged_video_path"]).is_file()
    assert phys_rep["packet_verification"]["checked"] is True
    assert phys_rep["output_frame_count"] == phys_rep["expected_total_frames"]
    assert abs(phys_rep["output_duration_ms"] - phys_rep["expected_total_duration_ms"]) < 100.0
    assert phys_rep["verification_status"] == "verified"

    # Physical & logical clip offsets must match exactly
    assert phys_rep["clip_offsets"] == logical_rep["clip_offsets"]

    # Source files untouched
    for vp_str, sz in orig_sizes.items():
        assert Path(vp_str).stat().st_size == sz

    # 3. Master SRT generation & provenance checks
    srt_rep = generate_master_srt(sess, s_entries, phys_rep, phys_dir, srt_reports_map=s_reports)
    assert srt_rep["status"] == "completed"
    assert srt_rep["repeated_gps_entries_preserved"] >= 1
    assert len(srt_rep["boundary_validations"]) == 2
    assert all(b["checks_passed"] for b in srt_rep["boundary_validations"])
    assert srt_rep["boundary_validations"][0]["recording_continuity"] == "gap"

    tele = [
        json.loads(line)
        for line in Path(srt_rep["master_telemetry_path"]).read_text(encoding="utf-8").splitlines()
    ]
    assert [r["global_subtitle_index"] for r in tele] == list(range(1, len(tele) + 1))

    # Check clip 2 first entry preserves exact 7-decimal lat/lon, orientation, original timestamp, and offset
    clip2_rows = [r for r in tele if r["source_clip_index"] == 2]
    assert clip2_rows[0]["latitude"] == 19.8432937
    assert clip2_rows[0]["longitude"] == 75.8829541
    assert clip2_rows[0]["camera_orientation"]["gimbal_yaw"] == -15.5
    assert clip2_rows[0]["original_recording_timestamp"].startswith("2026-10-16T11:00:05")
    assert clip2_rows[0]["global_start_ms"] == round(phys_rep["clip_offsets"][1]["start_offset_ms"], 3)
    assert clip2_rows[0]["recording_gap_from_previous_clip_ms"] is not None
    assert clip2_rows[0]["recording_gap_from_previous_clip_ms"] > 3000.0


def test_non_1to1_srt_missing_malformed_and_multiple_sessions(tmp_path):
    # Create two clips on different dates -> 2 separate sessions
    v1 = tmp_path / "day1.mp4"
    s1 = tmp_path / "day1.srt"
    v2 = tmp_path / "day2.mp4"
    s2 = tmp_path / "day2.srt"
    v1.write_bytes(b"v1")
    v2.write_bytes(b"v2")

    # 1 Hz SRT (3 entries for a 3-second, 90-frame 30fps video) WITHOUT FrameCnt, plus 1 malformed block & 1 missing GPS
    _write_srt_blocks(
        s1,
        [
            "1\n00:00:00,000 --> 00:00:01,000\n2026-10-16 10:00:00.000\n[latitude: 19.8300001] [longitude: 75.8600001]\n",
            "2\n00:00:01,000 --> 00:00:02,000\n2026-10-16 10:00:01.000\n[iso: 100]\n",
            "3\n00:00:02,000 --> 00:00:03,000\n2026-10-16 10:00:02.000\n[latitude: 19.8300001] [longitude: 75.8600001]\n",
            "4\nBAD_TIMECODE\nbroken\n",
        ],
    )
    _write_srt_blocks(
        s2,
        [
            "1\n00:00:00,000 --> 00:00:02,000\n2026-10-17 09:00:00.000\n[latitude: 20.100000] [longitude: 76.100000]\n",
        ],
    )

    v_map = {
        str(v1.resolve()): VideoMetadata("day1.mp4", str(v1.resolve()), 1024, duration_seconds=3.0, frame_count=90, r_frame_rate="30/1", r_frame_rate_float=30.0),
        str(v2.resolve()): VideoMetadata("day2.mp4", str(v2.resolve()), 1024, duration_seconds=2.0, frame_count=60, r_frame_rate="30/1", r_frame_rate_float=30.0),
    }
    e1, r1 = parse_srt_file(s1)
    e2, r2 = parse_srt_file(s2)
    s_entries = {str(s1.resolve()): e1, str(s2.resolve()): e2}
    s_reports = {str(s1.resolve()): r1, str(s2.resolve()): r2}

    pairs = [
        {"pair_id": 1, "filename": "day1", "video_path": str(v1), "srt_path": str(s1)},
        {"pair_id": 2, "filename": "day2", "video_path": str(v2), "srt_path": str(s2)},
    ]
    sess_manifest = validate_and_group_sessions(pairs, v_map, s_reports)
    assert sess_manifest["session_count"] == 2

    m1 = merge_session_videos(sess_manifest["sessions"][0], v_map, tmp_path / "out_s1", logical_merge_only=True)
    m2 = merge_session_videos(sess_manifest["sessions"][1], v_map, tmp_path / "out_s2", logical_merge_only=True)

    srt1 = generate_master_srt(sess_manifest["sessions"][0], s_entries, m1, tmp_path / "out_s1", srt_reports_map=s_reports)
    srt2 = generate_master_srt(sess_manifest["sessions"][1], s_entries, m2, tmp_path / "out_s2", srt_reports_map=s_reports)

    assert srt1["total_entries"] == 3
    assert srt1["missing_gps_entries"] == 1
    assert srt1["malformed_entries_in_sources"] == 1
    assert srt1["repeated_gps_entries_preserved"] == 1
    assert srt2["total_entries"] == 1

    rows1 = [
        json.loads(line)
        for line in Path(srt1["master_telemetry_path"]).read_text(encoding="utf-8").splitlines()
    ]
    # Non-1:1 SRT without FrameCnt must not fabricate 1:1 frame indices; missing GPS stays None (never interpolated)
    assert rows1[1]["frame_reference_source"] == "subtitle_playback_time"
    assert rows1[1]["global_frame_index"] is None
    assert rows1[1]["latitude"] is None and rows1[1]["longitude"] is None


def test_blocking_error_and_discrepancy_detection(monkeypatch, tmp_path):
    v1 = tmp_path / "c1.mp4"
    s1 = tmp_path / "c1.srt"
    v2 = tmp_path / "c2.mp4"
    s2 = tmp_path / "c2.srt"
    for p in (v1, v2):
        p.write_bytes(b"video_bytes")
    s1.write_text("1\n", encoding="utf-8")
    s2.write_text("1\n", encoding="utf-8")

    v_map = {
        str(v1.resolve()): VideoMetadata("c1.mp4", str(v1.resolve()), 100, duration_seconds=5.0, frame_count=150, r_frame_rate="30/1", r_frame_rate_float=30.0),
        str(v2.resolve()): VideoMetadata("c2.mp4", str(v2.resolve()), 100, duration_seconds=5.0, frame_count=150, r_frame_rate="30/1", r_frame_rate_float=30.0),
    }

    # 1. Blocking session validation errors must prevent merging
    invalid_sess = {
        "session_id": "session_invalid",
        "status": "invalid",
        "blocking_errors": [{"code": "video_unreadable", "message": "Corrupt video"}],
        "clips": [{"clip_index": 1, "video_path": str(v1), "srt_path": str(s1)}],
    }
    with pytest.raises(VideoMergeError, match="blocking validation errors"):
        merge_session_videos(invalid_sess, v_map, tmp_path / "blocked")

    # 2. Post-merge FFprobe frame-drop & duration discrepancy detection (never trusts exit code alone)
    valid_sess = {
        "session_id": "session_001",
        "status": "valid",
        "stream_copy_compatible": True,
        "clips": [
            {"clip_index": 1, "filename": "c1.mp4", "video_path": str(v1), "srt_path": str(s1)},
            {"clip_index": 2, "filename": "c2.mp4", "video_path": str(v2), "srt_path": str(s2)},
        ],
    }

    class _FakeProc:
        returncode = 0
        stderr = ""
        stdout = ""

    def _fake_run(cmd):
        out_file = Path(cmd[-1])
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(b"merged_fake")
        return _FakeProc()

    monkeypatch.setattr("backend.app.engines.video.merger._run_ffmpeg", _fake_run)
    # Return FFprobe metadata showing 30 dropped frames and 1000ms shorter duration (9.0s vs 10.0s)
    monkeypatch.setattr(
        "backend.app.engines.video.merger.extract_video_metadata",
        lambda path, ffprobe_path=None: VideoMetadata(
            filename=Path(path).name,
            source_path=str(path),
            file_size_bytes=11,
            duration_seconds=9.0,
            frame_count=270,
            r_frame_rate="30/1",
            r_frame_rate_float=30.0,
        ),
    )

    rep = merge_session_videos(valid_sess, v_map, tmp_path / "disc_out", verify_packets=False)
    assert rep["verification_status"] == "verified_with_warnings"
    codes = {d["code"] for d in rep["discrepancies"]}
    assert "duration_discrepancy" in codes
    assert "frame_drop_detected" in codes
