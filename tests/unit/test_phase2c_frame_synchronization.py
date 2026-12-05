"""Focused Phase 2C tests for frame-to-telemetry synchronization, sampling, and boundary verification."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from backend.app.engines.telemetry.master_srt import generate_master_srt
from backend.app.engines.telemetry.srt_parser import parse_srt_file
from backend.app.engines.telemetry.synchronizer import synchronize_session
from backend.app.engines.video.frame_processor import iter_session_frames
from backend.app.engines.video.merger import merge_session_videos
from backend.app.engines.video.metadata import VideoMetadata, extract_video_metadata
from backend.app.engines.video.session_validator import validate_and_group_sessions


def _make_clip(video_path: Path, fps: str, duration_sec: float) -> None:
    video_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size=160x120:rate={fps}:duration={duration_sec:.4f}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        pytest.skip(f"FFmpeg unavailable: {proc.stderr}")


def _meta(path: Path, duration: float, frames: int, fps_str: str, fps_float: float, is_vfr: bool = False) -> VideoMetadata:
    return VideoMetadata(
        filename=path.name,
        source_path=str(path.resolve()),
        file_size_bytes=1024,
        duration_seconds=duration,
        frame_count=frames,
        r_frame_rate=fps_str,
        r_frame_rate_float=fps_float,
        avg_frame_rate=fps_str,
        avg_frame_rate_float=fps_float,
        width=160,
        height=120,
        resolution="160x120",
        codec_name="h264",
        pixel_format="yuv420p",
        is_vfr=is_vfr,
    )


def test_exact_frame_cnt_vs_inconsistent_frame_cnt_and_error_stats(monkeypatch, tmp_path):
    v1 = tmp_path / "clip1.mp4"
    s1 = tmp_path / "clip1.srt"
    v1.write_bytes(b"v1")

    # 1. Valid & consistent FrameCnt + independent packet PTS offset by +12ms
    s1.write_text(
        """1
00:00:00,000 --> 00:00:00,033
FrameCnt: 1
2026-10-16 11:00:00.000
[iso: 100] [shutter: 1/1000] [fnum: 2.8] [ev: 0] [focal_len: 47.4] [latitude: 19.830001] [longitude: 75.860001] [rel_alt: 25.0 abs_alt: 465.0]

2
00:00:00,033 --> 00:00:00,066
FrameCnt: 2
2026-10-16 11:00:00.033
[latitude: 19.830001] [longitude: 75.860001]

3
00:00:00,066 --> 00:00:00,100
FrameCnt: 3
2026-10-16 11:00:00.066
[latitude: 19.830003] [longitude: 75.860003]
""",
        encoding="utf-8",
    )
    v_map = {str(v1.resolve()): _meta(v1, 0.1, 3, "30/1", 30.0)}
    ent, rep = parse_srt_file(s1)
    sess = {
        "session_id": "session_001",
        "clips": [{"clip_index": 1, "filename": "clip1.mp4", "video_path": str(v1), "srt_path": str(s1)}],
    }
    merge_rep = merge_session_videos(sess, v_map, tmp_path / "out1", logical_merge_only=True)
    srt_rep = generate_master_srt(sess, {str(s1.resolve()): ent}, merge_rep, tmp_path / "out1", srt_reports_map={str(s1.resolve()): rep})

    # Mock packet PTS with non-zero initial PTS (1000ms) and +12ms offset relative to SRT start
    monkeypatch.setattr(
        "backend.app.engines.telemetry.synchronizer.extract_frame_timestamps",
        lambda *a, **kw: [
            {"frame_index": 0, "pts_time": 1.000, "pts_ms": 1000.0, "duration_time": 0.033},
            {"frame_index": 1, "pts_time": 1.045, "pts_ms": 1045.0, "duration_time": 0.033},
            {"frame_index": 2, "pts_time": 1.078, "pts_ms": 1078.0, "duration_time": 0.033},
        ],
    )

    sync_rep = synchronize_session(sess, v_map, merge_rep, srt_rep["master_telemetry_path"], tmp_path / "out1")
    assert sync_rep["verification_status"] == "verified"
    assert sync_rep["exact_frame_reference_matches"] == 3
    assert sync_rep["index_conventions"]["global_frame_index"] == "0-based"
    assert sync_rep["index_conventions"]["source_subtitle_index"] == "1-based"
    assert sync_rep["per_clip_statistics"][0]["initial_pts_ms"] == 1000.0
    # Independent PTS vs SRT error must be measurable and non-zero (0ms, 12ms, 12ms -> mean 8.0ms)
    assert sync_rep["mean_sync_error_ms"] == 8.0
    assert sync_rep["median_sync_error_ms"] == 12.0
    assert sync_rep["max_sync_error_ms"] == 12.0

    rows = [json.loads(l) for l in Path(sync_rep["frame_mapping_path"]).read_text(encoding="utf-8").splitlines()]
    assert rows[0]["session_id"] == "session_001"
    assert rows[0]["raw_pts_ms"] == 1000.0
    assert rows[0]["source_pts_ms"] == 0.0
    assert rows[0]["iso"] == 100 and rows[0]["shutter_speed"] == "1/1000"
    assert rows[1]["latitude"] == 19.830001  # repeated GPS preserved

    # 2. Inconsistent FrameCnt (FrameCnt=2 has timestamp 5.0s) must fall back to timestamp matching & flag requires_review
    s_bad_fc = tmp_path / "clip1_badfc.srt"
    s_bad_fc.write_text(
        """1
00:00:00,000 --> 00:00:00,033
FrameCnt: 1
2026-10-16 11:00:00.000
[latitude: 19.830001] [longitude: 75.860001]

2
00:00:05,000 --> 00:00:05,033
FrameCnt: 2
2026-10-16 11:00:05.000
[latitude: 19.830002] [longitude: 75.860002]
""",
        encoding="utf-8",
    )
    ent2, rep2 = parse_srt_file(s_bad_fc)
    sess2 = {"session_id": "session_001", "clips": [{"clip_index": 1, "filename": "clip1.mp4", "video_path": str(v1), "srt_path": str(s_bad_fc)}]}
    merge_rep2 = merge_session_videos(sess2, v_map, tmp_path / "out2", logical_merge_only=True)
    srt_rep2 = generate_master_srt(sess2, {str(s_bad_fc.resolve()): ent2}, merge_rep2, tmp_path / "out2", srt_reports_map={str(s_bad_fc.resolve()): rep2})
    sync_rep2 = synchronize_session(
        sess2,
        v_map,
        merge_rep2,
        srt_rep2["master_telemetry_path"],
        tmp_path / "out2",
        sync_tolerance_ms=10.0,
    )
    assert sync_rep2["per_clip_statistics"][0]["frame_cnt_validation_status"] == "timestamp_inconsistent_frame_cnt_fallback_to_timestamp"
    assert sync_rep2["verification_status"] == "requires_review"
    assert sync_rep2["unmatched_frames"] == 2  # frames at 45ms and 78ms exceed 10ms tolerance to entry #1 and don't match 5000ms entry


def test_non_1to1_vfr_ambiguous_missing_gps_cross_session_and_fallback(monkeypatch, tmp_path):
    v1 = tmp_path / "vfr_clip.mp4"
    s1 = tmp_path / "vfr_clip.srt"
    v1.write_bytes(b"vfr")

    # Non-1:1 SRT without FrameCnt, overlapping ambiguous intervals, and 1 entry missing GPS
    s1.write_text(
        """1
00:00:00,000 --> 00:00:00,400
2026-10-16 11:00:00.000
[latitude: 19.830001] [longitude: 75.860001]

2
00:00:00,200 --> 00:00:00,600
2026-10-16 11:00:00.200
[latitude: 19.830002] [longitude: 75.860002]

3
00:00:00,650 --> 00:00:00,900
2026-10-16 11:00:00.650
[iso: 100]
""",
        encoding="utf-8",
    )
    v_map = {str(v1.resolve()): _meta(v1, 1.0, 4, "30000/1001", 29.97, is_vfr=True)}
    ent, rep = parse_srt_file(s1)
    sess = {"session_id": "session_001", "clips": [{"clip_index": 1, "filename": "vfr_clip.mp4", "video_path": str(v1), "srt_path": str(s1)}]}
    m_rep = merge_session_videos(sess, v_map, tmp_path / "out_vfr", logical_merge_only=True)
    srt_rep = generate_master_srt(sess, {str(s1.resolve()): ent}, m_rep, tmp_path / "out_vfr")

    # Inject a foreign-session line into master_telemetry.jsonl to prove cross-session isolation
    with Path(srt_rep["master_telemetry_path"]).open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "session_id": "session_999",
                    "global_subtitle_index": 999,
                    "global_start_ms": 250.0,
                    "global_end_ms": 300.0,
                    "source_clip_index": 1,
                    "latitude": 21.0,
                    "longitude": 77.0,
                }
            )
            + "\n"
        )

    # Variable frame timing packets: frame 0 @ 0ms, frame 1 @ 250ms (ambiguous: inside both #1 and #2), frame 2 @ 700ms (missing GPS), frame 3 @ 990ms (unmatched > 50ms)
    monkeypatch.setattr(
        "backend.app.engines.telemetry.synchronizer.extract_frame_timestamps",
        lambda *a, **kw: [
            {"frame_index": 0, "pts_time": 0.00, "pts_ms": 0.0, "duration_time": 0.25},
            {"frame_index": 1, "pts_time": 0.25, "pts_ms": 250.0, "duration_time": 0.45},
            {"frame_index": 2, "pts_time": 0.70, "pts_ms": 700.0, "duration_time": 0.29},
            {"frame_index": 3, "pts_time": 0.99, "pts_ms": 990.0, "duration_time": 0.01},
        ],
    )
    sync_rep = synchronize_session(sess, v_map, m_rep, srt_rep["master_telemetry_path"], tmp_path / "out_vfr", sync_tolerance_ms=50.0)
    assert sync_rep["total_srt_entries"] == 3  # session_999 excluded
    assert sync_rep["ambiguous_matches"] == 1
    assert sync_rep["missing_coordinate_frames"] == 1
    assert sync_rep["unmatched_frames"] == 1
    assert sync_rep["verification_status"] == "requires_review"
    assert sync_rep["synchronization_verified"] is False
    assert any("other recording sessions" in w for w in sync_rep["warnings"])

    rows = [json.loads(l) for l in Path(sync_rep["frame_mapping_path"]).read_text(encoding="utf-8").splitlines()]
    assert rows[1]["ambiguous_match"] is True
    assert rows[2]["telemetry_match_status"] == "missing_coordinates" and rows[2]["latitude"] is None
    assert rows[3]["telemetry_match_status"] == "unmatched"

    # When probe_packets=False on valid 1:1 GPS clip, status must be "estimated", never "verified"
    s_clean = tmp_path / "clean.srt"
    s_clean.write_text(
        "\n".join(
            f"{i + 1}\n00:00:00,{i * 250:03d} --> 00:00:00,{(i + 1) * 250 - 10:03d}\n[latitude: 19.83] [longitude: 75.86]\n"
            for i in range(4)
        ),
        encoding="utf-8",
    )
    v_clean = tmp_path / "clean.mp4"
    v_clean.write_bytes(b"clean")
    vc_map = {str(v_clean.resolve()): _meta(v_clean, 1.0, 4, "4/1", 4.0, is_vfr=True)}
    ec, rc = parse_srt_file(s_clean)
    sc = {"session_id": "session_001", "clips": [{"clip_index": 1, "filename": "clean.mp4", "video_path": str(v_clean), "srt_path": str(s_clean)}]}
    mc = merge_session_videos(sc, vc_map, tmp_path / "out_est", logical_merge_only=True)
    srtc = generate_master_srt(sc, {str(s_clean.resolve()): ec}, mc, tmp_path / "out_est")
    sync_est = synchronize_session(sc, vc_map, mc, srtc["master_telemetry_path"], tmp_path / "out_est", probe_packets=False)
    assert sync_est["verification_status"] == "estimated"
    assert sync_est["synchronization_verified"] is False
    assert sync_est["fallback_matches"] == 4
    assert sync_est["limitations"]


def test_boundary_overlap_classification_and_no_silent_250ms_clamping(tmp_path):
    v1 = tmp_path / "c1.mp4"
    s1 = tmp_path / "c1.srt"
    v2 = tmp_path / "c2.mp4"
    s2 = tmp_path / "c2.srt"
    v1.write_bytes(b"v1")
    v2.write_bytes(b"v2")
    # Clip 1 duration is 1.0s (1000ms), but SRT entry #1 ends at 1180ms (180ms subtitle overflow — must NOT be silently clamped!)
    s1.write_text("1\n00:00:00,000 --> 00:00:01,180\n2026-10-16 11:00:00.000\n[latitude: 19.83] [longitude: 75.86]\n", encoding="utf-8")
    s2.write_text("1\n00:00:00,000 --> 00:00:01,000\n2026-10-16 11:00:01.000\n[latitude: 19.84] [longitude: 75.87]\n", encoding="utf-8")

    v_map = {
        str(v1.resolve()): _meta(v1, 1.0, 30, "30/1", 30.0),
        str(v2.resolve()): _meta(v2, 1.0, 30, "30/1", 30.0),
    }
    e1, _ = parse_srt_file(s1)
    e2, _ = parse_srt_file(s2)
    sess = {
        "session_id": "session_001",
        "clips": [
            {"clip_index": 1, "filename": "c1.mp4", "video_path": str(v1), "srt_path": str(s1)},
            {"clip_index": 2, "filename": "c2.mp4", "video_path": str(v2), "srt_path": str(s2)},
        ],
    }
    m_rep = merge_session_videos(sess, v_map, tmp_path / "out_ov", logical_merge_only=True)
    srt_rep = generate_master_srt(sess, {str(s1.resolve()): e1, str(s2.resolve()): e2}, m_rep, tmp_path / "out_ov")
    assert len(srt_rep["boundary_adjustments"]) == 1
    adj = srt_rep["boundary_adjustments"][0]
    assert adj["classification"] == "subtitle_duration_overflow"
    assert adj["clamped"] is False
    assert srt_rep["boundary_validations"][0]["playback_overlap_detected"] is True


def test_real_ffmpeg_physical_vs_logical_equivalence_and_sampled_frame_integrity(tmp_path):
    # Two clips with DIFFERENT frame rates (30000/1001 and 25/1) + real FFmpeg stream-copy on matching FPS pair
    c1 = tmp_path / "clip_01.mp4"
    s1 = tmp_path / "clip_01.srt"
    c2 = tmp_path / "clip_02.mp4"
    s2 = tmp_path / "clip_02.srt"
    _make_clip(c1, fps="60000/1001", duration_sec=0.35)
    _make_clip(c2, fps="60000/1001", duration_sec=0.35)

    m1 = extract_video_metadata(c1)
    m2 = extract_video_metadata(c2)
    v_map = {str(c1.resolve()): m1, str(c2.resolve()): m2}

    for sp, n_frames, ts_base, lat in (
        (s1, m1.frame_count or 10, "2026-10-16 11:00:00", 19.8300),
        (s2, m2.frame_count or 10, "2026-10-16 11:00:01", 19.8310),
    ):
        blocks = []
        for i in range(n_frames):
            s_ms = int(round(i * (1000.0 / 59.94)))
            e_ms = int(round((i + 1) * (1000.0 / 59.94)))
            blocks.append(
                f"{i + 1}\n00:00:00,{s_ms:03d} --> 00:00:00,{e_ms:03d}\n"
                f"FrameCnt: {i + 1}\n{ts_base}.{s_ms:03d}\n"
                f"[latitude: {lat:.6f}] [longitude: 75.860000]\n"
            )
        sp.write_text("\n".join(blocks), encoding="utf-8")

    e1, r1 = parse_srt_file(s1)
    e2, r2 = parse_srt_file(s2)
    s_entries = {str(s1.resolve()): e1, str(s2.resolve()): e2}
    s_reports = {str(s1.resolve()): r1, str(s2.resolve()): r2}

    pairs = [
        {"pair_id": 1, "filename": "clip_01", "video_path": str(c1), "srt_path": str(s1)},
        {"pair_id": 2, "filename": "clip_02", "video_path": str(c2), "srt_path": str(s2)},
    ]
    sess_man = validate_and_group_sessions(pairs, v_map, s_reports)
    sess = sess_man["sessions"][0]

    out_phys = tmp_path / "phys"
    out_log = tmp_path / "log"
    mp = merge_session_videos(sess, v_map, out_phys, logical_merge_only=False, verify_packets=True)
    ml = merge_session_videos(sess, v_map, out_log, logical_merge_only=True)
    sp_rep = generate_master_srt(sess, s_entries, mp, out_phys, srt_reports_map=s_reports)
    sl_rep = generate_master_srt(sess, s_entries, ml, out_log, srt_reports_map=s_reports)

    sync_phys = synchronize_session(sess, v_map, mp, sp_rep["master_telemetry_path"], out_phys, probe_packets=True)
    sync_log = synchronize_session(sess, v_map, ml, sl_rep["master_telemetry_path"], out_log, probe_packets=True)

    assert sync_phys["verification_status"] == "verified"
    assert sync_phys["physical_vs_logical_verification"]["equivalent_mapping_guaranteed"] is True
    assert sync_phys["seam_boundary_checks"][0]["global_frame_index_contiguous"] is True
    assert sync_phys["seam_boundary_checks"][0]["next_source_frame_reset_to_zero"] is True

    rows_p = [json.loads(l) for l in Path(sync_phys["frame_mapping_path"]).read_text(encoding="utf-8").splitlines()]
    rows_l = [json.loads(l) for l in Path(sync_log["frame_mapping_path"]).read_text(encoding="utf-8").splitlines()]
    assert len(rows_p) == len(rows_l)
    for rp, rl in zip(rows_p, rows_l):
        assert rp["global_frame_index"] == rl["global_frame_index"]
        assert rp["source_frame_index"] == rl["source_frame_index"]
        assert rp["source_clip_index"] == rl["source_clip_index"]
        assert rp["global_subtitle_index"] == rl["global_subtitle_index"]
        assert rp["latitude"] == rl["latitude"]

    # Sample at target_sampling_fps=6.0 -> global_frame_index & source_frame_index must NOT be replaced by sample counter!
    sampled = list(
        iter_session_frames(
            sess,
            mp,
            sync_phys["frame_mapping_path"],
            target_sampling_fps=6.0,
            sampling_mode="fixed_fps",
        )
    )
    assert len(sampled) >= 3
    assert len(sampled) < len(rows_p)
    assert sampled[0].global_frame_index == 0
    assert any(f.global_frame_index != idx for idx, f in enumerate(sampled))
    assert any(f.source_clip_index == 2 and f.source_frame_index < f.global_frame_index for f in sampled)
    for f in sampled:
        assert f.telemetry["global_frame_index"] == f.global_frame_index
        assert f.telemetry["source_frame_index"] == f.source_frame_index
        assert f.telemetry["session_id"] == "session_001"


def test_different_fps_across_clips_under_reencode_mode(tmp_path):
    c1 = tmp_path / "fps30.mp4"
    s1 = tmp_path / "fps30.srt"
    c2 = tmp_path / "fps25.mp4"
    s2 = tmp_path / "fps25.srt"
    _make_clip(c1, fps="30000/1001", duration_sec=0.35)
    _make_clip(c2, fps="25/1", duration_sec=0.36)

    m1 = extract_video_metadata(c1)
    m2 = extract_video_metadata(c2)
    v_map = {str(c1.resolve()): m1, str(c2.resolve()): m2}

    s1.write_text("1\n00:00:00,000 --> 00:00:00,400\n2026-10-16 11:00:00.000\n[latitude: 19.830000] [longitude: 75.860000]\n", encoding="utf-8")
    s2.write_text("1\n00:00:00,000 --> 00:00:00,400\n2026-10-16 11:00:00.400\n[latitude: 19.830010] [longitude: 75.860010]\n", encoding="utf-8")
    e1, r1 = parse_srt_file(s1)
    e2, r2 = parse_srt_file(s2)

    pairs = [
        {"pair_id": 1, "filename": "fps30", "video_path": str(c1), "srt_path": str(s1)},
        {"pair_id": 2, "filename": "fps25", "video_path": str(c2), "srt_path": str(s2)},
    ]
    sess_man = validate_and_group_sessions(
        pairs,
        v_map,
        {str(s1.resolve()): r1, str(s2.resolve()): r2},
        fallback_strategy="reencode",
    )
    sess = sess_man["sessions"][0]
    m_rep = merge_session_videos(sess, v_map, tmp_path / "out_diff_fps", logical_merge_only=True)
    srt_rep = generate_master_srt(sess, {str(s1.resolve()): e1, str(s2.resolve()): e2}, m_rep, tmp_path / "out_diff_fps")
    sync_rep = synchronize_session(sess, v_map, m_rep, srt_rep["master_telemetry_path"], tmp_path / "out_diff_fps", probe_packets=True)

    assert sync_rep["verification_status"] == "verified"
    assert sync_rep["timing_sources"]["fps30.mp4"] == "ffprobe_packet_pts"
    assert sync_rep["timing_sources"]["fps25.mp4"] == "ffprobe_packet_pts"
    assert len(sync_rep["per_clip_statistics"]) == 2
    assert sync_rep["seam_boundary_checks"][0]["global_frame_index_contiguous"] is True
    assert sync_rep["seam_boundary_checks"][0]["next_source_frame_reset_to_zero"] is True
