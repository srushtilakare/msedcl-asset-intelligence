"""Unit tests for input folder scanning, pairing, and FFprobe video metadata extraction."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from backend.app.engines.input.folder_scanner import extract_recording_timestamp, scan_input_folder
from backend.app.engines.video.metadata import (
    VideoMetadata,
    VideoMetadataError,
    check_video_compatibility,
    extract_video_metadata,
)


def _create_synthetic_mp4(path: Path, fps: str = "60000/1001", duration: float = 0.5, size: str = "320x240") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size={size}:rate={fps}:duration={duration}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        pytest.skip(f"FFmpeg synthetic video generation unavailable: {proc.stderr}")


def test_extract_recording_timestamp():
    assert extract_recording_timestamp("DJI_20261016111345_0720_D") == "2026-10-16T11:13:45"
    assert extract_recording_timestamp("clip_without_ts") is None


def test_scanner_valid_case_insensitive_and_chronological(tmp_path):
    sub = tmp_path / "Flight_A"
    sub.mkdir()
    (sub / "DJI_20261016111412_0721_D.mp4").write_bytes(b"video2")
    (sub / "DJI_20261016111412_0721_D.SRT").write_text("1\n00:00:00,000 --> 00:00:00,100\nok\n", encoding="utf-8")
    (tmp_path / "DJI_20261016111345_0720_D.MP4").write_bytes(b"video1")
    (tmp_path / "DJI_20261016111345_0720_D.srt").write_text("1\n00:00:00,000 --> 00:00:00,100\nok\n", encoding="utf-8")

    report = scan_input_folder(str(tmp_path))
    assert report["status"] == "valid"
    assert report["summary"]["matched_pairs"] == 2
    assert report["pairs"][0]["filename"] == "DJI_20261016111345_0720_D"
    assert report["pairs"][1]["filename"] == "DJI_20261016111412_0721_D"


def test_scanner_detects_missing_empty_duplicate_and_ambiguous(tmp_path):
    # Valid pair
    (tmp_path / "DJI_20261016111345_0001_D.MP4").write_bytes(b"v")
    (tmp_path / "DJI_20261016111345_0001_D.SRT").write_text("1\n", encoding="utf-8")
    # Missing SRT
    (tmp_path / "DJI_20261016111350_0002_D.MP4").write_bytes(b"v2")
    # Missing video
    (tmp_path / "DJI_20261016111355_0003_D.SRT").write_text("1\n", encoding="utf-8")
    # Duplicate stem (.MP4 and .MOV)
    (tmp_path / "DJI_20261016111400_0004_D.MP4").write_bytes(b"v4a")
    (tmp_path / "DJI_20261016111400_0004_D.MOV").write_bytes(b"v4b")
    (tmp_path / "DJI_20261016111400_0004_D.SRT").write_text("1\n", encoding="utf-8")
    # Empty file
    (tmp_path / "DJI_20261016111405_0005_D.MP4").write_bytes(b"")
    (tmp_path / "DJI_20261016111405_0005_D.SRT").write_text("1\n", encoding="utf-8")
    # Ambiguous cross-directory match
    (tmp_path / "dir_a").mkdir()
    (tmp_path / "dir_b").mkdir()
    (tmp_path / "dir_a" / "CROSS_01.MP4").write_bytes(b"vc")
    (tmp_path / "dir_b" / "CROSS_01.SRT").write_text("1\n", encoding="utf-8")

    report = scan_input_folder(str(tmp_path))
    assert report["status"] == "invalid"
    assert report["summary"]["matched_pairs"] == 1
    assert report["summary"]["missing_srt"] == 2
    assert report["summary"]["missing_video"] == 2
    assert report["summary"]["duplicate_groups"] == 1
    assert report["summary"]["empty_files"] == 1
    assert report["summary"]["ambiguous_matches"] == 1


def test_scanner_invalid_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        scan_input_folder(str(tmp_path / "does_not_exist"))


def test_ffprobe_metadata_fractional_fps_and_compatibility(tmp_path):
    v1 = tmp_path / "clip1.mp4"
    v2 = tmp_path / "clip2.mp4"
    v3 = tmp_path / "clip_diff_res.mp4"
    _create_synthetic_mp4(v1, fps="60000/1001", duration=0.4, size="320x240")
    _create_synthetic_mp4(v2, fps="60000/1001", duration=0.4, size="320x240")
    _create_synthetic_mp4(v3, fps="30/1", duration=0.4, size="640x480")

    m1 = extract_video_metadata(v1)
    m2 = extract_video_metadata(v2)
    m3 = extract_video_metadata(v3)

    assert m1.r_frame_rate == "60000/1001"
    assert abs((m1.r_frame_rate_float or 0) - 59.94) < 0.05
    assert m1.width == 320 and m1.height == 240
    assert m1.codec_name == "h264"

    ok12, reasons12 = check_video_compatibility(m1, m2)
    assert ok12 and not reasons12

    ok13, reasons13 = check_video_compatibility(m1, m3)
    assert not ok13
    assert any("Resolution mismatch" in r for r in reasons13)
    assert any("Frame rate mismatch" in r for r in reasons13)


def test_ffprobe_missing_video_stream_raises(monkeypatch, tmp_path):
    dummy = tmp_path / "bad.mp4"
    dummy.write_bytes(b"not_a_video")
    monkeypatch.setattr(
        "backend.app.engines.video.metadata._run_ffprobe",
        lambda args, probe: {"streams": [{"codec_type": "audio"}], "format": {}},
    )
    with pytest.raises(VideoMetadataError):
        extract_video_metadata(dummy)
