"""Tests for progressive annotated inference video generation, playback, sampling FPS, and reconstruction."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import settings
from backend.app.database.session import Base, get_db
from backend.app.engines.models.base import (
    BaseClassifierAdapter,
    BaseDetectorAdapter,
    ClassificationPrediction,
    RawDetection,
)
from backend.app.engines.models.config_loader import ModelSpec
from backend.app.engines.models.registry import ModelRegistry
from backend.app.engines.video.annotated_video import (
    ProgressiveAnnotatedVideoWriter,
    inspect_survey_reconstruction_readiness,
    render_annotated_frame,
    resolve_output_dimensions,
    resolve_playback_timing,
    validate_mp4_with_ffprobe,
)
from backend.app.engines.video.frame_processor import compute_sampled_indices_from_timestamps
from backend.app.main import app
from backend.app.repositories import pipeline_repository as repo
from backend.app.services.pipeline_orchestrator import PipelineOrchestrator


def _ffmpeg_available() -> bool:
    import shutil

    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


class _MockPoleDetector(BaseDetectorAdapter):
    def __init__(self, spec: ModelSpec):
        super().__init__(spec, "cpu")
        self._loaded = True
        self.calls = 0

    def load(self) -> None:
        self._loaded = True

    def detect(self, image_bgr: np.ndarray, conf_threshold=None, iou_threshold=None, imgsz=None):
        self.calls += 1
        h, w = image_bgr.shape[:2]
        return [
            RawDetection(
                bounding_box=[w * 0.35, h * 0.15, w * 0.55, h * 0.85],
                confidence=0.88,
                class_id=0,
                class_name="electrical_pole",
            )
        ]


class _MockPoleClassifier(BaseClassifierAdapter):
    def __init__(self, spec: ModelSpec):
        super().__init__(spec, "cpu")
        self._loaded = True

    def load(self) -> None:
        self._loaded = True

    def classify(self, full_image_bgr: np.ndarray, top_region_bgr=None) -> ClassificationPrediction:
        return ClassificationPrediction(
            predicted_class="11kv_pole",
            confidence=0.91,
            probabilities={"11kv_pole": 0.91, "33kv_pole": 0.05, "dtc": 0.02, "lt_pole": 0.02},
            model_name=self.spec.name,
            model_version="mock-cls-v1",
            used_top_region=False,
        )


def _create_synthetic_survey(folder: Path, duration_sec: float = 1.0) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    v_path = folder / "DJI_20261016120000_0001_D.MP4"
    s_path = folder / "DJI_20261016120000_0001_D.SRT"
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size=1280x720:rate=30/1:duration={duration_sec:.2f}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(v_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        pytest.skip(f"FFmpeg unavailable: {proc.stderr}")

    frame_count = int(round(duration_sec * 30))
    blocks = []
    for i in range(frame_count):
        s_ms = int(round(i * (1000.0 / 30.0)))
        e_ms = int(round((i + 1) * (1000.0 / 30.0)))
        blocks.append(
            f"{i + 1}\n"
            f"00:00:00,{s_ms:03d} --> 00:00:00,{e_ms:03d}\n"
            f"FrameCnt: {i + 1}, DiffTime: 33ms\n"
            f"2026-10-16 12:00:00.{s_ms:03d}\n"
            f"[iso: 100] [shutter: 1/1000] [fnum: 2.8] [ev: 0] [focal_len: 47.40] "
            f"[latitude: 19.837214] [longitude: 75.869283] [rel_alt: 25.000 abs_alt: 465.000]\n"
        )
    s_path.write_text("\n".join(blocks), encoding="utf-8")


def test_timestamp_sampling_rates():
    # 30 FPS synthetic timeline for 4 seconds (120 frames)
    records = [
        {"global_frame_index": i, "global_pts_ms": round(i * (1000.0 / 30.0), 3)}
        for i in range(120)
    ]
    idx_1fps = compute_sampled_indices_from_timestamps(records, target_sampling_fps=1.0, sampling_mode="fixed_fps")
    idx_2fps = compute_sampled_indices_from_timestamps(records, target_sampling_fps=2.0, sampling_mode="fixed_fps")
    idx_5fps = compute_sampled_indices_from_timestamps(records, target_sampling_fps=5.0, sampling_mode="fixed_fps")
    idx_all = compute_sampled_indices_from_timestamps(records, target_sampling_fps=0.0, sampling_mode="all_frames")

    assert len(idx_1fps) == 4
    assert len(idx_2fps) == 8
    assert len(idx_5fps) == 20
    assert len(idx_all) == 120


def test_render_annotated_frame_preserves_original_buffer():
    orig = np.full((1080, 1920, 3), 100, dtype=np.uint8)
    snapshot = orig.copy()
    out_w, out_h = resolve_output_dimensions(1920, 1080, "720p")
    assert (out_w, out_h) == (1280, 720)

    rendered = render_annotated_frame(
        frame_bgr=orig,
        detections=[
            {
                "bounding_box": [400.0, 200.0, 600.0, 900.0],
                "detection_confidence": 0.91,
                "track_id": 3,
                "detected_class": "electrical_pole",
            }
        ],
        out_w=out_w,
        out_h=out_h,
        global_frame_index=15,
        source_frame_index=15,
        source_clip_index=1,
        playback_timestamp="00:00:00.500",
        pts_ms=500.0,
    )
    assert rendered.shape == (720, 1280, 3)
    # Original buffer must remain untouched for original-resolution crops
    assert np.array_equal(orig, snapshot)


def test_progressive_segments_and_cancel_preservation(tmp_path):
    if not _ffmpeg_available():
        pytest.skip("FFmpeg/FFprobe not installed")

    seg_dir = tmp_path / "segments"
    out_mp4 = tmp_path / "outputs" / "annotated_inference.mp4"
    timing = resolve_playback_timing("fixed_fps", 2.0, 1, 30.0, "source_duration")
    writer = ProgressiveAnnotatedVideoWriter(
        survey_run_id="srv-test",
        segments_dir=seg_dir,
        output_path=out_mp4,
        out_w=640,
        out_h=360,
        encoder_fps=timing["encoder_fps"],
        frame_repeat=timing["frame_repeat"],
        effective_sampling_fps=timing["effective_sampling_fps"],
        preserves_source_duration=timing["preserves_source_duration"],
        sampling_mode="fixed_fps",
        sampling_label="2.0 FPS",
        segment_size_frames=5,
    )

    frame = np.full((720, 1280, 3), 60, dtype=np.uint8)
    for i in range(7):
        writer.write_frame(
            frame_bgr=frame,
            detections=[
                {
                    "bounding_box": [300.0, 100.0, 420.0, 620.0],
                    "detection_confidence": 0.85,
                    "track_id": 1,
                    "detected_class": "electrical_pole",
                }
            ],
            global_frame_index=i * 15,
            source_frame_index=i * 15,
            source_clip_index=1,
            playback_timestamp=f"00:00:0{i // 2}.{(i % 2) * 500:03d}",
            pts_ms=i * 500.0,
        )

    # Segment 1 (frames 0..4) must already be finalized while segment 2 is open
    assert len(writer.finalized_segments) == 1
    seg1_path = Path(writer.finalized_segments[0]["file_path"])
    ok_seg, meta_seg, err_seg = validate_mp4_with_ffprobe(seg1_path)
    assert ok_seg, err_seg
    assert meta_seg is not None and meta_seg.codec_name == "h264"

    # Cancellation preserves finalized segments + partial MP4 without creating final annotated_inference.mp4
    cancel_res = writer.cancel_and_preserve()
    assert cancel_res["status"] == "partial_cancelled"
    assert cancel_res["finalized_segments_count"] == 2
    assert cancel_res["partial_video_path"] is not None
    partial_p = Path(cancel_res["partial_video_path"])
    ok_part, meta_part, err_part = validate_mp4_with_ffprobe(partial_p)
    assert ok_part, err_part
    assert meta_part is not None and (meta_part.duration_seconds or 0) > 2.5
    assert not out_mp4.exists()


def test_end_to_end_progressive_video_api_and_reconstruction(tmp_path, monkeypatch):
    if not _ffmpeg_available():
        pytest.skip("FFmpeg/FFprobe not installed")

    db_path = tmp_path / "prog_video.db"
    processed_dir = tmp_path / "processed"
    output_dir = tmp_path / "outputs"
    monkeypatch.setattr(settings, "processed_data_dir", processed_dir)
    monkeypatch.setattr(settings, "output_dir", output_dir)

    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}", connect_args={"check_same_thread": False}
    )

    @event.listens_for(engine, "connect")
    def _fk(conn, _):
        conn.execute("PRAGMA foreign_keys=ON")

    SessionFactory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    Base.metadata.create_all(bind=engine)

    survey_folder = tmp_path / "raw_survey"
    _create_synthetic_survey(survey_folder, duration_sec=1.0)

    with SessionFactory() as db:
        run = repo.ensure_cli_survey_run(
            db,
            substation_name="Video Sub",
            feeder_name="Video Fdr",
            network_type="HT",
            survey_name="Progressive Video Run",
            source_folder=str(survey_folder),
        )
        reg = ModelRegistry(device="cpu")
        det_mock = _MockPoleDetector(reg.config.models["pole_detector"])
        cls_mock = _MockPoleClassifier(reg.config.models["pole_classifier"])
        reg.register_custom_adapter("pole_detector", det_mock)
        reg.register_custom_adapter("pole_classifier", cls_mock)

        res = PipelineOrchestrator(
            db, model_registry=reg, processed_root=processed_dir, outputs_root=output_dir
        ).run(
            run.id,
            mode="full",
            job_config={
                "target_sampling_fps": 10.0,
                "sampling_mode": "fixed_fps",
                "annotated_video_resolution": "720p",
                "annotated_video_segment_frames": 5,
                "enable_optional_attributes": False,
            },
        )
        assert res["status"] == "completed"
        assert det_mock.calls == 10  # 1.0s @ 10 FPS = 10 sampled frames, no second inference pass
        survey_id = run.id

    final_mp4 = output_dir / survey_id / "annotated_inference.mp4"
    ok_final, meta_final, err_final = validate_mp4_with_ffprobe(final_mp4)
    assert ok_final, err_final
    assert meta_final is not None and meta_final.width == 1280 and meta_final.height == 720

    # Verify processing_report.json contains timing_breakdown & annotated_video metadata
    rep_json = json.loads((output_dir / survey_id / "processing_report.json").read_text(encoding="utf-8"))
    assert "timing_breakdown" in rep_json
    assert "operations" in rep_json["timing_breakdown"]
    assert "model_forward_inference_s" in rep_json["timing_breakdown"]["operations"]
    assert rep_json["annotated_video"]["status"] == "completed"

    def override_db():
        s = SessionFactory()
        try:
            yield s
        finally:
            s.close()

    monkeypatch.setattr("backend.app.main.SessionLocal", SessionFactory)
    monkeypatch.setattr("backend.app.main.initialize_database", lambda: None)
    app.dependency_overrides[get_db] = override_db
    try:
        with TestClient(app) as client:
            st = client.get(f"/api/v1/surveys/{survey_id}/annotated-video/status")
            assert st.status_code == 200
            st_body = st.json()
            assert st_body["final_available"] is True
            assert st_body["partial_available"] is True
            assert st_body["segments_manifest"]["finalized_segments_count"] >= 2

            # HTTP Range request playback verification
            rng = client.get(
                f"/api/v1/surveys/{survey_id}/annotated-video",
                headers={"Range": "bytes=0-1023"},
            )
            assert rng.status_code == 206
            assert rng.headers["content-range"].startswith("bytes 0-1023/")

            # Segment streaming
            seg_r = client.get(
                f"/api/v1/surveys/{survey_id}/annotated-video/segments/1",
                headers={"Range": "bytes=0-511"},
            )
            assert seg_r.status_code == 206

            # Partial & Final downloads
            p_dl = client.get(f"/api/v1/surveys/{survey_id}/annotated-video/partial/download")
            assert p_dl.status_code == 200
            assert len(p_dl.content) > 0

            f_dl = client.get(f"/api/v1/surveys/{survey_id}/exports/annotated_video/download")
            assert f_dl.status_code == 200
            assert len(f_dl.content) == final_mp4.stat().st_size

            # Listed in artifacts
            arts = client.get(f"/api/v1/surveys/{survey_id}/artifacts").json()["artifacts"]
            assert any(a["name"] == "Annotated Inference Video (MP4)" and a["available"] for a in arts)

            # Remove final MP4 and test reconstruction without repeating detection
            final_mp4.unlink()
            readiness = inspect_survey_reconstruction_readiness(
                survey_id, processed_root=processed_dir, outputs_root=output_dir
            )
            assert readiness["can_reconstruct"] is True
            rec_r = client.post(
                f"/api/v1/surveys/{survey_id}/annotated-video/reconstruct",
                json={"resolution_preset": "720p", "timing_mode": "source_duration"},
            )
            assert rec_r.status_code == 200
            assert rec_r.json()["reconstructed"] is True
            assert final_mp4.is_file() and det_mock.calls == 10

            # Even if processing_report.json is absent (e.g. during Stage 2/4 before report write),
            # reconstruction must infer the real sampled FPS from timestamps instead of falling back to 30 FPS!
            rep_path = output_dir / survey_id / "processing_report.json"
            rep_path.unlink()
            final_mp4.unlink()
            rec_r2 = client.post(
                f"/api/v1/surveys/{survey_id}/annotated-video/reconstruct",
                json={"resolution_preset": "720p", "timing_mode": "source_duration"},
            )
            assert rec_r2.status_code == 200
            meta2 = rec_r2.json()["metadata"]
            assert 8.0 <= float(meta2["effective_sampling_fps"]) <= 12.0
            assert 0.8 <= float(meta2["duration_seconds"]) <= 1.2
    finally:
        app.dependency_overrides.pop(get_db, None)
        engine.dispose()
