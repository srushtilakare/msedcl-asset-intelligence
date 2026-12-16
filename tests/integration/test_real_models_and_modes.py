"""Integration tests for real trained model readiness, load verification, detect-only mode, and live preview."""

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
from backend.app.engines.detection.pole_detector import PoleDetectorEngine
from backend.app.engines.models.base import BaseDetectorAdapter, RawDetection
from backend.app.engines.models.config_loader import ModelSpec
from backend.app.engines.models.registry import ModelRegistry
from backend.app.main import app
from backend.app.repositories import pipeline_repository as repo
from backend.app.services.pipeline_orchestrator import PipelineOrchestrator


class _ResizeTestDetector(BaseDetectorAdapter):
    def __init__(self, spec: ModelSpec):
        super().__init__(spec, "cpu")
        self._loaded = True

    def load(self) -> None:
        self._loaded = True

    def detect(self, image_bgr: np.ndarray, conf_threshold=None, iou_threshold=None, imgsz=None):
        h, w = image_bgr.shape[:2]
        return [RawDetection([w * 0.25, h * 0.1, w * 0.65, h * 0.9], 0.91, 0, "electrical_pole")]


def _make_two_frame_video_folder(folder: Path, frames_per_clip: int = 4) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    v_path = folder / "DJI_20261016111500_0001_D.MP4"
    s_path = folder / "DJI_20261016111500_0001_D.SRT"
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size=640x360:rate=30/1:duration={frames_per_clip / 30.0:.3f}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(v_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        pytest.skip(f"FFmpeg unavailable: {proc.stderr}")

    blocks = []
    for i in range(frames_per_clip):
        s_ms = int(round(i * (1000.0 / 30.0)))
        e_ms = int(round((i + 1) * (1000.0 / 30.0)))
        blocks.append(
            f"{i + 1}\n"
            f"00:00:00,{s_ms:03d} --> 00:00:00,{e_ms:03d}\n"
            f"FrameCnt: {i + 1}, DiffTime: 33ms\n"
            f"2026-10-16 11:15:00.{s_ms:03d}\n"
            f"[iso: 100] [shutter: 1/1000] [fnum: 2.8] [ev: 0] [focal_len: 47.40] "
            f"[latitude: 19.837214] [longitude: 75.869283] [rel_alt: 25.000 abs_alt: 465.000]\n"
        )
    s_path.write_text("\n".join(blocks), encoding="utf-8")


def test_real_checkpoints_inspection_and_loading():
    """Verify configured checkpoints are inspected safely, required models load, and missing material model stays Missing."""
    reg = ModelRegistry(device="cpu")
    avail = reg.check_availability()
    assert avail["config_valid"] is True
    assert avail["detect_only_ready"] is True
    assert avail["inference_ready"] is True

    det_info = avail["models"]["pole_detector"]
    assert det_info["status"] == "available"
    assert det_info["inspected_metadata"]["framework"] == "ultralytics_rtdetr"
    assert det_info["inspected_metadata"]["inspected_imgsz"] == 1280

    cls_info = avail["models"]["pole_classifier"]
    assert cls_info["status"] == "available"
    assert cls_info["inspected_metadata"]["framework"] == "pytorch_state_dict"
    assert cls_info["inspected_metadata"]["inspected_classes"] == [
        "11kv_pole",
        "33kv_pole",
        "dtc",
        "lt_pole",
    ]

    mat_info = avail["models"]["pole_material"]
    assert mat_info["architecture"] == "convnextv2_large"
    if mat_info["weights_exists"]:
        assert mat_info["status"] == "available"
        assert mat_info["readiness_state"] == "Ready (Unverified Mapping)"
        assert mat_info["mapping_verified"] is False
    else:
        assert mat_info["status"] == "missing_weights"
        assert mat_info["readiness_state"] == "Missing"

    # Load actual models and verify single forward pass
    det_adapter = reg.get_detector()
    cls_adapter = reg.get_classifier()
    assert det_adapter.is_loaded
    assert cls_adapter.is_loaded

    blank = np.zeros((320, 320, 3), dtype=np.uint8)
    dets = det_adapter.detect(blank, imgsz=320)
    assert isinstance(dets, list)

    pred = cls_adapter.classify(np.full((256, 128, 3), 128, dtype=np.uint8))
    assert pred.predicted_class in {"11kv_pole", "33kv_pole", "dtc", "lt_pole"}
    assert abs(sum(pred.probabilities.values()) - 1.0) < 1e-4
    assert "group_probs" in pred.raw_head_outputs
    assert "voltage_probs" in pred.raw_head_outputs


def test_original_resolution_crops_and_detect_only_live_preview(tmp_path, monkeypatch):
    """Verify original-res crops are preserved, detect_only skips classifier cleanly, and live preview API works."""
    orig_frame = np.full((1080, 1920, 3), 150, dtype=np.uint8)
    resized_frame = cv2.resize(orig_frame, (640, 360))
    spec = ModelSpec(
        name="pole_detector",
        task="detection",
        architecture="rtdetr",
        format="pt",
        weights_path="models/detection/RT-detr-best.pt",
        input_width=1280,
        input_height=1280,
        class_mapping={0: "electrical_pole"},
    )
    engine = PoleDetectorEngine(_ResizeTestDetector(spec), crop_padding=0.05)
    crops_dir = tmp_path / "crops"
    records = engine.detect_frame(
        image_bgr=resized_frame,
        global_frame_index=0,
        source_frame_index=0,
        timestamp_ms=0.0,
        playback_timestamp="00:00:00.000",
        source_video="clip.mp4",
        original_width=1920,
        original_height=1080,
        scale_x=3.0,
        scale_y=3.0,
        crops_dir=crops_dir,
        original_image_bgr=orig_frame,
    )
    assert len(records) == 1
    saved_crop = cv2.imread(records[0].crop_path)
    # Must match original 1080p scale (~40% width=768px, ~80% height=864px), NOT resized 640x360
    assert saved_crop.shape[1] > 700
    assert saved_crop.shape[0] > 800

    # Test detect_only end-to-end + live inference endpoints + single-image test-infer
    db_path = tmp_path / "det_only.db"
    processed_dir = tmp_path / "processed"
    output_dir = tmp_path / "outputs"
    monkeypatch.setattr(settings, "processed_data_dir", processed_dir)
    monkeypatch.setattr(settings, "output_dir", output_dir)

    engine_db = create_engine(
        f"sqlite:///{db_path.as_posix()}", connect_args={"check_same_thread": False}
    )

    @event.listens_for(engine_db, "connect")
    def _fk(conn, _):
        conn.execute("PRAGMA foreign_keys=ON")

    SessionFactory = sessionmaker(bind=engine_db, autoflush=False, expire_on_commit=False)
    Base.metadata.create_all(bind=engine_db)

    survey_folder = tmp_path / "survey_src"
    _make_two_frame_video_folder(survey_folder, frames_per_clip=4)

    with SessionFactory() as db:
        run = repo.ensure_cli_survey_run(
            db,
            substation_name="DetOnly Sub",
            feeder_name="DetOnly Fdr",
            network_type="HT",
            survey_name="DetOnly Survey",
            source_folder=str(survey_folder),
        )
        reg = ModelRegistry(device="cpu")
        reg.register_custom_adapter("pole_detector", _ResizeTestDetector(reg.config.models["pole_detector"]))
        res = PipelineOrchestrator(
            db, model_registry=reg, processed_root=processed_dir, outputs_root=output_dir
        ).run(run.id, mode="detect_only", sample_interval=1, job_config={"max_frames": 3})
        assert res["status"] == "completed"
        stages = {s["stage_name"]: s["status"] for s in res["stages"]}
        assert stages["detection_and_tracking"] == "completed"
        assert stages["geolocation_and_classification"] == "completed"
        assert stages["export_inventory"] == "completed"
        survey_id = run.id

    def override_db():
        s = SessionFactory()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_db] = override_db
    try:
        with TestClient(app) as client:
            assets = client.get(f"/api/v1/surveys/{survey_id}/assets").json()
            assert len(assets) == 1
            assert assets[0]["predicted_class"] is None
            assert assets[0]["classification_model_version"] == "skipped_detect_only"
            asset_id = assets[0]["id"]

            for view_kind in ("top_view", "classification_view", "full_view", "material_view", "annotated_frame"):
                img_r = client.get(f"/api/v1/assets/{asset_id}/images/{view_kind}")
                assert img_r.status_code == 200

            live_r = client.get(f"/api/v1/surveys/{survey_id}/live-inference")
            assert live_r.status_code == 200
            assert live_r.json()["frames_processed"] == 3
            assert live_r.json()["has_preview_frame"] is True

            live_img = client.get(f"/api/v1/surveys/{survey_id}/live-inference/frame")
            assert live_img.status_code == 200
            assert live_img.headers["content-type"].startswith("image/jpeg")

            # Single-image inference test endpoint on real classifier checkpoint
            infer_r = client.post(
                "/api/v1/models/pole_classifier/test-infer",
                json={"image_path": str(records[0].crop_path), "device": "cpu"},
            )
            assert infer_r.status_code == 200
            assert infer_r.json()["success"] is True
            assert infer_r.json()["predicted_class"] in {"11kv_pole", "33kv_pole", "dtc", "lt_pole"}
    finally:
        app.dependency_overrides.pop(get_db, None)
        engine_db.dispose()
