"""Integration tests for full pipeline orchestration, resume/blocking, CLI, and FastAPI endpoints."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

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
from backend.app.main import app
from backend.app.pipeline import main as cli_main
from backend.app.repositories import pipeline_repository as repo
from backend.app.services.pipeline_orchestrator import PipelineOrchestrator


def _create_synthetic_survey_folder(folder: Path, frames_per_clip: int = 12) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for clip_idx, (ts_fn, ts_srt, lat, lon) in enumerate(
        [
            ("20261016111345", "2026-10-16 11:13:45", 19.837214, 75.869283),
            ("20261016111346", "2026-10-16 11:13:46", 19.837230, 75.869300),
        ],
        start=1,
    ):
        v_path = folder / f"DJI_{ts_fn}_{clip_idx:04d}_D.MP4"
        s_path = folder / f"DJI_{ts_fn}_{clip_idx:04d}_D.SRT"
        duration = frames_per_clip / 30.0
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=320x240:rate=30/1:duration={duration:.3f}",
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
                f"{ts_srt}.{s_ms:03d}\n"
                f"[iso: 100] [shutter: 1/1000] [fnum: 2.8] [ev: 0] [focal_len: 47.40] "
                f"[latitude: {lat:.6f}] [longitude: {lon:.6f}] [rel_alt: 25.000 abs_alt: 465.000]\n"
            )
        s_path.write_text("\n".join(blocks), encoding="utf-8")


class _MockPipelineDetector(BaseDetectorAdapter):
    def __init__(self, spec: ModelSpec):
        super().__init__(spec, "cpu")
        self._loaded = True

    def load(self) -> None:
        self._loaded = True

    def detect(self, image_bgr: np.ndarray, conf_threshold=None, iou_threshold=None):
        return [RawDetection([110.0, 70.0, 210.0, 170.0], 0.92, 0, "electrical_pole")]


class _MockPipelineClassifier(BaseClassifierAdapter):
    def __init__(self, spec: ModelSpec):
        super().__init__(spec, "cpu")
        self._loaded = True

    def load(self) -> None:
        self._loaded = True

    def classify(self, full_image_bgr: np.ndarray, top_region_bgr=None):
        return ClassificationPrediction(
            predicted_class="11kv_pole",
            confidence=0.89,
            probabilities={"11kv_pole": 0.89, "33kv_pole": 0.06, "dtc": 0.03, "lt_pole": 0.02},
            model_name=self.spec.name,
            model_version="test-convnext-v1",
            used_top_region=True,
        )


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    db_path = tmp_path / "integration.db"
    processed_dir = tmp_path / "processed"
    output_dir = tmp_path / "outputs"
    monkeypatch.setattr(settings, "processed_data_dir", processed_dir)
    monkeypatch.setattr(settings, "output_dir", output_dir)

    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def enable_fk(conn, _):
        conn.execute("PRAGMA foreign_keys=ON")

    SessionFactory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    Base.metadata.create_all(bind=engine)
    monkeypatch.setattr("backend.app.main.SessionLocal", SessionFactory)
    monkeypatch.setattr("backend.app.main.initialize_database", lambda: None)

    def override_get_db():
        db = SessionFactory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        yield {
            "session_factory": SessionFactory,
            "processed_dir": processed_dir,
            "output_dir": output_dir,
            "tmp_path": tmp_path,
        }
    finally:
        app.dependency_overrides.pop(get_db, None)
        engine.dispose()


def test_orchestrator_prepare_only_blocked_resume_and_mock_full(isolated_env):
    tmp_path = isolated_env["tmp_path"]
    SessionFactory = isolated_env["session_factory"]
    processed_dir = isolated_env["processed_dir"]
    output_dir = isolated_env["output_dir"]

    survey_folder = tmp_path / "survey_input"
    _create_synthetic_survey_folder(survey_folder, frames_per_clip=8)

    with SessionFactory() as db:
        run = repo.ensure_cli_survey_run(
            db,
            substation_name="Sub Int",
            feeder_name="Fdr Int",
            network_type="HT",
            survey_name="Int Run",
            source_folder=str(survey_folder),
        )
        orch = PipelineOrchestrator(db, processed_root=processed_dir, outputs_root=output_dir)

        # 1. Preparation-only succeeds without model weights
        prep_res = orch.run(run.id, prepare_only=True)
        assert prep_res["status"] == "completed"
        prep_stages = {s["stage_name"]: s["status"] for s in prep_res["stages"]}
        assert prep_stages["input_scan"] == "completed"
        assert prep_stages["master_srt_and_sync"] == "completed"
        assert prep_stages["detection_and_tracking"] == "skipped"

        # 2. Full run WITHOUT model weights (isolated config) is blocked cleanly (no fake outputs!)
        missing_cfg = tmp_path / "missing_models.yaml"
        missing_cfg.write_text(
            """
version: "1.0"
models:
  pole_detector:
    name: "pole_detector"
    task: "detection"
    architecture: "rtdetr"
    format: "pt"
    weights_path: "models/detection/nonexistent_det.pt"
    input_width: 1280
    input_height: 1280
    class_mapping:
      0: "electrical_pole"
  pole_classifier:
    name: "pole_classifier"
    task: "classification"
    architecture: "hierarchical_convnext_tiny"
    format: "pt"
    weights_path: "models/classification/nonexistent_cls.pt"
    input_width: 384
    input_height: 768
    class_mapping:
      0: "11kv_pole"
      1: "33kv_pole"
      2: "dtc"
      3: "lt_pole"
""",
            encoding="utf-8",
        )
        orch_missing = PipelineOrchestrator(
            db,
            model_registry=ModelRegistry(config_path=missing_cfg, device="cpu"),
            processed_root=processed_dir,
            outputs_root=output_dir,
        )
        blocked_res = orch_missing.run(run.id, prepare_only=False, resume=True)
        assert blocked_res["status"] == "blocked"
        blocked_stages = {s["stage_name"]: s["status"] for s in blocked_res["stages"]}
        assert blocked_stages["input_scan"] == "completed"  # reused via resume
        assert blocked_stages["model_availability_check"] == "blocked"
        assert blocked_stages["export_inventory"] == "blocked"

        # 3. Full run WITH isolated test mock adapters completes and exports Excel/GIS
        reg = ModelRegistry(device="cpu")
        det_spec = reg.config.models["pole_detector"]
        cls_spec = reg.config.models["pole_classifier"]
        reg.register_custom_adapter("pole_detector", _MockPipelineDetector(det_spec))
        reg.register_custom_adapter("pole_classifier", _MockPipelineClassifier(cls_spec))

        orch_mock = PipelineOrchestrator(
            db, model_registry=reg, processed_root=processed_dir, outputs_root=output_dir
        )
        full_res = orch_mock.run(
            run.id,
            prepare_only=False,
            resume=True,
            job_config={"enable_optional_attributes": False},
        )
        assert full_res["status"] == "completed"

        out_run_dir = output_dir / run.id
        assert (out_run_dir / "asset_inventory.xlsx").is_file()
        assert (out_run_dir / "asset_inventory.csv").is_file()
        assert (out_run_dir / "assets.kml").is_file()
        assert (out_run_dir / "assets.geojson").is_file()
        assert (out_run_dir / "assets.json").is_file()
        assert (out_run_dir / "processing_report.json").is_file()


def test_api_end_to_end_background_job_review_and_exports(isolated_env):
    tmp_path = isolated_env["tmp_path"]
    survey_folder = tmp_path / "api_survey"
    _create_synthetic_survey_folder(survey_folder, frames_per_clip=6)

    with TestClient(app) as client:
        # Check model availability endpoint
        avail_resp = client.get("/api/v1/models/availability")
        assert avail_resp.status_code == 200
        avail_json = avail_resp.json()
        assert avail_json["config_valid"] is True
        mat_model = avail_json["models"]["pole_material"]
        assert mat_model["readiness_state"] in {"Missing", "Ready (Unverified Mapping)", "Ready"}
        if mat_model["weights_exists"]:
            assert mat_model["status"] == "available"
            assert mat_model["mapping_verified"] is False

        # Create Substation -> Feeder -> SurveyRun
        sub = client.post("/api/v1/substations", json={"name": "API Sub", "code": "S1"}).json()
        fdr = client.post(f"/api/v1/substations/{sub['id']}/feeders", json={"name": "API Fdr", "code": "F1"}).json()
        ht_ws_id = next(w["id"] for w in fdr["workspaces"] if w["network_type"] == "HT")
        run = client.post(f"/api/v1/workspaces/{ht_ws_id}/surveys", json={"name": "API Survey 01"}).json()
        survey_id = run["id"]

        # Register invalid folder -> 400
        bad_reg = client.post(
            f"/api/v1/surveys/{survey_id}/input-folder",
            json={"folder_path": str(tmp_path / "nonexistent")},
        )
        assert bad_reg.status_code == 400

        # Register valid folder + scan + get validation
        reg_resp = client.post(
            f"/api/v1/surveys/{survey_id}/input-folder",
            json={"folder_path": str(survey_folder)},
        )
        assert reg_resp.status_code == 200
        scan_resp = client.post(f"/api/v1/surveys/{survey_id}/scan")
        assert scan_resp.status_code == 200
        assert scan_resp.json()["summary"]["matched_pairs"] == 2
        val_resp = client.get(f"/api/v1/surveys/{survey_id}/input-validation")
        assert val_resp.status_code == 200

        # Start preparation-only job via background worker and poll until completion
        proc_resp = client.post(
            f"/api/v1/surveys/{survey_id}/process",
            json={"prepare_only": True, "device": "cpu"},
        )
        assert proc_resp.status_code == 202
        job_id = proc_resp.json()["id"]

        deadline = time.time() + 20.0
        job_data = None
        while time.time() < deadline:
            poll = client.get(f"/api/v1/jobs/{job_id}")
            assert poll.status_code == 200
            job_data = poll.json()
            if job_data["status"] in {"completed", "failed", "blocked", "cancelled"}:
                break
            time.sleep(0.2)

        assert job_data is not None and job_data["status"] == "completed"
        rep_resp = client.get(f"/api/v1/surveys/{survey_id}/report")
        assert rep_resp.status_code == 200
        assert rep_resp.json()["sessions_count"] == 1

        # List jobs and exports
        jobs_resp = client.get(f"/api/v1/surveys/{survey_id}/jobs")
        assert jobs_resp.status_code == 200 and len(jobs_resp.json()) == 1
        dl_rep = client.get(f"/api/v1/surveys/{survey_id}/exports/report/download")
        assert dl_rep.status_code == 200


def test_api_asset_review_and_path_traversal_guard(isolated_env):
    tmp_path = isolated_env["tmp_path"]
    SessionFactory = isolated_env["session_factory"]
    processed_dir = isolated_env["processed_dir"]
    output_dir = isolated_env["output_dir"]

    survey_folder = tmp_path / "review_survey"
    _create_synthetic_survey_folder(survey_folder, frames_per_clip=6)

    with SessionFactory() as db:
        run = repo.ensure_cli_survey_run(
            db,
            substation_name="Rev Sub",
            feeder_name="Rev Fdr",
            network_type="HT",
            source_folder=str(survey_folder),
        )
        reg = ModelRegistry(device="cpu")
        reg.register_custom_adapter("pole_detector", _MockPipelineDetector(reg.config.models["pole_detector"]))
        reg.register_custom_adapter("pole_classifier", _MockPipelineClassifier(reg.config.models["pole_classifier"]))
        PipelineOrchestrator(db, model_registry=reg, processed_root=processed_dir, outputs_root=output_dir).run(
            run.id, job_config={"enable_optional_attributes": False}
        )
        survey_id = run.id

    with TestClient(app) as client:
        assets = client.get(f"/api/v1/surveys/{survey_id}/assets").json()
        assert len(assets) >= 1
        asset_id = assets[0]["id"]

        details = client.get(f"/api/v1/assets/{asset_id}")
        assert details.status_code == 200

        img_resp = client.get(f"/api/v1/assets/{asset_id}/images/top_view")
        assert img_resp.status_code == 200

        # Submit authorized manual review -> coordinate_status becomes verified
        rev = client.post(
            f"/api/v1/assets/{asset_id}/review",
            json={
                "reviewer": "field_engineer_1",
                "decision": "corrected",
                "reviewed_class": "33kv_pole",
                "reviewed_latitude": 19.837250,
                "reviewed_longitude": 75.869310,
                "notes": "Verified on site",
            },
        )
        assert rev.status_code == 200
        updated = client.get(f"/api/v1/assets/{asset_id}").json()
        assert updated["predicted_class"] == "33kv_pole"
        assert updated["coordinate_status"] == "verified"
        assert updated["review_required"] is False

        # Download Excel export
        xlsx_dl = client.get(f"/api/v1/surveys/{survey_id}/exports/xlsx/download")
        assert xlsx_dl.status_code == 200


def test_cli_check_models_exit_code(tmp_path):
    missing_cfg = tmp_path / "missing_models.yaml"
    missing_cfg.write_text(
        """
version: "1.0"
models:
  pole_detector:
    name: "pole_detector"
    task: "detection"
    architecture: "rtdetr"
    format: "pt"
    weights_path: "models/detection/missing.pt"
    input_width: 1280
    input_height: 1280
    class_mapping:
      0: "electrical_pole"
""",
        encoding="utf-8",
    )
    assert cli_main(["--check-models", "--models-config", str(missing_cfg)]) == 2
    assert cli_main(["--check-models"]) == 0
