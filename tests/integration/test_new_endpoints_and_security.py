"""Integration tests for extended API endpoints, HTTP Range video streaming, telemetry lookup, and security."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import openpyxl
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import settings
from backend.app.database.session import Base, get_db
from backend.app.engines.export.excel_exporter import sanitize_spreadsheet_text
from backend.app.engines.models.base import (
    BaseClassifierAdapter,
    BaseDetectorAdapter,
    ClassificationPrediction,
    RawDetection,
)
from backend.app.engines.models.config_loader import ModelSpec
from backend.app.engines.models.registry import ModelRegistry
from backend.app.main import app
from backend.app.repositories import pipeline_repository as repo
from backend.app.services.pipeline_orchestrator import PipelineOrchestrator


def _make_clip(folder: Path, name: str, frames: int = 8) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    v_path = folder / f"{name}.MP4"
    s_path = folder / f"{name}.SRT"
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=320x240:rate=30/1:duration={frames / 30.0:.3f}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(v_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        pytest.skip(f"FFmpeg unavailable: {proc.stderr}")

    blocks = []
    for i in range(frames):
        s_ms = int(round(i * (1000.0 / 30.0)))
        e_ms = int(round((i + 1) * (1000.0 / 30.0)))
        blocks.append(
            f"{i + 1}\n"
            f"00:00:00,{s_ms:03d} --> 00:00:00,{e_ms:03d}\n"
            f"FrameCnt: {i + 1}, DiffTime: 33ms\n"
            f"2026-10-16 11:13:45.{s_ms:03d}\n"
            f"[iso: 100] [shutter: 1/1000] [fnum: 2.8] [ev: 0] [focal_len: 47.40] "
            f"[latitude: 19.837214] [longitude: 75.869283] [rel_alt: 25.000 abs_alt: 465.000]\n"
        )
    s_path.write_text("\n".join(blocks), encoding="utf-8")


class _Det(BaseDetectorAdapter):
    def __init__(self, spec: ModelSpec):
        super().__init__(spec, "cpu")
        self._loaded = True

    def load(self) -> None:
        self._loaded = True

    def detect(self, image_bgr, conf_threshold=None, iou_threshold=None):
        return [RawDetection([110.0, 40.0, 190.0, 210.0], 0.91, 0, "electrical_pole")]


class _Cls(BaseClassifierAdapter):
    def __init__(self, spec: ModelSpec):
        super().__init__(spec, "cpu")
        self._loaded = True

    def load(self) -> None:
        self._loaded = True

    def classify(self, full_image_bgr, top_region_bgr=None):
        return ClassificationPrediction(
            predicted_class="11kv_pole",
            confidence=0.88,
            probabilities={"11kv_pole": 0.88, "33kv_pole": 0.06, "dtc": 0.04, "lt_pole": 0.02},
            model_name=self.spec.name,
            model_version="test-v1",
            used_top_region=True,
        )


@pytest.fixture
def isolated_api(tmp_path, monkeypatch):
    db_path = tmp_path / "ext_api.db"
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


def test_spreadsheet_formula_injection_sanitized():
    assert sanitize_spreadsheet_text("=CMD|' /C calc'!A0") == "'=CMD|' /C calc'!A0"
    assert sanitize_spreadsheet_text("+1+1") == "'+1+1"
    assert sanitize_spreadsheet_text("-10") == "'-10"
    assert sanitize_spreadsheet_text("@SUM(A1)") == "'@SUM(A1)"
    assert sanitize_spreadsheet_text("POLE-0001") == "POLE-0001"


def test_extended_endpoints_range_streaming_and_geo_context(isolated_api):
    tmp_path = isolated_api["tmp_path"]
    SessionFactory = isolated_api["session_factory"]
    processed_dir = isolated_api["processed_dir"]
    output_dir = isolated_api["output_dir"]

    survey_folder = tmp_path / "ext_survey"
    _make_clip(survey_folder, "DJI_20261016111345_0001_D", frames=8)

    with SessionFactory() as db:
        run = repo.ensure_cli_survey_run(
            db,
            substation_name="Ext Sub",
            feeder_name="Ext Fdr",
            network_type="HT",
            survey_name="Ext Survey",
            source_folder=str(survey_folder),
        )
        reg = ModelRegistry(device="cpu")
        reg.register_custom_adapter("pole_detector", _Det(reg.config.models["pole_detector"]))
        reg.register_custom_adapter("pole_classifier", _Cls(reg.config.models["pole_classifier"]))
        PipelineOrchestrator(
            db, model_registry=reg, processed_root=processed_dir, outputs_root=output_dir
        ).run(run.id)
        survey_id = run.id

    with TestClient(app) as client:
        # Dashboard & Survey directory
        dash = client.get("/api/v1/dashboard")
        assert dash.status_code == 200
        assert dash.json()["counts"]["identified_assets"] == 1

        surveys = client.get("/api/v1/surveys")
        assert surveys.status_code == 200 and len(surveys.json()) == 1

        detail = client.get(f"/api/v1/surveys/{survey_id}")
        assert detail.status_code == 200 and detail.json()["sessions_count"] == 1

        # Substation & Feeder edit
        sub_id = detail.json()["substation"]["id"]
        fdr_id = detail.json()["feeder"]["id"]
        assert client.patch(f"/api/v1/substations/{sub_id}", json={"code": "SUB-EXT"}).status_code == 200
        assert client.get(f"/api/v1/feeders/{fdr_id}").status_code == 200
        assert client.patch(f"/api/v1/feeders/{fdr_id}", json={"code": "FDR-EXT"}).status_code == 200

        # Filesystem browse & blocked system directory check
        browse_ok = client.get("/api/v1/filesystem/browse", params={"path": str(tmp_path)})
        assert browse_ok.status_code == 200
        blocked_sys = client.get("/api/v1/filesystem/browse", params={"path": "C:\\Windows"})
        assert blocked_sys.status_code in (400, 403)

        # Sessions + HTTP Range 206 video streaming
        sess_resp = client.get(f"/api/v1/surveys/{survey_id}/sessions")
        assert sess_resp.status_code == 200
        assert sess_resp.json()["session_count"] == 1
        assert "sync_error_definition" in sess_resp.json()["sessions"][0]["sync_report"]

        range_resp = client.get(
            f"/api/v1/surveys/{survey_id}/sessions/session_001/video",
            headers={"Range": "bytes=0-1023"},
        )
        assert range_resp.status_code == 206
        assert range_resp.headers["accept-ranges"] == "bytes"
        assert range_resp.headers["content-range"].startswith("bytes 0-1023/")

        # Telemetry pagination & authoritative frame lookup
        tele_resp = client.get(
            f"/api/v1/surveys/{survey_id}/sessions/session_001/telemetry",
            params={"page": 1, "page_size": 5},
        )
        assert tele_resp.status_code == 200 and tele_resp.json()["total"] == 8

        lookup_resp = client.get(
            f"/api/v1/surveys/{survey_id}/sessions/session_001/frame-lookup",
            params={"timestamp_ms": 100.0},
        )
        assert lookup_resp.status_code == 200
        assert "global_frame_index" in lookup_resp.json()

        # Geolocation context window + review + export regeneration
        assets = client.get(f"/api/v1/surveys/{survey_id}/assets").json()
        asset_id = assets[0]["id"]
        geo_ctx = client.get(f"/api/v1/assets/{asset_id}/geolocation-context", params={"window": 6})
        assert geo_ctx.status_code == 200
        assert len(geo_ctx.json()["entries"]) == 8

        client.post(
            f"/api/v1/assets/{asset_id}/review",
            json={
                "reviewer": "qa_eng",
                "decision": "corrected",
                "reviewed_class": "33kv_pole",
                "reviewed_latitude": 19.837500,
                "reviewed_longitude": 75.869500,
            },
        )
        regen = client.post(f"/api/v1/surveys/{survey_id}/exports/regenerate")
        assert regen.status_code == 200

        prev = client.get(f"/api/v1/surveys/{survey_id}/excel-preview")
        assert prev.status_code == 200
        assert prev.json()["rows"][0]["predicted_asset_class"] == "33kv_pole"

        arts = client.get(f"/api/v1/surveys/{survey_id}/artifacts")
        assert arts.status_code == 200
        assert any(a["name"] == "Merged Video" and a["available"] for a in arts.json()["artifacts"])

        # Settings & Diagnostics & Model Config Validation
        assert client.get("/api/v1/settings").status_code == 200
        assert client.get("/api/v1/diagnostics").status_code == 200
        assert client.post("/api/v1/models/validate-config").json()["valid"] is True

        # Processing report must show export_inventory as completed (not running) and label missing material weights
        rep = client.get(f"/api/v1/surveys/{survey_id}/report")
        assert rep.status_code == 200
        rep_json = rep.json()
        stages_by_name = {s["stage_name"]: s for s in rep_json["stages"]}
        assert stages_by_name["export_inventory"]["status"] == "completed"
        assert rep_json["export_completeness"] == "incomplete_missing_material_model"
        assert rep_json["artifact_status"]["xlsx"]["verified"] is True
        assert any(a["name"] == "Technical Report Excel" and a["available"] for a in arts.json()["artifacts"])

    # Startup stale-job recovery must transition dangling running/queued jobs cleanly
    with SessionFactory() as db:
        stale_job = repo.create_processing_job(
            db,
            survey_run_id=survey_id,
            mode="full",
            device="cpu",
            sample_interval=30,
            stage_names=["input_scan", "export_inventory"],
        )
        repo.update_job_status(db, stale_job.id, status="running", current_stage="input_scan")
        repo.update_stage_result(db, stale_job.id, "input_scan", status="running", mark_started=True)
        recovered = repo.recover_interrupted_jobs(db)
        assert recovered == 1
        db.expire_all()
        reloaded = repo.get_job_with_stages(db, stale_job.id)
        assert reloaded.status == "failed"
        assert reloaded.completed_at is not None
        assert any(s.status == "failed" for s in reloaded.stages)
