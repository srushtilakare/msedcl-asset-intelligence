"""Phase 14: Synthetic end-to-end smoke test covering UI/API workflow, pipeline, review, and final exports."""

from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import openpyxl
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
from backend.app.services.pipeline_orchestrator import PipelineOrchestrator


def _build_synthetic_dji_folder(folder: Path, frames_per_clip: int = 8) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    v_path = folder / "DJI_20261206101500_0001_D.MP4"
    s_path = folder / "DJI_20261206101500_0001_D.SRT"
    duration = frames_per_clip / 30.0
    proc = subprocess.run(
        [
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
        ],
        capture_output=True,
        text=True,
        check=False,
    )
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
            f"2026-12-06 10:15:00.{s_ms:03d}\n"
            f"[iso: 100] [shutter: 1/1000] [fnum: 2.8] [ev: 0] [focal_len: 47.40] "
            f"[latitude: 19.837214] [longitude: 75.869283] [rel_alt: 25.000 abs_alt: 465.000]\n"
        )
    s_path.write_text("\n".join(blocks), encoding="utf-8")


class _SmokeDetector(BaseDetectorAdapter):
    def __init__(self, spec: ModelSpec):
        super().__init__(spec, "cpu")
        self._loaded = True

    def load(self) -> None:
        self._loaded = True

    def detect(self, image_bgr: np.ndarray, conf_threshold=None, iou_threshold=None):
        # Tall vertical pole box so it qualifies as canonical full-pole crop cleanly
        return [RawDetection([120.0, 20.0, 195.0, 220.0], 0.94, 0, "electrical_pole")]


class _SmokeClassifier(BaseClassifierAdapter):
    def __init__(self, spec: ModelSpec):
        super().__init__(spec, "cpu")
        self._loaded = True

    def load(self) -> None:
        self._loaded = True

    def classify(self, pole_crop_bgr: np.ndarray, top_crop_bgr: np.ndarray | None = None):
        return ClassificationPrediction(
            predicted_class="11kv_pole",
            confidence=0.89,
            probabilities={"11kv_pole": 0.89, "33kv_pole": 0.06, "dtc": 0.03, "lt_pole": 0.02},
            model_name=self.spec.name,
            model_version="smoke-v1",
            used_top_region=top_crop_bgr is not None,
        )


def test_final_end_to_end_synthetic_smoke(tmp_path: Path, monkeypatch):
    # Isolate database and artifacts cleanly inside tmp_path
    db_file = tmp_path / "smoke.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_conn, _):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.close()

    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    monkeypatch.setattr(settings, "raw_data_dir", tmp_path / "raw")
    monkeypatch.setattr(settings, "processed_data_dir", tmp_path / "processed")
    monkeypatch.setattr(settings, "output_dir", tmp_path / "outputs")
    for p in (settings.raw_data_dir, settings.processed_data_dir, settings.output_dir):
        p.mkdir(parents=True, exist_ok=True)

    survey_input = tmp_path / "raw" / "smoke_survey"
    _build_synthetic_dji_folder(survey_input)

    def _override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    client = TestClient(app)

    try:
        # 1. Substation -> Feeder -> Survey -> Input Folder -> Scan
        sub_r = client.post("/api/v1/substations", json={"name": "Smoke Sub", "code": "SMK01"})
        assert sub_r.status_code == 201
        sub_id = sub_r.json()["id"]

        fdr_r = client.post(
            f"/api/v1/substations/{sub_id}/feeders",
            json={"name": "Smoke Feeder", "code": "FDR01"},
        )
        assert fdr_r.status_code == 201
        ws_ht = next(w["id"] for w in fdr_r.json()["workspaces"] if w["network_type"] == "HT")

        srv_r = client.post(
            f"/api/v1/workspaces/{ws_ht}/surveys",
            json={"name": "Smoke Run 1"},
        )
        assert srv_r.status_code == 201
        survey_id = srv_r.json()["id"]

        reg_r = client.post(
            f"/api/v1/surveys/{survey_id}/input-folder",
            json={"folder_path": str(survey_input)},
        )
        assert reg_r.status_code == 200

        scan_r = client.post(f"/api/v1/surveys/{survey_id}/scan")
        assert scan_r.status_code == 200
        assert scan_r.json()["summary"]["matched_pairs"] == 1

        # 2. Execute end-to-end orchestrator synchronously with mocked RT-DETR + ConvNeXt models
        reg = ModelRegistry(device="cpu")
        det_spec = reg.config.models["pole_detector"]
        cls_spec = reg.config.models["pole_classifier"]
        reg.register_custom_adapter("pole_detector", _SmokeDetector(det_spec))
        reg.register_custom_adapter("pole_classifier", _SmokeClassifier(cls_spec))

        with TestingSession() as db:
            orch = PipelineOrchestrator(
                db=db,
                model_registry=reg,
                processed_root=settings.processed_data_dir,
                outputs_root=settings.output_dir,
            )
            res = orch.run(
                survey_id,
                prepare_only=False,
                device="cpu",
                sample_interval=2,
                job_config={"target_sampling_fps": 6.0, "sampling_mode": "fixed_fps"},
            )
            assert res["status"] == "completed"

        # 3. Inspect Final Exports & Category Excel Preview via API
        fe_r = client.get(f"/api/v1/surveys/{survey_id}/final-exports")
        assert fe_r.status_code == 200
        fe_data = fe_r.json()
        assert fe_data["generated"] is True
        assert fe_data["validation_report"]["validation_passed"] is True
        assert fe_data["validation_report"]["excel_row_counts_by_category"]["HT"] >= 1

        prev_ht = client.get(f"/api/v1/surveys/{survey_id}/final-exports/preview/HT")
        assert prev_ht.status_code == 200
        assert prev_ht.json()["column_count"] == 81

        # 4. Submit manual HT-LT Composite + PSC Material + Coordinate correction
        assets_r = client.get(f"/api/v1/surveys/{survey_id}/assets")
        assert assets_r.status_code == 200
        asset_list = assets_r.json()
        assert len(asset_list) >= 1
        target_id = asset_list[0]["id"]

        # Reject invalid PSJ spelling via 422
        bad_mat = client.post(
            f"/api/v1/assets/{target_id}/review",
            json={"reviewer": "eng1", "decision": "corrected", "reviewed_material": "PSJ"},
        )
        assert bad_mat.status_code == 422

        rev_r = client.post(
            f"/api/v1/assets/{target_id}/review",
            json={
                "reviewer": "eng1",
                "decision": "corrected",
                "reviewed_class": "ht_lt_composite",
                "reviewed_material": "PSC",
                "reviewed_latitude": 19.83755555,
                "reviewed_longitude": 75.86955555,
                "notes": "Verified composite pole in field check",
            },
        )
        assert rev_r.status_code == 200

        # 5. Regenerate final exports & verify asset re-routed to HT_LT_composite_pole_import.xlsx
        regen_r = client.post(
            f"/api/v1/surveys/{survey_id}/exports/regenerate",
            json={"export_policy": "draft_include_proposed"},
        )
        assert regen_r.status_code == 200
        vr_after = regen_r.json()["exports"]["validation_report"]
        assert vr_after["excel_row_counts_by_category"]["HTLT"] >= 1
        assert vr_after["missing_image_refs_count"] == 0

        # 6. Download HT-LT composite Excel & Complete Survey ZIP over FastAPI
        dl_htlt = client.get(f"/api/v1/surveys/{survey_id}/final-exports/download/ht_lt_composite_excel")
        assert dl_htlt.status_code == 200
        dl_xl_path = tmp_path / "downloaded_htlt.xlsx"
        dl_xl_path.write_bytes(dl_htlt.content)
        wb = openpyxl.load_workbook(dl_xl_path, data_only=True)
        ws = wb.active
        hdrs = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
        assert len(hdrs) == 81
        row_dict = {hdrs[i]: ws.cell(row=2, column=i + 1).value for i in range(len(hdrs))}
        assert row_dict["substation_code"] == "SMK01"
        assert row_dict["pole_category"] == "HTLT"
        assert row_dict["pole_height"] == 11
        assert row_dict["clearance_from_ground"] == 11
        assert row_dict["shared_double_supply"] == "Yes"
        assert row_dict["jumper_type"] == "Aluminium"
        assert row_dict["guarding"] is None
        assert row_dict["pole_type"] == "PSC"
        assert row_dict["pole_number_id"] is None
        assert row_dict["location_code_x"] == "19.83755555"
        assert row_dict["location_code_y"] == "75.86955555"
        assert row_dict["drone_image_reference"].endswith(".jpg")
        wb.close()

        dl_zip = client.get(f"/api/v1/surveys/{survey_id}/final-exports/download/complete_survey_deliverables")
        assert dl_zip.status_code == 200
        zip_file = tmp_path / "complete.zip"
        zip_file.write_bytes(dl_zip.content)
        with zipfile.ZipFile(zip_file) as zf:
            names = zf.namelist()
            assert "excel/HT_LT_composite_pole_import.xlsx" in names
            assert f"images/ht_lt_composite/{row_dict['drone_image_reference']}" in names
            assert "reports/export_validation_report.json" in names
            assert not any(n.endswith((".pt", ".pth", ".db", ".mp4")) for n in names)
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
