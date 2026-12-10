"""End-to-end integration tests for Geotagged Pole Image Processing mode (individual & scene)."""

from __future__ import annotations

import json
import zipfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import openpyxl
import pytest
from fastapi.testclient import TestClient
from PIL import ExifTags, Image
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import settings
from backend.app.database.models import PhysicalAsset, SurveyRun
from backend.app.database.session import Base, get_db
from backend.app.engines.export.final_export_packager import generate_final_export_package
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
from backend.app.workers.pipeline_worker import LocalPipelineWorker


class _SceneDetectorMock(BaseDetectorAdapter):
    """Emits two genuine detections (plus overlapping dup + sub-threshold box) for scene mode tests."""

    def __init__(self, spec: ModelSpec):
        super().__init__(spec, "cpu")
        self._loaded = True

    def load(self) -> None:
        self._loaded = True

    def detect(self, image_bgr: np.ndarray, conf_threshold=None, iou_threshold=None):
        return [
            RawDetection([40.0, 20.0, 120.0, 280.0], 0.91, 0, "electrical_pole"),
            RawDetection([43.0, 24.0, 117.0, 276.0], 0.78, 0, "electrical_pole"),  # Same-image dup -> suppressed
            RawDetection([220.0, 25.0, 300.0, 285.0], 0.87, 0, "electrical_pole"),  # Distinct 2nd pole
            RawDetection([340.0, 120.0, 390.0, 270.0], 0.34, 0, "electrical_pole"),  # Below 0.60 -> dropped
        ]


class _ClassifierMock(BaseClassifierAdapter):
    def __init__(self, spec: ModelSpec):
        super().__init__(spec, "cpu")
        self._loaded = True

    def load(self) -> None:
        self._loaded = True

    def classify(self, full_image_bgr: np.ndarray, top_region_bgr=None):
        return ClassificationPrediction(
            predicted_class="11kv_pole",
            confidence=0.92,
            probabilities={"11kv_pole": 0.92, "33kv_pole": 0.04, "dtc": 0.02, "lt_pole": 0.02},
            model_name=self.spec.name,
            model_version="img-cls-test-v1",
            used_top_region=False,
        )


def _save_geotagged_jpg(
    path: Path,
    arr_rgb: np.ndarray,
    *,
    lat_dms: tuple | None = None,
    lon_dms: tuple | None = None,
    xmp_xml: str | None = None,
) -> None:
    exif = Image.Exif()
    exif[271] = "DJI"
    exif[306] = "2026:12:07 12:10:00"
    exif.get_ifd(ExifTags.IFD.Exif)[36867] = "2026:12:07 12:10:00"
    if lat_dms and lon_dms:
        gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
        gps[1] = "N"
        gps[2] = tuple(Fraction(n, d) for n, d in lat_dms)
        gps[3] = "E"
        gps[4] = tuple(Fraction(n, d) for n, d in lon_dms)
    kwargs: dict = {"format": "JPEG", "quality": 95, "exif": exif.tobytes()}
    if xmp_xml:
        kwargs["xmp"] = xmp_xml.encode("utf-8")
    Image.fromarray(arr_rgb.astype(np.uint8), mode="RGB").save(path, **kwargs)


def _setup_isolated_env(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "image_mode.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _fk_on(conn, _):
        cur = conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.close()

    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    monkeypatch.setattr(settings, "raw_data_dir", tmp_path / "raw")
    monkeypatch.setattr(settings, "processed_data_dir", tmp_path / "processed")
    monkeypatch.setattr(settings, "output_dir", tmp_path / "outputs")
    for d in (settings.raw_data_dir, settings.processed_data_dir, settings.output_dir):
        d.mkdir(parents=True, exist_ok=True)
    return engine, TestingSession


def test_individual_pole_images_e2e_worker_and_unified_exports(tmp_path: Path, monkeypatch):
    engine, TestingSession = _setup_isolated_env(tmp_path, monkeypatch)

    img_dir = tmp_path / "raw" / "pole_photos"
    img_dir.mkdir(parents=True)

    # Photo 1: EXIF GPS + matching XMP (no conflict) + duplicate copy -> auto-consolidated
    arr1 = np.full((240, 120, 3), 150, dtype=np.uint8)
    arr1[:, 50:70, :] = 60
    p1 = img_dir / "pole_exif_01.jpg"
    _save_geotagged_jpg(
        p1,
        arr1,
        lat_dms=((19, 1), (50, 1), (2000, 100)),
        lon_dms=((75, 1), (52, 1), (3000, 100)),
    )
    (img_dir / "pole_exif_01_copy.jpg").write_bytes(p1.read_bytes())

    # Photo 2: Missing GPS -> must still classify and retain for manual coordinate review
    arr2 = np.full((240, 120, 3), 100, dtype=np.uint8)
    arr2[20:220, 40:80, 0] = 210
    p2 = img_dir / "pole_no_gps_02.jpg"
    _save_geotagged_jpg(p2, arr2)

    def _override_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    client = TestClient(app)

    try:
        sub = client.post("/api/v1/substations", json={"name": "ImgSub", "code": "IS01"}).json()
        fdr = client.post(f"/api/v1/substations/{sub['id']}/feeders", json={"name": "ImgFdr", "code": "IF01"}).json()
        ws_ht = next(w["id"] for w in fdr["workspaces"] if w["network_type"] == "HT")

        srv = client.post(
            f"/api/v1/workspaces/{ws_ht}/surveys",
            json={
                "name": "Geotagged Individual Test",
                "input_type": "geotagged_images",
                "image_processing_mode": "individual_pole_images",
                "recursive_scan": True,
            },
        )
        assert srv.status_code == 201
        survey_id = srv.json()["id"]
        assert srv.json()["input_type"] == "geotagged_images"
        assert srv.json()["image_processing_mode"] == "individual_pole_images"

        assert client.post(
            f"/api/v1/surveys/{survey_id}/input-folder",
            json={"folder_path": str(img_dir)},
        ).status_code == 200

        scan_r = client.post(f"/api/v1/surveys/{survey_id}/scan")
        assert scan_r.status_code == 200
        scan_json = scan_r.json()
        assert scan_json["input_type"] == "geotagged_images"
        assert scan_json["summary"]["valid_images"] == 3
        assert scan_json["summary"]["exact_duplicates"] == 1

        # Test real ConvNeXt checkpoint if present locally; else clean mock classifier
        reg = ModelRegistry(device="cpu")
        if not Path("models/classification/pole_type/best.pt").is_file():
            reg.register_custom_adapter("pole_classifier", _ClassifierMock(reg.config.models["pole_classifier"]))
        # Deliberately break detector registration to prove individual_pole_images bypasses RT-DETR!
        reg.register_custom_adapter("pole_detector", _SceneDetectorMock(reg.config.models["pole_detector"]))

        worker = LocalPipelineWorker(max_workers=1, session_factory=TestingSession)
        with TestingSession() as db:
            job = worker.submit_job(
                db,
                survey_run_id=survey_id,
                mode="full",
                device="cpu",
                job_config={
                    "input_type": "geotagged_images",
                    "image_processing_mode": "individual_pole_images",
                    "image_batch_size": 2,
                },
                session_factory=TestingSession,
                model_registry=reg,
                processed_root=settings.processed_data_dir,
                outputs_root=settings.output_dir,
            )
            fut = worker.get_future(job.id)
            assert fut is not None
            fut.result(timeout=60)
        worker.shutdown(wait=True)

        # Verify 2 deduplicated assets persisted WITHOUT fake video/track/SRT fields
        with TestingSession() as db:
            assets = list(
                db.query(PhysicalAsset)
                .filter(PhysicalAsset.survey_run_id == survey_id)
                .order_by(PhysicalAsset.asset_code)
                .all()
            )
            assert len(assets) == 2
            for a in assets:
                assert a.source_type == "geotagged_images"
                assert a.source_video is None
                assert a.source_srt is None
                assert a.source_frame_index is None
                assert a.global_frame_index is None
                assert a.supporting_track_ids_json is None
                assert a.detection_confidence is None  # Bypassed RT-DETR -> never fabricated!
                assert a.source_image_filename is not None
                assert a.predicted_class in {"11kv_pole", "33kv_pole", "lt_pole", "dtc"}

            gps_asset = next(a for a in assets if a.source_image_filename == "pole_exif_01.jpg")
            nogps_asset = next(a for a in assets if a.source_image_filename == "pole_no_gps_02.jpg")
            assert gps_asset.latitude is not None and gps_asset.longitude is not None
            assert gps_asset.coordinate_status == "extracted_image_metadata"
            assert nogps_asset.latitude is None and nogps_asset.longitude is None
            assert nogps_asset.coordinate_status == "unavailable"
            assert nogps_asset.review_required is True

            # Verify 6 image-specific reports generated
            rep_dir = settings.processed_data_dir / survey_id / "reports"
            for rname in (
                "image_input_validation_report.json",
                "image_metadata_extraction_report.json",
                "image_duplicate_report.json",
                "image_geolocation_report.json",
                "image_classification_report.json",
                "image_processing_summary.json",
            ):
                assert (rep_dir / rname).is_file(), f"Missing report: {rname}"

            # Verify Sheet1 category-specific Excel & ZIP image matching
            fin_root = settings.output_dir / survey_id / "final_exports"
            val_rep = json.loads((fin_root / "reports" / "export_validation_report.json").read_text(encoding="utf-8"))
            assert val_rep["schema_column_counts_by_category"] == {"HT": 81, "LT": 107, "DTC": 81, "HTLT": 81}
            assert val_rep["included_assets_count"] == 2
            assert val_rep["missing_image_refs_count"] == 0

            with zipfile.ZipFile(fin_root / "downloads" / "images_all_poles.zip", "r") as zf:
                assert len(zf.namelist()) == 2

            # Verify draft vs approved policy distinction: approve 1, leave 1 pending -> approved_only excludes pending
            repo.record_manual_review(db, gps_asset.id, reviewer="qa", decision="approved", notes="Verified")
            approved_pkg = generate_final_export_package(
                survey_run_id=survey_id,
                survey_name="Geotagged Individual Test",
                out_dir=settings.output_dir / f"{survey_id}_approved",
                asset_rows=repo.build_asset_export_rows(db, survey_id),
                processing_summary={"survey_run_id": survey_id},
                source_rows=[],
                quality_issues=[],
                export_policy="approved_only",
            )
            assert approved_pkg["validation_report"]["included_assets_count"] == 1
            assert approved_pkg["validation_report"]["excluded_assets_count"] == 1
            wb = openpyxl.load_workbook(approved_pkg["excel_paths"]["HT"] if gps_asset.predicted_class in {"11kv_pole", "33kv_pole"} else approved_pkg["excel_paths"]["LT"] if gps_asset.predicted_class == "lt_pole" else approved_pkg["excel_paths"]["DTC"])
            exp_cols = 107 if gps_asset.predicted_class == "lt_pole" else 81
            assert wb.active.max_column == exp_cols and wb.active.max_row == 2
            wb.close()
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_original_scene_images_multi_pole_detection_and_shared_gps_ambiguity(tmp_path: Path, monkeypatch):
    engine, TestingSession = _setup_isolated_env(tmp_path, monkeypatch)
    scene_dir = tmp_path / "raw" / "scenes"
    scene_dir.mkdir(parents=True)

    scene_arr = np.full((300, 420, 3), 130, dtype=np.uint8)
    scene_arr[20:280, 45:115, :] = 40
    scene_arr[25:285, 225:295, :] = 220
    _save_geotagged_jpg(
        scene_dir / "scene_01.jpg",
        scene_arr,
        lat_dms=((19, 1), (51, 1), (1000, 100)),
        lon_dms=((75, 1), (53, 1), (2000, 100)),
    )

    try:
        with TestingSession() as db:
            run = repo.ensure_cli_survey_run(
                db,
                substation_name="SceneSub",
                feeder_name="SceneFdr",
                network_type="HT",
                survey_name="Scene Test",
                source_folder=str(scene_dir),
            )
            repo.register_source_folder(
                db,
                run.id,
                str(scene_dir),
                input_type="geotagged_images",
                image_processing_mode="original_scene_images",
            )

            reg = ModelRegistry(device="cpu")
            reg.register_custom_adapter("pole_detector", _SceneDetectorMock(reg.config.models["pole_detector"]))
            reg.register_custom_adapter("pole_classifier", _ClassifierMock(reg.config.models["pole_classifier"]))

            orch = PipelineOrchestrator(
                db=db,
                model_registry=reg,
                processed_root=settings.processed_data_dir,
                outputs_root=settings.output_dir,
            )
            res = orch.run(
                run.id,
                mode="full",
                device="cpu",
                job_config={
                    "input_type": "geotagged_images",
                    "image_processing_mode": "original_scene_images",
                    "detection_confidence_threshold": 0.60,
                },
            )
            assert res["status"] == "completed"

            assets = list(db.query(PhysicalAsset).filter(PhysicalAsset.survey_run_id == run.id).order_by(PhysicalAsset.asset_code).all())
            # 4 raw boxes -> 1 <0.60 filtered, 1 overlapping dup suppressed -> EXACTLY 2 assets created!
            assert len(assets) == 2
            for a in assets:
                assert a.detection_confidence is not None and float(a.detection_confidence) >= 0.60
                assert a.coordinate_status == "requires_review"
                assert "multi_pole_scene_shared" in (a.coordinate_source or "")
                assert a.review_required is True
                assert "Multiple poles" in (a.review_reason or "")
                assert a.source_video is None and a.supporting_track_ids_json is None

            # Verify identical coordinates across the 2 scene poles WITHOUT artificial coordinate offsets
            assert assets[0].latitude == assets[1].latitude and assets[0].longitude == assets[1].longitude
    finally:
        engine.dispose()
