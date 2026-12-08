"""End-to-end integration tests for runtime confidence enforcement, same-frame dedup, tracking, and exports."""

from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path

import cv2
import numpy as np
import openpyxl
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import settings
from backend.app.database.models import PhysicalAsset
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
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.candidate_verifier import verify_physical_pole_candidate
from backend.app.engines.tracking.tracker import TrackObservation
from backend.app.main import app
from backend.app.repositories import pipeline_repository as repo
from backend.app.services.pipeline_orchestrator import PipelineOrchestrator, _resolve_effective_config
from scripts import prepare_hard_negative_dataset as hnm_mod


def _build_dji_clip(folder: Path, frames: int = 12) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    v_path = folder / "DJI_20261207100000_0001_D.MP4"
    s_path = folder / "DJI_20261207100000_0001_D.SRT"
    fps = 5.0
    duration = frames / fps
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=640x480:rate=5/1:duration={duration:.3f}",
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
        s_ms = int(round(i * (1000.0 / fps)))
        e_ms = int(round((i + 1) * (1000.0 / fps)))
        sec = s_ms // 1000
        ms_rem = s_ms % 1000
        blocks.append(
            f"{i + 1}\n"
            f"00:00:{sec:02d},{ms_rem:03d} --> 00:00:{e_ms // 1000:02d},{e_ms % 1000:03d}\n"
            f"FrameCnt: {i + 1}, DiffTime: 200ms\n"
            f"2026-12-07 10:00:{sec:02d}.{ms_rem:03d}\n"
            f"[iso: 100] [shutter: 1/1000] [fnum: 2.8] [ev: 0] [focal_len: 47.40] "
            f"[latitude: {19.837214 + i * 0.00005:.6f}] [longitude: {75.869283 + i * 0.00005:.6f}] [rel_alt: 25.000 abs_alt: 465.000]\n"
        )
    s_path.write_text("\n".join(blocks), encoding="utf-8")


class _ScenarioDetector(BaseDetectorAdapter):
    """Deterministic frame-indexed detector exercising real multi-scenario detections."""

    def __init__(self, spec: ModelSpec):
        super().__init__(spec, "cpu")
        self._loaded = True
        self._call_idx = 0

    def load(self) -> None:
        self._loaded = True

    def detect(self, image_bgr: np.ndarray, conf_threshold=None, iou_threshold=None):
        idx = self._call_idx
        self._call_idx += 1
        # Track A (far left x=60): valid high-conf peak (0.86) + lower-conf clearer frame (0.55) + low support (0.48)
        if idx == 0:
            return [RawDetection([30.0, 40.0, 90.0, 440.0], 0.86, 0, "electrical_pole")]
        if idx == 1:
            return [RawDetection([32.0, 42.0, 92.0, 442.0], 0.55, 0, "electrical_pole")]
        if idx == 2:
            return [RawDetection([34.0, 44.0, 94.0, 444.0], 0.48, 0, "electrical_pole")]
        # Isolated sub-threshold false positives (0.26, 0.49, 0.38): must NOT start tracks
        if idx == 3:
            return [RawDetection([500.0, 220.0, 580.0, 420.0], 0.26, 0, "electrical_pole")]
        if idx == 4:
            return [
                RawDetection([502.0, 222.0, 582.0, 422.0], 0.49, 0, "electrical_pole"),
                RawDetection([200.0, 240.0, 270.0, 430.0], 0.38, 0, "electrical_pole"),
            ]
        # Track B (center x=245): same-frame concentric duplicate boxes (0.91 + 0.78 + 0.41) -> 1 track
        if idx == 6:
            return [
                RawDetection([212.0, 35.0, 278.0, 445.0], 0.91, 0, "electrical_pole"),
                RawDetection([217.0, 42.0, 273.0, 438.0], 0.78, 0, "electrical_pole"),
                RawDetection([215.0, 38.0, 275.0, 442.0], 0.41, 0, "electrical_pole"),
            ]
        if idx == 7:
            return [RawDetection([214.0, 38.0, 280.0, 448.0], 0.88, 0, "electrical_pole")]
        # Tracks C (x=450) & D (x=575): distinct simultaneous side-by-side poles at idx=12..13
        if idx == 12:
            return [
                RawDetection([420.0, 50.0, 480.0, 430.0], 0.89, 0, "electrical_pole"),
                RawDetection([545.0, 50.0, 605.0, 430.0], 0.87, 0, "electrical_pole"),
            ]
        if idx == 13:
            return [
                RawDetection([422.0, 52.0, 482.0, 432.0], 0.85, 0, "electrical_pole"),
                RawDetection([547.0, 52.0, 607.0, 432.0], 0.84, 0, "electrical_pole"),
            ]
        return []


class _ScenarioClassifier(BaseClassifierAdapter):
    def __init__(self, spec: ModelSpec):
        super().__init__(spec, "cpu")
        self._loaded = True

    def load(self) -> None:
        self._loaded = True

    def classify(self, pole_crop_bgr: np.ndarray, top_crop_bgr: np.ndarray | None = None):
        return ClassificationPrediction(
            predicted_class="11kv_pole",
            confidence=0.91,
            probabilities={"11kv_pole": 0.91, "33kv_pole": 0.05, "dtc": 0.02, "lt_pole": 0.02},
            model_name=self.spec.name,
            model_version="e2e-scenario-v1",
            used_top_region=top_crop_bgr is not None,
        )


def test_runtime_defaults_orchestrator_dedup_and_export_e2e(tmp_path: Path, monkeypatch):
    # 1. Verify runtime Settings defaults match experimental 0.50 normal, 0.70 strong, and balanced tracking/dedup enabled
    assert float(settings.detection_confidence_threshold) == pytest.approx(0.50)
    assert float(settings.detection_strong_confidence_threshold) == pytest.approx(0.70)
    assert float(settings.detection_candidate_collection_threshold) == pytest.approx(0.25)
    assert settings.tracker_allow_low_confidence_new_tracks is False
    assert settings.tracker_suppress_same_frame_duplicates is True
    assert settings.tracker_enable_camera_motion_compensation is True
    assert settings.tracklet_association_enabled is True
    assert settings.asset_grouping_auto_merge_enabled is True

    eff_bal = _resolve_effective_config(1, False, {"accuracy_profile": "balanced", "detection_confidence_threshold": 0.50})
    assert eff_bal["tracker_high_conf_threshold"] == pytest.approx(0.50)
    assert eff_bal["detection_strong_confidence_threshold"] == pytest.approx(0.70)
    assert eff_bal["tracker_low_conf_threshold"] == pytest.approx(0.35)
    assert eff_bal["tracker_allow_low_confidence_new_tracks"] is False
    assert eff_bal["tracker_suppress_same_frame_duplicates"] is True
    assert eff_bal["tracker_enable_camera_motion_compensation"] is True
    assert eff_bal["tracklet_association_enabled"] is True
    assert eff_bal["asset_grouping_auto_merge_enabled"] is True

    # 2. Isolated SQLite DB + storage dirs
    db_file = tmp_path / "e2e_runtime.db"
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

    survey_input = tmp_path / "raw" / "itwara_e2e"
    _build_dji_clip(survey_input, frames=14)

    def _override_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    client = TestClient(app)

    try:
        # API settings endpoint exposes runtime thresholds and balanced flags
        set_r = client.get("/api/v1/settings")
        assert set_r.status_code == 200
        rt_cfg = set_r.json()["runtime_configurable"]
        assert float(rt_cfg["detection_confidence_threshold"]) == pytest.approx(0.50)
        assert float(rt_cfg["detection_strong_confidence_threshold"]) == pytest.approx(0.70)
        assert rt_cfg["tracker_allow_low_confidence_new_tracks"] is False
        assert rt_cfg["tracker_suppress_same_frame_duplicates"] is True
        assert rt_cfg["tracklet_association_enabled"] is True
        assert rt_cfg["asset_grouping_auto_merge_enabled"] is True

        sub = client.post("/api/v1/substations", json={"name": "Motibagh Test", "code": "MTB"}).json()
        fdr = client.post(f"/api/v1/substations/{sub['id']}/feeders", json={"name": "Dukhi Test", "code": "DN"}).json()
        ws_ht = next(w["id"] for w in fdr["workspaces"] if w["network_type"] == "HT")
        srv = client.post(f"/api/v1/workspaces/{ws_ht}/surveys", json={"name": "E2E Runtime Fix"}).json()
        survey_id = srv["id"]

        assert client.post(f"/api/v1/surveys/{survey_id}/input-folder", json={"folder_path": str(survey_input)}).status_code == 200
        assert client.post(f"/api/v1/surveys/{survey_id}/scan").status_code == 200

        reg = ModelRegistry(device="cpu")
        det_spec = reg.config.models["pole_detector"]
        cls_spec = reg.config.models["pole_classifier"]
        reg.register_custom_adapter("pole_detector", _ScenarioDetector(det_spec))
        reg.register_custom_adapter("pole_classifier", _ScenarioClassifier(cls_spec))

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
                sample_interval=1,
                job_config={
                    "accuracy_profile": "balanced",
                    "detection_confidence_threshold": 0.60,
                    "sampling_mode": "every_n_frames",
                    "sample_interval": 1,
                    "adaptive_recovery_enabled": False,
                    "high_res_recovery_enabled": False,
                    "tiled_inference_enabled": False,
                },
            )
            assert res["status"] == "completed"

        # Inspect coverage & tracking reports
        cov_rep = json.loads((settings.processed_data_dir / survey_id / "detections" / "detection_coverage_report.json").read_text(encoding="utf-8"))
        filt_sum = cov_rep["observed_measurements"]["filtering_summary"]
        assert filt_sum["effective_acceptance_threshold"] == pytest.approx(0.60)
        assert filt_sum["allow_low_confidence_new_tracks"] is False

        trk_rep = json.loads((settings.processed_data_dir / survey_id / "tracks" / "tracking_quality_report.json").read_text(encoding="utf-8"))
        assert trk_rep["diagnostics"]["rejected_reasons_breakdown"]["same_frame_duplicate_box"] >= 2
        assert trk_rep["summary"]["isolated_low_confidence_tracks"] == 0

        # Must yield EXACTLY 4 assets: Track A, Track B (deduped), Track C, Track D (simultaneous conflict preserved)
        with TestingSession() as db:
            db_assets = list(db.query(PhysicalAsset).filter(PhysicalAsset.survey_run_id == survey_id).order_by(PhysicalAsset.asset_code).all())
            grp_dec = (settings.processed_data_dir / survey_id / "assets" / "asset_grouping_decisions.jsonl").read_text(encoding="utf-8")
            assert len(db_assets) == 4, (
                f"Expected 4 assets, got {[(a.asset_code, a.supporting_track_ids_json, a.global_frame_index, a.detection_confidence) for a in db_assets]}; "
                f"grouping_decisions={grp_dec}"
            )
            for pa in db_assets:
                assert float(pa.detection_confidence) >= 0.60
                ev_path = settings.processed_data_dir / survey_id / "assets" / pa.asset_code / "evidence.json"
                assert ev_path.is_file()
                ev_data = json.loads(ev_path.read_text(encoding="utf-8"))
                am = ev_data.get("acceptance_metrics") or {}
                assert float(am["max_detection_confidence"]) >= 0.60
                assert int(am["accepted_observation_count"]) >= 1

            # Verify draft vs approved exports & ZIP/Excel parity
            rows = repo.build_asset_export_rows(db, survey_id)
            draft_pkg = generate_final_export_package(
                survey_run_id=survey_id,
                survey_name="E2E Runtime Fix",
                out_dir=settings.output_dir / survey_id,
                asset_rows=rows,
                processing_summary={"survey_run_id": survey_id},
                source_rows=[],
                quality_issues=[],
                export_policy="draft_include_proposed",
            )
            assert draft_pkg["validation_report"]["included_assets_count"] == 4
            assert "DRAFT" in draft_pkg["validation_report"]["policy_label"]

            with zipfile.ZipFile(draft_pkg["zip_paths"]["images_11kv_pole"], "r") as zf:
                assert len(zf.namelist()) == 4
            wb = openpyxl.load_workbook(draft_pkg["excel_paths"]["HT"])
            assert wb.active.max_row == 5 and wb.active.max_column == 115
            wb.close()

            # Approve 3 assets, reject 1 asset, verify approved_only excludes the rejected/unreviewed one cleanly
            for pa in db_assets[:3]:
                repo.record_manual_review(db, pa.id, reviewer="qa", decision="confirm_pole", notes="Verified pole")
            repo.record_manual_review(db, db_assets[3].id, reviewer="qa", decision="reject_non_pole", false_positive_category="pipes", notes="Non-pole pipe")

            rows_after = repo.build_asset_export_rows(db, survey_id)
            approved_pkg = generate_final_export_package(
                survey_run_id=survey_id,
                survey_name="E2E Runtime Fix",
                out_dir=settings.output_dir / f"{survey_id}_approved",
                asset_rows=rows_after,
                processing_summary={"survey_run_id": survey_id},
                source_rows=[],
                quality_issues=[],
                export_policy="approved_only",
            )
            assert approved_pkg["validation_report"]["included_assets_count"] == 3
            assert approved_pkg["validation_report"]["excluded_assets_count"] == 1
            assert "APPROVED" in approved_pkg["validation_report"]["policy_label"]
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_circular_non_pole_verifier_and_seven_negative_categories(tmp_path: Path, monkeypatch):
    # Construct synthetic near-square circular target image (like rusty drum/tank lid)
    circ_img = np.full((140, 140, 3), 210, dtype=np.uint8)
    cv2.circle(circ_img, (70, 70), 48, (40, 40, 40), -1)
    circ_path = tmp_path / "circular_drum.jpg"
    cv2.imwrite(str(circ_path), circ_img)

    obs = TrackObservation(
        frame_index=2398,
        source_frame_index=700,
        timestamp_ms=23333.0,
        playback_timestamp="00:00:23.333",
        bounding_box=[400.0, 300.0, 540.0, 440.0],
        detection_confidence=0.567,
        detected_class="electrical_pole",
        source_video="clip.mp4",
        source_clip_index=1,
        image_width=1920,
        image_height=1080,
        crop_path=str(circ_path),
    )
    asset = PhysicalPoleAsset(
        asset_id="POLE-0141",
        supporting_track_ids=[99],
        observations=[obs],
        association_status="single_observation",
    )
    res = verify_physical_pole_candidate(
        asset,
        crop_image_path=str(circ_path),
        classification_info={"predicted_class": "lt_pole", "classification_confidence": 0.68},
        config={"verification_min_det_confidence": 0.60, "verification_low_conf_threshold": 0.35},
    )
    assert "circular_non_pole_structure_cue" in res.heuristic_flags
    assert res.verification_status == "suspected_false_positive"
    assert res.verification_label == "Suspicious non-pole candidate"
    assert res.review_required is True

    # Verify 7 standardized confirmed_negatives subdirectories are scaffolded and unreviewed stays separate
    hnm_out = tmp_path / "hnm"
    for cat in hnm_mod.HARD_NEGATIVE_CATEGORIES:
        assert isinstance(cat, str)
    # Minimal isolated DB check for hard negative prep
    db_file = tmp_path / "hnm.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    TestSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    monkeypatch.setattr(settings, "processed_data_dir", tmp_path / "processed")
    monkeypatch.setattr(hnm_mod, "SessionLocal", TestSession)
    with TestSession() as db:
        run = repo.ensure_cli_survey_run(db, substation_name="S", feeder_name="F", network_type="LT", survey_name="T", source_folder=str(tmp_path))
        rep = hnm_mod.prepare_hard_negative_mining(run.id, output_root=hnm_out)
        assert len(rep["confirmed_negative_categories"]) == 7
        for cat in rep["confirmed_negative_categories"]:
            assert (hnm_out / "confirmed_negatives" / cat).is_dir()
    engine.dispose()
