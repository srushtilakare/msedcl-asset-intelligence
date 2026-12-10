"""Regression tests for electrical pole detection confidence filtering and false-positive reduction."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import settings
from backend.app.database.models import Base, PhysicalAsset
from backend.app.engines.detection.pole_detector import (
    PoleDetectionRecord,
    PoleDetectorEngine,
    is_supported_pole_class,
)
from backend.app.engines.detection.selective_inference import (
    reconcile_same_frame_detections,
    resolve_secondary_inference_config,
)
from backend.app.engines.export.final_export_packager import generate_final_export_package
from backend.app.engines.geolocation.pole_geolocation import estimate_pole_geolocation
from backend.app.engines.models.base import BaseDetectorAdapter, RawDetection
from backend.app.engines.models.config_loader import ModelSpec
from backend.app.engines.models.registry import ModelRegistry
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.tracker import ByteTrackStyleTracker
from backend.app.engines.tracking.view_selector import select_best_top_view_with_report
from backend.app.repositories import pipeline_repository as repo
from backend.app.schemas.pipeline import ProcessSurveyRequest, RuntimeSettingsUpdate
from backend.app.services.pipeline_orchestrator import PipelineOrchestrator
from scripts.replay_asset_association import EXPERIMENT_PRESETS, run_single_experiment


class _MockDetectorAdapter(BaseDetectorAdapter):
    def __init__(self, spec: ModelSpec, outputs: list[RawDetection]) -> None:
        super().__init__(spec, "cpu")
        self._loaded = True
        self._outputs = outputs
        self.calls: list[dict] = []

    def load(self) -> None:
        self._loaded = True

    def get_capabilities(self):
        return {
            "architecture": "rtdetr",
            "active_runtime": "pytorch",
            "resolved_device": "cpu",
            "supports_conf_threshold": True,
            "supports_imgsz": True,
            "supports_max_det": True,
            "supports_iou_nms": False,
            "supports_batch_inference": False,
            "max_batch_size": 1,
            "default_imgsz": 1280,
            "default_conf_threshold": self.spec.confidence_threshold,
            "supported_devices": ["cpu", "cuda"],
        }

    def detect(self, image_bgr, conf_threshold=None, iou_threshold=None, imgsz=None, max_det=None):
        self.calls.append({"conf_threshold": conf_threshold, "imgsz": imgsz, "shape": image_bgr.shape})
        return list(self._outputs)


def _spec(conf: float = 0.60) -> ModelSpec:
    return ModelSpec(
        name="pole_detector",
        task="detection",
        architecture="rtdetr",
        format="pt",
        weights_path="models/detection/RT-detr-best.pt",
        input_width=1280,
        input_height=1280,
        confidence_threshold=conf,
        iou_threshold=0.45,
        model_version="rtdetr_test",
        supported_classes=["electrical_pole"],
        class_mapping={0: "electrical_pole"},
    )


def _det(frame_idx: int, box: list[float], conf: float, ts_ms: float | None = None, cls_name: str = "electrical_pole") -> PoleDetectionRecord:
    return PoleDetectionRecord(
        detection_id=f"d_{frame_idx}_{int(box[0])}",
        frame_index=frame_idx,
        source_frame_index=frame_idx,
        timestamp_ms=float(ts_ms if ts_ms is not None else frame_idx * 500.0),
        playback_timestamp="00:00:00.000",
        bounding_box=list(box),
        detection_confidence=conf,
        detected_class=cls_name,
        source_video="clip_01.mp4",
        source_clip_index=1,
        image_width=1920,
        image_height=1080,
        sharpness_score=90.0,
    )


def test_confidence_boundaries_and_defensive_post_inference_validation() -> None:
    """Reject 0.26, 0.49, non-finite confidences, unsupported classes, and invalid boxes; accept 0.60 and 0.94."""
    raw = [
        RawDetection([100.0, 50.0, 200.0, 400.0], 0.26, 0, "electrical_pole"),
        RawDetection([220.0, 50.0, 320.0, 400.0], 0.49, 0, "electrical_pole"),
        RawDetection([340.0, 50.0, 440.0, 400.0], 0.60, 0, "electrical_pole"),
        RawDetection([460.0, 50.0, 560.0, 400.0], 0.94, 0, "electrical_pole"),
        RawDetection([580.0, 50.0, 680.0, 400.0], math.nan, 0, "electrical_pole"),
        RawDetection([580.0, 50.0, 680.0, 400.0], 1.25, 0, "electrical_pole"),
        RawDetection([700.0, 50.0, 800.0, 400.0], 0.92, 2, "car"),
        RawDetection([820.0, 50.0, 920.0, 400.0], 0.91, 0, "truck"),
        RawDetection([300.0, 200.0, 280.0, 350.0], 0.88, 0, "electrical_pole"),
        RawDetection([2000.0, 50.0, 2100.0, 400.0], 0.88, 0, "electrical_pole"),
    ]
    adapter = _MockDetectorAdapter(_spec(0.60), raw)
    engine = PoleDetectorEngine(
        adapter,
        conf_threshold=0.60,
        acceptance_threshold=0.60,
        filtering_mode="strict_inference",
        imgsz=1280,
    )
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    recs = engine.detect_frame(frame, 0, 0, 0.0, "00:00:00.000", "clip_01.mp4")

    assert adapter.calls[0]["conf_threshold"] == pytest.approx(0.60)
    assert [r.detection_confidence for r in recs] == [0.60, 0.94]

    reasons = [r["reason"] for r in engine.last_rejected_candidates]
    assert reasons.count("below_confidence_threshold") == 2
    assert reasons.count("non_finite_confidence") == 1
    assert reasons.count("invalid_detection") == 1
    assert reasons.count("unsupported_detection_class") == 2
    assert "zero_or_negative_area" in reasons
    assert "out_of_bounds" in reasons
    assert is_supported_pole_class(0, "electrical_pole", adapter.spec) is True
    assert is_supported_pole_class(1, "electrical_pole", adapter.spec) is False
    assert is_supported_pole_class(0, "tree", adapter.spec) is False


def test_two_level_tracking_policy_and_high_cls_cannot_override_low_det() -> None:
    """Low-conf 0.49 supports an existing >=0.60 track, while unmatched 0.26/0.49 cannot create new tracks."""
    raw = [
        RawDetection([100.0, 50.0, 180.0, 450.0], 0.92, 0, "electrical_pole"),  # Track 1 anchor (>=0.60)
        RawDetection([600.0, 50.0, 680.0, 450.0], 0.49, 0, "electrical_pole"),  # Unmatched support candidate (no anchor)
        RawDetection([900.0, 50.0, 980.0, 450.0], 0.26, 0, "electrical_pole"),  # Rejected (<0.35 support)
    ]
    adapter = _MockDetectorAdapter(_spec(0.60), raw)
    engine = PoleDetectorEngine(
        adapter,
        conf_threshold=0.60,
        acceptance_threshold=0.60,
        candidate_collection_threshold=0.25,
        support_threshold=0.35,
        filtering_mode="two_stage_collect",
    )
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    recs0 = engine.detect_frame(frame, 0, 0, 0.0, "00:00:00.000", "clip_01.mp4")

    assert adapter.calls[0]["conf_threshold"] == pytest.approx(0.25)
    assert [r.acceptance_status for r in recs0] == ["accepted", "support_candidate"]

    tracker = ByteTrackStyleTracker(
        high_conf_threshold=0.60,
        low_conf_threshold=0.35,
        iou_threshold=0.30,
        min_hits=2,
        session_id="s1",
        allow_low_confidence_new_tracks=False,
    )
    a0 = tracker.update(0, recs0, frame_timestamp_ms=0.0)
    assert len(a0) == 1  # Unmatched 0.49 did NOT create a new track!

    # Frame 15 (t=500ms): 0.49 observation aligns strongly with Track 1 -> supports existing track
    supp_det = _det(15, [104.0, 52.0, 184.0, 452.0], 0.49, ts_ms=500.0)
    a1 = tracker.update(15, [supp_det], frame_timestamp_ms=500.0)
    assert len(a1) == 1 and a1[0][0] == a0[0][0]

    tracks = tracker.finalize_all()
    assert len(tracks) == 1
    assert tracks[0].hit_count == 2
    assert tracks[0].observations[1].association_method == "low_conf_recovery"
    diag = tracker.get_tracking_diagnostics()
    assert diag["low_conf_support_used_count"] == 1
    assert diag["filtered_low_conf_unmatched_count"] == 1

    # High classification confidence (0.94 dtc) cannot rescue a 0.26 detection rejected before asset creation
    from backend.app.engines.tracking.candidate_verifier import verify_physical_pole_candidate

    low_asset = PhysicalPoleAsset(
        asset_id="POLE-0006",
        supporting_track_ids=[99],
        observations=[],
        association_status="single_observation",
    )
    low_asset.observations = [
        type("Obs", (), {
            "frame_index": 0,
            "source_frame_index": 0,
            "timestamp_ms": 0.0,
            "playback_timestamp": "00:00:00.000",
            "bounding_box": [10.0, 10.0, 50.0, 100.0],
            "detection_confidence": 0.26,
            "detected_class": "electrical_pole",
            "source_video": "clip_01.mp4",
            "source_clip_index": 1,
            "image_width": 1920,
            "image_height": 1080,
            "sharpness_score": 80.0,
            "crop_path": None,
            "evidence_frame_path": None,
            "telemetry": {},
            "session_id": "s1",
        })()
    ]
    ver_low = verify_physical_pole_candidate(
        low_asset,
        classification_info={"predicted_class": "dtc", "classification_confidence": 0.94, "probabilities": {"dtc": 0.94}},
    )
    assert ver_low.verification_status in {"insufficient_observation_evidence", "suspected_false_positive"}
    assert ver_low.review_required is True


def test_adaptive_recovery_tiled_inference_and_reconciliation_respect_acceptance() -> None:
    """Adaptive recovery pass, tiled inference, and reconciliation never bypass acceptance or class rules."""
    sec_cfg = resolve_secondary_inference_config(
        detector_capabilities={"supports_imgsz": True},
        acceptance_confidence_threshold=0.60,
        tile_confidence_threshold=None,
    )
    assert sec_cfg["tile_confidence_threshold"] == pytest.approx(0.60)

    tile_raw = [
        RawDetection([10.0, 10.0, 90.0, 220.0], 0.30, 0, "electrical_pole"),
        RawDetection([110.0, 10.0, 190.0, 220.0], 0.90, 2, "car"),
        RawDetection([210.0, 10.0, 290.0, 220.0], 0.72, 0, "electrical_pole"),
    ]
    adapter = _MockDetectorAdapter(_spec(0.60), tile_raw)
    engine = PoleDetectorEngine(
        adapter,
        conf_threshold=0.60,
        acceptance_threshold=0.60,
        filtering_mode="strict_inference",
        imgsz=640,
    )
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    rec_dets = engine.detect_frame(
        frame, 30, 30, 1000.0, "00:00:01.000", "clip_01.mp4", inference_pass="recovery"
    )
    assert len(rec_dets) == 1 and rec_dets[0].detection_confidence == pytest.approx(0.72)

    tiled_out = engine.detect_tiled_raw(
        frame,
        tile_width=1280,
        tile_height=1080,
        tile_conf_threshold=None,
        max_tiles=1,
    )
    assert adapter.calls[-1]["conf_threshold"] == pytest.approx(0.60)
    assert len(tiled_out["candidates"]) == 1
    assert tiled_out["candidates"][0]["confidence"] == pytest.approx(0.72)

    rec_out = reconcile_same_frame_detections(
        [
            {"bounding_box": [10, 10, 80, 200], "confidence": 0.49, "class_name": "electrical_pole"},
            {"bounding_box": [100, 10, 180, 200], "confidence": 0.91, "class_name": "tree"},
            {"bounding_box": [200, 10, 280, 200], "confidence": 0.75, "class_name": "electrical_pole"},
        ],
        min_confidence=0.60,
        allowed_classes={"electrical_pole"},
    )
    assert rec_out["diagnostics"]["reconciled_count"] == 1
    assert rec_out["diagnostics"]["filtered_invalid_or_rejected_count"] == 2


def test_schema_validation_persistence_export_and_geolocation_preservation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate 0.25-0.95 bounds, orchestrator persistence, export exclusion, cached replay, and geolocation."""
    with pytest.raises(ValidationError):
        ProcessSurveyRequest(detection_confidence_threshold=0.10)
    with pytest.raises(ValidationError):
        ProcessSurveyRequest(detection_confidence_threshold=0.99)
    with pytest.raises(ValidationError):
        RuntimeSettingsUpdate(detection_confidence_threshold=0.15)
    req_ok = ProcessSurveyRequest(detection_confidence_threshold=0.60)
    assert req_ok.detection_confidence_threshold == pytest.approx(0.60)

    input_dir = tmp_path / "survey_in"
    input_dir.mkdir()
    clip = input_dir / "clip_01.mp4"
    srt = input_dir / "clip_01.srt"
    raw_avi = tmp_path / "raw.avi"

    import cv2

    w, h, fps = 640, 360, 24
    writer = cv2.VideoWriter(str(raw_avi), cv2.VideoWriter_fourcc(*"MJPG"), float(fps), (w, h))
    for _ in range(12):
        writer.write(np.zeros((h, w, 3), dtype=np.uint8))
    writer.release()
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(raw_avi), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:00,500\n"
        "<font size=\"28\">SrtCnt : 1, DiffTime : 500ms\n"
        "2025-11-26 10:15:00.000\n"
        "[latitude: 19.85600] [longitude: 75.84600] [rel_alt: 30.0 abs_alt: 45.0]</font>\n",
        encoding="utf-8",
    )

    class _MixedDet(BaseDetectorAdapter):
        def __init__(self, spec: ModelSpec) -> None:
            super().__init__(spec, "cpu")
            self._loaded = True

        def load(self) -> None:
            self._loaded = True

        def detect(self, image_bgr: np.ndarray, conf_threshold=None, imgsz=None, max_det=None):
            return [
                RawDetection([100.0, 40.0, 150.0, 300.0], 0.91, 0, "electrical_pole"),
                RawDetection([400.0, 40.0, 450.0, 300.0], 0.26, 0, "electrical_pole"),
                RawDetection([500.0, 40.0, 550.0, 300.0], 0.49, 0, "electrical_pole"),
                RawDetection([250.0, 40.0, 310.0, 300.0], 0.94, 1, "car"),
            ]

    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "outputs"
    monkeypatch.setattr(settings, "processed_data_dir", proc_dir)
    monkeypatch.setattr(settings, "output_dir", out_dir)
    engine = create_engine(f"sqlite:///{tmp_path / 'conf_test.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    try:
        with SessionLocal() as db:
            run = repo.ensure_cli_survey_run(
                db,
                substation_name="Sub",
                feeder_name="Feed",
                network_type="LT",
                survey_name="ItwaraSynth",
                source_folder=str(input_dir),
            )
            run_id = run.id
            reg = ModelRegistry(device="cpu")
            reg.register_custom_adapter("pole_detector", _MixedDet(reg.config.models["pole_detector"]))
            orch = PipelineOrchestrator(db, model_registry=reg, processed_root=proc_dir, outputs_root=out_dir)
            res = orch.run(
                run_id,
                mode="detect_only",
                sample_interval=4,
                job_config={
                    "mode": "detect_only",
                    "sampling_mode": "legacy_interval",
                    "sample_interval": 4,
                    "detection_confidence_threshold": 0.60,
                    "detection_candidate_collection_threshold": 0.25,
                    "detection_filtering_mode": "two_stage_collect",
                    "tracker_low_conf_threshold": 0.35,
                    "tracker_allow_low_confidence_new_tracks": False,
                    "detection_image_size": 640,
                },
            )
            assert res["status"] == "completed"
            assets = list(db.scalars(select(PhysicalAsset).where(PhysicalAsset.survey_run_id == run_id)).all())
            assert len(assets) == 1
            assert assets[0].detection_confidence == pytest.approx(0.91)
            assert assets[0].latitude == pytest.approx(19.856, abs=1e-4)

        cov = json.loads((proc_dir / run_id / "detections" / "detection_coverage_report.json").read_text(encoding="utf-8"))
        fs = cov["observed_measurements"]["filtering_summary"]
        assert fs["effective_acceptance_threshold"] == pytest.approx(0.60)
        assert fs["unsupported_detector_classes"] >= 1
        assert fs["filtered_low_confidence_detections"] >= 2

        proc_rep = json.loads((proc_dir / run_id / "reports" / "processing_report.json").read_text(encoding="utf-8"))
        assert proc_rep["effective_config"]["detection_confidence_threshold"] == pytest.approx(0.60)
        assert proc_rep["effective_config"]["tracker_allow_low_confidence_new_tracks"] is False
    finally:
        engine.dispose()

    # Export safeguard test: filtered/low-conf rejected and unresolved suspicious items withheld under approved_only
    dummy_img = tmp_path / "pole.jpg"
    import cv2 as _cv2

    _cv2.imwrite(str(dummy_img), np.zeros((120, 60, 3), dtype=np.uint8))
    exp_out = generate_final_export_package(
        out_dir=tmp_path / "exports",
        survey_run_id="run-1",
        survey_name="Itwara",
        processing_summary={"survey_run_id": "run-1"},
        source_rows=[],
        quality_issues=[],
        asset_rows=[
            {
                "asset_id": "POLE-0001",
                "predicted_asset_class": "dtc",
                "detection_confidence": 0.94,
                "classification_confidence": 0.92,
                "latitude": 19.839,
                "longitude": 75.876,
                "coordinate_status": "estimated",
                "classification_image": str(dummy_img),
                "review_decision": "approved",
                "association_status": "confident",
                "review_required": False,
            },
            {
                "asset_id": "POLE-0006",
                "predicted_asset_class": "dtc",
                "detection_confidence": 0.26,
                "classification_confidence": 0.94,
                "latitude": 19.839,
                "longitude": 75.876,
                "coordinate_status": "requires_review",
                "classification_image": str(dummy_img),
                "association_status": "filtered_low_confidence",
                "candidate_verification_status": "filtered_low_confidence",
                "review_required": True,
            },
        ],
        export_policy="approved_only",
        schema_path=None,
    )
    assert exp_out["validation_report"]["included_assets_count"] == 1
    assert exp_out["validation_report"]["excluded_assets_count"] == 1
    assert exp_out["validation_report"]["schema_column_counts_by_category"] == {"HT": 81, "LT": 107, "DTC": 81, "HTLT": 81}

    # Cached replay experiment without running detector inference
    manifest = {"sessions": [{"session_id": "session_001", "clips": []}]}
    cached_dets = {
        "session_001": [
            {
                "detection_id": "d1",
                "frame_index": 0,
                "source_frame_index": 0,
                "timestamp_ms": 0.0,
                "playback_timestamp": "00:00:00.000",
                "bounding_box": [100.0, 50.0, 160.0, 350.0],
                "detection_confidence": 0.94,
                "detected_class": "electrical_pole",
                "source_video": "clip_01.mp4",
                "source_clip_index": 1,
                "image_width": 1920,
                "image_height": 1080,
            },
            {
                "detection_id": "d2",
                "frame_index": 30,
                "source_frame_index": 30,
                "timestamp_ms": 500.0,
                "playback_timestamp": "00:00:00.500",
                "bounding_box": [500.0, 50.0, 560.0, 350.0],
                "detection_confidence": 0.26,
                "detected_class": "electrical_pole",
                "source_video": "clip_01.mp4",
                "source_clip_index": 1,
                "image_width": 1920,
                "image_height": 1080,
            },
        ]
    }
    rep_res = run_single_experiment(
        survey_id="synth",
        survey_dir=tmp_path,
        exp_key="G_conf_060_combined",
        exp_cfg=EXPERIMENT_PRESETS["G_conf_060_combined"],
        session_manifest=manifest,
        detections_by_sid=cached_dets,
        telemetry_by_sid={"session_001": [{"matched_telemetry_index": 0, "global_start_ms": 0.0, "global_end_ms": 500.0, "frame_index": 0, "global_pts_ms": 0.0, "latitude": 19.8395, "longitude": 75.8760, "source_srt": "clip_01.srt"}]},
        frame_map_by_sid={"session_001": {}},
        clip_gaps_by_sid={"session_001": {}},
        cls_by_orig_tid={("session_001", 1): {"asset_code": "POLE-0001", "predicted_class": "dtc", "classification_confidence": 0.92, "probabilities": {"dtc": 0.92}}},
        obs_to_orig_code={("clip_01.mp4", 0, 100.0, 50.0, 160.0, 350.0): "POLE-0001"},
    )
    assert rep_res["counts"]["accepted_detections"] == 1
    assert rep_res["counts"]["filtered_low_confidence_detections"] == 1
    assert rep_res["counts"]["proposed_physical_asset_groups"] == 1

    # Explicit geolocation check after view selection
    asset_geo = PhysicalPoleAsset(
        asset_id="POLE-0001",
        supporting_track_ids=[1],
        association_status="confident",
        observations=[
            type("Obs", (), {
                "frame_index": 0,
                "source_frame_index": 0,
                "timestamp_ms": 0.0,
                "playback_timestamp": "00:00:00.000",
                "bounding_box": [100.0, 50.0, 160.0, 350.0],
                "detection_confidence": 0.94,
                "detected_class": "electrical_pole",
                "source_video": "clip_01.mp4",
                "source_clip_index": 1,
                "image_width": 1920,
                "image_height": 1080,
                "sharpness_score": 80.0,
                "crop_path": str(dummy_img),
                "evidence_frame_path": None,
                "telemetry": {"matched_telemetry_index": 0, "global_pts_ms": 0.0, "latitude": 19.8395, "longitude": 75.8760, "telemetry_match_status": "matched", "telemetry_index": 0},
                "session_id": "session_001",
            })()
        ],
    )
    tv, _, _ = select_best_top_view_with_report(asset_geo)
    geo = estimate_pole_geolocation(asset_geo, tv, [{"matched_telemetry_index": 0, "global_start_ms": 0.0, "global_end_ms": 500.0, "latitude": 19.8395, "longitude": 75.8760, "source_srt": "clip_01.srt"}])
    assert geo.latitude == pytest.approx(19.8395, abs=1e-4)
    assert geo.longitude == pytest.approx(75.8760, abs=1e-4)
