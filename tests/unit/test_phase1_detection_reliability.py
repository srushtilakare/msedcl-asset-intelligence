"""Phase 1 Regression Tests — Detection Reliability, 0.50 Threshold, Tiers, Strategies, Recovery & Temporal Verification."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pytest

from backend.app.core.config import settings
from backend.app.engines.detection.adaptive_recovery import detect_recovery_windows, resolve_adaptive_recovery_config
from backend.app.engines.detection.pole_detector import (
    PoleDetectionRecord,
    PoleDetectorEngine,
    classify_detection_confidence_tier,
    validate_detection_configuration,
)
from backend.app.engines.detection.selective_inference import (
    plan_secondary_inference_targets,
    reconcile_same_frame_detections,
    resolve_secondary_inference_config,
)
from backend.app.engines.models.base import BaseDetectorAdapter, RawDetection
from backend.app.engines.models.config_loader import ModelSpec
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset, group_physical_pole_assets, resolve_asset_grouping_config
from backend.app.engines.tracking.candidate_verifier import (
    suppress_same_frame_duplicate_detections,
    verify_physical_pole_candidate,
)
from backend.app.engines.tracking.tracker import ByteTrackStyleTracker, TrackObservation
from backend.app.services.pipeline_orchestrator import _resolve_effective_config


class _StrategyMockDetector(BaseDetectorAdapter):
    def __init__(self, spec: ModelSpec, raw_preds: list[RawDetection]) -> None:
        super().__init__(spec, "cpu")
        self._loaded = True
        self._raw = raw_preds
        self.calls: list[dict] = []

    def load(self) -> None:
        self._loaded = True

    def get_capabilities(self) -> dict:
        return {
            "architecture": "rtdetr",
            "active_runtime": "mock",
            "resolved_device": "cpu",
            "supports_conf_threshold": True,
            "supports_imgsz": True,
            "supports_max_det": True,
            "supports_iou_nms": False,
            "supports_batch_inference": False,
            "max_batch_size": 1,
            "default_imgsz": 1280,
            "default_conf_threshold": 0.50,
            "supported_devices": ["cpu"],
        }

    def detect(self, image_bgr, conf_threshold=None, iou_threshold=None, imgsz=None, max_det=None):
        eff = float(conf_threshold if conf_threshold is not None else 0.50)
        self.calls.append({"conf_threshold": eff, "imgsz": imgsz, "shape": image_bgr.shape})
        return [r for r in self._raw if float(r.confidence) >= eff]


def _spec() -> ModelSpec:
    return ModelSpec(
        name="pole_detector",
        task="detection",
        architecture="rtdetr",
        format="pt",
        weights_path="models/detection/RT-detr-best.pt",
        input_width=1280,
        input_height=1280,
        confidence_threshold=0.50,
        iou_threshold=0.45,
        model_version="rtdetr_phase1_test",
        supported_classes=["electrical_pole"],
        class_mapping={0: "electrical_pole"},
    )


def _det(fi: int, box: list[float], conf: float, *, ts_ms: float | None = None, crop_path: str | None = None) -> PoleDetectionRecord:
    return PoleDetectionRecord(
        detection_id=f"d_{fi}_{int(box[0])}_{round(conf,3)}",
        frame_index=fi,
        source_frame_index=fi,
        timestamp_ms=float(ts_ms if ts_ms is not None else fi * 500.0),
        playback_timestamp=f"00:00:{fi:02d}.000",
        bounding_box=list(box),
        detection_confidence=conf,
        detected_class="electrical_pole",
        source_video="clip.mp4",
        source_clip_index=1,
        image_width=1920,
        image_height=1080,
        sharpness_score=100.0,
        crop_path=crop_path,
    )


def test_phase1_runtime_defaults_and_tier_boundaries() -> None:
    """Verify experimental 0.50/0.70/0.25/0.35 defaults and exact boundary confidence tiering."""
    assert float(settings.detection_confidence_threshold) == pytest.approx(0.50)
    assert float(settings.detection_strong_confidence_threshold) == pytest.approx(0.70)
    assert float(settings.detection_candidate_collection_threshold) == pytest.approx(0.25)
    assert float(settings.tracker_high_conf_threshold) == pytest.approx(0.50)
    assert float(settings.tracker_low_conf_threshold) == pytest.approx(0.35)
    assert settings.tracker_allow_low_confidence_new_tracks is False

    eff = _resolve_effective_config(1, False, None)
    assert eff["detection_confidence_threshold"] == pytest.approx(0.50)
    assert eff["detection_strong_confidence_threshold"] == pytest.approx(0.70)
    assert eff["detection_candidate_collection_threshold"] == pytest.approx(0.25)
    assert eff["tracker_high_conf_threshold"] == pytest.approx(0.50)
    assert eff["tracker_low_conf_threshold"] == pytest.approx(0.35)
    assert eff["tracker_allow_low_confidence_new_tracks"] is False

    t_below = classify_detection_confidence_tier(0.249)
    t_weak_rec = classify_detection_confidence_tier(0.25)
    t_weak_supp = classify_detection_confidence_tier(0.499)
    t_mod_exact = classify_detection_confidence_tier(0.50)
    t_mod_high = classify_detection_confidence_tier(0.699)
    t_strong_exact = classify_detection_confidence_tier(0.70)

    assert t_below["confidence_tier"] == "ignored"
    assert t_weak_rec["confidence_tier"] == "weak_recovery_candidate"
    assert t_weak_supp["confidence_tier"] == "weak_support_candidate"
    assert t_weak_supp["eligible_for_normal_tracking"] is False
    assert t_weak_supp["eligible_for_track_support"] is True
    assert t_mod_exact["confidence_tier"] == "moderate_candidate"
    assert t_mod_exact["eligible_for_normal_tracking"] is True
    assert t_mod_high["confidence_tier"] == "moderate_candidate"
    assert t_strong_exact["confidence_tier"] == "strong_candidate"
    assert t_strong_exact["requires_verification"] is True


def test_strategy_a_strict_vs_strategy_b_two_stage_reporting_and_weak_isolation() -> None:
    """Compare Strategy A (strict 0.50) vs Strategy B (0.25 collect / 0.50 accept) accurately without fabricated claims."""
    raw = [
        RawDetection([100.0, 40.0, 180.0, 420.0], 0.70, 0, "electrical_pole"),  # strong boundary
        RawDetection([300.0, 40.0, 380.0, 420.0], 0.50, 0, "electrical_pole"),  # exact normal boundary (moderate)
        RawDetection([500.0, 40.0, 580.0, 420.0], 0.42, 0, "electrical_pole"),  # weak support
        RawDetection([700.0, 40.0, 780.0, 420.0], 0.28, 0, "electrical_pole"),  # weak recovery
        RawDetection([900.0, 40.0, 980.0, 420.0], 0.20, 0, "electrical_pole"),  # ignored
    ]
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    # Strategy A: strict_inference @ 0.50 -> sub-0.50 unavailable from primary inference
    ad_a = _StrategyMockDetector(_spec(), raw)
    eng_a = PoleDetectorEngine(
        ad_a,
        acceptance_threshold=0.50,
        strong_threshold=0.70,
        candidate_collection_threshold=0.25,
        support_threshold=0.35,
        filtering_mode="strict_inference",
    )
    recs_a = eng_a.detect_frame(frame, 0, 0, 0.0, "00:00:00.000", "clip.mp4")
    val_a = validate_detection_configuration(ad_a, conf_threshold=0.50, filtering_mode="strict_inference")
    assert ad_a.calls[0]["conf_threshold"] == pytest.approx(0.50)
    assert val_a["effective_config"]["model_inference_confidence_threshold"] == pytest.approx(0.50)
    assert val_a["effective_config"]["sub_acceptance_candidates_available_from_primary"] is False
    assert [r.confidence_tier for r in recs_a] == ["strong_candidate", "moderate_candidate"]

    # Strategy B: two_stage_collect @ 0.25 -> retains weak support for tracking, never solo assets
    ad_b = _StrategyMockDetector(_spec(), raw)
    eng_b = PoleDetectorEngine(
        ad_b,
        acceptance_threshold=0.50,
        strong_threshold=0.70,
        candidate_collection_threshold=0.25,
        support_threshold=0.35,
        filtering_mode="two_stage_collect",
    )
    recs_b = eng_b.detect_frame(frame, 0, 0, 0.0, "00:00:00.000", "clip.mp4")
    val_b = validate_detection_configuration(ad_b, conf_threshold=0.50, filtering_mode="two_stage_collect")
    assert ad_b.calls[0]["conf_threshold"] == pytest.approx(0.25)
    assert val_b["effective_config"]["model_inference_confidence_threshold"] == pytest.approx(0.25)
    assert val_b["effective_config"]["sub_acceptance_candidates_available_from_primary"] is True
    assert [(r.acceptance_status, r.confidence_tier) for r in recs_b] == [
        ("accepted", "strong_candidate"),
        ("accepted", "moderate_candidate"),
        ("support_candidate", "weak_support_candidate"),
    ]

    tracker = ByteTrackStyleTracker(
        high_conf_threshold=0.50,
        low_conf_threshold=0.35,
        allow_low_confidence_new_tracks=False,
    )
    assigned0 = tracker.update(0, recs_b, frame_timestamp_ms=0.0)
    assert len(assigned0) == 2  # unmatched 0.42 weak candidate MUST NOT initialize a new track

    # Frame 1: 0.42 supports existing moderate 0.50 track cleanly
    assigned1 = tracker.update(1, [_det(1, [302.0, 42.0, 382.0, 422.0], 0.42, ts_ms=500.0)], frame_timestamp_ms=500.0)
    assert len(assigned1) == 1
    tracks = tracker.finalize_all()
    assert len(tracks) == 2
    assert tracker.get_tracking_diagnostics()["low_conf_support_used_count"] == 1
    assert tracker.get_tracking_diagnostics()["filtered_low_conf_unmatched_count"] == 1


def test_moderate_retention_temporal_verification_and_same_frame_dedup(tmp_path: Path) -> None:
    """Verify moderate [0.50..0.70) retention, strong still verified, same-frame non-inflation, and appearance checks."""
    img1 = np.full((160, 40, 3), 180, dtype=np.uint8)
    img1[:, 15:25, :] = 60
    p1 = tmp_path / "c1.jpg"
    p2 = tmp_path / "c2.jpg"
    cv2.imwrite(str(p1), img1)
    cv2.imwrite(str(p2), img1)

    # Moderate multi-observation track (0.54, 0.58, 0.56 across 1.0s) -> supported_pole_candidate (NOT rejected for < 0.70!)
    tracker = ByteTrackStyleTracker(high_conf_threshold=0.50, low_conf_threshold=0.35, min_hits=2)
    tracker.update(0, [_det(0, [100.0, 20.0, 140.0, 180.0], 0.54, ts_ms=0.0, crop_path=str(p1))], frame_timestamp_ms=0.0)
    tracker.update(1, [_det(1, [102.0, 22.0, 142.0, 182.0], 0.58, ts_ms=500.0, crop_path=str(p2))], frame_timestamp_ms=500.0)
    tracker.update(2, [_det(2, [104.0, 24.0, 144.0, 184.0], 0.56, ts_ms=1000.0, crop_path=str(p2))], frame_timestamp_ms=1000.0)
    tracks = tracker.finalize_all()
    grp = group_physical_pole_assets(tracks, config=resolve_asset_grouping_config(acceptance_threshold=0.50, strong_threshold=0.70))
    assert len(grp["assets"]) == 1
    mod_asset = grp["assets"][0]
    assert mod_asset.confidence_tier == "moderate_candidate"
    assert mod_asset.median_detection_confidence == pytest.approx(0.56)

    v_mod = verify_physical_pole_candidate(mod_asset, config={"verification_min_det_confidence": 0.50, "verification_strong_det_confidence": 0.70})
    assert v_mod.verification_status == "supported_pole_candidate"
    assert v_mod.temporal_evidence["independent_temporal_observations"] == 3
    assert v_mod.temporal_evidence["observations_ge_0_50"] == 3
    assert v_mod.temporal_evidence["observations_ge_0_70"] == 0
    assert v_mod.temporal_evidence["appearance_consistency"]["available"] is True
    assert float(v_mod.temporal_evidence["appearance_consistency"]["mean_combined_similarity"]) >= 0.90

    # Overlapping detections on the SAME frame cannot inflate independent temporal support
    dup_obs_1 = TrackObservation(0, 0, 0.0, "00:00:00.000", [10, 10, 50, 150], 0.88, "electrical_pole", "c.mp4", 1, 1920, 1080, crop_path=str(p1))
    dup_obs_2 = TrackObservation(0, 0, 0.0, "00:00:00.000", [12, 12, 48, 148], 0.85, "electrical_pole", "c.mp4", 1, 1920, 1080, crop_path=str(p1))
    strong_single_frame_asset = PhysicalPoleAsset(asset_id="POLE-STRONG", supporting_track_ids=[1], observations=[dup_obs_1, dup_obs_2], association_status="single_observation")
    v_strong = verify_physical_pole_candidate(strong_single_frame_asset, config={"verification_min_det_confidence": 0.50, "verification_strong_det_confidence": 0.70})
    assert v_strong.temporal_evidence["independent_temporal_observations"] == 1
    assert v_strong.verification_status == "requires_pole_verification"
    assert v_strong.manual_override is False  # Strong >= 0.70 is never automatically confirmed!

    kept, sup = suppress_same_frame_duplicate_detections([_det(0, [10, 10, 50, 150], 0.88), _det(0, [12, 12, 48, 148], 0.85)])
    assert len(kept) == 1 and len(sup) == 1


def test_recovery_triggers_resolutions_and_tiling_coordinate_consistency() -> None:
    """Verify moderate-confidence, empty-frame, isolated/fragmented triggers + 640/960/1280 + tiled coords."""
    ad = _StrategyMockDetector(_spec(), [RawDetection([10.0, 20.0, 50.0, 140.0], 0.62, 0, "electrical_pole")])
    for imgsz in (640, 960, 1280):
        cfg_val = validate_detection_configuration(ad, conf_threshold=0.50, imgsz=imgsz)
        assert cfg_val["effective_config"]["imgsz"] == imgsz

    sampled = [
        {"global_frame_index": 0, "source_clip_index": 1, "timestamp_ms": 0.0, "detections_count": 0, "status": "processed"},
        {"global_frame_index": 30, "source_clip_index": 1, "timestamp_ms": 1000.0, "detections_count": 1, "status": "processed"},
        {"global_frame_index": 60, "source_clip_index": 1, "timestamp_ms": 2000.0, "detections_count": 0, "status": "processed"},
        {"global_frame_index": 90, "source_clip_index": 1, "timestamp_ms": 3000.0, "detections_count": 0, "status": "processed"},
        {"global_frame_index": 120, "source_clip_index": 1, "timestamp_ms": 4000.0, "detections_count": 0, "status": "processed"},
        {"global_frame_index": 150, "source_clip_index": 1, "timestamp_ms": 5000.0, "detections_count": 0, "status": "processed"},
    ]
    raw_by_f = {
        30: [{"detection_confidence": 0.58, "bounding_box": [100.0, 100.0, 140.0, 220.0], "image_width": 3840, "image_height": 2160}],
    }
    sec_cfg = resolve_secondary_inference_config(
        detector_capabilities=ad.get_capabilities(),
        source_width=3840,
        source_height=2160,
        tiled_inference_enabled=True,
        acceptance_confidence_threshold=0.50,
        empty_interval_seconds=2.5,
    )
    sec_cfg["strong_conf_threshold"] = 0.70
    plan = plan_secondary_inference_targets(sampled, raw_by_f, sec_cfg, tile_grid_size=6)
    targets = {t["global_frame_index"]: t for t in plan["selected_targets"]}
    assert 30 in targets
    assert "moderate_confidence_detection" in targets[30]["trigger_reasons"]
    assert "isolated_or_fragmented_pole" in targets[30]["trigger_reasons"]
    assert any("empty_detection_interval" in t["trigger_reasons"] for t in plan["selected_targets"])

    # Tiled coordinates transform back to 3840x2160 frame coordinates accurately without exceeding bounds
    eng = PoleDetectorEngine(ad, acceptance_threshold=0.50, filtering_mode="strict_inference")
    frame_4k = np.zeros((2160, 3840, 3), dtype=np.uint8)
    tres = eng.detect_tiled_raw(frame_4k, tile_width=1280, tile_height=1280, overlap_x=0.20, overlap_y=0.20, max_tiles=2)
    assert tres["tiles_processed"] == 2
    assert len(tres["candidates"]) == 2
    recon = reconcile_same_frame_detections(tres["candidates"], min_confidence=0.50)
    assert recon["diagnostics"]["reconciled_count"] == 2
    for c in recon["consolidated_candidates"]:
        assert 0.0 <= c["bounding_box"][0] < c["bounding_box"][2] <= 3840.0
        assert 0.0 <= c["bounding_box"][1] < c["bounding_box"][3] <= 2160.0

    # Adaptive recovery config & windows pick up moderate and fragmented detections cleanly
    a_cfg = resolve_adaptive_recovery_config(enabled=True, low_conf_threshold=0.50, empty_interval_seconds=2.0)
    a_cfg["strong_conf_threshold"] = 0.70
    fmap = [{"global_frame_index": f["global_frame_index"], "source_clip_index": 1, "global_pts_ms": f["timestamp_ms"], "session_id": "s1"} for f in sampled]
    wins = detect_recovery_windows(
        "s1",
        fmap,
        sampled,
        [{"frame_index": 30, "detection_confidence": 0.58, "bounding_box": [100, 100, 140, 220], "image_width": 3840, "image_height": 2160}],
        [{"clip_index": 1, "start_offset_ms": 0.0, "end_offset_ms": 5000.0}],
        a_cfg,
    )
    all_reasons = {r for w in wins for r in w["trigger_reasons"]}
    assert "moderate_confidence_detection" in all_reasons
    assert "fragmented_or_short_duration_detection" in all_reasons


def test_frontend_and_backend_threshold_constants_aligned() -> None:
    """Ensure frontend ProcessingConfigPanel defaults match backend 0.50 normal & 0.70 strong settings."""
    panel_txt = Path("frontend/components/processing/ProcessingConfigPanel.tsx").read_text(encoding="utf-8")
    assert "detection_confidence_threshold: 0.5" in panel_txt
    assert "detection_strong_confidence_threshold: 0.7" in panel_txt
    assert 'detection_filtering_mode: "two_stage_collect"' in panel_txt
    assert "tracker_low_conf_threshold: 0.35" in panel_txt
    assert "tracker_allow_low_confidence_new_tracks: false" in panel_txt
