"""Focused Phase 3A tests for RT-DETR configuration, bbox correctness, coverage diagnostics, and evaluation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from backend.app.engines.detection.coverage import build_detection_coverage_report
from backend.app.engines.detection.evaluator import (
    evaluate_frame_detections,
    load_detections_jsonl,
    load_yolo_annotations_dir,
)
from backend.app.engines.detection.pole_detector import (
    PoleDetectorEngine,
    diagnose_and_clip_bbox,
    validate_detection_configuration,
)
from backend.app.engines.models.adapters import RTDETRDetectorAdapter
from backend.app.engines.models.base import BaseDetectorAdapter, RawDetection
from backend.app.engines.models.config_loader import ModelSpec


class _MockRTDETRAdapter(BaseDetectorAdapter):
    def __init__(self, spec: ModelSpec, raw_boxes: list[RawDetection]):
        super().__init__(spec, "cpu")
        self._loaded = True
        self._raw = raw_boxes
        self.last_kwargs: dict = {}
        self.last_infer_timings = {"preprocess_s": 0.002, "inference_s": 0.015, "postprocess_s": 0.001}
        self.last_effective_imgsz = 1280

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
        self.last_kwargs = {
            "conf_threshold": conf_threshold,
            "iou_threshold": iou_threshold,
            "imgsz": imgsz,
            "max_det": max_det,
        }
        return self._raw


def _rtdetr_spec() -> ModelSpec:
    return ModelSpec(
        name="pole_detector",
        task="detection",
        architecture="rtdetr",
        format="pt",
        weights_path="models/detection/RT-detr-best.pt",
        input_width=1280,
        input_height=1280,
        confidence_threshold=0.35,
        iou_threshold=0.45,
        model_version="rtdetr_test",
        class_mapping={0: "electrical_pole"},
    )


def test_config_validation_reports_unsupported_rtdetr_and_batch_options():
    spec = _rtdetr_spec()
    adapter = _MockRTDETRAdapter(spec, [])
    val = validate_detection_configuration(
        adapter,
        conf_threshold=0.25,
        iou_threshold=0.45,
        imgsz=960,
        max_det=100,
        batch_size=4,
        sampling_mode="fixed_fps",
        target_sampling_fps=2.0,
    )
    opt_names = {u["option"] for u in val["unsupported_options"]}
    assert "iou_threshold" in opt_names
    assert "detection_batch_size" in opt_names
    assert val["effective_config"]["iou_threshold"] is None
    assert val["effective_config"]["batch_size"] == 1
    assert val["effective_config"]["imgsz"] == 960
    assert val["effective_config"]["max_det"] == 100

    # Also verify RTDETRDetectorAdapter declares supports_iou_nms=False
    real_adapter = RTDETRDetectorAdapter(spec, resolved_device="cpu")
    assert real_adapter.get_capabilities()["supports_iou_nms"] is False

    with pytest.raises(ValueError):
        validate_detection_configuration(adapter, conf_threshold=1.5)


def test_bbox_scaling_clipping_invalid_rejection_and_nearby_poles_preserved():
    spec = _rtdetr_spec()
    # Two nearby/overlapping poles (IoU ~ 0.6) PLUS invalid boxes
    raw = [
        RawDetection([50.0, 20.0, 100.0, 170.0], 0.85, 0, "electrical_pole"),
        RawDetection([58.0, 22.0, 108.0, 172.0], 0.72, 0, "electrical_pole"),  # heavy overlap, must NOT be NMS-suppressed for RT-DETR!
        RawDetection([-10.0, 10.0, 30.0, 100.0], 0.30, 0, "electrical_pole"),  # low_confidence_candidate, clipped to x1=0
        RawDetection([100.0, 100.0, 90.0, 150.0], 0.90, 0, "electrical_pole"),  # zero/negative width
        RawDetection([math.nan, 10.0, 50.0, 50.0], 0.90, 0, "electrical_pole"),  # non-finite
        RawDetection([999.0, 10.0, 1050.0, 50.0], 0.90, 0, "electrical_pole"),  # out of bounds
        RawDetection([10.0, 10.0, 20.0, 50.0], 0.10, 0, "electrical_pole"),  # below conf_threshold=0.25
    ]
    adapter = _MockRTDETRAdapter(spec, raw)
    engine = PoleDetectorEngine(adapter, conf_threshold=0.25, imgsz=1280, max_det=50)

    # Resized inference image (320x180) vs original frame (640x360) -> scale_x=2.0, scale_y=2.0
    infer_img = np.full((180, 320, 3), 120, dtype=np.uint8)
    orig_img = np.full((360, 640, 3), 120, dtype=np.uint8)
    recs = engine.detect_frame(
        image_bgr=infer_img,
        global_frame_index=42,
        source_frame_index=12,
        timestamp_ms=1400.0,
        playback_timestamp="00:00:01.400",
        source_video="C:/data/Clip_02.MP4",
        source_clip_index=2,
        original_width=640,
        original_height=360,
        crops_dir=None,
        evidence_dir=None,
        original_image_bgr=orig_img,
        source_playback_timestamp="00:00:00.400",
        master_playback_timestamp="00:00:01.400",
        synchronization_status="matched",
    )

    assert adapter.last_kwargs["iou_threshold"] is None  # RT-DETR must not receive YOLO NMS IoU
    assert len(recs) == 3  # Both overlapping poles + clipped low-conf candidate preserved
    assert recs[0].bounding_box == [100.0, 40.0, 200.0, 340.0]
    assert recs[1].bounding_box == [116.0, 44.0, 216.0, 344.0]
    assert recs[2].bounding_box == [0.0, 20.0, 60.0, 200.0]
    assert recs[2].candidate_quality == "low_confidence_candidate"
    assert recs[0].source_video_filename == "Clip_02.MP4"
    assert recs[0].source_frame_index == 12
    assert recs[0].frame_index == 42
    assert recs[0].source_playback_timestamp == "00:00:00.400"
    assert recs[0].master_playback_timestamp == "00:00:01.400"
    assert recs[0].synchronization_status == "matched"
    assert recs[0].detection_method == "rtdetr_full_frame"
    assert recs[0].effective_inference_resolution == "1280x1280"
    assert recs[0].inference_duration_ms is not None and recs[0].inference_duration_ms >= 18.0

    rej_reasons = {r["reason"] for r in engine.last_rejected_candidates}
    assert {"zero_or_negative_area", "non_finite_coords", "out_of_bounds", "below_confidence_threshold"} <= rej_reasons
    assert diagnose_and_clip_bbox([10, 10, 10.5, 50], 100, 100)[1] == "below_min_size"


def test_coverage_report_calculations_empty_runs_and_failures():
    sampled = [
        {"global_frame_index": i, "timestamp_ms": i * 500.0, "playback_timestamp": f"00:00:{i // 2:02d}.000", "detections_count": 2 if i == 0 else 0, "status": "failed" if i == 12 else "processed"}
        for i in range(13)
    ]
    detections = [
        {"detection_id": "d1", "bounding_box": [10, 10, 30, 60], "detection_confidence": 0.30, "candidate_quality": "low_confidence_candidate"},
        {"detection_id": "d2", "bounding_box": [100, 10, 250, 310], "detection_confidence": 0.85, "candidate_quality": "standard_candidate"},
    ]
    rep = build_detection_coverage_report(
        sampled_frames=sampled,
        detections=detections,
        total_source_frames=300,
        effective_config={"architecture": "rtdetr", "imgsz": 1280, "confidence_threshold": 0.25},
        rejected_candidates=[{"reason": "out_of_bounds"}],
        total_wall_seconds=2.0,
        total_inference_seconds=1.2,
        empty_run_threshold_frames=10,
    )
    obs = rep["observed_measurements"]
    assert obs["total_source_frames"] == 300
    assert obs["total_sampled_frames"] == 13
    assert obs["successfully_processed_frames"] == 12
    assert obs["failed_or_skipped_frames"] == 1
    assert obs["frames_with_detections"] == 1
    assert obs["frames_without_detections"] == 11
    assert obs["total_raw_detections"] == 2
    assert obs["multiple_detection_frames_count"] == 1
    assert obs["rejected_candidates_count"] == 1
    assert len(obs["long_empty_intervals"]) == 1
    assert obs["long_empty_intervals"][0]["consecutive_sampled_frames"] == 11
    assert obs["actual_inference_throughput"]["sampled_frames_per_second"] == 6.0
    assert rep["ground_truth_metrics"]["real_accuracy_measured"] is False
    assert "physical_pole_recall" in rep["unavailable_metrics"]


def test_evaluator_one_to_one_duplicates_fn_and_unannotated_exclusion(tmp_path):
    # Write synthetic detections JSONL across frames 0, 1, 2, and unannotated frame 99
    det_file = tmp_path / "session_001_detections.jsonl"
    det_rows = [
        # Frame 0: 2 duplicate predictions on 1 GT box -> 1 TP, 1 FP!
        {"frame_index": 0, "bounding_box": [100.0, 50.0, 160.0, 250.0], "detection_confidence": 0.90},
        {"frame_index": 0, "bounding_box": [105.0, 55.0, 162.0, 252.0], "detection_confidence": 0.70},
        # Frame 1: 0 predictions while GT has 1 pole -> 1 FN
        # Frame 2: explicit negative frame (empty .txt) with 1 FP prediction -> 1 FP
        {"frame_index": 2, "bounding_box": [10.0, 10.0, 50.0, 100.0], "detection_confidence": 0.60},
        # Frame 99: unannotated frame -> MUST BE EXCLUDED (not treated as FP!)
        {"frame_index": 99, "bounding_box": [200.0, 100.0, 260.0, 300.0], "detection_confidence": 0.95},
    ]
    det_file.write_text("\n".join(json.dumps(r) for r in det_rows) + "\n", encoding="utf-8")

    # Write YOLO TXT annotations for frames 0, 1, 2 ONLY (1000x1000 image)
    ann_dir = tmp_path / "annotations"
    ann_dir.mkdir()
    # Frame 0 GT: [100, 50, 160, 250] -> cx=0.13, cy=0.15, w=0.06, h=0.20
    (ann_dir / "frame_0000000.txt").write_text("0 0.13 0.15 0.06 0.20\n", encoding="utf-8")
    # Frame 1 GT: 1 missed pole
    (ann_dir / "frame_0000001.txt").write_text("0 0.50 0.50 0.05 0.20\n", encoding="utf-8")
    # Frame 2 GT: explicit negative (0 poles)
    (ann_dir / "frame_0000002.txt").write_text("", encoding="utf-8")

    preds = load_detections_jsonl(det_file)
    gts = load_yolo_annotations_dir(ann_dir, (1000, 1000))
    res = evaluate_frame_detections(preds, gts, iou_threshold=0.50)

    assert res["annotated_frames_evaluated"] == 3
    assert res["excluded_unannotated_frames"] == 1  # frame 99 excluded
    assert res["true_positives"] == 1
    assert res["false_positives"] == 2  # duplicate on frame 0 + FP on frame 2
    assert res["false_negatives"] == 1  # missed pole on frame 1
    assert res["precision"] == round(1 / 3, 4)
    assert res["recall"] == 0.5
