"""Lightweight tests for Phase 3C selective high-resolution and SAHI-style tiled detection."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import settings
from backend.app.database.models import Base
from backend.app.engines.detection.coverage import build_detection_coverage_report
from backend.app.engines.detection.evaluator import evaluate_frame_detections, load_detections_jsonl
from backend.app.engines.detection.pole_detector import PoleDetectorEngine, get_detector_capabilities
from backend.app.engines.detection.selective_inference import (
    generate_tile_grid,
    map_tile_box_to_original_frame,
    plan_secondary_inference_targets,
    reconcile_same_frame_detections,
    resolve_secondary_inference_config,
)
from backend.app.engines.models.base import BaseDetectorAdapter, RawDetection
from backend.app.engines.models.config_loader import ModelSpec
from backend.app.engines.tracking.tracker import reconstruct_tracks_from_detections_jsonl
from backend.app.repositories import pipeline_repository as repo
from backend.app.services.pipeline_orchestrator import PipelineOrchestrator


class _CapabilityRestrictedDetector(BaseDetectorAdapter):
    def __init__(self, supports_imgsz: bool = False, supported_vals: list[int] | None = None) -> None:
        spec = ModelSpec(
            name="restricted_det",
            task="detection",
            architecture="rtdetr",
            format="pt",
            weights_path="unused.pt",
            required=True,
            device="cpu",
            batch_size=1,
            input_width=1280,
            input_height=1280,
            confidence_threshold=0.25,
            iou_threshold=0.45,
            model_version="restricted_v1",
            class_mapping={0: "electrical_pole"},
        )
        super().__init__(spec, resolved_device="cpu")
        self._supports_imgsz = supports_imgsz
        self._supported_vals = supported_vals
        self._loaded = True

    def load(self) -> None:
        self._loaded = True

    def get_capabilities(self) -> dict:
        return {
            "architecture": "rtdetr",
            "active_runtime": "pytorch",
            "resolved_device": "cpu",
            "supports_conf_threshold": True,
            "supports_imgsz": self._supports_imgsz,
            "supported_imgsz_values": self._supported_vals,
            "supports_max_det": True,
            "supports_iou_nms": False,
            "supports_batch_inference": False,
            "max_batch_size": 1,
            "default_imgsz": 1280,
            "default_conf_threshold": 0.25,
            "supported_devices": ["cpu"],
        }

    def detect(self, image_bgr: np.ndarray, conf_threshold: float | None = None, imgsz: int | None = None, max_det: int | None = None) -> list[RawDetection]:
        return []


class _MockSelectiveDetector(BaseDetectorAdapter):
    """Simulates standard full-frame miss on small distant pole vs high-res/tiled recovery."""

    def __init__(self, *, cancel_on_call: int | None = None) -> None:
        spec = ModelSpec(
            name="mock_rtdetr",
            task="detection",
            architecture="rtdetr",
            format="pt",
            weights_path="unused.pt",
            required=True,
            device="cpu",
            batch_size=1,
            input_width=1280,
            input_height=1280,
            confidence_threshold=0.25,
            iou_threshold=0.45,
            model_version="rtdetr_mock_v1",
            class_mapping={0: "electrical_pole"},
        )
        super().__init__(spec, resolved_device="cpu")
        self._loaded = True
        self.calls: list[dict] = []
        self.cancel_on_call = cancel_on_call
        self.cancelled_triggered = False

    def load(self) -> None:
        self._loaded = True

    def detect(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float | None = None,
        imgsz: int | None = None,
        max_det: int | None = None,
    ) -> list[RawDetection]:
        h, w = image_bgr.shape[:2]
        eff_imgsz = int(imgsz or 1280)
        self.last_effective_imgsz = eff_imgsz
        call_idx = len(self.calls) + 1
        self.calls.append({"shape": (w, h), "imgsz": eff_imgsz, "conf": conf_threshold})
        if self.cancel_on_call is not None and call_idx >= self.cancel_on_call:
            self.cancelled_triggered = True

        # Detect synthetic bright vertical pole only when crop is smaller tile (or high-res)
        # Green-channel threshold locates drawn synthetic small pole on dark background
        ys, xs = np.where(image_bgr[:, :, 1] > 180)
        if len(xs) == 0 or len(ys) == 0:
            return []

        bw = int(xs.max() - xs.min() + 1)
        bh = int(ys.max() - ys.min() + 1)
        # Simulate standard full-frame inference missing tiny pole (<=18px wide on 960x540 -> low area)
        # whereas tiled crop (smaller input w/h) OR high-res imgsz >= 1280 catches it!
        is_tiled_crop = w <= 560 and h <= 560
        is_high_res = eff_imgsz >= 1280 and not is_tiled_crop

        if not is_tiled_crop and not is_high_res and bw <= 20:
            return []

        return [
            RawDetection(
                bounding_box=[float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                confidence=0.86 if is_tiled_crop else 0.72,
                class_id=0,
                class_name="electrical_pole",
            )
        ]


def test_disabled_defaults_and_config_validation() -> None:
    """Disabled secondary defaults preserve existing behavior and validate unsupported resolutions."""
    caps_no_imgsz = get_detector_capabilities(_CapabilityRestrictedDetector(supports_imgsz=False))
    cfg_default = resolve_secondary_inference_config(detector_capabilities=caps_no_imgsz)
    assert cfg_default["enabled"] is False
    assert cfg_default["high_res_recovery_enabled"] is False
    assert cfg_default["tiled_inference_enabled"] is False

    # Requesting high-res on adapter without dynamic imgsz explicitly reports unsupported & disables safely
    cfg_unsup = resolve_secondary_inference_config(
        detector_capabilities=caps_no_imgsz,
        high_res_recovery_enabled=True,
        secondary_high_res_imgsz=1280,
    )
    assert cfg_unsup["high_res_recovery_enabled"] is False
    assert cfg_unsup["unsupported_options"][0]["option"] == "secondary_high_res_imgsz"

    # Explicit value outside adapter supported list also reports unsupported
    caps_list = get_detector_capabilities(_CapabilityRestrictedDetector(supports_imgsz=True, supported_vals=[640, 1280]))
    cfg_bad_res = resolve_secondary_inference_config(
        detector_capabilities=caps_list,
        high_res_recovery_enabled=True,
        secondary_high_res_imgsz=960,
    )
    assert cfg_bad_res["high_res_recovery_enabled"] is False
    assert "960" in cfg_bad_res["warnings"][0]

    with pytest.raises(ValueError):
        resolve_secondary_inference_config(detector_capabilities=caps_list, tile_overlap_x=1.0)
    with pytest.raises(ValueError):
        resolve_secondary_inference_config(detector_capabilities=caps_list, secondary_high_res_imgsz=64)


def test_tile_grid_coverage_overlap_edge_and_small_frame() -> None:
    """Verify complete frame coverage, overlap math, edge clamping, and frames smaller than tile size."""
    w, h = 3840, 2160
    grid = generate_tile_grid(w, h, tile_width=1280, tile_height=1280, overlap_x=0.20, overlap_y=0.20)
    assert len(grid) > 1

    # Check 100% pixel coverage (no missing border regions) and overlap between adjacent tiles
    cov = np.zeros((h, w), dtype=np.int32)
    for t in grid:
        assert 0 <= t["x1"] < t["x2"] <= w
        assert 0 <= t["y1"] < t["y2"] <= h
        assert t["width"] == 1280 and t["height"] == 1280
        cov[t["y1"]:t["y2"], t["x1"]:t["x2"]] += 1
    assert np.all(cov >= 1), "Missing pixels in tile coverage grid!"
    # Interior regions must be overlapped (coverage >= 2 at tile seams)
    assert cov.max() >= 2

    # Frame smaller than tile size -> 1 single tile covering full frame without upscaling
    small_grid = generate_tile_grid(800, 600, tile_width=1280, tile_height=1280, overlap_x=0.20, overlap_y=0.20)
    assert len(small_grid) == 1
    assert small_grid[0]["x1"] == 0 and small_grid[0]["x2"] == 800
    assert small_grid[0]["y1"] == 0 and small_grid[0]["y2"] == 600
    assert small_grid[0]["touches_frame_left"] and small_grid[0]["touches_frame_right"]


def test_coordinate_mapping_no_double_scaling_and_invalid_bboxes() -> None:
    """Tile-local conversion preserves 1:1 original coords even if primary path had scale != 1, and rejects bad boxes."""
    tile = {
        "tile_id": "tile_r0_c1",
        "x1": 1000,
        "y1": 500,
        "x2": 2280,
        "y2": 1780,
        "width": 1280,
        "height": 1280,
        "touches_frame_left": False,
        "touches_frame_top": False,
        "touches_frame_right": False,
        "touches_frame_bottom": False,
    }
    res = map_tile_box_to_original_frame([2.0, 40.0, 42.0, 240.0], tile, frame_width=3840, frame_height=2160)
    assert res["valid"] is True
    assert res["bounding_box"] == [1002.0, 540.0, 1042.0, 740.0]
    assert res["truncated_at_tile_edge"] is True
    assert "left" in res["truncated_edges"]

    # Invalid boxes rejected
    assert map_tile_box_to_original_frame([float("nan"), 10, 20, 30], tile, 3840, 2160)["valid"] is False
    assert map_tile_box_to_original_frame([50, 50, 50, 100], tile, 3840, 2160)["valid"] is False
    assert map_tile_box_to_original_frame([-50, -50, -10, -10], tile, 3840, 2160)["valid"] is False

    # Verify PoleDetectorEngine.detect_tiled_raw never double-scales coordinates on original frame
    adapter = _MockSelectiveDetector()
    engine = PoleDetectorEngine(adapter, imgsz=640)
    frame_bgr = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Draw crisp small pole in lower-right quadrant (x=900..914, y=420..520)
    frame_bgr[420:520, 900:914, 1] = 240
    t_res = engine.detect_tiled_raw(
        frame_bgr,
        tile_width=480,
        tile_height=480,
        overlap_x=0.20,
        overlap_y=0.20,
        tile_conf_threshold=0.25,
    )
    assert t_res["tiles_processed"] == t_res["tiles_generated"]
    assert len(t_res["candidates"]) >= 1
    for c in t_res["candidates"]:
        bx1, by1, bx2, by2 = c["bounding_box"]
        assert 895.0 <= bx1 <= 905.0 and 910.0 <= bx2 <= 920.0
        # Either the complete pole (y=420..520) or a truncated tile-edge fragment (e.g. y=420..480)
        assert 415.0 <= by1 <= 425.0
        if c["truncated_at_tile_edge"]:
            assert by2 <= 525.0
        else:
            assert 515.0 <= by2 <= 525.0

    rec_tile = reconcile_same_frame_detections(t_res["candidates"])["consolidated_candidates"]
    assert len(rec_tile) == 1
    assert rec_tile[0]["bounding_box"] == [900.0, 420.0, 914.0, 520.0]
    assert rec_tile[0]["truncated_at_tile_edge"] is False


def test_reconciliation_duplicates_nearby_poles_truncation_and_ambiguous() -> None:
    """Safe reconciliation merges tile duplicates & prefers complete poles over fragments, while preserving nearby & ambiguous poles."""
    # Case 1: Overlapping tiles detect same pole (plus full-frame vs truncated fragment at tile edge)
    raw = [
        # Truncated top half in tile_r0_c0 even with slightly higher conf 0.90
        {
            "raw_id": "t0_frag",
            "bounding_box": [200.0, 100.0, 240.0, 260.0],
            "confidence": 0.90,
            "source_pass_type": "tiled",
            "tile_id": "tile_r0_c0",
            "inference_call_id": "tile_0_r0_c0",
            "truncated_at_tile_edge": True,
        },
        # Complete full pole in overlapping tile_r1_c0 (non-truncated, conf 0.80)
        {
            "raw_id": "t1_full",
            "bounding_box": [200.0, 100.0, 240.0, 420.0],
            "confidence": 0.80,
            "source_pass_type": "tiled",
            "tile_id": "tile_r1_c0",
            "inference_call_id": "tile_0_r1_c0",
            "truncated_at_tile_edge": False,
        },
        # High-res duplicate agreeing closely with t1_full
        {
            "raw_id": "hr_dup",
            "bounding_box": [202.0, 103.0, 239.0, 417.0],
            "confidence": 0.78,
            "source_pass_type": "high_res_full_frame",
            "tile_id": None,
            "inference_call_id": "hr_0",
            "truncated_at_tile_edge": False,
        },
        # Second DISTINCT nearby pole next to P1 (e.g. double-pole horizontally offset)
        {
            "raw_id": "nearby_pole_2",
            "bounding_box": [230.0, 100.0, 270.0, 420.0],
            "confidence": 0.82,
            "source_pass_type": "high_res_full_frame",
            "tile_id": None,
            "inference_call_id": "hr_0",
            "truncated_at_tile_edge": False,
        },
    ]
    out = reconcile_same_frame_detections(raw)
    cons = out["consolidated_candidates"]
    diag = out["diagnostics"]
    # Truncated fragment + hr_dup merge into t1_full (1 canonical); nearby_pole_2 preserved distinctly!
    assert len(cons) == 2
    assert diag["suppressed_duplicate_count"] == 2
    assert diag["suppressed_truncated_fragments_count"] == 1
    kept_ids = {c["raw_id"] for c in cons}
    assert "t1_full" in kept_ids and "nearby_pole_2" in kept_ids

    # Case 2: Ambiguous cross-pass partial overlap preserved instead of silently deleted
    ambig_raw = [
        {
            "raw_id": "a_std",
            "bounding_box": [100.0, 100.0, 160.0, 400.0],
            "confidence": 0.80,
            "source_pass_type": "standard_full_frame",
            "inference_call_id": "std_0",
            "truncated_at_tile_edge": False,
        },
        {
            "raw_id": "b_tile",
            "bounding_box": [126.0, 100.0, 186.0, 400.0],
            "confidence": 0.76,
            "source_pass_type": "tiled",
            "tile_id": "tile_r0_c0",
            "inference_call_id": "tile_0_r0_c0",
            "truncated_at_tile_edge": False,
        },
    ]
    amb_out = reconcile_same_frame_detections(ambig_raw)
    assert len(amb_out["consolidated_candidates"]) == 2
    assert amb_out["diagnostics"]["ambiguous_candidate_count"] == 2
    assert all(c["reconciliation_status"] == "ambiguous_candidate" for c in amb_out["consolidated_candidates"])


def test_selective_planner_budgets_and_exploration_reservation() -> None:
    """Enforces frame & model-call budgets independently and protects exploration quota."""
    caps = get_detector_capabilities(_CapabilityRestrictedDetector(supports_imgsz=True))
    cfg = resolve_secondary_inference_config(
        detector_capabilities=caps,
        high_res_recovery_enabled=True,
        secondary_high_res_imgsz=1280,
        tiled_inference_enabled=True,
        tile_width=640,
        tile_height=640,
        tile_overlap_x=0.20,
        tile_overlap_y=0.20,
        secondary_max_frames=4,
        secondary_max_model_calls=12,  # 1 high-res + 2 tiles = 3 calls/frame * 4 frames = 12 calls
        secondary_max_tiles_per_frame=2,
        exploration_budget_ratio=0.25,  # Reserves 1 frame (3 calls) out of 4 frames
    )
    sampled = [
        {"global_frame_index": i, "timestamp_ms": float(i * 1000), "status": "processed"}
        for i in range(10)
    ]
    # Frames 0..5 all have high-priority small/low-conf detections; 6..9 have 0 detections
    raw_dets = {
        i: [
            {
                "detection_confidence": 0.30,
                "bounding_box": [100.0, 100.0, 115.0, 140.0],
                "image_width": 1920,
                "image_height": 1080,
            }
        ]
        for i in range(6)
    }
    plan = plan_secondary_inference_targets(
        sampled_frames=sampled,
        raw_detections_by_frame=raw_dets,
        config=cfg,
        tile_grid_size=6,
    )
    diag = plan["diagnostics"]
    assert diag["selected_frames_count"] == 4
    assert diag["planned_model_calls"] <= 12
    assert diag["trigger_selected_frames"] == 3
    assert diag["exploration_selected_frames"] == 1
    assert any(t["global_frame_index"] >= 6 for t in plan["selected_targets"])

    # Tile cancellation check stops midway between tiles
    cancel_adapter = _MockSelectiveDetector(cancel_on_call=2)
    eng = PoleDetectorEngine(cancel_adapter)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    res_cancel = eng.detect_tiled_raw(
        frame,
        tile_width=640,
        tile_height=640,
        overlap_x=0.20,
        overlap_y=0.20,
        cancel_check=lambda: cancel_adapter.cancelled_triggered,
    )
    assert res_cancel["cancelled"] is True
    assert res_cancel["tiles_processed"] == 2
    assert res_cancel["tiles_processed"] < res_cancel["tiles_generated"]


def test_real_ffmpeg_tiled_recovery_reconciliation_tracking_and_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Synthetic end-to-end verification (synthetic pole & mocked detector, NOT real ML accuracy):
    Small pole missed at standard full-frame pass (baseline recall = 0.0) is recovered via
    tiled pass (consolidated recall = 1.0), without counting tiled calls as extra frames,
    feeds chronological tracker + reconstructs tracks from persisted JSONL, and produces
    extended detection_coverage_report.json.
    """
    import cv2

    input_dir = tmp_path / "survey_in"
    input_dir.mkdir()
    clip = input_dir / "clip_01.mp4"
    srt = input_dir / "clip_01.srt"

    w, h, fps = 960, 540, 24
    raw_avi = tmp_path / "raw.avi"
    writer = cv2.VideoWriter(str(raw_avi), cv2.VideoWriter_fourcc(*"MJPG"), float(fps), (w, h))
    # 12 frames (0.5s). Put small crisp vertical green pole at (760..774, 240..330) on frames 2..8
    for idx in range(12):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        if 2 <= idx <= 8:
            img[240:330, 760:774, 1] = 240
        writer.write(img)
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
        "[iso : 100] [shutter : 1/500] [fnum : 2.8] "
        "[latitude: 19.07600] [longitude: 72.87770] [rel_alt: 30.0 abs_alt: 45.0]</font>\n",
        encoding="utf-8",
    )

    from backend.app.engines.models.registry import ModelRegistry

    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "outputs"
    monkeypatch.setattr(settings, "processed_data_dir", proc_dir)
    monkeypatch.setattr(settings, "output_dir", out_dir)
    engine = create_engine(f"sqlite:///{tmp_path / 'p3c.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    mock_det = _MockSelectiveDetector()
    try:
        with SessionLocal() as db:
            run = repo.ensure_cli_survey_run(
                db,
                substation_name="SubP3C",
                feeder_name="Feed3C",
                network_type="HT",
                survey_name="Run3C",
                source_folder=str(input_dir),
            )
            run_id = run.id
            reg = ModelRegistry(device="cpu")
            reg.register_custom_adapter("pole_detector", mock_det)

            orch = PipelineOrchestrator(db, model_registry=reg, processed_root=proc_dir, outputs_root=out_dir)
            res = orch.run(
                run_id,
                mode="detect_only",
                sample_interval=4,
                job_config={
                    "mode": "detect_only",
                    "sampling_mode": "legacy_interval",
                    "sample_interval": 4,  # Sample global frames 0, 4, 8 (2 frames contain small pole)
                    "detection_confidence_threshold": 0.25,
                    "detection_image_size": 640,  # Primary standard inference uses 640 -> misses tiny 14px pole
                    "tiled_inference_enabled": True,
                    "tile_width": 480,
                    "tile_height": 480,
                    "tile_overlap_x": 0.20,
                    "tile_overlap_y": 0.20,
                    "secondary_max_frames": 3,
                    "secondary_max_model_calls": 30,
                    "secondary_max_tiles_per_frame": 12,
                    "tile_confidence_threshold": 0.25,
                    "secondary_exploration_budget_ratio": 1.0,
                    "tracker_min_hits": 2,
                },
            )
            assert res["status"] == "completed"

        cov_path = proc_dir / run_id / "detections" / "detection_coverage_report.json"
        cov = json.loads(cov_path.read_text(encoding="utf-8"))
        sec = cov["secondary_inference"]
        # 3 video frames sampled (0, 4, 8), even though tiling executed multiple model calls!
        assert cov["observed_measurements"]["total_sampled_frames"] == 3
        assert sec["enabled"] is True
        assert sec["standard_inference_calls"] == 3
        assert sec["tiled_inference_calls"] > 3
        assert sec["selected_secondary_frames"] == 3
        assert sec["additional_raw_detections"] >= 2
        assert cov["ground_truth_metrics"]["real_accuracy_measured"] is False

        # Phase 3A evaluator compares saved baseline vs consolidated detections on same GT annotations
        base_preds = load_detections_jsonl(proc_dir / run_id / "detections" / "session_001_baseline_detections.jsonl")
        cons_preds = load_detections_jsonl(proc_dir / run_id / "detections" / "session_001_detections.jsonl")
        gt = {
            4: [[760.0, 240.0, 774.0, 330.0]],
            8: [[760.0, 240.0, 774.0, 330.0]],
        }
        eval_base = evaluate_frame_detections(base_preds, gt, iou_threshold=0.50, dataset_label="synthetic_p3c")
        eval_cons = evaluate_frame_detections(cons_preds, gt, iou_threshold=0.50, dataset_label="synthetic_p3c")
        assert eval_base["recall"] == 0.0
        assert eval_cons["recall"] == 1.0

        # Verify reconciliation debug artifact exists and tracking reconstructs identically from JSONL
        assert (proc_dir / run_id / "detections" / "session_001_reconciliation_debug.jsonl").is_file()
        replayed_tracks = reconstruct_tracks_from_detections_jsonl(
            proc_dir / run_id / "detections" / "session_001_detections.jsonl",
            frame_mapping_path=proc_dir / run_id / "sessions" / "session_001" / "synchronization" / "frame_mapping.jsonl",
            sample_interval=4,
            min_hits=2,
        )
        saved_tracks = json.loads((proc_dir / run_id / "tracks" / "session_001_tracks.json").read_text(encoding="utf-8"))
        assert len(replayed_tracks) == len(saved_tracks) == 1
        assert replayed_tracks[0].hit_count == saved_tracks[0]["hit_count"] == 2
        assert replayed_tracks[0].is_confirmed is True

        # Also test PipelineCancelledError propagation mid-secondary loop
        def _mock_cancel(db_sess, j_id):
            return len(mock_det.calls) >= 5

        monkeypatch.setattr(repo, "is_job_cancel_requested", _mock_cancel)
        mock_det.calls.clear()
        with SessionLocal() as db:
            orch2 = PipelineOrchestrator(db, model_registry=reg, processed_root=proc_dir, outputs_root=out_dir)
            cancelled_res = orch2.run(
                run_id,
                mode="detect_only",
                sample_interval=4,
                job_config={
                    "mode": "detect_only",
                    "sampling_mode": "legacy_interval",
                    "sample_interval": 4,
                    "detection_confidence_threshold": 0.25,
                    "detection_image_size": 640,
                    "tiled_inference_enabled": True,
                    "tile_width": 480,
                    "tile_height": 480,
                    "secondary_max_frames": 3,
                    "secondary_max_model_calls": 30,
                    "secondary_exploration_budget_ratio": 1.0,
                },
            )
            assert cancelled_res["status"] == "cancelled"
    finally:
        engine.dispose()
