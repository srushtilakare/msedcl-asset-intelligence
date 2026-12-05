"""Focused Phase 3B tests for adaptive sampling, recovery triggers, budget enforcement, and chronological tracking."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend.app.database.session import Base
from backend.app.engines.detection.adaptive_recovery import (
    detect_recovery_windows,
    resolve_adaptive_recovery_config,
    select_recovery_frames,
)
from backend.app.engines.detection.coverage import build_detection_coverage_report
from backend.app.engines.detection.evaluator import evaluate_frame_detections
from backend.app.engines.models.base import BaseClassifierAdapter, BaseDetectorAdapter, ClassificationPrediction, RawDetection
from backend.app.engines.models.config_loader import ModelSpec
from backend.app.engines.models.registry import ModelRegistry
from backend.app.engines.video.frame_processor import iter_selected_session_frames
from backend.app.repositories import pipeline_repository as repo
from backend.app.services.pipeline_orchestrator import PipelineCancelledError, PipelineOrchestrator


def _synthetic_fmap(n_frames: int, fps: float = 30.0, session_id: str = "session_001", clip_splits: list[int] | None = None):
    step_ms = 1000.0 / fps
    splits = clip_splits or [n_frames]
    records = []
    cur_clip = 1
    src_idx = 0
    clip_end_idx = splits[0]
    for gidx in range(n_frames):
        while gidx >= clip_end_idx and cur_clip < len(splits):
            cur_clip += 1
            src_idx = 0
            clip_end_idx = splits[cur_clip - 1]
        records.append(
            {
                "session_id": session_id,
                "global_frame_index": gidx,
                "source_frame_index": src_idx,
                "source_clip_index": cur_clip,
                "source_video": f"clip_{cur_clip}.mp4",
                "global_pts_ms": round(gidx * step_ms, 3),
                "global_playback_timestamp": f"00:00:{gidx / fps:06.3f}",
            }
        )
        src_idx += 1
    return records


def test_disabled_recovery_and_profile_config_validation():
    # Default fixed_fps with disabled recovery preserves existing single-pass behavior
    cfg_off = resolve_adaptive_recovery_config(sampling_mode="fixed_fps", primary_fps=2.0, source_fps=30.0)
    assert cfg_off["enabled"] is False
    cov = build_detection_coverage_report([], [], 100, {"architecture": "rtdetr"})
    assert cov["adaptive_recovery"]["enabled"] is False
    assert cov["adaptive_recovery"]["additional_processed_frames"] == 0

    # Profiles & clamping against source FPS
    cfg_fast = resolve_adaptive_recovery_config(
        enabled=True, sampling_mode="adaptive_fps", profile="fast_testing", source_fps=29.97
    )
    assert cfg_fast["primary_fps"] == 1.0
    assert cfg_fast["recovery_fps"] == 3.0
    assert cfg_fast["max_additional_budget_ratio"] == 0.20
    assert cfg_fast["profile_experimental"] is True

    cfg_clamp = resolve_adaptive_recovery_config(
        enabled=True, sampling_mode="adaptive_fps", profile="high_coverage", source_fps=5.0
    )
    assert cfg_clamp["recovery_fps"] == 5.0
    assert any("clamped" in w for w in cfg_clamp["warnings"])


def test_all_recovery_triggers_consolidation_budget_and_cross_session_isolation():
    # 300 frames @ 29.97 FPS (~10.01s) across 2 clips (0..149, 150..299)
    fmap = _synthetic_fmap(300, fps=30000.0 / 1001.0, session_id="session_001", clip_splits=[150, 300])
    # Inject foreign session frames that MUST be ignored
    fmap.append(
        {
            "session_id": "session_999",
            "global_frame_index": 300,
            "source_frame_index": 0,
            "source_clip_index": 1,
            "source_video": "other.mp4",
            "global_pts_ms": 100.0,
        }
    )
    clip_offsets = [
        {"clip_index": 1, "start_offset_ms": 0.0, "end_offset_ms": fmap[149]["global_pts_ms"], "duration_ms": fmap[149]["global_pts_ms"]},
        {"clip_index": 2, "start_offset_ms": fmap[150]["global_pts_ms"], "end_offset_ms": fmap[299]["global_pts_ms"], "duration_ms": fmap[299]["global_pts_ms"] - fmap[150]["global_pts_ms"]},
    ]
    # Primary sampled every 30 frames (10 frames)
    primary_indices = list(range(0, 300, 30))
    primary_sampled = [
        {
            "global_frame_index": g,
            "source_frame_index": fmap[g]["source_frame_index"],
            "source_clip_index": fmap[g]["source_clip_index"],
            "timestamp_ms": fmap[g]["global_pts_ms"],
            "detections_count": 1 if g in {0, 30, 60} else 0,
            "status": "failed" if g == 90 else "processed",
        }
        for g in primary_indices
    ]
    # Primary detections triggering: low_confidence (g=0), small_bbox (g=30), image_boundary (g=60)
    primary_dets = [
        {"frame_index": 0, "source_clip_index": 1, "timestamp_ms": fmap[0]["global_pts_ms"], "detection_confidence": 0.28, "bounding_box": [400, 200, 460, 450], "image_width": 1920, "image_height": 1080},
        {"frame_index": 30, "source_clip_index": 1, "timestamp_ms": fmap[30]["global_pts_ms"], "detection_confidence": 0.85, "bounding_box": [500, 300, 515, 335], "image_width": 1920, "image_height": 1080},
        {"frame_index": 60, "source_clip_index": 1, "timestamp_ms": fmap[60]["global_pts_ms"], "detection_confidence": 0.80, "bounding_box": [5, 100, 80, 400], "image_width": 1920, "image_height": 1080},
    ]
    cfg = resolve_adaptive_recovery_config(
        enabled=True,
        sampling_mode="adaptive_fps",
        primary_fps=1.0,
        recovery_fps=6.0,
        max_additional_budget_ratio=0.50,  # 10 * 0.50 = 5 frames max!
        max_recovery_window_seconds=2.5,
        low_conf_threshold=0.40,
        empty_interval_seconds=2.5,
        boundary_recovery=True,
        source_fps=29.97,
    )

    windows = detect_recovery_windows("session_001", fmap, primary_sampled, primary_dets, clip_offsets, cfg)
    reasons_found = {r for w in windows for r in w["trigger_reasons"]}
    assert "failed_primary_inference" in reasons_found
    assert "low_confidence_detection" in reasons_found
    assert "small_bounding_box" in reasons_found
    assert "image_boundary_box" in reasons_found
    assert "empty_detection_interval" in reasons_found
    assert "clip_boundary" in reasons_found

    plan = select_recovery_frames("session_001", fmap, primary_sampled, windows, cfg)
    selected = plan["selected_frames"]
    diag = plan["diagnostics"]
    assert diag["budget_limit"] == 5
    assert len(selected) <= 5  # Strictly enforced budget
    assert diag["previously_processed_skipped"] >= 1
    # Ensure no processed primary frame (except failed frame 90 retry) is selected, and no foreign session frame 300
    selected_ids = [s["global_frame_index"] for s in selected]
    assert len(selected_ids) == len(set(selected_ids))
    assert 300 not in selected_ids
    for p_ok in {0, 30, 60, 120, 150, 180, 210, 240, 270}:
        assert p_ok not in selected_ids


def test_overlapping_window_consolidation_and_bounded_exploration(tmp_path):
    fmap = _synthetic_fmap(180, fps=30.0)
    clip_offsets = [{"clip_index": 1, "start_offset_ms": 0.0, "end_offset_ms": 6000.0, "duration_ms": 6000.0}]
    # Two nearby detections at frame 30 (1.0s) and frame 45 (1.5s) whose windows overlap
    primary_sampled = [
        {"global_frame_index": g, "source_frame_index": g, "source_clip_index": 1, "timestamp_ms": fmap[g]["global_pts_ms"], "detections_count": 1 if g in {30, 45} else 0, "status": "processed"}
        for g in (0, 30, 45, 90, 150)
    ]
    primary_dets = [
        {"frame_index": 30, "source_clip_index": 1, "timestamp_ms": 1000.0, "detection_confidence": 0.28, "bounding_box": [200, 100, 260, 300], "image_width": 1280, "image_height": 720},
        {"frame_index": 45, "source_clip_index": 1, "timestamp_ms": 1500.0, "detection_confidence": 0.80, "bounding_box": [10, 100, 70, 300], "image_width": 1280, "image_height": 720},
    ]
    cfg = resolve_adaptive_recovery_config(
        enabled=True,
        sampling_mode="adaptive_fps",
        primary_fps=1.0,
        recovery_fps=6.0,
        max_additional_budget_ratio=1.0,
        max_recovery_window_seconds=3.0,
        low_conf_threshold=0.40,
        empty_interval_seconds=2.0,
        boundary_recovery=False,
    )
    windows = detect_recovery_windows("session_001", fmap, primary_sampled, primary_dets, clip_offsets, cfg)
    # Nearby triggers at 1.0s and 1.5s should consolidate into a single window with both reasons
    merged = [w for w in windows if "low_confidence_detection" in w["trigger_reasons"] and "image_boundary_box" in w["trigger_reasons"]]
    assert len(merged) == 1
    assert any("bounded_unsampled_exploration" in w["trigger_reasons"] or "empty_detection_interval" in w["trigger_reasons"] for w in windows)


def test_real_ffmpeg_targeted_recovery_cancellation_and_chronological_pole_recovery(tmp_path, monkeypatch):
    # Synthetic FFmpeg 1-clip survey (24 frames @ 24fps = 1.0s)
    survey_dir = tmp_path / "survey"
    survey_dir.mkdir()
    vp = survey_dir / "DJI_20261016110000_0001_D.MP4"
    sp = survey_dir / "DJI_20261016110000_0001_D.SRT"

    proc = subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=24/1:duration=1.0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vp),
        ],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        pytest.skip(f"FFmpeg unavailable: {proc.stderr}")

    blocks = []
    for i in range(24):
        s_ms = int(round(i * (1000.0 / 24.0)))
        e_ms = int(round((i + 1) * (1000.0 / 24.0)))
        blocks.append(
            f"{i + 1}\n00:00:00,{s_ms:03d} --> 00:00:00,{e_ms:03d}\n"
            f"FrameCnt: {i + 1}\n2026-10-16 11:00:00.{s_ms:03d}\n"
            f"[latitude: 19.837214] [longitude: 75.869283]\n"
        )
    sp.write_text("\n".join(blocks), encoding="utf-8")

    # Setup isolated DB & orchestrator
    db_path = tmp_path / "p3b.db"
    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "outputs"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}", connect_args={"check_same_thread": False})
    @event.listens_for(engine, "connect")
    def enable_fk(conn, _):
        conn.execute("PRAGMA foreign_keys=ON")
    SessionFactory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    Base.metadata.create_all(bind=engine)

    # Synthetic detector:
    # - Primary samples @ 2 FPS (~frames 0 and 12) return 0 detections!
    # - Recovery frames (e.g. frames 4..8 around 200-350ms, triggered by clip_boundary/exploration) detect a synthetic pole!
    seen_calls: list[int] = []

    class _SyntheticPoleRecoveryDetector(BaseDetectorAdapter):
        def __init__(self, spec: ModelSpec):
            super().__init__(spec, "cpu")
            self._loaded = True
        def load(self) -> None:
            self._loaded = True
        def detect(self, image_bgr, conf_threshold=None, iou_threshold=None, imgsz=None, max_det=None):
            # Identify frame index via pixel brightness or call sequence: wait — use frame counter via external hook?
            # Better: inspect PipelineOrchestrator's frame order via deterministic call count!
            # Primary runs frames 0, 12 (call 0, 1 -> return []); recovery runs remaining frames -> return pole!
            call_i = len(seen_calls)
            seen_calls.append(call_i)
            if call_i < 2:
                return []
            return [RawDetection([110.0, 40.0, 180.0, 210.0], 0.88, 0, "electrical_pole")]

    class _MockCls(BaseClassifierAdapter):
        def __init__(self, spec: ModelSpec):
            super().__init__(spec, "cpu")
            self._loaded = True
        def load(self) -> None:
            self._loaded = True
        def classify(self, full_image_bgr, top_region_bgr=None):
            return ClassificationPrediction(
                predicted_class="11kv_pole",
                confidence=0.9,
                probabilities={"11kv_pole": 0.9, "33kv_pole": 0.04, "dtc": 0.03, "lt_pole": 0.03},
                model_name=self.spec.name,
                model_version="test-v1",
            )

    try:
        with SessionFactory() as db:
            run = repo.ensure_cli_survey_run(
                db, substation_name="Sub3B", feeder_name="Fdr3B", network_type="HT",
                survey_name="P3B Survey", source_folder=str(survey_dir),
            )
            reg = ModelRegistry(device="cpu")
            reg.register_custom_adapter("pole_detector", _SyntheticPoleRecoveryDetector(reg.config.models["pole_detector"]))
            reg.register_custom_adapter("pole_classifier", _MockCls(reg.config.models["pole_classifier"]))

            orch = PipelineOrchestrator(db, model_registry=reg, processed_root=proc_dir, outputs_root=out_dir)
            res = orch.run(
                run.id,
                job_config={
                    "sampling_mode": "adaptive_fps",
                    "target_sampling_fps": 2.0,
                    "adaptive_recovery_enabled": True,
                    "adaptive_recovery_fps": 12.0,
                    "adaptive_max_additional_budget_ratio": 2.0,
                    "adaptive_empty_interval_seconds": 0.4,
                    "adaptive_boundary_recovery_enabled": True,
                },
            )
            assert res["status"] == "completed"

            det_dir = proc_dir / run.id / "detections"
            cov = json.loads((det_dir / "detection_coverage_report.json").read_text(encoding="utf-8"))
            assert cov["adaptive_recovery"]["enabled"] is True
            assert cov["adaptive_recovery"]["primary_sampled_frames"] == 2
            assert cov["adaptive_recovery"]["additional_processed_frames"] >= 2
            assert cov["adaptive_recovery"]["additional_detections_discovered"] >= 2
            assert cov["ground_truth_metrics"]["real_accuracy_measured"] is False

            # Verify chronological order in persisted detections & sampled frames (no duplicate frame_index!)
            sampled_rows = [
                json.loads(l)
                for l in (det_dir / "session_001_sampled_frames.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            sampled_indices = [r["global_frame_index"] for r in sampled_rows]
            assert sampled_indices == sorted(sampled_indices)
            assert len(sampled_indices) == len(set(sampled_indices))

            det_rows = [
                json.loads(l)
                for l in (det_dir / "session_001_detections.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            assert all(d["inference_pass"] == "recovery" for d in det_rows)
            assert all(d["recovery_trigger_reason"] for d in det_rows)
            assert all(d["recovery_window_id"] for d in det_rows)

            # Synthetic ground-truth evaluation: primary pass alone had 0 TP, recovered pass detects the synthetic pole!
            gt_synthetic = {det_rows[0]["frame_index"]: [{"bounding_box": [110.0, 40.0, 180.0, 210.0]}]}
            preds_primary = {}
            preds_combined = {det_rows[0]["frame_index"]: [det_rows[0]]}
            eval_primary = evaluate_frame_detections(preds_primary, gt_synthetic, dataset_label="synthetic_p3b_demo", real_accuracy_measured=False)
            eval_combined = evaluate_frame_detections(preds_combined, gt_synthetic, dataset_label="synthetic_p3b_demo", real_accuracy_measured=False)
            assert eval_primary["recall"] == 0.0
            assert eval_combined["recall"] == 1.0
            assert eval_combined["real_accuracy_measured"] is False

            # Test cancellation in targeted recovery frame reader
            fmap_path = proc_dir / run.id / "sessions" / "session_001" / "synchronization" / "frame_mapping.jsonl"
            m_rep = json.loads((proc_dir / run.id / "sessions" / "session_001" / "video" / "video_merge_report.json").read_text(encoding="utf-8"))
            sess_obj = json.loads((proc_dir / run.id / "manifests" / "session_manifest.json").read_text(encoding="utf-8"))["sessions"][0]
            cancelled = list(
                iter_selected_session_frames(
                    sess_obj, m_rep, fmap_path, target_global_indices=[2, 4, 6, 8], cancel_check=lambda: True
                )
            )
            assert cancelled == []
    finally:
        engine.dispose()
