"""Unit and synthetic regression tests for Phase 4A timestamp-aware temporal pole tracking."""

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
from backend.app.engines.detection.pole_detector import PoleDetectionRecord
from backend.app.engines.models.base import BaseDetectorAdapter, RawDetection
from backend.app.engines.models.config_loader import ModelSpec
from backend.app.engines.models.registry import ModelRegistry
from backend.app.engines.tracking.asset_associator import associate_physical_assets
from backend.app.engines.tracking.tracker import (
    ByteTrackStyleTracker,
    build_tracking_quality_report,
    reconstruct_tracks_from_detections_jsonl,
)
from backend.app.repositories import pipeline_repository as repo
from backend.app.services.pipeline_orchestrator import PipelineOrchestrator


def _det(
    frame_idx: int,
    box: list[float],
    conf: float = 0.85,
    ts_ms: float | None = None,
    clip_idx: int = 1,
    width: int = 1920,
    height: int = 1080,
) -> PoleDetectionRecord:
    eff_ts = float(ts_ms) if ts_ms is not None else float(frame_idx) * 200.0
    return PoleDetectionRecord(
        detection_id=f"d_{clip_idx}_{frame_idx}_{int(box[0])}",
        frame_index=frame_idx,
        source_frame_index=frame_idx,
        timestamp_ms=eff_ts,
        playback_timestamp="00:00:00.000",
        bounding_box=list(box),
        detection_confidence=conf,
        detected_class="electrical_pole",
        source_video=f"clip_{clip_idx:02d}.mp4",
        source_clip_index=clip_idx,
        image_width=width,
        image_height=height,
        sharpness_score=80.0,
    )


def test_single_pole_closely_spaced_and_overlapping_distinct_poles() -> None:
    """One pole across frames, closely spaced parallel poles, and overlapping distinct boxes maintain 1-to-1 IDs."""
    tracker = ByteTrackStyleTracker(iou_threshold=0.3, min_hits=2, session_id="s1")

    # Frame 0: Pole A and nearby overlapping distinct Pole B (overlapping edges!)
    a0 = tracker.update(
        0,
        [
            _det(0, [200.0, 100.0, 260.0, 460.0], 0.90, ts_ms=0.0),
            _det(0, [242.0, 105.0, 302.0, 465.0], 0.86, ts_ms=0.0),
        ],
        frame_timestamp_ms=0.0,
    )
    assert len({tid for tid, _ in a0}) == 2  # Distinct track IDs enforced on same frame

    # Frame 1 & Frame 2: Slight rightward shift; one-to-one assignment keeps exact identities separated
    a1 = tracker.update(
        5,
        [
            _det(5, [210.0, 102.0, 270.0, 462.0], 0.88, ts_ms=250.0),
            _det(5, [252.0, 107.0, 312.0, 467.0], 0.84, ts_ms=250.0),
        ],
        frame_timestamp_ms=250.0,
    )
    a2 = tracker.update(
        10,
        [
            _det(10, [220.0, 104.0, 280.0, 464.0], 0.87, ts_ms=500.0),
            _det(10, [262.0, 109.0, 322.0, 469.0], 0.85, ts_ms=500.0),
        ],
        frame_timestamp_ms=500.0,
    )
    assert [tid for tid, _ in a0] == [tid for tid, _ in a1] == [tid for tid, _ in a2]

    tracks = tracker.finalize_all()
    assert len(tracks) == 2
    assert all(t.hit_count == 3 and t.is_confirmed for t in tracks)
    assert all(t.lifecycle_state == "confirmed" for t in tracks)


def test_short_interruption_recovery_low_conf_and_isolated_candidates() -> None:
    """Short missed intervals enter temporarily_lost -> recovered; isolated low-conf and single-frame poles stay reviewable."""
    tracker = ByteTrackStyleTracker(
        high_conf_threshold=0.45,
        low_conf_threshold=0.15,
        iou_threshold=0.25,
        max_age_seconds=2.0,
        min_hits=2,
        session_id="s_life",
    )

    # Track 1 starts strong at t=0, is missed at t=400ms (temporarily_lost), maintained by low conf at t=800ms (recovered), confirmed!
    tracker.update(0, [_det(0, [300.0, 100.0, 360.0, 450.0], 0.88, ts_ms=0.0)], frame_timestamp_ms=0.0)
    tracker.update(10, [], frame_timestamp_ms=400.0)  # Short interruption -> temporarily_lost
    tracker.update(
        20,
        [
            _det(20, [305.0, 102.0, 365.0, 452.0], 0.24, ts_ms=800.0),  # Low-conf recovers Track 1!
            _det(20, [900.0, 120.0, 950.0, 420.0], 0.28, ts_ms=800.0),  # Isolated low-conf candidate!
            _det(20, [1400.0, 140.0, 1460.0, 440.0], 0.82, ts_ms=800.0),  # Single-frame high-conf candidate!
        ],
        frame_timestamp_ms=800.0,
    )

    tracks = tracker.finalize_all()
    assert len(tracks) == 3

    t_rec = tracks[0]
    assert t_rec.hit_count == 2
    assert t_rec.is_confirmed is True
    assert t_rec.recovered_count == 1
    assert t_rec.missed_intervals_count == 1
    assert t_rec.lifecycle_state == "recovered"
    assert "temporarily_lost" in t_rec.lifecycle_history
    assert "recovered" in t_rec.lifecycle_history
    assert t_rec.observations[1].detection_confidence == pytest.approx(0.24)
    assert t_rec.observations[1].association_method == "low_conf_recovery"

    t_single = next(t for t in tracks[1:] if t.candidate_review_status == "single_observation")
    t_low_iso = next(t for t in tracks[1:] if t.candidate_review_status == "isolated_low_confidence")
    assert t_low_iso.hit_count == 1
    assert t_low_iso.is_confirmed is False  # Isolated low-conf NEVER confirmed automatically
    assert t_low_iso.requires_review is True
    assert t_low_iso.candidate_review_status == "isolated_low_confidence"
    assert t_low_iso.lifecycle_state == "requires_review"

    assert t_single.hit_count == 1
    assert t_single.is_confirmed is False
    assert t_single.requires_review is True
    assert t_single.candidate_review_status == "single_observation"


def test_irregular_sampling_timestamp_aging_and_camera_pan() -> None:
    """Timestamp-aware aging, irregular adaptive bursts, fast camera pan, and cross-clip separation work cleanly."""
    tracker = ByteTrackStyleTracker(
        iou_threshold=0.30,
        max_age_seconds=1.0,
        max_age_frames=30,
        min_hits=2,
        max_center_distance_ratio=0.25,
        session_id="s_ts",
    )

    # Rapid horizontal camera pan between irregular sampled frames (t=0 -> 150ms -> 650ms -> 850ms):
    # Pole shifts 160 px horizontally per step (box width only 50px => raw IoU == 0.0!),
    # yet spatial + camera-motion continuation associates the same pole continuously!
    tracker.update(0, [_det(0, [200.0, 200.0, 250.0, 600.0], 0.90, ts_ms=0.0)], frame_timestamp_ms=0.0)
    tracker.update(4, [_det(4, [360.0, 202.0, 410.0, 602.0], 0.89, ts_ms=150.0)], frame_timestamp_ms=150.0)
    tracker.update(19, [_det(19, [520.0, 204.0, 570.0, 604.0], 0.88, ts_ms=650.0)], frame_timestamp_ms=650.0)

    # Now track is missed at t=950ms (300ms < 1000ms -> still alive!) and t=1800ms (1150ms > 1000ms -> expired!)
    tracker.update(28, [], frame_timestamp_ms=950.0)
    assert tracker.active_track_count == 1
    tracker.update(54, [], frame_timestamp_ms=1800.0)
    assert tracker.active_track_count == 0

    # Clip 2 at exact same location must NOT merge into Clip 1 inside temporal tracker
    tracker.update(60, [_det(60, [520.0, 204.0, 570.0, 604.0], 0.91, ts_ms=2000.0, clip_idx=2)], frame_timestamp_ms=2000.0)

    tracks = tracker.finalize_all()
    assert len(tracks) == 2
    assert tracks[0].hit_count == 3
    assert tracks[0].terminated_by_timeout is True
    assert "terminated" in tracks[0].lifecycle_history
    assert any(o.association_method == "spatial_motion_continuation" for o in tracks[0].observations)
    assert tracks[1].source_clip_indices == [2]


def test_ambiguous_competition_determinism_jsonl_replay_and_missing_timestamp_fallback(tmp_path: Path) -> None:
    """Ambiguous matches record explicit review reasons; runs are deterministic and JSONL replay is exact."""
    # Ambiguous competition: Track 1 & Track 2 at t=0; candidate shifts symmetrically between them at t=200ms
    def _run_sequence():
        tr = ByteTrackStyleTracker(
            iou_threshold=0.25,
            min_hits=2,
            ambiguity_margin=0.20,
            session_id="s_det",
        )
        tr.update(
            0,
            [
                _det(0, [200.0, 100.0, 260.0, 400.0], 0.90, ts_ms=0.0),
                _det(0, [240.0, 100.0, 300.0, 400.0], 0.89, ts_ms=0.0),
            ],
            frame_timestamp_ms=0.0,
        )
        tr.update(
            6,
            [_det(6, [220.0, 100.0, 280.0, 400.0], 0.88, ts_ms=200.0)],
            frame_timestamp_ms=200.0,
        )
        return tr.finalize_all(), tr.get_tracking_diagnostics()

    tracks_a, diag_a = _run_sequence()
    tracks_b, diag_b = _run_sequence()
    assert [t.to_dict() for t in tracks_a] == [t.to_dict() for t in tracks_b]  # Deterministic
    assert diag_a["ambiguous_associations_count"] >= 1
    assert any(t.requires_review and t.ambiguous_association_reasons for t in tracks_a)

    # Fallback when timestamps are unavailable (< 0 / missing) still works and logs fallback count
    tr_fb = ByteTrackStyleTracker(min_hits=2, session_id="s_fb")
    d0 = _det(0, [100.0, 100.0, 150.0, 350.0], 0.90, ts_ms=-1.0)
    d1 = _det(3, [105.0, 100.0, 155.0, 350.0], 0.90, ts_ms=-1.0)
    tr_fb.update(0, [d0], telemetry={})
    tr_fb.update(3, [d1], telemetry={})
    fb_tracks = tr_fb.finalize_all()
    fb_diag = tr_fb.get_tracking_diagnostics()
    assert fb_tracks[0].hit_count == 2
    assert fb_diag["timestamp_fallback_frames"] == 2

    # Chronological reconstruction from persisted detections JSONL matches online tracking
    dets_jsonl = tmp_path / "session_001_detections.jsonl"
    fmap_jsonl = tmp_path / "frame_mapping.jsonl"
    raw_dets = [
        _det(0, [100.0, 100.0, 150.0, 380.0], 0.92, ts_ms=0.0),
        _det(6, [106.0, 102.0, 156.0, 382.0], 0.30, ts_ms=200.0),  # low conf continuation
        _det(15, [112.0, 104.0, 162.0, 384.0], 0.89, ts_ms=500.0),
    ]
    tr_online = ByteTrackStyleTracker(iou_threshold=0.25, min_hits=2, session_id="session_001")
    for d in raw_dets:
        tr_online.update(d.frame_index, [d], frame_timestamp_ms=d.timestamp_ms)
    online_tracks = tr_online.finalize_all()

    dets_jsonl.write_text("\n".join(json.dumps(d.to_dict()) for d in raw_dets) + "\n", encoding="utf-8")
    fmap_jsonl.write_text(
        "\n".join(
            json.dumps({"global_frame_index": d.frame_index, "global_pts_ms": d.timestamp_ms, "latitude": 19.8, "longitude": 75.8})
            for d in raw_dets
        ) + "\n",
        encoding="utf-8",
    )
    replayed = reconstruct_tracks_from_detections_jsonl(
        dets_jsonl,
        frame_mapping_path=fmap_jsonl,
        session_id="session_001",
        iou_threshold=0.25,
        min_hits=2,
    )
    assert len(replayed) == len(online_tracks) == 1
    assert [o.to_dict() for o in replayed[0].observations] == [
        {**o.to_dict(), "telemetry": replayed[0].observations[i].telemetry}
        for i, o in enumerate(online_tracks[0].observations)
    ]
    assert replayed[0].to_dict()["confidence_stats"] == online_tracks[0].to_dict()["confidence_stats"]

    # Tracking quality report check
    q_rep = build_tracking_quality_report(online_tracks, session_diagnostics=[tr_online.get_tracking_diagnostics()], processing_duration_s=0.012)
    assert q_rep["summary"]["total_detections_consumed"] == 3
    assert q_rep["summary"]["confirmed_tracks"] == 1
    assert q_rep["ground_truth_metrics"]["identity_switch_accuracy_measured"] is False
    assert "NOT unique physical pole" in q_rep["terminology_note"]


def test_orchestrator_generates_tracking_quality_report_and_preserves_asset_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Synthetic end-to-end verification that orchestrator emits tracking_quality_report.json and keeps asset association working."""
    import cv2

    input_dir = tmp_path / "survey_in"
    input_dir.mkdir()
    clip = input_dir / "clip_01.mp4"
    srt = input_dir / "clip_01.srt"

    w, h, fps = 640, 360, 24
    raw_avi = tmp_path / "raw.avi"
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
        "[iso : 100] [shutter : 1/500] [fnum : 2.8] "
        "[latitude: 19.07600] [longitude: 72.87770] [rel_alt: 30.0 abs_alt: 45.0]</font>\n",
        encoding="utf-8",
    )

    class _MockTwoPoleDet(BaseDetectorAdapter):
        def __init__(self, spec: ModelSpec) -> None:
            super().__init__(spec, "cpu")
            self._loaded = True
            self.step = 0

        def load(self) -> None:
            self._loaded = True

        def detect(self, image_bgr: np.ndarray, conf_threshold=None, imgsz=None, max_det=None):
            dx = self.step * 8.0
            self.step += 1
            return [
                RawDetection([120.0 + dx, 60.0, 160.0 + dx, 290.0], 0.88, 0, "electrical_pole"),
                RawDetection([360.0 + dx, 60.0, 400.0 + dx, 290.0], 0.84, 0, "electrical_pole"),
            ]

    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "outputs"
    monkeypatch.setattr(settings, "processed_data_dir", proc_dir)
    monkeypatch.setattr(settings, "output_dir", out_dir)
    engine = create_engine(f"sqlite:///{tmp_path / 'p4a.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    try:
        with SessionLocal() as db:
            run = repo.ensure_cli_survey_run(
                db,
                substation_name="SubP4A",
                feeder_name="Feed4A",
                network_type="HT",
                survey_name="Run4A",
                source_folder=str(input_dir),
            )
            run_id = run.id
            reg = ModelRegistry(device="cpu")
            reg.register_custom_adapter("pole_detector", _MockTwoPoleDet(reg.config.models["pole_detector"]))

            orch = PipelineOrchestrator(db, model_registry=reg, processed_root=proc_dir, outputs_root=out_dir)
            res = orch.run(
                run_id,
                mode="detect_only",
                sample_interval=4,
                job_config={
                    "mode": "detect_only",
                    "sampling_mode": "legacy_interval",
                    "sample_interval": 4,
                    "detection_confidence_threshold": 0.25,
                    "detection_image_size": 640,
                },
            )
            assert res["status"] == "completed"

        tq_path = proc_dir / run_id / "tracks" / "tracking_quality_report.json"
        assert tq_path.is_file()
        tq = json.loads(tq_path.read_text(encoding="utf-8"))
        assert tq["summary"]["tracks_created"] == 2
        assert tq["summary"]["confirmed_tracks"] == 2
        assert tq["ground_truth_metrics"]["identity_switch_accuracy_measured"] is False

        tracks_raw = json.loads((proc_dir / run_id / "tracks" / "session_001_tracks.json").read_text(encoding="utf-8"))
        assert len(tracks_raw) == 2
        assert tracks_raw[0]["session_id"] == "session_001"
        assert tracks_raw[0]["lifecycle_state"] == "confirmed"
    finally:
        engine.dispose()
