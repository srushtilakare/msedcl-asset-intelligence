"""Unit and synthetic regression tests for Phase 4B fragmented-track and cross-clip tracklet association."""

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
from backend.app.engines.models.base import BaseDetectorAdapter, RawDetection
from backend.app.engines.models.config_loader import ModelSpec
from backend.app.engines.models.registry import ModelRegistry
from backend.app.engines.tracking.asset_associator import associate_physical_assets
from backend.app.engines.tracking.tracker import PoleTrack, TrackObservation
from backend.app.engines.tracking.tracklet_associator import (
    associate_tracklets,
    resolve_tracklet_association_config,
)
from backend.app.repositories import pipeline_repository as repo
from backend.app.services.pipeline_orchestrator import PipelineOrchestrator


def _obs(
    frame_idx: int,
    src_frame_idx: int,
    pts_ms: float,
    box: list[float],
    *,
    clip_idx: int = 1,
    session_id: str = "session_001",
    conf: float = 0.88,
    lat: float | None = 19.07600,
    lon: float | None = 72.87770,
    rec_ts: str | None = None,
    gimbal_pitch: float | None = None,
) -> TrackObservation:
    tele: dict = {"global_pts_ms": pts_ms}
    if lat is not None and lon is not None:
        tele["latitude"] = lat
        tele["longitude"] = lon
    if rec_ts is not None:
        tele["original_recording_timestamp"] = rec_ts
    if gimbal_pitch is not None:
        tele["camera_orientation"] = {"gimbal_pitch": gimbal_pitch}
    return TrackObservation(
        frame_index=frame_idx,
        source_frame_index=src_frame_idx,
        timestamp_ms=pts_ms,
        playback_timestamp="00:00:00.000",
        bounding_box=list(box),
        detection_confidence=conf,
        detected_class="electrical_pole",
        source_video=f"clip_{clip_idx:02d}.mp4",
        source_clip_index=clip_idx,
        image_width=1920,
        image_height=1080,
        sharpness_score=90.0,
        telemetry=tele,
        session_id=session_id,
    )


def _track(tid: int, observations: list[TrackObservation], session_id: str = "session_001") -> PoleTrack:
    confs = [o.detection_confidence for o in observations]
    clips = sorted({o.source_clip_index for o in observations})
    return PoleTrack(
        track_id=tid,
        start_frame=observations[0].frame_index,
        end_frame=observations[-1].frame_index,
        start_timestamp_ms=observations[0].timestamp_ms,
        end_timestamp_ms=observations[-1].timestamp_ms,
        source_clip_indices=clips,
        observations=observations,
        mean_confidence=sum(confs) / len(confs),
        max_confidence=max(confs),
        hit_count=len(observations),
        is_confirmed=len(observations) >= 2,
        session_id=session_id,
        min_confidence=min(confs),
        duration_ms=observations[-1].timestamp_ms - observations[0].timestamp_ms,
    )


def _enabled_cfg(**overrides) -> dict:
    return resolve_tracklet_association_config(enabled=True, **overrides)


def test_disabled_default_and_within_clip_occlusion_fragment_recovery() -> None:
    """Disabled mode preserves standalone tracklets; enabled mode recovers temporarily occluded same-clip fragments."""
    t1 = _track(
        1,
        [
            _obs(0, 0, 0.0, [400.0, 200.0, 480.0, 620.0], rec_ts="2025-11-26T10:00:00.000"),
            _obs(15, 15, 500.0, [410.0, 200.0, 490.0, 620.0], rec_ts="2025-11-26T10:00:00.500"),
        ],
    )
    # 2.5s temporary occlusion gap, then re-acquired cleanly along trajectory
    t2 = _track(
        2,
        [
            _obs(90, 90, 3000.0, [460.0, 200.0, 540.0, 620.0], rec_ts="2025-11-26T10:00:03.000"),
            _obs(105, 105, 3500.0, [470.0, 200.0, 550.0, 620.0], rec_ts="2025-11-26T10:00:03.500"),
        ],
    )

    disabled_res = associate_tracklets([t1, t2], resolve_tracklet_association_config(enabled=False))
    assert disabled_res["enabled"] is False
    assert disabled_res["associated_groups"] == [[1], [2]]
    assert disabled_res["report"]["summary"]["accepted_associations"] == 0

    res = associate_tracklets([t1, t2], _enabled_cfg(within_clip_max_gap_seconds=5.0))
    assert res["report"]["summary"]["accepted_associations"] == 1
    assert res["associated_groups"] == [[1, 2]]
    assert res["report"]["ground_truth_metrics"]["real_association_accuracy_measured"] is False
    # Original tracklets and observation provenance preserved unchanged
    assert t1.track_id == 1 and t2.track_id == 2
    assert len(t1.observations) == 2 and len(t2.observations) == 2


def test_cross_clip_full_to_top_and_top_to_full_bidirectional() -> None:
    """Associates same pole across consecutive clips in BOTH full->top and top->full view sequences."""
    app = {
        1: np.array([0.8, 0.4, 0.2], dtype=np.float32),
        2: np.array([0.7, 0.5, 0.25], dtype=np.float32),
        3: np.array([0.8, 0.4, 0.2], dtype=np.float32),
        4: np.array([0.7, 0.5, 0.25], dtype=np.float32),
    }

    # Case A: Clip 1 has full-pole oblique view, Clip 2 (source_frame_index resets to 0) has overhead top-view
    t_full = _track(
        1,
        [
            _obs(100, 100, 3333.0, [880.0, 180.0, 960.0, 720.0], clip_idx=1, rec_ts="2025-11-26T10:01:00.000", gimbal_pitch=-35.0),
            _obs(115, 115, 3833.0, [890.0, 220.0, 970.0, 700.0], clip_idx=1, rec_ts="2025-11-26T10:01:00.500", gimbal_pitch=-45.0),
        ],
    )
    t_top = _track(
        2,
        [
            _obs(120, 0, 4000.0, [885.0, 350.0, 975.0, 440.0], clip_idx=2, rec_ts="2025-11-26T10:01:00.700", gimbal_pitch=-88.0),
            _obs(135, 15, 4500.0, [888.0, 380.0, 978.0, 470.0], clip_idx=2, rec_ts="2025-11-26T10:01:01.200", gimbal_pitch=-90.0),
        ],
    )
    res_ft = associate_tracklets([t_full, t_top], _enabled_cfg(), appearance_descriptors=app)
    assert res_ft["accepted_links"][0].decision == "accepted"
    assert res_ft["accepted_links"][0].viewpoint_transition == "full_to_top"
    assets_ft = associate_physical_assets([t_full, t_top], tracklet_association_result=res_ft)
    assert len(assets_ft) == 1
    assert assets_ft[0].supporting_track_ids == [1, 2]
    assert len(assets_ft[0].observations) == 4  # Retains BOTH full-view and top-view!

    # Case B: Top-view FIRST in Clip 1, full-view AFTER in Clip 2 (reversed pitch order)
    t_top_first = _track(
        3,
        [
            _obs(100, 100, 3333.0, [885.0, 350.0, 975.0, 440.0], clip_idx=1, rec_ts="2025-11-26T10:01:00.000", gimbal_pitch=-89.0),
            _obs(115, 115, 3833.0, [888.0, 320.0, 978.0, 410.0], clip_idx=1, rec_ts="2025-11-26T10:01:00.500", gimbal_pitch=-75.0),
        ],
    )
    t_full_next = _track(
        4,
        [
            _obs(120, 0, 4000.0, [885.0, 180.0, 975.0, 680.0], clip_idx=2, rec_ts="2025-11-26T10:01:00.700", gimbal_pitch=-40.0),
            _obs(135, 15, 4500.0, [890.0, 160.0, 980.0, 700.0], clip_idx=2, rec_ts="2025-11-26T10:01:01.200", gimbal_pitch=-30.0),
        ],
    )
    res_tf = associate_tracklets([t_top_first, t_full_next], _enabled_cfg(), appearance_descriptors=app)
    assert res_tf["accepted_links"][0].decision == "accepted"
    assert res_tf["accepted_links"][0].viewpoint_transition == "top_to_full"


def test_hard_conflicts_gps_only_appearance_only_gaps_and_unrelated_sessions() -> None:
    """Rejects identical-GPS distinct poles, similar-appearance distant poles, simultaneous frames, gaps, & unrelated sessions."""
    ident_desc = {
        1: np.array([1.0, 0.0, 0.0], dtype=np.float32),
        2: np.array([1.0, 0.0, 0.0], dtype=np.float32),
    }

    # 1. Identical drone GPS & identical appearance, yet physically separated by large horizontal jump -> MUST reject
    t_left = _track(1, [_obs(0, 0, 0.0, [100.0, 150.0, 160.0, 550.0], lat=19.8, lon=75.8, rec_ts="2025-11-26T10:00:00.000")])
    t_right = _track(2, [_obs(10, 10, 400.0, [1500.0, 150.0, 1560.0, 550.0], lat=19.8, lon=75.8, rec_ts="2025-11-26T10:00:00.400")])
    res_sep = associate_tracklets([t_left, t_right], _enabled_cfg(), appearance_descriptors=ident_desc)
    assert len(res_sep["accepted_links"]) == 0
    assert res_sep["candidates"][0].decision == "rejected"

    # 2. Simultaneous observations on exact same frame -> hard conflict
    t_sim_a = _track(1, [_obs(0, 0, 0.0, [300.0, 100.0, 350.0, 400.0]), _obs(1, 1, 33.3, [305.0, 100.0, 355.0, 400.0])])
    t_sim_b = _track(2, [_obs(1, 1, 33.3, [310.0, 100.0, 360.0, 400.0]), _obs(2, 2, 66.6, [315.0, 100.0, 365.0, 400.0])])
    res_sim = associate_tracklets([t_sim_a, t_sim_b], _enabled_cfg())
    assert len(res_sim["accepted_links"]) == 0
    assert "simultaneous_observation_conflict" in res_sim["candidates"][0].hard_conflicts

    # 3. Master playback gap == 100ms, BUT original recording timestamp gap == 120 seconds -> rejected continuity failure!
    t_c1 = _track(1, [_obs(10, 10, 1000.0, [400.0, 100.0, 460.0, 500.0], clip_idx=1, rec_ts="2025-11-26T10:00:10.000")])
    t_c2 = _track(2, [_obs(11, 0, 1100.0, [402.0, 102.0, 462.0, 502.0], clip_idx=2, rec_ts="2025-11-26T10:02:10.000")])
    res_gap = associate_tracklets([t_c1, t_c2], _enabled_cfg(cross_clip_max_gap_seconds=8.0))
    assert len(res_gap["accepted_links"]) == 0
    assert "recording_continuity_failure" in res_gap["candidates"][0].hard_conflicts

    # 4. Unrelated recording sessions -> never associated even with identical positions
    t_s1 = _track(1, [_obs(0, 0, 0.0, [400.0, 100.0, 460.0, 500.0], session_id="session_001")], session_id="session_001")
    t_s2 = _track(2, [_obs(0, 0, 100.0, [402.0, 102.0, 462.0, 502.0], session_id="session_002")], session_id="session_002")
    res_sess = associate_tracklets([t_s1, t_s2], _enabled_cfg())
    assert len(res_sess["accepted_links"]) == 0
    assert (1, 2) in [tuple(p) for p in res_sess["conflict_pairs"]]


def test_missing_telemetry_appearance_ambiguity_and_anti_transitivity() -> None:
    """Handles missing telemetry/appearance, competing ambiguous targets, anti-transitivity, and determinism."""
    # 1. Missing cross-clip continuity + missing GPS + missing appearance -> insufficient_evidence (not falsely accepted!)
    t_a = _track(1, [_obs(0, 0, 0.0, [400.0, 100.0, 460.0, 450.0], clip_idx=1, lat=None, lon=None, rec_ts=None)])
    t_b = _track(2, [_obs(1, 0, 100.0, [402.0, 100.0, 462.0, 450.0], clip_idx=2, lat=None, lon=None, rec_ts=None)])
    res_miss = associate_tracklets([t_a, t_b], _enabled_cfg())
    assert len(res_miss["accepted_links"]) == 0
    assert res_miss["candidates"][0].decision == "insufficient_evidence"
    assert "gps_supporting" in res_miss["candidates"][0].missing_evidence

    # 2. Ambiguous competing targets within ambiguity_margin -> marked ambiguous instead of guessing!
    t_src = _track(1, [_obs(0, 0, 0.0, [500.0, 100.0, 560.0, 450.0], rec_ts="2025-11-26T10:00:00.000")])
    t_cand_a = _track(2, [_obs(10, 10, 400.0, [485.0, 100.0, 545.0, 450.0], rec_ts="2025-11-26T10:00:00.400")])
    t_cand_b = _track(3, [_obs(10, 10, 400.0, [515.0, 100.0, 575.0, 450.0], rec_ts="2025-11-26T10:00:00.400")])
    res_amb1 = associate_tracklets([t_src, t_cand_a, t_cand_b], _enabled_cfg(ambiguity_margin=0.10))
    res_amb2 = associate_tracklets([t_src, t_cand_a, t_cand_b], _enabled_cfg(ambiguity_margin=0.10))
    assert len(res_amb1["accepted_links"]) == 0
    assert len(res_amb1["ambiguous_links"]) >= 1
    assert [c.to_dict() for c in res_amb1["candidates"]] == [c.to_dict() for c in res_amb2["candidates"]]  # Deterministic!

    # 3. Anti-transitivity: T1 (frame 0..2) conflicts with T3 (frame 2..3 on frame 2!);
    # T2 (frame 5..6) could link from T1 AND link to T3, which would transitively merge conflicting {T1, T3}!
    # Second link MUST be blocked by transitive conflict guard!
    x1 = _track(
        1,
        [
            _obs(0, 0, 0.0, [400.0, 100.0, 460.0, 460.0], rec_ts="2025-11-26T10:00:00.000"),
            _obs(2, 2, 100.0, [402.0, 100.0, 462.0, 460.0], rec_ts="2025-11-26T10:00:00.100"),
        ],
    )
    x3 = _track(
        3,
        [
            _obs(2, 2, 100.0, [700.0, 100.0, 760.0, 460.0], rec_ts="2025-11-26T10:00:00.100"),
            _obs(4, 4, 200.0, [500.0, 100.0, 560.0, 460.0], rec_ts="2025-11-26T10:00:00.200"),
        ],
    )
    x2 = _track(
        2,
        [
            _obs(6, 6, 300.0, [405.0, 100.0, 465.0, 460.0], rec_ts="2025-11-26T10:00:00.300"),
        ],
    )
    # Link x1 -> x2 has strong alignment; x3 ends at frame 4 and also tries linking to x2, OR x2 -> x4...
    # Let's make x2 end before x3_late (x3 conflicts with x1 at frame 2? Wait: x3 at frame 2 conflicts with x1!).
    # Wait: candidate generation links earlier->later (x3 before x2); x1->x2 accepted (score higher), x3->x2 rejected by branching!
    # Also test chain T1(f0, f5 conflict T3@f5) -> T2(f8..f10) -> T3(f5 & f12? Wait if T3 starts at f12 it doesn't overlap f5, whereas if T1 & T3 share f5 and T1 ends f5, T2 is f7..f9, x3 shares f5 and reappears? Track keys of x1 and x3 overlap at f2, so x1->x3 hard conflict, and if x1->{x2} accepted first, {x1,x2} cannot join x3!).
    res_trans = associate_tracklets([x1, x3, x2], _enabled_cfg())
    for grp in res_trans["associated_groups"]:
        assert not (1 in grp and 3 in grp), "Transitive chain illegally bypassed hard conflict between 1 and 3!"


def test_orchestrator_emits_tracklet_association_report_and_preserves_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Synthetic pipeline test verifies tracklet_association_report.json, JSONL debug, and preserved provenance."""
    import cv2

    input_dir = tmp_path / "survey_in"
    input_dir.mkdir()
    clip1 = input_dir / "clip_01.mp4"
    srt1 = input_dir / "clip_01.srt"

    w, h, fps = 640, 360, 24
    raw_avi = tmp_path / "raw.avi"
    writer = cv2.VideoWriter(str(raw_avi), cv2.VideoWriter_fourcc(*"MJPG"), float(fps), (w, h))
    for _ in range(12):
        writer.write(np.zeros((h, w, 3), dtype=np.uint8))
    writer.release()
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(raw_avi), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip1)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    srt1.write_text(
        "1\n00:00:00,000 --> 00:00:00,500\n"
        "<font size=\"28\">SrtCnt : 1, DiffTime : 500ms\n"
        "2025-11-26 10:15:00.000\n"
        "[iso : 100] [shutter : 1/500] [fnum : 2.8] "
        "[latitude: 19.07600] [longitude: 72.87770] [rel_alt: 30.0 abs_alt: 45.0]</font>\n",
        encoding="utf-8",
    )

    class _MockFragDet(BaseDetectorAdapter):
        def __init__(self, spec: ModelSpec) -> None:
            super().__init__(spec, "cpu")
            self._loaded = True
            self.step = 0

        def load(self) -> None:
            self._loaded = True

        def detect(self, image_bgr: np.ndarray, conf_threshold=None, imgsz=None, max_det=None):
            # Sampled at interval 1 -> 12 frames; miss frames 3..7 to test fragmented track creation & report
            idx = self.step
            self.step += 1
            if 3 <= idx <= 7:
                return []
            return [RawDetection([280.0, 80.0, 340.0, 300.0], 0.90, 0, "electrical_pole")]

    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "outputs"
    monkeypatch.setattr(settings, "processed_data_dir", proc_dir)
    monkeypatch.setattr(settings, "output_dir", out_dir)
    engine = create_engine(f"sqlite:///{tmp_path / 'p4b.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    try:
        with SessionLocal() as db:
            run = repo.ensure_cli_survey_run(
                db,
                substation_name="SubP4B",
                feeder_name="Feed4B",
                network_type="HT",
                survey_name="Run4B",
                source_folder=str(input_dir),
            )
            run_id = run.id
            reg = ModelRegistry(device="cpu")
            reg.register_custom_adapter("pole_detector", _MockFragDet(reg.config.models["pole_detector"]))

            orch = PipelineOrchestrator(db, model_registry=reg, processed_root=proc_dir, outputs_root=out_dir)
            res = orch.run(
                run_id,
                mode="detect_only",
                sample_interval=1,
                job_config={
                    "mode": "detect_only",
                    "sampling_mode": "legacy_interval",
                    "sample_interval": 1,
                    "tracker_max_age_seconds": 0.15,  # Forces track expiration across frames 3..7!
                    "tracklet_association_enabled": True,
                    "tracklet_within_clip_max_gap_seconds": 2.0,
                },
            )
            assert res["status"] == "completed"

        ta_rep_path = proc_dir / run_id / "tracks" / "tracklet_association_report.json"
        ta_cand_path = proc_dir / run_id / "tracks" / "tracklet_candidates.jsonl"
        assert ta_rep_path.is_file()
        assert ta_cand_path.is_file()
        rep = json.loads(ta_rep_path.read_text(encoding="utf-8"))
        assert rep["enabled"] is True
        assert rep["summary"]["total_input_tracks"] == 2
        assert rep["summary"]["accepted_associations"] == 1
        assert rep["ground_truth_metrics"]["real_association_accuracy_measured"] is False
    finally:
        engine.dispose()
