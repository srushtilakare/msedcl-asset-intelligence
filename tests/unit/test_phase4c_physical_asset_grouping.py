"""Unit and synthetic regression tests for Phase 4C conflict-safe physical asset grouping."""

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
from backend.app.engines.export.gis_exporter import export_csv
from backend.app.engines.models.base import BaseDetectorAdapter, RawDetection
from backend.app.engines.models.config_loader import ModelSpec
from backend.app.engines.models.registry import ModelRegistry
from backend.app.engines.tracking.asset_associator import (
    associate_physical_assets,
    group_physical_pole_assets,
    resolve_asset_grouping_config,
)
from backend.app.engines.tracking.tracker import PoleTrack, TrackObservation
from backend.app.engines.tracking.tracklet_associator import (
    TrackletAssociationCandidate,
    associate_tracklets,
    resolve_tracklet_association_config,
)
from backend.app.engines.tracking.view_selector import select_best_classification_view, select_best_top_view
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
    conf: float = 0.90,
    lat: float | None = 19.0760,
    lon: float | None = 72.8777,
    gimbal_pitch: float | None = None,
) -> TrackObservation:
    tele: dict = {"global_pts_ms": pts_ms}
    if lat is not None and lon is not None:
        tele["latitude"] = lat
        tele["longitude"] = lon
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
        sharpness_score=85.0,
        telemetry=tele,
        session_id=session_id,
    )


def _track(
    tid: int,
    observations: list[TrackObservation],
    *,
    session_id: str = "session_001",
    confirmed: bool | None = None,
    requires_review: bool = False,
    ambig_reasons: list[str] | None = None,
) -> PoleTrack:
    confs = [o.detection_confidence for o in observations]
    clips = sorted({o.source_clip_index for o in observations})
    is_conf = confirmed if confirmed is not None else (len(observations) >= 2)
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
        is_confirmed=is_conf,
        session_id=session_id,
        min_confidence=min(confs),
        duration_ms=observations[-1].timestamp_ms - observations[0].timestamp_ms,
        requires_review=requires_review,
        ambiguous_association_reasons=list(ambig_reasons or []),
    )


def test_component_conflict_transitivity_and_weak_evidence_blocking() -> None:
    """Blocks component-level & transitive conflicts even on pre-accepted links, and rejects weak/correlated-only links."""
    # T1 (f0..f2) conflicts with T3 (f2..f4) via simultaneous f2!
    # T2 (f6..f8) sits downstream; mocked accepted links (T1->T2 and T2->T3) attempt transitive merge!
    t1 = _track(1, [_obs(0, 0, 0.0, [300.0, 100.0, 360.0, 480.0]), _obs(2, 2, 100.0, [302.0, 100.0, 362.0, 480.0])])
    t2 = _track(2, [_obs(6, 6, 300.0, [306.0, 100.0, 366.0, 480.0]), _obs(8, 8, 400.0, [308.0, 100.0, 368.0, 480.0])])
    t3 = _track(3, [_obs(2, 2, 100.0, [800.0, 100.0, 860.0, 480.0]), _obs(10, 10, 500.0, [310.0, 100.0, 370.0, 480.0])])

    mock_accepted = [
        TrackletAssociationCandidate(
            source_track_id=1,
            target_track_id=2,
            session_id="session_001",
            candidate_scope="within_clip",
            association_score=0.88,
            individual_evidence_scores={"motion_and_spatial_continuity": 0.90, "geometry_and_viewpoint": 0.92},
            available_evidence=["motion_and_spatial_continuity", "geometry_and_viewpoint"],
            missing_evidence=[],
            hard_conflicts=[],
            decision="accepted",
            decision_reason="mocked_strong_pair",
        ),
        TrackletAssociationCandidate(
            source_track_id=2,
            target_track_id=3,
            session_id="session_001",
            candidate_scope="within_clip",
            association_score=0.80,
            individual_evidence_scores={"motion_and_spatial_continuity": 0.80, "geometry_and_viewpoint": 0.85},
            available_evidence=["motion_and_spatial_continuity", "geometry_and_viewpoint"],
            missing_evidence=[],
            hard_conflicts=[],
            decision="accepted",
            decision_reason="mocked_transitive_trap",
        ),
    ]
    res = group_physical_pole_assets(
        [t1, t2, t3],
        tracklet_association_result={"enabled": True, "accepted_links": mock_accepted, "conflict_pairs": []},
    )
    rep = res["report"]["summary"]
    assert rep["accepted_group_merges"] == 1
    assert rep["rejected_group_merges"] == 1
    assert rep["transitive_conflicts_prevented"] == 1
    assert rep["unassigned_observations"] == 0
    assert rep["duplicate_observation_assignments"] == 0
    # T1 & T3 MUST never share an asset group!
    assert len(res["assets"]) == 2
    t3_asset = next(a for a in res["assets"] if 3 in a.supporting_track_ids)
    assert 1 not in t3_asset.supporting_track_ids
    assert t3_asset.identity_resolution_status == "conflicting_association"
    assert t3_asset.review_required is True

    # Correlated non-identifying evidence (temporal + continuity + GPS + high aggregate score, low spatial) MUST be rejected
    ta = _track(10, [_obs(0, 0, 0.0, [200.0, 100.0, 260.0, 480.0]), _obs(1, 1, 50.0, [202.0, 100.0, 262.0, 480.0])])
    tb = _track(11, [_obs(4, 4, 200.0, [1100.0, 100.0, 1160.0, 480.0]), _obs(5, 5, 250.0, [1102.0, 100.0, 1162.0, 480.0])])
    weak_link = TrackletAssociationCandidate(
        source_track_id=10,
        target_track_id=11,
        session_id="session_001",
        candidate_scope="within_clip",
        association_score=0.82,
        individual_evidence_scores={
            "temporal_compatibility": 0.95,
            "recording_continuity": 0.90,
            "motion_and_spatial_continuity": 0.15,  # No real spatial/motion support!
            "geometry_and_viewpoint": 0.95,
            "gps_supporting": 1.0,
        },
        available_evidence=["temporal_compatibility", "recording_continuity", "motion_and_spatial_continuity", "geometry_and_viewpoint", "gps_supporting"],
        missing_evidence=[],
        hard_conflicts=[],
        decision="accepted",
        decision_reason="weak_correlated_only",
    )
    weak_res = group_physical_pole_assets(
        [ta, tb],
        tracklet_association_result={"enabled": True, "accepted_links": [weak_link], "conflict_pairs": []},
    )
    assert len(weak_res["assets"]) == 2
    assert weak_res["report"]["summary"]["rejected_group_merges"] == 1


def test_legacy_override_prevention_cross_session_gps_identical_and_stable_ids() -> None:
    """Enforces conflict guards even without Phase 4B, rejects identical-GPS/cross-session merges, and ensures stable IDs."""
    # Cross-session + identical GPS + identical class + identical bbox MUST NOT merge
    s1_t = _track(1, [_obs(0, 0, 0.0, [300.0, 100.0, 360.0, 460.0], session_id="session_001"), _obs(1, 1, 40.0, [302.0, 100.0, 362.0, 460.0], session_id="session_001")], session_id="session_001")
    s2_t = _track(2, [_obs(0, 0, 0.0, [300.0, 100.0, 360.0, 460.0], session_id="session_002"), _obs(1, 1, 40.0, [302.0, 100.0, 362.0, 460.0], session_id="session_002")], session_id="session_002")
    res_xs = group_physical_pole_assets([s1_t, s2_t], tracklet_association_result=None)
    assert len(res_xs["assets"]) == 2

    # Same-clip distinct nearby / identical-GPS poles co-occurring -> MUST NOT merge in legacy fallback
    p1 = _track(1, [_obs(0, 0, 0.0, [200.0, 100.0, 260.0, 460.0]), _obs(5, 5, 200.0, [205.0, 100.0, 265.0, 460.0])])
    p2 = _track(2, [_obs(5, 5, 200.0, [900.0, 100.0, 960.0, 460.0]), _obs(10, 10, 400.0, [905.0, 100.0, 965.0, 460.0])])
    # Also single-observation candidate retained (never dropped!) alongside resolved assets
    p_single = _track(3, [_obs(20, 20, 800.0, [1400.0, 100.0, 1450.0, 450.0], conf=0.35)], confirmed=False, requires_review=True)

    res1 = group_physical_pole_assets([p1, p2, p_single], tracklet_association_result=None)
    res2 = group_physical_pole_assets([p1, p2, p_single], tracklet_association_result=None)
    assert len(res1["assets"]) == 3
    assert [a.internal_asset_id for a in res1["assets"]] == [a.internal_asset_id for a in res2["assets"]]
    assert [a.asset_id for a in res1["assets"]] == [a.asset_id for a in res2["assets"]]
    assert res1["track_to_asset"] == res2["track_to_asset"]
    assert res1["observation_to_asset"] == res2["observation_to_asset"]
    assert res1["report"]["summary"]["single_observation_candidates_retained"] == 1
    assert res1["report"]["summary"]["resolved_asset_count"] == 2
    assert res1["report"]["summary"]["unresolved_candidate_count"] == 1
    assert res1["assets"][2].identity_resolution_status == "insufficient_evidence"
    assert res1["assets"][2].review_required is True


def test_valid_vs_uncertain_full_and_top_view_associations_and_resolved_counts() -> None:
    """Preserves valid full+top evidence cleanly while flagging unsupported full->top transitions & ambiguous candidates."""
    # Valid full-view (Clip 1) + top-view (Clip 2) with strong spatial & width alignment + changed drone GPS
    # Note: slight drone GPS shift (8m) while spatial alignment holds does NOT falsely split the pole!
    t_full = _track(
        1,
        [
            _obs(10, 10, 0.0, [880.0, 180.0, 960.0, 720.0], clip_idx=1, lat=19.07600, lon=72.87770, gimbal_pitch=-35.0),
            _obs(20, 20, 500.0, [885.0, 220.0, 965.0, 700.0], clip_idx=1, lat=19.07602, lon=72.87772, gimbal_pitch=-45.0),
        ],
    )
    t_top = _track(
        2,
        [
            _obs(25, 0, 700.0, [886.0, 350.0, 974.0, 440.0], clip_idx=2, lat=19.07606, lon=72.87776, gimbal_pitch=-89.0),
            _obs(30, 5, 950.0, [888.0, 380.0, 976.0, 470.0], clip_idx=2, lat=19.07608, lon=72.87778, gimbal_pitch=-90.0),
        ],
    )
    valid_link = TrackletAssociationCandidate(
        source_track_id=1,
        target_track_id=2,
        session_id="session_001",
        candidate_scope="cross_clip",
        association_score=0.82,
        individual_evidence_scores={
            "motion_and_spatial_continuity": 0.85,
            "geometry_and_viewpoint": 0.78,
            "gps_supporting": 0.70,
        },
        available_evidence=["motion_and_spatial_continuity", "geometry_and_viewpoint", "gps_supporting"],
        missing_evidence=[],
        hard_conflicts=[],
        decision="accepted",
        decision_reason="valid_full_to_top",
        viewpoint_transition="full_to_top",
    )
    res_ft = group_physical_pole_assets(
        [t_full, t_top],
        tracklet_association_result={"enabled": True, "accepted_links": [valid_link], "conflict_pairs": []},
    )
    assert len(res_ft["assets"]) == 1
    asset = res_ft["assets"][0]
    assert asset.has_full_view_evidence is True
    assert asset.has_top_view_evidence is True
    assert asset.identity_resolution_status == "requires_identity_review"
    assert len(asset.observations) == 4
    # Confirm view selectors choose appropriate views cleanly
    tv, _ = select_best_top_view(asset)
    cv, _ = select_best_classification_view(asset)
    assert tv.is_valid_top_view is True
    assert cv.frame_index in {10, 20}

    # Unsupported full-to-top transition (low spatial support < 0.60) MUST NOT force merge
    t_top_far = _track(
        3,
        [
            _obs(25, 0, 700.0, [1200.0, 350.0, 1290.0, 440.0], clip_idx=2, gimbal_pitch=-89.0),
            _obs(30, 5, 950.0, [1205.0, 380.0, 1295.0, 470.0], clip_idx=2, gimbal_pitch=-90.0),
        ],
    )
    weak_ft_link = TrackletAssociationCandidate(
        source_track_id=1,
        target_track_id=3,
        session_id="session_001",
        candidate_scope="cross_clip",
        association_score=0.68,
        individual_evidence_scores={
            "motion_and_spatial_continuity": 0.42,  # Below 0.60 view-transition threshold!
            "geometry_and_viewpoint": 0.50,
            "gps_supporting": 0.90,
        },
        available_evidence=["motion_and_spatial_continuity", "geometry_and_viewpoint", "gps_supporting"],
        missing_evidence=[],
        hard_conflicts=[],
        decision="accepted",
        decision_reason="unsupported_view_transition",
        viewpoint_transition="full_to_top",
    )
    res_unsup = group_physical_pole_assets(
        [t_full, t_top_far],
        tracklet_association_result={"enabled": True, "accepted_links": [weak_ft_link], "conflict_pairs": []},
    )
    assert len(res_unsup["assets"]) == 2
    assert res_unsup["report"]["summary"]["possible_duplicate_candidates"] >= 1


def test_orchestrator_emits_grouping_report_mappings_and_export_status_compatibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Synthetic pipeline test verifies grouping report, asset map JSON, stable IDs, and exporter review status visibility."""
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

    class _MockGroupingDet(BaseDetectorAdapter):
        def __init__(self, spec: ModelSpec) -> None:
            super().__init__(spec, "cpu")
            self._loaded = True
            self.step = 0

        def load(self) -> None:
            self._loaded = True

        def detect(self, image_bgr: np.ndarray, conf_threshold=None, imgsz=None, max_det=None):
            idx = self.step
            self.step += 1
            # Frames 0..10 (at interval 2 -> 6 sampled frames): Pole 1 steady, Pole 2 appears once on frame 4!
            if idx == 2:
                return [
                    RawDetection([120.0, 60.0, 180.0, 300.0], 0.90, 0, "electrical_pole"),
                    RawDetection([420.0, 60.0, 470.0, 290.0], 0.85, 0, "electrical_pole"),
                ]
            return [RawDetection([120.0, 60.0, 180.0, 300.0], 0.90, 0, "electrical_pole")]

    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "outputs"
    monkeypatch.setattr(settings, "processed_data_dir", proc_dir)
    monkeypatch.setattr(settings, "output_dir", out_dir)
    engine = create_engine(f"sqlite:///{tmp_path / 'p4c.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    try:
        with SessionLocal() as db:
            run = repo.ensure_cli_survey_run(
                db,
                substation_name="SubP4C",
                feeder_name="Feed4C",
                network_type="HT",
                survey_name="Run4C",
                source_folder=str(input_dir),
            )
            run_id = run.id
            reg = ModelRegistry(device="cpu")
            reg.register_custom_adapter("pole_detector", _MockGroupingDet(reg.config.models["pole_detector"]))

            orch = PipelineOrchestrator(db, model_registry=reg, processed_root=proc_dir, outputs_root=out_dir)
            res = orch.run(
                run_id,
                mode="detect_only",
                sample_interval=2,
                job_config={
                    "mode": "detect_only",
                    "sampling_mode": "legacy_interval",
                    "sample_interval": 2,
                },
            )
            assert res["status"] == "completed"
            rows = repo.build_asset_export_rows(db, run_id)
            assert len(rows) == 2
            statuses = {r["asset_id"]: r["association_status"] for r in rows}
            assert "POLE-0001" in statuses and "POLE-0002" in statuses
            # Single-observation pole MUST be retained AND exported with review_required=True!
            single_row = next(r for r in rows if r["association_status"] == "single_observation")
            assert single_row["review_required"] is True

            csv_path = tmp_path / "export_check.csv"
            export_csv(rows, csv_path)
            csv_text = csv_path.read_text(encoding="utf-8")
            assert "association_status" in csv_text
            assert "single_observation" in csv_text

        grp_rep_path = proc_dir / run_id / "assets" / "physical_asset_grouping_report.json"
        map_path = proc_dir / run_id / "assets" / "track_and_observation_asset_map.json"
        assert grp_rep_path.is_file()
        assert map_path.is_file()
        grp_rep = json.loads(grp_rep_path.read_text(encoding="utf-8"))
        assert grp_rep["summary"]["total_candidate_asset_groups"] == 2
        assert grp_rep["summary"]["resolved_asset_count"] == 1
        assert grp_rep["summary"]["unresolved_candidate_count"] == 1
        assert grp_rep["summary"]["unassigned_observations"] == 0
        assert grp_rep["summary"]["duplicate_observation_assignments"] == 0
        assert grp_rep["ground_truth_metrics"]["physical_deduplication_accuracy_measured"] is False
    finally:
        engine.dispose()
