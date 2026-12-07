"""Regression tests for false-positive suppression, tracking, multi-view deduplication, review & export safeguards."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import openpyxl
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import settings
from backend.app.database.models import PhysicalAsset, RecordingSessionRecord
from backend.app.database.session import Base
from backend.app.engines.detection.pole_detector import PoleDetectionRecord
from backend.app.engines.export.final_export_packager import generate_final_export_package
from backend.app.engines.geolocation.pole_geolocation import estimate_pole_geolocation
from backend.app.engines.telemetry.srt_parser import parse_srt_file
from backend.app.engines.tracking.asset_associator import (
    PhysicalPoleAsset,
    group_physical_pole_assets,
    resolve_asset_grouping_config,
)
from backend.app.engines.tracking.candidate_verifier import (
    suppress_same_frame_duplicate_detections,
    verify_physical_pole_candidate,
)
from backend.app.engines.tracking.tracker import ByteTrackStyleTracker, PoleTrack, TrackObservation
from backend.app.engines.tracking.tracklet_associator import (
    associate_tracklets,
    resolve_tracklet_association_config,
)
from backend.app.engines.tracking.view_selector import (
    select_best_classification_view,
    select_best_top_view_with_report,
)
from backend.app.engines.tracking.visual_audit import generate_asset_visual_audit
from backend.app.repositories import pipeline_repository as repo
from scripts import prepare_hard_negative_dataset as hnm_mod


def _det(
    frame_idx: int,
    box: list[float],
    conf: float,
    *,
    clip: int = 1,
    det_id: str | None = None,
    crop_path: str | None = None,
    ts_ms: float | None = None,
) -> PoleDetectionRecord:
    return PoleDetectionRecord(
        detection_id=det_id or f"det_{frame_idx}_{int(box[0])}",
        frame_index=frame_idx,
        source_frame_index=frame_idx,
        timestamp_ms=ts_ms if ts_ms is not None else frame_idx * (1000.0 / 30.0),
        playback_timestamp="00:00:00.000",
        bounding_box=list(box),
        detection_confidence=conf,
        detected_class="electrical_pole",
        source_video=f"DJI_{clip:04d}_W.MP4",
        source_clip_index=clip,
        image_width=1920,
        image_height=1080,
        sharpness_score=90.0,
        crop_path=crop_path,
    )


def _obs(
    frame_idx: int,
    box: list[float],
    conf: float = 0.85,
    *,
    clip: int = 1,
    ts_ms: float | None = None,
    crop_path: str | None = None,
    lat: float | None = 19.856395,
    lon: float | None = 75.846879,
    rec_ts: str | None = None,
    interpolated_box: bool = False,
) -> TrackObservation:
    tel: dict = {
        "latitude": lat,
        "longitude": lon,
        "coordinate_valid": lat is not None and lon is not None,
        "telemetry_match_status": "matched",
        "matching_method": "exact_frame_reference",
        "matched_telemetry_index": frame_idx,
        "interpolated_box": interpolated_box,
    }
    if rec_ts:
        tel["original_recording_timestamp"] = rec_ts
    return TrackObservation(
        frame_index=frame_idx,
        source_frame_index=frame_idx,
        timestamp_ms=ts_ms if ts_ms is not None else frame_idx * 33.33,
        playback_timestamp="00:00:00.000",
        bounding_box=list(box),
        detection_confidence=conf,
        detected_class="electrical_pole",
        source_video=f"DJI_{clip:04d}_W.MP4",
        source_clip_index=clip,
        image_width=1920,
        image_height=1080,
        sharpness_score=90.0,
        crop_path=crop_path,
        telemetry=tel,
        session_id="session_001",
    )


def test_candidate_verification_flags_fp_cues_and_protects_single_frame_genuine_poles(tmp_path: Path):
    # Weak horizontal vehicle-like crop + high closed-set cls conf -> MUST still trigger suspicion!
    truck_img = tmp_path / "truck.jpg"
    img_h = np.full((140, 310, 3), 90, dtype=np.uint8)
    cv2.rectangle(img_h, (20, 40), (290, 110), (140, 60, 50), -1)  # horizontal truck-like band
    cv2.imwrite(str(truck_img), img_h)

    asset_fp = PhysicalPoleAsset(
        asset_id="POLE-FP",
        supporting_track_ids=[1],
        observations=[
            _obs(10, [400, 400, 710, 540], conf=0.31, ts_ms=0.0, crop_path=str(truck_img)),
            _obs(25, [405, 420, 715, 560], conf=0.29, ts_ms=500.0, crop_path=str(truck_img)),
            # Interpolated entry must NOT count as independent detector observation!
            _obs(40, [410, 440, 720, 580], conf=0.30, ts_ms=1000.0, interpolated_box=True),
        ],
        association_status="ambiguous_requires_review",
    )
    res_fp = verify_physical_pole_candidate(
        asset_fp,
        crop_image_path=str(truck_img),
        classification_info={"predicted_class": "11kv_pole", "classification_confidence": 0.92},
    )
    assert res_fp.verification_status == "suspected_false_positive"
    assert res_fp.temporal_evidence["actual_detector_observations"] == 2  # Interpolated excluded!
    assert "wide_horizontal_non_pole_geometry" in res_fp.heuristic_flags
    assert res_fp.review_required is True

    # Single-frame genuine strong vertical pole -> MUST NOT be auto-rejected!
    pole_img = tmp_path / "pole.jpg"
    img_v = np.full((340, 100, 3), 130, dtype=np.uint8)
    cv2.rectangle(img_v, (44, 20), (56, 320), (60, 60, 60), -1)
    cv2.imwrite(str(pole_img), img_v)
    asset_single = PhysicalPoleAsset(
        asset_id="POLE-1FRAME",
        supporting_track_ids=[2],
        observations=[_obs(50, [900, 200, 1000, 540], conf=0.88, ts_ms=1500.0, crop_path=str(pole_img))],
        association_status="single_observation",
    )
    res_single = verify_physical_pole_candidate(
        asset_single,
        crop_image_path=str(pole_img),
        classification_info={"predicted_class": "11kv_pole", "classification_confidence": 0.90},
    )
    assert res_single.verification_status == "requires_pole_verification"
    assert res_single.review_required is True


def test_same_frame_nested_box_suppression_and_vertical_pan_tracking_deduplication(tmp_path: Path):
    # Frame 0: Pole + nested duplicate on same pole + distinct wide-apart pole inside frame
    dets_f0 = [
        _det(0, [880.0, 200.0, 1040.0, 520.0], 0.85, det_id="d0_a"),
        _det(0, [890.0, 210.0, 1030.0, 400.0], 0.36, det_id="d0_nested"),  # Nested same-pole duplicate!
        _det(0, [200.0, 150.0, 320.0, 500.0], 0.90, det_id="d0_b"),       # Simultaneous distinct pole B
    ]
    kept, suppressed = suppress_same_frame_duplicate_detections(dets_f0)
    assert [d.detection_id for d in kept] == ["d0_b", "d0_a"]
    assert len(suppressed) == 1 and suppressed[0]["suppressed_detection_id"] == "d0_nested"

    # Distinct small pole inside huge gantry wide box (IoU=0.05 < min_containment_iou) is NOT suppressed!
    dets_gantry = [
        _det(0, [548.0, 232.0, 1080.0, 1062.0], 0.72, det_id="gantry"),
        _det(0, [890.0, 468.0, 1070.0, 597.0], 0.68, det_id="crossarm"),
    ]
    kept_g, sup_g = suppress_same_frame_duplicate_detections(dets_gantry)
    assert len(kept_g) == 2 and len(sup_g) == 0

    # Fast vertical pan (+330px in 0.5s with dx=2px) recovers continuity under improved tracker settings
    tracker = ByteTrackStyleTracker(
        iou_threshold=0.3,
        max_center_distance_ratio=0.28,
        local_dist_ratio_limit=3.5,
        spatial_min_score=0.34,
        min_scale_similarity=0.32,
        enable_camera_motion_compensation=True,
        suppress_same_frame_duplicates=True,
        sample_interval=15,
    )
    tracker.update(0, [_det(0, [890.0, 468.0, 1070.0, 597.0], 0.75, ts_ms=0.0)], frame_timestamp_ms=0.0)
    tracker.update(15, [_det(15, [891.0, 791.0, 1073.0, 933.0], 0.65, ts_ms=500.0)], frame_timestamp_ms=500.0)
    tracks = tracker.finalize_all()
    assert len(tracks) == 1
    assert tracks[0].hit_count == 2


def test_safety_guards_prevent_unsafe_transitive_and_gps_only_merges(tmp_path: Path):
    # Track A and Track C co-occur simultaneously in frame 5; Track B bridges them temporally -> MUST NOT transitively merge!
    tr_a = PoleTrack(1, 0, 5, 0.0, 200.0, [1], [
        _obs(0, [300, 100, 380, 450], rec_ts="2026-10-22T12:36:17.000"),
        _obs(5, [305, 105, 385, 455], rec_ts="2026-10-22T12:36:17.200"),
    ], 0.9, 0.9, 2, True, session_id="session_001")
    tr_c = PoleTrack(3, 5, 10, 200.0, 400.0, [1], [
        _obs(5, [310, 110, 390, 460], rec_ts="2026-10-22T12:36:17.200"),
        _obs(10, [312, 112, 392, 462], rec_ts="2026-10-22T12:36:17.400"),
    ], 0.9, 0.9, 2, True, session_id="session_001")
    tr_b = PoleTrack(2, 15, 20, 500.0, 700.0, [1], [
        _obs(15, [308, 108, 388, 458], rec_ts="2026-10-22T12:36:17.500"),
    ], 0.9, 0.9, 1, False, session_id="session_001")

    t_cfg = resolve_tracklet_association_config(enabled=True)
    g_cfg = resolve_asset_grouping_config(auto_merge_enabled=True)
    t_res = associate_tracklets([tr_a, tr_b, tr_c], config=t_cfg)
    g_res = group_physical_pole_assets([tr_a, tr_b, tr_c], config=g_cfg, tracklet_association_result=t_res)

    # Track 1 and Track 3 MUST remain in distinct assets despite identical GPS & Track 2!
    assets = g_res["assets"]
    asset_with_1 = next(a for a in assets if 1 in a.supporting_track_ids)
    asset_with_3 = next(a for a in assets if 3 in a.supporting_track_ids)
    assert asset_with_1 is not asset_with_3


def test_manual_review_export_safeguards_hard_negatives_and_srt_longtitude(tmp_path: Path, monkeypatch):
    # 1. Verify [longtitude: ...] SRT typo compatibility preserved
    srt_p = tmp_path / "clip.SRT"
    srt_p.write_text(
        "1\n00:00:00,000 --> 00:00:00,033\n2026-10-22 12:36:17.000\n"
        "[Drone: Yaw:-62.4, Pitch:1.9, Roll:3.8] [latitude: 19.856395] [longtitude: 75.846879]\n",
        encoding="utf-8",
    )
    entries, rep = parse_srt_file(srt_p)
    assert len(entries) == 1 and entries[0].longitude == 75.846879 and entries[0].coordinate_valid is True

    # 2. Setup isolated DB to verify review decisions, verified coord preservation, and export safeguards
    db_file = tmp_path / "rev_exp.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _fk_on(conn, _):
        cur = conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.close()

    Base.metadata.create_all(bind=engine)
    TestSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    monkeypatch.setattr(settings, "processed_data_dir", tmp_path / "processed")
    monkeypatch.setattr(hnm_mod, "SessionLocal", TestSession)

    full_img = tmp_path / "full.jpg"
    cv2.imwrite(str(full_img), np.full((300, 100, 3), 120, dtype=np.uint8))

    with TestSession() as db:
        run = repo.ensure_cli_survey_run(db, substation_name="S", feeder_name="F", network_type="HT", survey_name="T", source_folder=str(tmp_path))
        sess = RecordingSessionRecord(survey_run_id=run.id, session_code="session_001", session_index=1, status="completed")
        db.add(sess)
        db.commit()
        db.refresh(sess)

        a_ok = PhysicalAsset(survey_run_id=run.id, session_id=sess.id, asset_code="POLE-0001", supporting_track_ids_json="[1]", association_status="confident", predicted_class="11kv_pole", detection_confidence=0.90, classification_confidence=0.92, latitude=19.85, longitude=75.84, coordinate_status="verified", coordinate_method="authorized_human_review", classification_image_path=str(full_img), review_required=False)
        a_rej = PhysicalAsset(survey_run_id=run.id, session_id=sess.id, asset_code="POLE-0002", supporting_track_ids_json="[2]", association_status="confident", predicted_class="lt_pole", detection_confidence=0.35, classification_confidence=0.50, latitude=19.85, longitude=75.84, coordinate_status="requires_review", classification_image_path=str(full_img), review_required=True)
        a_dup = PhysicalAsset(survey_run_id=run.id, session_id=sess.id, asset_code="POLE-0003", supporting_track_ids_json="[3]", association_status="confident", predicted_class="11kv_pole", detection_confidence=0.70, classification_confidence=0.80, latitude=19.85, longitude=75.84, coordinate_status="requires_review", classification_image_path=str(full_img), review_required=True)
        a_susp = PhysicalAsset(survey_run_id=run.id, session_id=sess.id, asset_code="POLE-0004", supporting_track_ids_json="[4]", association_status="suspected_false_positive", predicted_class="11kv_pole", detection_confidence=0.30, classification_confidence=0.45, latitude=19.85, longitude=75.84, coordinate_status="requires_review", classification_image_path=str(full_img), review_required=True)
        db.add_all([a_ok, a_rej, a_dup, a_susp])
        db.commit()

        repo.record_manual_review(db, a_ok.id, reviewer="qa", decision="confirm_pole", notes="Genuine 11kV")
        repo.record_manual_review(db, a_rej.id, reviewer="qa", decision="reject_non_pole", false_positive_category="tree", notes="Roadside tree")
        repo.record_manual_review(db, a_dup.id, reviewer="qa", decision="confirm_duplicate", duplicate_of_asset_code="POLE-0001")

        rows = repo.build_asset_export_rows(db, run.id)
        out_dir = tmp_path / "exports"
        pkg = generate_final_export_package(
            survey_run_id=run.id,
            survey_name="T",
            out_dir=out_dir,
            asset_rows=rows,
            processing_summary={"survey_run_id": run.id},
            source_rows=[],
            quality_issues=[],
            export_policy="draft_include_proposed",
            include_suspected_false_positives=False,
        )
        # Only POLE-0001 exported; POLE-0002 (rejected_non_pole), POLE-0003 (superseded_duplicate), POLE-0004 (unresolved suspected FP) excluded!
        vr = pkg["validation_report"]
        assert vr["included_assets_count"] == 1
        assert vr["excluded_assets_count"] == 3
        wb = openpyxl.load_workbook(pkg["excel_paths"]["HT"])
        assert wb.active.max_row == 2 and wb.active.max_column == 115
        wb.close()

        # Verify visual audit leaves manual GT fields strictly blank
        audit = generate_asset_visual_audit(
            [{"asset_id": "POLE-0001", "predicted_class": "11kv_pole", "full_view_image_path": str(full_img)}],
            tmp_path / "audit",
            survey_id=run.id,
        )
        with Path(audit["asset_accuracy_audit_csv"]).open("r", encoding="utf-8") as fh:
            r0 = next(csv.DictReader(fh))
            assert r0["is_genuine_pole"] == "" and r0["ground_truth_class"] == ""

        # Verify hard negative prep segregates confirmed negatives cleanly from unreviewed suspicions
        fp_jsonl = tmp_path / "fp.jsonl"
        fp_jsonl.write_text(json.dumps({"asset_id": "POLE-0004", "original_asset_codes": ["POLE-0004"]}) + "\n", encoding="utf-8")
        hnm_res = hnm_mod.prepare_hard_negative_mining(run.id, fp_jsonl=fp_jsonl, output_root=tmp_path / "hnm")
        assert hnm_res["counts"]["confirmed_negatives"] == 1   # POLE-0002 only
        assert hnm_res["counts"]["candidate_negatives"] == 1   # POLE-0004 stays unconfirmed!
        assert hnm_res["counts"]["confirmed_positives"] == 1   # POLE-0001 only

    engine.dispose()
