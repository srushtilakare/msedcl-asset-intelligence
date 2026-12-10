"""Regression tests for DJI SRT parsing, top-view fallback retention, controlled geolocation fallbacks, and offline recomputation."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import settings
from backend.app.database.models import (
    GeolocationEstimate,
    PhysicalAsset,
    RecordingSessionRecord,
    SelectedObservation,
)
from backend.app.database.session import Base
from backend.app.engines.export.gis_exporter import export_geojson, export_kml
from backend.app.engines.export.unified_schema import (
    load_unified_excel_schema,
    map_asset_to_unified_row,
)
from backend.app.engines.geolocation.geolocation_reports import (
    apply_coordinate_conflicts_to_results,
    build_geolocation_selection_report,
    detect_coordinate_conflicts,
)
from backend.app.engines.geolocation.pole_geolocation import estimate_pole_geolocation
from backend.app.engines.telemetry.master_srt import generate_master_srt
from backend.app.engines.telemetry.srt_parser import parse_srt_file
from backend.app.engines.telemetry.synchronizer import synchronize_session
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.top_view_selector import select_best_top_view_observation
from backend.app.engines.tracking.tracker import TrackObservation
from backend.app.engines.tracking.view_selector import (
    SelectedView,
    select_best_top_view_with_report,
)
from backend.app.engines.video.metadata import VideoMetadata
from backend.app.repositories import pipeline_repository as repo
from scripts import recompute_geolocation as recomp_mod


def _draw_top_patch(size: int = 90) -> np.ndarray:
    img = np.full((size, size, 3), 125, dtype=np.uint8)
    c = size // 2
    cv2.circle(img, (c, c), 15, (60, 65, 70), -1)
    cv2.line(img, (15, c), (size - 15, c), (40, 45, 50), 5)
    for ix in (22, c, size - 22):
        cv2.circle(img, (ix, c), 5, (220, 220, 220), -1)
    return img


def _draw_side_patch(w: int = 120, h: int = 360) -> np.ndarray:
    img = np.full((h, w, 3), 135, dtype=np.uint8)
    c = w // 2
    cv2.rectangle(img, (c - 10, 20), (c + 10, h - 20), (65, 70, 75), -1)
    cv2.rectangle(img, (20, 60), (w - 20, 70), (40, 40, 45), -1)
    return img


def _make_tel(coords: list[tuple[float | None, float | None]], *, step_ms: float = 100.0) -> list[dict]:
    out = []
    for i, (lat, lon) in enumerate(coords):
        out.append(
            {
                "session_id": "sess_1",
                "source_clip_index": 1,
                "source_srt": "DJI_0844_W.SRT",
                "source_srt_filename": "DJI_0844_W.SRT",
                "source_video": "DJI_0844_W.MP4",
                "source_subtitle_index": i + 1,
                "global_subtitle_index": i + 1,
                "global_frame_index": i,
                "source_frame_index": i,
                "frame_count": i + 1,
                "original_recording_timestamp": f"2026-10-22T12:36:17.{i:03d}",
                "relative_altitude": 17.82,
                "absolute_altitude": 478.44,
                "focal_length": 24.0,
                "camera_orientation": {"drone_pitch": 1.9, "drone_roll": 3.8, "drone_yaw": -62.4},
                "global_start_ms": i * step_ms,
                "global_end_ms": (i + 1) * step_ms,
                "latitude": lat,
                "longitude": lon,
                "coordinate_valid": lat is not None and lon is not None,
                "matching_method": "exact_frame_reference",
                "telemetry_match_status": "matched" if (lat is not None and lon is not None) else "missing_coordinates",
            }
        )
    return out


def test_dji_longtitude_typo_and_drone_orientation_survive_master_srt_and_sync(tmp_path: Path):
    srt_path = tmp_path / "DJI_0844_W.SRT"
    blocks = []
    for i in range(15):
        s_ms = i * 33
        e_ms = (i + 1) * 33
        blocks.append(
            f"{i + 1}\n"
            f"00:00:00,{s_ms:03d} --> 00:00:00,{e_ms:03d}\n"
            f'<font size="28">FrameCnt: {i + 1}, DiffTime: 33ms\n'
            f"2026-10-22 12:36:17.{s_ms:03d}\n"
            f"[iso: 100] [shutter: 1/640.0] [fnum: 280] [ev: -0.7] [focal_len: 240] "
            f"[Drone: Yaw:-62.4, Pitch:1.9, Roll:3.8] "
            f"[latitude: 19.856395] [longtitude: 75.846879] [rel_alt: 17.820 abs_alt: 478.438]</font>\n"
        )
    srt_path.write_text("\n".join(blocks), encoding="utf-8")

    entries, report = parse_srt_file(srt_path)
    assert len(entries) == 15
    assert report.valid_coordinate_count == 15
    assert report.invalid_coordinate_count == 0
    assert report.missing_telemetry_count == 0
    assert entries[0].latitude == 19.856395
    assert entries[0].longitude == 75.846879
    assert entries[0].coordinate_valid is True
    assert entries[0].camera_orientation == {"drone_yaw": -62.4, "drone_pitch": 1.9, "drone_roll": 3.8}

    vid_path = tmp_path / "DJI_0844_W.MP4"
    sess_manifest = {
        "session_id": "session_001",
        "clips": [
            {
                "clip_index": 1,
                "filename": "DJI_0844_W.MP4",
                "video_path": str(vid_path),
                "srt_path": str(srt_path),
                "frame_count": 15,
                "duration_seconds": 0.5,
                "r_frame_rate": "30000/1001",
            }
        ],
    }
    merge_rep = {
        "session_id": "session_001",
        "clip_offsets": [
            {
                "clip_index": 1,
                "filename": "DJI_0844_W.MP4",
                "video_path": str(vid_path.resolve()),
                "srt_path": str(srt_path.resolve()),
                "start_frame_index": 0,
                "frame_count": 15,
                "start_offset_ms": 0.0,
                "duration_ms": 500.0,
                "r_frame_rate": "30000/1001",
                "fps": 29.97,
            }
        ],
    }
    vmeta = {
        str(vid_path): VideoMetadata(
            filename="DJI_0844_W.MP4",
            source_path=str(vid_path),
            file_size_bytes=1024,
            duration_seconds=0.5,
            frame_count=15,
            r_frame_rate="30000/1001",
            r_frame_rate_float=29.97,
            avg_frame_rate="30000/1001",
            avg_frame_rate_float=29.97,
            width=1920,
            height=1080,
            resolution="1920x1080",
            codec_name="h264",
        )
    }
    srt_rep = generate_master_srt(sess_manifest, {str(srt_path.resolve()): entries}, merge_rep, output_dir=tmp_path / "out", srt_reports_map={str(srt_path.resolve()): report})
    assert srt_rep["total_entries"] == 15
    assert srt_rep["missing_gps_entries"] == 0
    assert srt_rep["invalid_coordinate_entries"] == 0

    sync_rep = synchronize_session(
        sess_manifest,
        vmeta,
        merge_rep,
        master_telemetry_path=srt_rep["master_telemetry_path"],
        output_dir=tmp_path / "out",
        probe_packets=False,
    )
    assert sync_rep["matched_frames"] == 15
    assert sync_rep["missing_coordinate_frames"] == 0


def test_missing_gimbal_and_fallback_top_views_retain_valid_coordinates(tmp_path: Path):
    top_img = tmp_path / "top.jpg"
    side_img = tmp_path / "side.jpg"
    cv2.imwrite(str(top_img), _draw_top_patch())
    cv2.imwrite(str(side_img), _draw_side_patch())

    tel_series = _make_tel([(19.85639500, 75.84687900)] * 15)

    # 1. Missing gimbal metadata + compact crop -> likely_overhead & estimated
    obs_overhead_nogimbal = TrackObservation(
        frame_index=7,
        source_frame_index=7,
        timestamp_ms=700.0,
        playback_timestamp="00:00:00.700",
        bounding_box=[915, 495, 1005, 585],
        detection_confidence=0.90,
        detected_class="electrical_pole",
        source_video="DJI_0844_W.MP4",
        source_clip_index=1,
        image_width=1920,
        image_height=1080,
        sharpness_score=95.0,
        crop_path=str(top_img),
        telemetry=dict(tel_series[7], matched_telemetry_index=7),
        session_id="sess_1",
    )
    asset_ok = PhysicalPoleAsset(
        internal_asset_id="int_1",
        asset_id="POLE-0001",
        supporting_track_ids=[1],
        observations=[obs_overhead_nogimbal],
        association_status="confident",
        session_id="sess_1",
        source_clip_indices=[1],
    )
    top_ok, _, tv_out_ok = select_best_top_view_with_report(asset_ok, require_synchronized_telemetry=True, require_source_image=True)
    assert tv_out_ok["is_valid_top_view"] is True
    assert tv_out_ok["viewpoint_evidence_level"] == "likely_overhead"
    geo_ok = estimate_pole_geolocation(asset_ok, top_ok, tel_series, frame_pole_counts={7: 1})
    assert geo_ok.latitude == 19.85639500 and geo_ok.longitude == 75.84687900

    # 2. Full/side fallback only (is_valid_top_view=False) -> still preserves coordinates with fallback status + review!
    obs_side = TrackObservation(
        frame_index=7,
        source_frame_index=7,
        timestamp_ms=700.0,
        playback_timestamp="00:00:00.700",
        bounding_box=[900, 320, 1020, 680],
        detection_confidence=0.92,
        detected_class="electrical_pole",
        source_video="DJI_0844_W.MP4",
        source_clip_index=1,
        image_width=1920,
        image_height=1080,
        sharpness_score=95.0,
        crop_path=str(side_img),
        telemetry=dict(tel_series[7], matched_telemetry_index=7),
        session_id="sess_1",
    )
    asset_side = PhysicalPoleAsset(
        internal_asset_id="int_2",
        asset_id="POLE-0002",
        supporting_track_ids=[2],
        observations=[obs_side],
        association_status="confident",
        session_id="sess_1",
        source_clip_indices=[1],
    )
    top_side, _, tv_out_side = select_best_top_view_with_report(asset_side, require_synchronized_telemetry=True, require_source_image=True)
    assert tv_out_side["is_valid_top_view"] is False
    assert tv_out_side["is_fallback"] is True

    geo_side = estimate_pole_geolocation(asset_side, top_side, tel_series, frame_pole_counts={7: 1})
    assert geo_side.latitude == 19.85639500 and geo_side.longitude == 75.84687900
    assert geo_side.coordinate_status == "requires_review"
    assert geo_side.coordinate_evidence_status == "fallback_coordinate_estimate"
    assert geo_side.review_required is True
    assert geo_side.supporting_evidence["valid_top_view"] is False


def test_controlled_fallbacks_alternate_observation_alt_windows_and_jump_guard():
    # A) Alternate same-asset observation when primary observation lacks telemetry/is unmatched
    tel_a = _make_tel([(19.856395, 75.846879)] * 20)
    tel_a[2]["latitude"] = None
    tel_a[2]["longitude"] = None

    obs_unmatched = TrackObservation(
        frame_index=2,
        source_frame_index=2,
        timestamp_ms=200.0,
        playback_timestamp="00:00:00.200",
        bounding_box=[910, 490, 990, 570],
        detection_confidence=0.90,
        detected_class="electrical_pole",
        source_video="DJI_0844_W.MP4",
        source_clip_index=1,
        image_width=1920,
        image_height=1080,
        sharpness_score=80.0,
        telemetry={"telemetry_match_status": "unmatched", "matched_telemetry_index": 2, "session_id": "sess_1"},
        session_id="sess_1",
    )
    obs_good = TrackObservation(
        frame_index=12,
        source_frame_index=12,
        timestamp_ms=1200.0,
        playback_timestamp="00:00:01.200",
        bounding_box=[910, 490, 990, 570],
        detection_confidence=0.89,
        detected_class="electrical_pole",
        source_video="DJI_0844_W.MP4",
        source_clip_index=1,
        image_width=1920,
        image_height=1080,
        sharpness_score=85.0,
        telemetry=dict(tel_a[12], matched_telemetry_index=12),
        session_id="sess_1",
    )
    asset_alt = PhysicalPoleAsset(
        internal_asset_id="int_alt",
        asset_id="POLE-ALT",
        supporting_track_ids=[1],
        observations=[obs_unmatched, obs_good],
        association_status="confident",
        session_id="sess_1",
        source_clip_indices=[1],
    )
    top_unmatched = SelectedView(
        view_type="top_view",
        frame_index=2,
        source_frame_index=2,
        timestamp_ms=200.0,
        playback_timestamp="00:00:00.200",
        source_video="DJI_0844_W.MP4",
        bounding_box=[910, 490, 990, 570],
        detection_confidence=0.90,
        suitability_score=0.70,
        selection_method="visual_geometry_heuristic",
        image_path=None,
        evidence={"viewpoint_evidence_level": "likely_overhead"},
        requires_review=False,
        is_valid_top_view=True,
    )
    geo_alt = estimate_pole_geolocation(asset_alt, top_unmatched, tel_a)
    assert geo_alt.latitude == 19.856395 and geo_alt.longitude == 75.846879
    assert geo_alt.coordinate_status == "requires_review"
    assert geo_alt.coordinate_evidence_status == "fallback_coordinate_estimate"
    assert geo_alt.supporting_evidence["fallback_source"] == "alternate_asset_observation_window"

    # B) Bounded alternative window ±15 when ±6 around center has transient GPS nulls
    coords_dropout: list[tuple[float | None, float | None]] = [(19.856500, 75.846600)] * 40
    for k in range(14, 27):  # indices 14..26 (center 20 +/- 6) are None
        coords_dropout[k] = (None, None)
    tel_drop = _make_tel(coords_dropout)
    obs_drop = TrackObservation(
        frame_index=20,
        source_frame_index=20,
        timestamp_ms=2000.0,
        playback_timestamp="00:00:02.000",
        bounding_box=[910, 490, 990, 570],
        detection_confidence=0.9,
        detected_class="electrical_pole",
        source_video="DJI_0844_W.MP4",
        source_clip_index=1,
        image_width=1920,
        image_height=1080,
        sharpness_score=90.0,
        telemetry=dict(tel_drop[20], matched_telemetry_index=20, telemetry_match_status="missing_coordinates"),
        session_id="sess_1",
    )
    asset_drop = PhysicalPoleAsset(
        internal_asset_id="int_drop",
        asset_id="POLE-DROP",
        supporting_track_ids=[1],
        observations=[obs_drop],
        association_status="confident",
        session_id="sess_1",
        source_clip_indices=[1],
    )
    top_drop = SelectedView(
        view_type="top_view",
        frame_index=20,
        source_frame_index=20,
        timestamp_ms=2000.0,
        playback_timestamp="00:00:02.000",
        source_video="DJI_0844_W.MP4",
        bounding_box=[910, 490, 990, 570],
        detection_confidence=0.90,
        suitability_score=0.72,
        selection_method="visual_geometry_heuristic",
        image_path=None,
        evidence={"viewpoint_evidence_level": "likely_overhead"},
        requires_review=False,
        is_valid_top_view=True,
    )
    geo_drop = estimate_pole_geolocation(asset_drop, top_drop, tel_drop)
    assert geo_drop.latitude == 19.856500 and geo_drop.longitude == 75.846600
    assert geo_drop.coordinate_evidence_status == "fallback_coordinate_estimate"
    assert geo_drop.supporting_evidence["fallback_source"] == "alternative_window_15"

    # C) Dominant window mode across abrupt jump must NOT override valid anchor!
    coords_jump = [(19.837000, 75.869000)] * 6 + [(19.837500, 75.869500)] * 2  # ~76m away
    tel_jump = _make_tel(coords_jump)
    obs_j = TrackObservation(
        frame_index=6,
        source_frame_index=6,
        timestamp_ms=600.0,
        playback_timestamp="00:00:00.600",
        bounding_box=[910, 490, 990, 570],
        detection_confidence=0.9,
        detected_class="electrical_pole",
        source_video="DJI_0844_W.MP4",
        source_clip_index=1,
        image_width=1920,
        image_height=1080,
        sharpness_score=90.0,
        telemetry=dict(tel_jump[6], matched_telemetry_index=6),
        session_id="sess_1",
    )
    asset_j = PhysicalPoleAsset(
        internal_asset_id="int_j",
        asset_id="POLE-JUMP",
        supporting_track_ids=[1],
        observations=[obs_j],
        association_status="confident",
        session_id="sess_1",
        source_clip_indices=[1],
    )
    top_j = SelectedView(
        view_type="top_view",
        frame_index=6,
        source_frame_index=6,
        timestamp_ms=600.0,
        playback_timestamp="00:00:00.600",
        source_video="DJI_0844_W.MP4",
        bounding_box=[910, 490, 990, 570],
        detection_confidence=0.90,
        suitability_score=0.80,
        selection_method="visual_geometry_heuristic",
        image_path=None,
        evidence={"viewpoint_evidence_level": "likely_overhead"},
        requires_review=False,
        is_valid_top_view=True,
    )
    geo_j = estimate_pole_geolocation(asset_j, top_j, tel_jump)
    assert (geo_j.latitude, geo_j.longitude) == (19.8375, 75.8695)
    assert geo_j.coordinate_evidence_status == "ambiguous_coordinate"
    assert geo_j.review_required is True


def test_offline_recompute_script_dry_run_and_apply_preserves_verified_and_classification(tmp_path: Path, monkeypatch):
    # Create isolated SQLite DB & Survey Artifacts
    db_file = tmp_path / "test_recomp.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _fk_on(conn, _):
        cur = conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.close()

    Base.metadata.create_all(bind=engine)
    TestSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    proc_root = tmp_path / "processed"
    monkeypatch.setattr(settings, "processed_data_dir", proc_root)
    monkeypatch.setattr(settings, "database_path", db_file)
    monkeypatch.setattr(recomp_mod, "SessionLocal", TestSession)

    # Create raw DJI SRT with [longtitude: ...] typo
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    srt_path = raw_dir / "DJI_0844_W.SRT"
    vid_path = raw_dir / "DJI_0844_W.MP4"
    blocks = []
    for i in range(10):
        s_ms = i * 33
        e_ms = (i + 1) * 33
        blocks.append(
            f"{i + 1}\n00:00:00,{s_ms:03d} --> 00:00:00,{e_ms:03d}\n"
            f'<font size="28">FrameCnt: {i + 1}, DiffTime: 33ms\n2026-10-22 12:36:17.{s_ms:03d}\n'
            f"[Drone: Yaw:-62.4, Pitch:1.9, Roll:3.8] [latitude: 19.856395] [longtitude: 75.846879]</font>\n"
        )
    srt_path.write_text("\n".join(blocks), encoding="utf-8")

    top_p = raw_dir / "top.jpg"
    full_p = raw_dir / "full.jpg"
    cv2.imwrite(str(top_p), _draw_top_patch())
    cv2.imwrite(str(full_p), _draw_side_patch())

    with TestSession() as db:
        run = repo.ensure_cli_survey_run(
            db,
            substation_name="MIDC Substation",
            feeder_name="Chandan Jeera",
            network_type="HT",
            survey_name="recomp_test",
            source_folder=str(raw_dir),
            substation_code="MIDC",
            feeder_code="CJ",
        )
        sid = run.id
        sess_rec = RecordingSessionRecord(
            survey_run_id=sid,
            session_code="session_001",
            session_index=1,
            status="completed",
        )
        db.add(sess_rec)
        db.commit()
        db.refresh(sess_rec)

        survey_dir = proc_root / sid
        (survey_dir / "manifests").mkdir(parents=True, exist_ok=True)
        (survey_dir / "sessions" / "session_001" / "video").mkdir(parents=True, exist_ok=True)
        (survey_dir / "tracks").mkdir(parents=True, exist_ok=True)

        (survey_dir / "manifests" / "session_manifest.json").write_text(
            json.dumps(
                {
                    "sessions": [
                        {
                            "session_id": "session_001",
                            "clips": [
                                {
                                    "clip_index": 1,
                                    "filename": "DJI_0844_W.MP4",
                                    "video_path": str(vid_path),
                                    "srt_path": str(srt_path),
                                    "frame_count": 10,
                                    "duration_seconds": 0.33,
                                    "r_frame_rate": "30000/1001",
                                    "resolution": "1920x1080",
                                }
                            ],
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        (survey_dir / "sessions" / "session_001" / "video" / "video_merge_report.json").write_text(
            json.dumps(
                {
                    "session_id": "session_001",
                    "clip_offsets": [
                        {
                            "clip_index": 1,
                            "filename": "DJI_0844_W.MP4",
                            "video_path": str(vid_path.resolve()),
                            "srt_path": str(srt_path.resolve()),
                            "start_frame_index": 0,
                            "frame_count": 10,
                            "start_offset_ms": 0.0,
                            "duration_ms": 333.0,
                            "r_frame_rate": "30000/1001",
                            "fps": 29.97,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        tracks_json = [
            {
                "track_id": 1,
                "observations": [
                    {
                        "frame_index": 4,
                        "source_frame_index": 4,
                        "timestamp_ms": 133.0,
                        "playback_timestamp": "00:00:00.133",
                        "bounding_box": [910, 490, 990, 570],
                        "detection_confidence": 0.90,
                        "detected_class": "electrical_pole",
                        "source_video": str(vid_path),
                        "source_clip_index": 1,
                        "image_width": 1920,
                        "image_height": 1080,
                        "sharpness_score": 90.0,
                        "crop_path": str(top_p),
                        "telemetry": {"latitude": 19.856395, "longitude": None, "coordinate_valid": False},
                        "session_id": "session_001",
                    }
                ],
            },
            {
                "track_id": 2,
                "observations": [
                    {
                        "frame_index": 7,
                        "source_frame_index": 7,
                        "timestamp_ms": 233.0,
                        "playback_timestamp": "00:00:00.233",
                        "bounding_box": [910, 490, 990, 570],
                        "detection_confidence": 0.88,
                        "detected_class": "electrical_pole",
                        "source_video": str(vid_path),
                        "source_clip_index": 1,
                        "image_width": 1920,
                        "image_height": 1080,
                        "sharpness_score": 90.0,
                        "crop_path": str(top_p),
                        "telemetry": {"latitude": 19.856395, "longitude": None, "coordinate_valid": False},
                        "session_id": "session_001",
                    }
                ],
            },
        ]
        (survey_dir / "tracks" / "session_001_tracks.json").write_text(json.dumps(tracks_json), encoding="utf-8")

        # POLE-0001 unavailable (must recover), POLE-0002 manually verified (must NOT overwrite!)
        a1 = PhysicalAsset(
            survey_run_id=sid,
            session_id=sess_rec.id,
            asset_code="POLE-0001",
            supporting_track_ids_json="[1]",
            association_status="confident",
            predicted_class="33kv_pole",
            detection_confidence=0.90,
            classification_confidence=0.91,
            latitude=None,
            longitude=None,
            coordinate_method="neighbouring_gps_consistency",
            coordinate_status="unavailable",
            coordinate_quality_score=0.077,
            classification_image_path=str(full_p),
            review_required=True,
        )
        a2 = PhysicalAsset(
            survey_run_id=sid,
            session_id=sess_rec.id,
            asset_code="POLE-0002",
            supporting_track_ids_json="[2]",
            association_status="confident",
            predicted_class="11kv_pole",
            detection_confidence=0.88,
            classification_confidence=0.87,
            latitude=19.85000001,
            longitude=75.84000002,
            coordinate_method="authorized_human_review",
            coordinate_status="verified",
            coordinate_quality_score=1.0,
            classification_image_path=str(full_p),
            review_required=False,
        )
        db.add_all([a1, a2])
        db.flush()
        db.add_all(
            [
                SelectedObservation(
                    physical_asset_id=a1.id,
                    view_type="classification_view",
                    frame_index=4,
                    source_frame_index=4,
                    timestamp_ms=133.0,
                    playback_timestamp="00:00:00.133",
                    source_video=str(vid_path),
                    bbox_json="[910, 490, 990, 570]",
                    detection_confidence=0.90,
                    suitability_score=0.9,
                    selection_method="full_pole",
                    image_path=str(full_p),
                    requires_review=False,
                ),
                SelectedObservation(
                    physical_asset_id=a1.id,
                    view_type="top_view",
                    frame_index=4,
                    source_frame_index=4,
                    timestamp_ms=133.0,
                    playback_timestamp="00:00:00.133",
                    source_video=str(vid_path),
                    bbox_json="[910, 490, 990, 570]",
                    detection_confidence=0.90,
                    suitability_score=0.1,
                    selection_method="fallback",
                    image_path=None,
                    requires_review=True,
                ),
            ]
        )
        db.commit()

    # 1. Dry-run leaves DB unchanged
    dry_res = recomp_mod.recompute_survey_geolocation(sid, apply=False)
    assert dry_res["before_summary"]["valid_coordinates"] == 1
    assert dry_res["after_summary"]["valid_coordinates"] == 2
    assert dry_res["after_summary"]["verified_preserved_count"] == 1
    with TestSession() as db:
        a1_db = db.scalar(select(PhysicalAsset).where(PhysicalAsset.asset_code == "POLE-0001"))
        assert a1_db.latitude is None and a1_db.coordinate_status == "unavailable"

    # 2. Apply updates POLE-0001 cleanly while preserving classification & manually verified POLE-0002!
    app_res = recomp_mod.recompute_survey_geolocation(sid, apply=True)
    assert app_res["database_backup_path"] is not None
    assert Path(app_res["database_backup_path"]).is_file()
    with TestSession() as db:
        a1_db = db.scalar(select(PhysicalAsset).where(PhysicalAsset.asset_code == "POLE-0001"))
        a2_db = db.scalar(select(PhysicalAsset).where(PhysicalAsset.asset_code == "POLE-0002"))
        assert a1_db.latitude == 19.85639500 and a1_db.longitude == 75.84687900
        assert a1_db.predicted_class == "33kv_pole" and a1_db.classification_image_path == str(full_p)
        assert a2_db.latitude == 19.85000001 and a2_db.longitude == 75.84000002
        assert a2_db.coordinate_status == "verified"

        # Test unified schema & GIS export propagation on recomputed rows
        rows = repo.build_asset_export_rows(db, sid)
        schema = load_unified_excel_schema()
        u_row, u_prov = map_asset_to_unified_row(
            rows[0],
            workbook_category="HT",
            exported_image_filename="POLE-0001_full.jpg",
            schema=schema,
        )
        assert len(u_row) == 81
        assert u_row["location_code_x"] == "19.85639500"
        assert u_row["location_code_y"] == "75.84687900"
        assert u_row["latitude"] == 19.856395
        assert u_row["longitude"] == 75.846879
        assert u_prov["location_code_x"] == "geolocation"
        assert rows[0]["pole_image"] == str(full_p)

        kml_p = export_kml(rows, tmp_path / "assets.kml")
        root = ET.fromstring(kml_p.read_text(encoding="utf-8"))
        coords_text = root.find(".//{http://www.opengis.net/kml/2.2}coordinates").text
        assert "75.8468790,19.8563950,0" in coords_text

        geo_p = export_geojson(rows, tmp_path / "assets.geojson")
        gj = json.loads(geo_p.read_text(encoding="utf-8"))
        assert gj["metadata"]["exported_features"] == 2

    engine.dispose()
