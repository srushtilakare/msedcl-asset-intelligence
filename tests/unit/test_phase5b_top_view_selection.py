"""Phase 5B tests: top-view observation identification, orientation vs drone attitude, sync checks, and reporting."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from backend.app.engines.geolocation.pole_geolocation import estimate_pole_geolocation
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.full_view_selector import BoundedFrameCache
from backend.app.engines.tracking.top_view_selector import (
    assess_camera_orientation,
    assess_original_frame_alignment,
    build_top_view_selection_report,
    resolve_top_view_selection_config,
    save_top_view_selection_artifacts,
    select_best_top_view_observation,
)
from backend.app.engines.tracking.tracker import TrackObservation
from backend.app.engines.tracking.view_selector import (
    materialize_asset_views,
    select_best_classification_view,
    select_best_top_view,
    select_best_top_view_with_report,
)


def _draw_top_crown_patch(width: int = 90, height: int = 90, *, blur_ksize: int = 0) -> np.ndarray:
    img = np.full((height, width, 3), 125, dtype=np.uint8)
    cx, cy = width // 2, height // 2
    cv2.circle(img, (cx, cy), max(8, width // 6), (65, 70, 75), -1)
    cv2.line(img, (int(width * 0.15), cy), (int(width * 0.85), cy), (45, 45, 50), 5)
    for ix in [int(width * 0.22), cx, int(width * 0.78)]:
        cv2.circle(img, (ix, cy), max(3, width // 18), (215, 220, 225), -1)
        cv2.circle(img, (ix, cy), max(3, width // 18), (40, 40, 45), 1)
    if blur_ksize >= 3:
        img = cv2.GaussianBlur(img, (blur_ksize, blur_ksize), sigmaX=blur_ksize / 2.0)
    return img


def _draw_full_side_patch(width: int = 140, height: int = 380) -> np.ndarray:
    img = np.full((height, width, 3), 140, dtype=np.uint8)
    cx = width // 2
    cv2.rectangle(img, (cx - 10, 25), (cx + 10, height - 20), (65, 70, 75), -1)
    cv2.rectangle(img, (25, 65), (width - 25, 73), (45, 45, 50), -1)
    cv2.rectangle(img, (30, 100), (width - 30, 107), (45, 45, 50), -1)
    return img


def _sync_tele(
    *,
    gimbal_pitch: float | None = None,
    drone_pitch: float | None = None,
    match_status: str = "verified",
    matching_method: str = "frame_cnt_exact",
    ambiguous: bool = False,
    lat: float | None = 19.837214,
    lon: float | None = 75.869283,
    diff_ms: float = 4.0,
    source_srt: str = "clip1.SRT",
    clip_ok: bool = True,
    tile_bounds: list[int] | None = None,
    extra: dict | None = None,
) -> dict:
    orient: dict[str, float] = {}
    if gimbal_pitch is not None:
        orient["gimbal_pitch"] = gimbal_pitch
    if drone_pitch is not None:
        orient["drone_pitch"] = drone_pitch
    d = {
        "latitude": lat,
        "longitude": lon,
        "coordinate_valid": lat is not None and lon is not None and -90.0 <= float(lat) <= 90.0 and -180.0 <= float(lon) <= 180.0,
        "telemetry_match_status": match_status,
        "matching_method": matching_method,
        "ambiguous_match": ambiguous,
        "timestamp_difference_ms": diff_ms,
        "same_clip_telemetry_range": clip_ok,
        "source_srt": source_srt,
        "original_recording_timestamp": "2026-01-01T10:00:05.000",
        "camera_orientation": orient or None,
    }
    if tile_bounds is not None:
        d["tile_bounds"] = tile_bounds
    if extra:
        d.update(extra)
    return d


def _obs(
    frame_idx: int,
    bbox: list[float],
    crop_path: str | None,
    telemetry: dict,
    *,
    conf: float = 0.90,
    clip_idx: int = 1,
    source_video: str = "clip1.mp4",
    iw: int = 1920,
    ih: int = 1080,
    session_id: str = "sess_1",
) -> TrackObservation:
    return TrackObservation(
        frame_index=frame_idx,
        source_frame_index=frame_idx,
        timestamp_ms=frame_idx * 100.0,
        playback_timestamp=f"00:00:{frame_idx * 0.1:06.3f}",
        bounding_box=bbox,
        detection_confidence=conf,
        detected_class="electrical_pole",
        source_video=source_video,
        source_clip_index=clip_idx,
        image_width=iw,
        image_height=ih,
        crop_path=crop_path,
        telemetry=telemetry,
        session_id=session_id,
    )


def _asset(asset_id: str, observations: list[TrackObservation]) -> PhysicalPoleAsset:
    return PhysicalPoleAsset(
        internal_asset_id=f"int_{asset_id}",
        asset_id=asset_id,
        supporting_track_ids=[1, 2],
        observations=observations,
        association_status="confident",
        session_id="sess_1",
        source_clip_indices=sorted({o.source_clip_index for o in observations}),
    )


def test_orientation_vs_drone_body_attitude_and_missing_gimbal_metadata(tmp_path: Path):
    top_p = tmp_path / "top.jpg"
    cv2.imwrite(str(top_p), _draw_top_crown_patch())

    # Drone pitched -89 deg forward/down, camera gimbal pitch MISSING -> must NOT become orientation_supported
    obs_drone_only = _obs(
        1,
        [910, 490, 1000, 580],
        str(top_p),
        _sync_tele(gimbal_pitch=None, drone_pitch=-89.0),
    )
    orient_d = assess_camera_orientation(obs_drone_only)
    assert orient_d["camera_orientation_available"] is False
    assert orient_d["drone_orientation_present_only"] is True

    # Real camera gimbal nadir (-89 deg) beats image-only & drone-only
    obs_gimbal = _obs(
        2,
        [905, 485, 995, 575],
        str(top_p),
        _sync_tele(gimbal_pitch=-89.0, drone_pitch=-10.0),
    )
    asset = _asset("POLE-0001", [obs_drone_only, obs_gimbal])
    outcome = select_best_top_view_observation(asset)

    assert outcome["selected_observation"].frame_index == 2
    assert outcome["viewpoint_evidence_level"] == "orientation_supported_overhead"
    assert outcome["selection_method"] == "gimbal_metadata_guided"
    assert outcome["is_valid_top_view"] is True
    assert outcome["requires_top_view_review"] is False

    # When only no-gimbal candidate exists, never claim orientation_supported_overhead
    asset_no_gimbal = _asset("POLE-0002", [obs_drone_only])
    out_nog = select_best_top_view_observation(asset_no_gimbal)
    assert out_nog["viewpoint_evidence_level"] == "likely_overhead"
    assert out_nog["selection_method"] == "visual_geometry_heuristic"
    assert "camera_gimbal_orientation" in out_nog["selected_assessment"].missing_evidence


def test_oblique_and_full_side_rejected_against_anti_compensation(tmp_path: Path):
    top_p = tmp_path / "top.jpg"
    side_p = tmp_path / "side.jpg"
    cv2.imwrite(str(top_p), _draw_top_crown_patch())
    cv2.imwrite(str(side_p), _draw_full_side_patch())

    # Very high conf oblique candidate (gimbal -48 deg) and tall full-view (conf 0.99)
    obs_oblique = _obs(1, [900, 460, 1000, 610], str(top_p), _sync_tele(gimbal_pitch=-48.0), conf=0.99)
    obs_side = _obs(2, [880, 200, 1020, 620], str(side_p), _sync_tele(gimbal_pitch=-15.0), conf=0.99)
    obs_valid = _obs(3, [850, 480, 940, 570], str(top_p), _sync_tele(gimbal_pitch=None), conf=0.78)

    asset = _asset("POLE-0003", [obs_oblique, obs_side, obs_valid])
    outcome = select_best_top_view_observation(asset)
    assert outcome["selected_observation"].frame_index == 3
    assert outcome["is_valid_top_view"] is True
    assert outcome["rejection_reason_counts"]["oblique_view_unsuitable"] >= 1
    assert outcome["rejection_reason_counts"]["full_or_side_view_unsuitable"] >= 1

    # Asset with ONLY oblique & full/side -> fallback needing review, score capped < min_suitability
    asset_bad = _asset("POLE-0004", [obs_oblique, obs_side])
    view, chosen, out_bad = select_best_top_view_with_report(
        asset_bad,
        require_synchronized_telemetry=True,
        require_source_image=True,
    )
    assert out_bad["is_valid_top_view"] is False
    assert out_bad["is_fallback"] is True
    assert out_bad["requires_top_view_review"] is True
    assert view.is_valid_top_view is False
    assert view.requires_review is True
    assert view.image_path is None  # Invalid top-view does not save top_view.jpg as verified
    assert view.suitability_score < 0.45


def test_original_frame_alignment_and_tiled_detections_and_principal_point(tmp_path: Path):
    top_p = tmp_path / "top.jpg"
    cv2.imwrite(str(top_p), _draw_top_crown_patch())

    # Tiled detection in top-left corner of 1920x1080 original frame vs near center of 1920x1080 frame
    obs_corner_tiled = _obs(
        1,
        [180, 120, 270, 210],
        str(top_p),
        _sync_tele(gimbal_pitch=-90.0, tile_bounds=[0, 0, 500, 500]),
    )
    obs_centered = _obs(
        2,
        [915, 495, 1005, 585],
        str(top_p),
        _sync_tele(gimbal_pitch=-90.0, tile_bounds=[640, 320, 1280, 960]),
    )

    a_corner = assess_original_frame_alignment(obs_corner_tiled)
    a_center = assess_original_frame_alignment(obs_centered)
    assert a_corner["tiled_detection"] is True
    assert a_corner["reference_type"] == "original_image_center_proxy"
    assert a_center["alignment_score"] > a_corner["alignment_score"] + 0.4

    # Calibrated principal point shift changes reference point cleanly
    a_cal = assess_original_frame_alignment(obs_corner_tiled, principal_point_xy=(225.0, 165.0))
    assert a_cal["reference_type"] == "calibrated_principal_point"
    assert a_cal["alignment_score"] > 0.98

    asset = _asset("POLE-0005", [obs_corner_tiled, obs_centered])
    out = select_best_top_view_observation(asset)
    assert out["selected_observation"].frame_index == 2


def test_telemetry_sync_issues_and_missing_image_and_unrelated_session_rejected(tmp_path: Path):
    top_p = tmp_path / "top.jpg"
    cv2.imwrite(str(top_p), _draw_top_crown_patch())

    obs_invalid_bbox = _obs(1, [900, 500, 900, 500], str(top_p), _sync_tele(gimbal_pitch=-90.0))
    obs_missing_img = _obs(2, [915, 495, 1005, 585], str(tmp_path / "missing.jpg"), _sync_tele(gimbal_pitch=-90.0))
    obs_ambig_tel = _obs(3, [915, 495, 1005, 585], str(top_p), _sync_tele(gimbal_pitch=-90.0, ambiguous=True))
    obs_unmatched_tel = _obs(4, [915, 495, 1005, 585], str(top_p), _sync_tele(gimbal_pitch=-90.0, match_status="unmatched"))
    obs_wrong_session = _obs(5, [915, 495, 1005, 585], str(top_p), _sync_tele(gimbal_pitch=-90.0), session_id="wrong_sess")
    obs_good = _obs(6, [910, 490, 1000, 580], str(top_p), _sync_tele(gimbal_pitch=-90.0))

    asset = _asset("POLE-0006", [obs_invalid_bbox, obs_missing_img, obs_ambig_tel, obs_unmatched_tel, obs_wrong_session, obs_good])
    out = select_best_top_view_observation(asset, require_synchronized_telemetry=True, require_source_image=True)

    assert out["selected_observation"].frame_index == 6
    assert out["rejection_reason_counts"]["invalid_or_empty_crop"] == 1
    assert out["rejection_reason_counts"]["missing_source_image"] == 1
    assert out["rejection_reason_counts"]["ambiguous_telemetry_match"] == 1
    assert out["rejection_reason_counts"]["missing_synchronized_telemetry"] == 1
    assert out["rejection_reason_counts"]["unrelated_session_observation"] == 1


def test_cross_clip_top_before_full_preserves_phase5a_full_view_and_geolocation(tmp_path: Path):
    top_p = tmp_path / "top_c1.jpg"
    full_p = tmp_path / "full_c2.jpg"
    cv2.imwrite(str(top_p), _draw_top_crown_patch(95, 95))
    cv2.imwrite(str(full_p), _draw_full_side_patch(150, 400))

    # Top-view happens BEFORE full-view and across consecutive clips
    obs_top_c1 = _obs(
        5,
        [910, 495, 1005, 590],
        str(top_p),
        _sync_tele(gimbal_pitch=-88.0, source_srt="clip1.SRT"),
        clip_idx=1,
        source_video="clip1.mp4",
    )
    obs_full_c2 = _obs(
        25,
        [450, 120, 600, 520],
        str(full_p),
        _sync_tele(gimbal_pitch=-18.0, source_srt="clip2.SRT"),
        clip_idx=2,
        source_video="clip2.mp4",
        conf=0.95,
    )

    asset = _asset("POLE-0007", [obs_top_c1, obs_full_c2])
    cache = BoundedFrameCache(max_entries=4)

    top_v, top_o, top_out = select_best_top_view_with_report(
        asset, frame_cache=cache, require_synchronized_telemetry=True, require_source_image=True
    )
    cls_v, cls_o = select_best_classification_view(asset, frame_cache=cache)

    assert top_o.frame_index == 5 and top_o.source_clip_index == 1
    assert cls_o.frame_index == 25 and cls_o.source_clip_index == 2
    assert cls_v.requires_review is False

    # Materialize preserves full_view.jpg / classification_view.jpg separately from top_view.jpg
    assets_root = tmp_path / "assets"
    ev = materialize_asset_views(asset, top_v, top_o, cls_v, cls_o, assets_root, frame_cache=cache)
    assert Path(ev["artifact_paths"]["top_view"]).exists()
    assert Path(ev["artifact_paths"]["full_view"]).exists()
    assert ev["top_view_selection"]["viewpoint_evidence_level"] == "orientation_supported_overhead"

    # Existing geolocation compatibility (6-frame neighbourhood SRT medoid)
    telemetry_list = [
        {
            "global_subtitle_index": i + 1,
            "global_start_ms": i * 100.0,
            "global_end_ms": (i + 1) * 100.0,
            "source_srt": "clip1.SRT",
            "latitude": 19.837214,
            "longitude": 75.869283,
        }
        for i in range(40)
    ]
    geo = estimate_pole_geolocation(asset, top_v, telemetry_list, frame_pole_counts={5: 1})
    assert geo.coordinate_status == "estimated"
    assert geo.selected_frame_index == 5
    assert geo.latitude == 19.837214

    # Determinism & report/JSONL artifact generation
    top_v2, _, top_out2 = select_best_top_view_with_report(
        asset, frame_cache=cache, require_synchronized_telemetry=True, require_source_image=True
    )
    assert top_v.frame_index == top_v2.frame_index
    assert top_v.suitability_score == top_v2.suitability_score

    report = build_top_view_selection_report([top_out], processing_duration_s=0.02)
    arts = save_top_view_selection_artifacts([top_out], report, tmp_path / "reports")
    rep_json = json.loads(Path(arts["top_view_selection_report_json"]).read_text(encoding="utf-8"))
    assert rep_json["summary"]["assets_with_selected_top_view"] == 1
    assert rep_json["summary"]["orientation_supported_candidates"] == 1
    lines = Path(arts["top_view_candidates_jsonl"]).read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2


def test_config_validation_and_ffmpeg_top_view_extraction_and_zero_gps_proof(tmp_path: Path):
    cfg = resolve_top_view_selection_config({"top_view_weight_viewpoint": 7.0, "top_view_weight_alignment": 3.0})
    assert abs(sum(cfg["weights"].values()) - 1.0) < 1e-5
    assert cfg["calibration_status"] == "experimental_initial_defaults"

    # FFmpeg-style OpenCV clip with compact top crown near original frame center
    vid_p = tmp_path / "top_vid.mp4"
    writer = cv2.VideoWriter(str(vid_p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480))
    frame = np.full((480, 640, 3), 130, dtype=np.uint8)
    frame[195:285, 275:365] = _draw_top_crown_patch(90, 90)
    writer.write(frame)
    writer.release()

    # Repeated/valid GPS on a tall side-view does NOT prove overhead viewpoint!
    side_crop = tmp_path / "side_with_gps.jpg"
    cv2.imwrite(str(side_crop), _draw_full_side_patch(140, 380))
    obs_side_good_gps = _obs(
        1,
        [250, 40, 390, 420],
        str(side_crop),
        _sync_tele(gimbal_pitch=None, match_status="verified"),
        iw=640,
        ih=480,
    )
    obs_top_from_vid = _obs(
        0,
        [275, 195, 365, 285],
        None,  # Extracted straight from video frame 0 via Phase 5A cache/loader
        _sync_tele(gimbal_pitch=None, match_status="verified"),
        source_video=str(vid_p),
        iw=640,
        ih=480,
    )

    asset_side_only = _asset("POLE-SIDE", [obs_side_good_gps])
    out_side = select_best_top_view_observation(asset_side_only)
    assert out_side["is_valid_top_view"] is False
    assert out_side["viewpoint_evidence_level"] == "full_or_side_view"

    asset_vid = _asset("POLE-VID", [obs_side_good_gps, obs_top_from_vid])
    view, chosen, out_vid = select_best_top_view_with_report(asset_vid, require_synchronized_telemetry=True, require_source_image=True)
    assert chosen.frame_index == 0
    assert out_vid["selected_assessment"].image_source_kind == "source_video_frame"
    assert view.is_valid_top_view is True


def test_exact_frame_reference_telemetry_outranks_interval_and_nearest(tmp_path: Path):
    top_p = tmp_path / "top.jpg"
    cv2.imwrite(str(top_p), _draw_top_crown_patch())

    obs_nearest = _obs(
        1,
        [915, 495, 1005, 585],
        str(top_p),
        _sync_tele(matching_method="nearest_within_tolerance", match_status="tolerance_matched", diff_ms=25.0),
    )
    obs_interval = _obs(
        2,
        [915, 495, 1005, 585],
        str(top_p),
        _sync_tele(matching_method="timestamp_interval", match_status="matched", diff_ms=15.0),
    )
    obs_exact = _obs(
        3,
        [915, 495, 1005, 585],
        str(top_p),
        _sync_tele(matching_method="exact_frame_reference", match_status="matched", diff_ms=0.0),
    )

    asset = _asset("POLE-SYNC", [obs_nearest, obs_interval, obs_exact])
    out = select_best_top_view_observation(asset)
    assert out["selected_observation"].frame_index == 3
    scores = {c["provenance"]["global_frame_index"]: c["telemetry_reliability"]["telemetry_reliability_score"] for c in out["all_candidates"]}
    assert scores[3] > scores[2] > scores[1]


