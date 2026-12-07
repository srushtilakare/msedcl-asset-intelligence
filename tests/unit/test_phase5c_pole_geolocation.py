"""Phase 5C tests: neighboring SRT coordinate selection, spatial checks, conflicts, reports, and offline eval."""

from __future__ import annotations

import json
from pathlib import Path

from backend.app.engines.geolocation.geolocation_reports import (
    apply_coordinate_conflicts_to_results,
    build_geolocation_selection_report,
    detect_coordinate_conflicts,
    evaluate_geolocation_against_ground_truth,
    save_geolocation_artifacts,
)
from backend.app.engines.geolocation.pole_geolocation import estimate_pole_geolocation
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.tracker import TrackObservation
from backend.app.engines.tracking.view_selector import SelectedView


def _make_tel_series(
    coords: list[tuple[float | None, float | None]],
    *,
    session_id: str = "sess_1",
    clip_indices: list[int] | None = None,
    step_ms: float = 100.0,
    gap_after_idx: dict[int, float] | None = None,
) -> list[dict]:
    records = []
    t_ms = 0.0
    gaps = gap_after_idx or {}
    for i, (lat, lon) in enumerate(coords):
        ci = clip_indices[i] if clip_indices is not None else 1
        records.append(
            {
                "session_id": session_id,
                "source_clip_index": ci,
                "source_srt": f"clip{ci}.SRT",
                "source_srt_filename": f"clip{ci}.SRT",
                "source_video": f"clip{ci}.MP4",
                "source_subtitle_index": i + 1,
                "global_subtitle_index": i + 1,
                "global_frame_index": i,
                "original_recording_timestamp": f"2026-01-01T10:00:{i:02d}",
                "relative_altitude": 25.0,
                "absolute_altitude": 525.0,
                "focal_length": 24.0,
                "camera_orientation": {"gimbal_pitch": -90.0},
                "global_start_ms": t_ms,
                "global_end_ms": t_ms + step_ms,
                "latitude": lat,
                "longitude": lon,
                "matching_method": "exact_frame_reference",
                "telemetry_match_status": "matched",
            }
        )
        t_ms += step_ms + gaps.get(i, 0.0)
    return records


def _asset_and_view(
    asset_id: str,
    frame_idx: int,
    timestamp_ms: float,
    *,
    matched_tel_idx: int | None = None,
    global_sub_idx: int | None = None,
    valid_top: bool = True,
    vp_level: str = "orientation_supported_overhead",
    obs_tele_extra: dict | None = None,
    obs_count: int = 3,
    clip_idx: int = 1,
    session_id: str = "sess_1",
) -> tuple[PhysicalPoleAsset, SelectedView]:
    tel = {
        "session_id": session_id,
        "matching_method": "exact_frame_reference",
        "telemetry_match_status": "matched",
        "original_recording_timestamp": "2026-01-01T10:00:05",
        "relative_altitude": 25.0,
        "absolute_altitude": 525.0,
        "camera_orientation": {"gimbal_pitch": -90.0},
    }
    if matched_tel_idx is not None:
        tel["matched_telemetry_index"] = matched_tel_idx
    if global_sub_idx is not None:
        tel["global_subtitle_index"] = global_sub_idx
    if obs_tele_extra:
        tel.update(obs_tele_extra)

    observations = []
    for k in range(max(1, obs_count)):
        f = frame_idx if k == 0 else frame_idx + k
        ts = timestamp_ms if k == 0 else timestamp_ms + k * 100.0
        observations.append(
            TrackObservation(
                frame_index=f,
                source_frame_index=f,
                timestamp_ms=ts,
                playback_timestamp="00:00:01.000",
                bounding_box=[910.0, 490.0, 990.0, 570.0],
                detection_confidence=0.92,
                detected_class="electrical_pole",
                source_video=f"clip{clip_idx}.MP4",
                source_clip_index=clip_idx,
                image_width=1920,
                image_height=1080,
                sharpness_score=90.0,
                telemetry=dict(tel) if k == 0 else {"session_id": session_id},
                session_id=session_id,
            )
        )

    asset = PhysicalPoleAsset(
        internal_asset_id=f"int_{asset_id}",
        asset_id=asset_id,
        supporting_track_ids=[1],
        observations=observations,
        association_status="confident",
        session_id=session_id,
        source_clip_indices=[clip_idx],
    )
    view = SelectedView(
        view_type="top_view",
        frame_index=frame_idx,
        source_frame_index=frame_idx,
        timestamp_ms=timestamp_ms,
        playback_timestamp="00:00:01.000",
        source_video=f"clip{clip_idx}.MP4",
        bounding_box=[910.0, 490.0, 990.0, 570.0],
        detection_confidence=0.92,
        suitability_score=0.88 if valid_top else 0.25,
        selection_method="gimbal_metadata_guided" if valid_top else "visual_geometry_heuristic",
        image_path=None,
        evidence={
            "viewpoint_evidence_level": vp_level,
            "center_proximity": 0.96,
            "is_fallback": not valid_top,
        },
        requires_review=not valid_top,
        review_reason=None if valid_top else "No valid overhead top view.",
        is_valid_top_view=valid_top,
    )
    return asset, view


def test_paired_precision_preservation_no_ghost_lat_lon_fabrication():
    # Even though 19.8371000 and 75.8699000 appear most frequently individually if split,
    # they NEVER occur together as a valid pair! Paired analysis must select only an observed pair.
    coords = [
        (19.8371000, 75.8691000),
        (19.8371000, 75.8691001),
        (19.8371000, 75.8691002),
        (19.83721456, 75.86928364),
        (19.83721456, 75.86928364),
        (19.83721456, 75.86928364),
        (19.83721456, 75.86928364),  # center idx 6
        (19.83721456, 75.86928364),
        (19.8372000, 75.8699000),
        (19.8372001, 75.8699000),
        (19.8372002, 75.8699000),
        (19.8372003, 75.8699000),
        (19.8372004, 75.8699000),
    ]
    tel = _make_tel_series(coords)
    asset, view = _asset_and_view("POLE-0001", 6, 650.0, matched_tel_idx=6)

    geo = estimate_pole_geolocation(asset, view, tel)
    # Preserves full precision 8 decimal digits and NEVER pairs 19.8371 with 75.8699
    assert geo.latitude == 19.83721456
    assert geo.longitude == 75.86928364
    assert [geo.latitude, geo.longitude] != [19.8371, 75.8699]
    assert geo.gps_repeat_count == 5
    # Verify NEVER auto-marked verified / manually_verified
    assert geo.coordinate_status != "verified"
    assert geo.coordinate_evidence_status != "manually_verified"


def test_competing_equal_support_and_dominant_mismatch_and_jumps():
    # Equal-support two distinct clusters (~20m apart) inside window -> ambiguous_coordinate
    coords_comp = [
        (19.837000, 75.869000),
        (19.837000, 75.869000),
        (19.837000, 75.869000),
        (19.837000, 75.869000),
        (19.837200, 75.869200),  # center ~28m away
        (19.837200, 75.869200),
        (19.837200, 75.869200),
        (19.837200, 75.869200),
    ]
    tel_comp = _make_tel_series(coords_comp)
    asset, view = _asset_and_view("POLE-COMP", 4, 450.0, matched_tel_idx=4)
    geo_comp = estimate_pole_geolocation(asset, view, tel_comp)
    assert geo_comp.review_required is True
    assert geo_comp.coordinate_evidence_status == "ambiguous_coordinate"
    assert geo_comp.coordinate_status == "requires_review"

    # Dominant differs significantly from selected entry (far shift + jump) -> flagged for review
    coords_jump = [
        (19.837000, 75.869000),
        (19.837000, 75.869000),
        (19.837000, 75.869000),
        (19.837000, 75.869000),
        (19.837000, 75.869000),
        (19.837250, 75.869250),  # center jumps ~38m
        (19.837250, 75.869250),
    ]
    tel_jump = _make_tel_series(coords_jump)
    asset_j, view_j = _asset_and_view("POLE-JUMP", 5, 550.0, matched_tel_idx=5)
    geo_j = estimate_pole_geolocation(asset_j, view_j, tel_jump)
    assert geo_j.review_required is True
    assert geo_j.supporting_evidence["primary_window"]["spatial_pattern"] == "abrupt_coordinate_jump"


def test_invalid_missing_coords_spatial_medoid_and_continuous_movement():
    # Spatial cluster within 3m without exact identity -> selects observed medoid (NEVER averaged)
    coords_cluster = [
        (0.0, 0.0),          # invalid null island -> excluded
        (95.0, 75.0),        # invalid lat -> excluded
        (19.837210, 75.869280),
        (19.837214, 75.869283),  # medoid center idx 3
        (19.837218, 75.869286),
        (19.837213, 75.869282),
        (None, 75.869283),   # invalid missing lat -> excluded
    ]
    tel = _make_tel_series(coords_cluster)
    asset, view = _asset_and_view("POLE-MED", 3, 350.0, matched_tel_idx=3)
    geo = estimate_pole_geolocation(asset, view, tel)
    prim = geo.supporting_evidence["primary_window"]
    assert prim["invalid_or_missing_count"] == 3
    assert prim["valid_gps_count"] == 4
    assert prim["window_selection_method"] == "spatial_cluster_medoid"
    # Selected coordinate MUST be an actual observed pair from source telemetry
    assert (geo.latitude, geo.longitude) in [
        (19.837210, 75.869280),
        (19.837214, 75.869283),
        (19.837218, 75.869286),
        (19.837213, 75.869282),
    ]
    assert geo.coordinate_evidence_status == "supported_drone_coordinate_estimate"
    assert geo.coordinate_status == "estimated"

    # Continuous drone movement (> 15m over window) -> flagged for review
    coords_move = [(19.837000 + i * 0.00004, 75.869000) for i in range(13)]
    tel_move = _make_tel_series(coords_move)
    asset_m, view_m = _asset_and_view("POLE-MOVE", 6, 650.0, matched_tel_idx=6)
    geo_m = estimate_pole_geolocation(asset_m, view_m, tel_move)
    assert geo_m.supporting_evidence["primary_window"]["spatial_pattern"] == "continuous_drone_movement"
    assert geo_m.review_required is True
    assert geo_m.coordinate_evidence_status == "estimated_requires_review"


def test_clip_session_boundaries_zero_vs_one_based_and_diagnostic_windows():
    # Clip 1 (entries 0..4), validated continuous Clip 2 (entries 5..9), then DIFFERENT session entries 10..12
    coords = [(19.837214, 75.869283)] * 10 + [(19.845000, 75.875000)] * 3
    clips = [1] * 5 + [2] * 5 + [3] * 3
    tel = _make_tel_series(coords, session_id="sess_1", clip_indices=clips)
    for k in range(10, 13):
        tel[k]["session_id"] = "sess_other"

    # Non-1:1 SRT/frame check: frame_index=20 maps via global_subtitle_index=6 (0-based index 5 in Clip 2!)
    asset, view = _asset_and_view("POLE-BOUND", 20, 9999.0, global_sub_idx=6, clip_idx=2)
    geo = estimate_pole_geolocation(
        asset,
        view,
        tel,
        validated_clip_gaps_ms={(1, 2): 50.0},
    )
    assert geo.selected_telemetry_index == 5  # 1-based sub 6 -> 0-based idx 5
    prim = geo.supporting_evidence["primary_window"]
    assert prim["actual_window_size"] == 10  # 0..9 only; stopped before sess_other (10..12), never padded
    assert prim["crossed_validated_clip_boundary"] is True
    assert any("stopped_at_session_boundary" in r for r in prim["boundary_restrictions"])
    # Larger diagnostic windows also do NOT override primary window or cross sess_other
    assert set(geo.diagnostic_windows.keys()) == {"window_5", "window_6", "window_15", "window_30", "window_60"}
    assert geo.diagnostic_windows["window_60"]["actual_window_size"] == 10

    # Now stop at unvalidated large gap between Clip 1 and Clip 2 (> 5s)
    tel_gap = _make_tel_series(coords[:10], session_id="sess_1", clip_indices=clips[:10], gap_after_idx={4: 20_000.0})
    geo_gap = estimate_pole_geolocation(asset, view, tel_gap)
    prim_gap = geo_gap.supporting_evidence["primary_window"]
    assert prim_gap["actual_window_size"] == 5  # Clip 2 entries 5..9 only
    assert any("stopped_at_excessive_recording_gap" in r for r in prim_gap["boundary_restrictions"])


def test_missing_top_view_ambiguous_sync_and_altitude_safety():
    tel = _make_tel_series([(19.837214, 75.869283)] * 13)

    # Full/side fallback (is_valid_top_view=False) with valid synchronized GPS -> preserves valid fallback
    # coordinate while honestly flagging fallback status & requiring review!
    asset_no_tv, view_no_tv = _asset_and_view(
        "POLE-NOTV",
        6,
        650.0,
        matched_tel_idx=6,
        valid_top=False,
        vp_level="full_or_side_view",
    )
    geo_no_tv = estimate_pole_geolocation(asset_no_tv, view_no_tv, tel)
    assert geo_no_tv.latitude == 19.837214 and geo_no_tv.longitude == 75.869283
    assert geo_no_tv.coordinate_status == "requires_review"
    assert geo_no_tv.coordinate_evidence_status == "fallback_coordinate_estimate"
    assert geo_no_tv.review_required is True
    assert geo_no_tv.supporting_evidence["valid_top_view"] is False
    assert geo_no_tv.supporting_evidence["non_top_view_fallback"] is True
    assert geo_no_tv.selected_telemetry_index == 6  # Context preserved for review endpoint
    assert geo_no_tv.supporting_evidence["provenance"]["drone_telemetry_preserved"]["relative_altitude"] == 25.0

    # Genuinely unavailable telemetry with non-valid top view -> unavailable
    asset_no_tel, view_no_tel = _asset_and_view(
        "POLE-NOTEL",
        6,
        650.0,
        matched_tel_idx=None,
        valid_top=False,
        vp_level="full_or_side_view",
    )
    geo_no_tel = estimate_pole_geolocation(asset_no_tel, view_no_tel, [])
    assert geo_no_tel.latitude is None and geo_no_tel.longitude is None
    assert geo_no_tel.coordinate_status == "unavailable"
    assert geo_no_tel.coordinate_evidence_status == "missing_telemetry"

    # Ambiguous telemetry synchronization -> ambiguous_coordinate
    asset_amb, view_amb = _asset_and_view(
        "POLE-AMB",
        6,
        650.0,
        matched_tel_idx=6,
        obs_tele_extra={"ambiguous_match": True},
    )
    geo_amb = estimate_pole_geolocation(asset_amb, view_amb, tel)
    assert geo_amb.coordinate_evidence_status == "ambiguous_coordinate"
    assert geo_amb.review_required is True


def test_cross_asset_conflicts_preserve_identities_reporting_and_offline_eval(tmp_path: Path):
    tel = _make_tel_series([(19.837214, 75.869283)] * 13)
    a1, v1 = _asset_and_view("POLE-0001", 6, 650.0, matched_tel_idx=6)
    a2, v2 = _asset_and_view("POLE-0002", 7, 750.0, matched_tel_idx=7)

    g1 = estimate_pole_geolocation(a1, v1, tel, frame_pole_counts={6: 1})
    g2 = estimate_pole_geolocation(a2, v2, tel, frame_pole_counts={7: 1})

    conflicts = detect_coordinate_conflicts([g1, g2], conflict_distance_meters=3.0)
    assert conflicts["total_conflicts"] == 1
    assert "identical_selected_coordinates" in conflicts["conflicts"][0]["conflict_types"]
    apply_coordinate_conflicts_to_results([g1, g2], conflicts)

    # Distinct identities and coordinates untouched (never merged, never fabricated offset!)
    assert g1.asset_id == "POLE-0001" and g2.asset_id == "POLE-0002"
    assert g1.latitude == g2.latitude == 19.837214
    assert g1.review_required is True and g2.review_required is True
    assert g1.coordinate_evidence_status == "ambiguous_coordinate"

    report = build_geolocation_selection_report([g1, g2], conflicts, processing_duration_s=0.03)
    assert report["summary"]["total_physical_assets"] == 2
    assert report["summary"]["coordinate_conflicts_total"] == 1
    arts = save_geolocation_artifacts([g1, g2], conflicts, report, tmp_path / "geo_out")
    assert Path(arts["geolocation_selection_report_json"]).is_file()
    assert Path(arts["coordinate_conflicts_json"]).is_file()
    lines = Path(arts["geolocation_candidates_jsonl"]).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    # Offline evaluation against explicit ID ground-truth references (NEVER nearest GPS)
    references = [
        {"asset_id": "POLE-0001", "latitude": 19.837214, "longitude": 75.869283},  # 0m error
        {"asset_id": "POLE-0002", "latitude": 19.837250, "longitude": 75.869283},  # ~4m north
        {"asset_id": "POLE-UNMATCHED", "latitude": 19.840000, "longitude": 75.870000},
    ]
    eval_res = evaluate_geolocation_against_ground_truth(
        [g1, g2],
        references,
        reference_source="synthetic_unit_fixture",
        verification_status="synthetic_test",
    )
    assert eval_res["summary"]["matched_reference_poles"] == 2
    assert eval_res["summary"]["unevaluable_asset_count"] == 1
    assert eval_res["summary"]["mean_absolute_error_meters"] > 1.5
    assert eval_res["summary"]["tolerance_percentages"]["within_5m_pct"] == 100.0
