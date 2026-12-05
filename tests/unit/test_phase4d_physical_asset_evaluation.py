"""Unit and CLI tests for Phase 4D physical pole ground-truth validation, evaluation, and benchmarking."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from backend.app.engines.tracking.physical_evaluator import (
    GroundTruthValidationError,
    compare_configurations,
    evaluate_physical_assets,
    load_ground_truth_file,
    load_predicted_survey_artifacts,
    save_physical_evaluation_reports,
    validate_ground_truth_dataset,
)
from scripts.evaluate_physical_assets import main as eval_cli_main


def _gt_obs(
    gt_id: str,
    src_frame: int,
    box: list[float],
    *,
    clip: str = "clip_01.mp4",
    sess: str = "session_001",
    obs_type: str = "full_view",
) -> dict:
    return {
        "gt_pole_id": gt_id,
        "session_id": sess,
        "source_video": clip,
        "source_frame_index": src_frame,
        "global_frame_index": src_frame,
        "bounding_box": list(box),
        "observation_type": obs_type,
        "verification_status": "verified",
    }


def _pred_asset(
    asset_code: str,
    obs_tuples: list[tuple[str, int, list[float], int]],
    *,
    sess: str = "session_001",
    res_status: str = "resolved",
    assoc_status: str = "confident",
    review_required: bool = False,
) -> dict:
    return {
        "internal_asset_id": f"pole_int_{asset_code}",
        "asset_id": asset_code,
        "session_id": sess,
        "supporting_track_ids": sorted({t[3] for t in obs_tuples}),
        "identity_resolution_status": res_status,
        "association_status": assoc_status,
        "review_required": review_required,
        "observations": [
            {
                "session_id": sess,
                "source_video": vid,
                "source_frame_index": sf,
                "frame_index": sf,
                "bounding_box": list(box),
                "_track_id": tid,
            }
            for (vid, sf, box, tid) in obs_tuples
        ],
    }


def _artifacts(assets: list[dict], tracks: list[dict] | None = None, model_calls: int = 10, wall_s: float = 2.0) -> dict:
    return {
        "artifact_dir": "mock_dir",
        "assets": assets,
        "tracks": tracks or [],
        "detection_coverage_report": {
            "effective_model_configuration": {"sampling_mode": "fixed_fps", "target_sampling_fps": 2.0, "imgsz": 1280, "model_version": "rtdetr_v1"},
            "observed_measurements": {
                "successfully_processed_frames": model_calls,
                "actual_inference_throughput": {"total_wall_seconds": wall_s},
            },
            "secondary_inference": {"total_model_calls": model_calls},
        },
    }


def test_ground_truth_validation_csv_and_invalid_inputs(tmp_path: Path) -> None:
    """Validates GT rules cleanly, distinguishes conflicting IDs from valid nearby poles, and parses CSV."""
    # Valid multiple nearby poles on same frame (different boxes & different GT IDs)
    valid_gt = {
        "annotation_completeness": {
            "is_full_survey_complete": False,
            "reviewed_clips": [{"session_id": "session_001", "source_video": "clip_01.mp4", "start_source_frame": 0, "end_source_frame": 10, "exhaustive": True}],
            "explicit_empty_frames": [{"session_id": "session_001", "source_video": "clip_01.mp4", "source_frame_index": 5, "verified": True}],
        },
        "annotations": [
            _gt_obs("GT-1", 0, [100.0, 100.0, 150.0, 400.0]),
            _gt_obs("GT-2", 0, [160.0, 100.0, 210.0, 400.0]),
        ],
    }
    assert validate_ground_truth_dataset(valid_gt)["valid"] is True

    # Invalid cases: missing ID, bad bbox, duplicate same ID per frame, conflicting overlap IDs, inconsistent completeness & empty conflict
    bad_gt = {
        "annotation_completeness": {
            "is_full_survey_complete": True,
            "reviewed_clips": [{"session_id": "session_001", "source_video": "clip_01.mp4", "start_source_frame": 0, "end_source_frame": 5, "exhaustive": False}],
            "explicit_empty_frames": [{"session_id": "session_001", "source_video": "clip_01.mp4", "source_frame_index": 0}],
        },
        "annotations": [
            _gt_obs("", 0, [100.0, 100.0, 150.0, 400.0]),
            _gt_obs("GT-1", 0, [200.0, 100.0, 250.0, 400.0]),
            _gt_obs("GT-1", 0, [210.0, 100.0, 260.0, 400.0]),  # Incompatible same GT-1 twice in frame 0
            _gt_obs("GT-2", 0, [202.0, 100.0, 252.0, 400.0]),  # Conflicting GT-2 on nearly identical box as GT-1
            _gt_obs("GT-3", 2, [300.0, 100.0, 250.0, 400.0]),  # Inverted bbox x2 < x1
        ],
    }
    res = validate_ground_truth_dataset(bad_gt)
    assert res["valid"] is False
    codes = {e["code"] for e in res["errors"]}
    assert "missing_gt_pole_id" in codes
    assert "inconsistent_completeness_declaration" in codes
    assert "multiple_incompatible_observations_for_same_identity" in codes
    assert "conflicting_physical_identities" in codes
    assert "invalid_bounding_box" in codes
    assert "inconsistent_empty_frame_declaration" in codes

    # CSV loading including verified empty frame
    csv_file = tmp_path / "gt.csv"
    csv_file.write_text(
        "gt_pole_id,session_id,source_video,source_frame_index,x1,y1,x2,y2,verification_status\n"
        "GT-1,session_001,clip_01.mp4,0,100,100,150,400,verified\n"
        ",session_001,clip_01.mp4,4,,,,,verified_empty\n",
        encoding="utf-8",
    )
    loaded_csv = load_ground_truth_file(csv_file)
    assert len(loaded_csv["annotations"]) == 1
    assert len(loaded_csv["annotation_completeness"]["explicit_empty_frames"]) == 1
    assert validate_ground_truth_dataset(loaded_csv)["valid"] is True


def test_perfect_missed_fp_duplicate_merge_split_and_exact_count_trap() -> None:
    """Tests 1:1 matching, missed pole, FP asset, duplicate, merge, split, and equal total count trap."""
    gt_2 = {
        "annotation_completeness": {
            "is_full_survey_complete": False,
            "reviewed_clips": [{"session_id": "session_001", "source_video": "clip_01.mp4", "start_source_frame": 0, "end_source_frame": 20, "exhaustive": True}],
        },
        "annotations": [
            _gt_obs("GT-A", 0, [100.0, 100.0, 160.0, 450.0]),
            _gt_obs("GT-A", 4, [110.0, 100.0, 170.0, 450.0]),
            _gt_obs("GT-B", 0, [500.0, 100.0, 560.0, 450.0]),
            _gt_obs("GT-B", 4, [510.0, 100.0, 570.0, 450.0]),
        ],
    }

    # 1. Perfect 1-to-1 matching
    ev_perf = evaluate_physical_assets(
        gt_2,
        _artifacts([
            _pred_asset("POLE-0001", [("clip_01.mp4", 0, [100, 100, 160, 450], 1), ("clip_01.mp4", 4, [110, 100, 170, 450], 1)]),
            _pred_asset("POLE-0002", [("clip_01.mp4", 0, [500, 100, 560, 450], 2), ("clip_01.mp4", 4, [510, 100, 570, 450], 2)]),
        ]),
    )
    pm = ev_perf["physical_asset_metrics"]
    assert pm["physical_pole_precision"] == 1.0
    assert pm["physical_pole_recall"] == 1.0
    assert pm["physical_pole_f1_score"] == 1.0
    assert pm["missed_physical_pole_count"] == 0
    assert ev_perf["evaluation_scope"] == "annotated_segments_only"

    # 2. Equal total count trap: 1 missed (GT-B) + 1 duplicate of GT-A => 2 GT vs 2 Pred (count error 0, YET precision=0.5, recall=0.5!)
    ev_trap = evaluate_physical_assets(
        gt_2,
        _artifacts([
            _pred_asset("POLE-0001", [("clip_01.mp4", 0, [100, 100, 160, 450], 1)]),
            _pred_asset("POLE-0002", [("clip_01.mp4", 4, [110, 100, 170, 450], 2)]),
        ]),
    )
    pm_t = ev_trap["physical_asset_metrics"]
    assert pm_t["absolute_physical_asset_count_error"] == 0
    assert pm_t["correct_one_to_one_matches"] == 1
    assert pm_t["missed_physical_pole_count"] == 1
    assert pm_t["extra_duplicate_asset_record_count"] == 1
    assert pm_t["incorrect_split_event_count"] == 1
    assert pm_t["physical_pole_precision"] == 0.5
    assert pm_t["physical_pole_recall"] == 0.5

    # 3. Incorrect merge (1 predicted asset contains both GT-A & GT-B) + 1 false positive on annotated frame
    ev_merge_fp = evaluate_physical_assets(
        gt_2,
        _artifacts([
            _pred_asset("POLE-0001", [
                ("clip_01.mp4", 0, [100, 100, 160, 450], 1),
                ("clip_01.mp4", 4, [510, 100, 570, 450], 1),
            ]),
            _pred_asset("POLE-0002", [("clip_01.mp4", 10, [900, 200, 960, 450], 2)]),  # Inside reviewed frame 0..20, matches 0 GT!
        ]),
    )
    pm_m = ev_merge_fp["physical_asset_metrics"]
    assert pm_m["incorrect_merge_event_count"] == 1
    assert pm_m["gt_poles_affected_by_merges_count"] == 2
    assert pm_m["false_positive_asset_count"] == 1
    assert pm_m["missed_physical_pole_count"] == 1  # One of GT-A/GT-B was matched 1:1 to POLE-0001, the other unmatched!
    assert len(ev_merge_fp["details"]["ambiguous_identity_matches"]) == 1


def test_unannotated_frames_empty_frames_cross_clip_tracking_and_empty_cases() -> None:
    """Tests unevaluable unannotated predictions vs verified empty-frame FPs, cross-clip & tracking metrics, determinism, and empty inputs."""
    gt_cc = {
        "annotation_completeness": {
            "is_full_survey_complete": False,
            "reviewed_clips": [
                {"session_id": "session_001", "source_video": "clip_01.mp4", "start_source_frame": 0, "end_source_frame": 10, "exhaustive": True},
                {"session_id": "session_001", "source_video": "clip_02.mp4", "start_source_frame": 0, "end_source_frame": 5, "exhaustive": True},
            ],
            "explicit_empty_frames": [
                {"session_id": "session_001", "source_video": "clip_03.mp4", "source_frame_index": 1, "verified": True},
            ],
        },
        "annotations": [
            _gt_obs("GT-CC", 2, [300, 100, 360, 460], clip="clip_01.mp4"),
            _gt_obs("GT-CC", 5, [305, 100, 365, 460], clip="clip_01.mp4"),
            _gt_obs("GT-CC", 8, [310, 100, 370, 460], clip="clip_01.mp4"),
            _gt_obs("GT-CC", 1, [315, 220, 395, 300], clip="clip_02.mp4", obs_type="top_view"),
        ],
    }
    tracks = [
        {"track_id": 1, "session_id": "session_001", "recovered_count": 1},
        {"track_id": 2, "session_id": "session_001", "recovered_count": 0},
        {"track_id": 3, "session_id": "session_001", "recovered_count": 0},
    ]
    # POLE-0001 matches GT-CC across clip_01 (with ID switch track 1 -> track 2!) AND clip_02 (track 3)
    # POLE-UNANN lies purely in unreviewed clip_04 => unevaluable (NOT false positive!)
    # POLE-EMPTY lies in explicit verified empty clip_03:1 => confirmed false positive!
    assets = [
        _pred_asset("POLE-0001", [
            ("clip_01.mp4", 2, [300, 100, 360, 460], 1),
            ("clip_01.mp4", 5, [305, 100, 365, 460], 2),  # Track switch within clip_01!
            ("clip_01.mp4", 8, [310, 100, 370, 460], 2),
            ("clip_02.mp4", 1, [315, 220, 395, 300], 3),
        ], res_status="requires_identity_review", assoc_status="ambiguous_requires_review", review_required=True),
        _pred_asset("POLE-UNANN", [("clip_04.mp4", 0, [100, 100, 150, 400], 4)]),
        _pred_asset("POLE-EMPTY", [("clip_03.mp4", 1, [200, 100, 260, 400], 5)]),
    ]
    ev1 = evaluate_physical_assets(gt_cc, _artifacts(assets, tracks))
    ev2 = evaluate_physical_assets(gt_cc, _artifacts(assets, tracks))
    assert ev1["physical_asset_metrics"] == ev2["physical_asset_metrics"]  # Deterministic

    pm = ev1["physical_asset_metrics"]
    assert pm["unevaluable_predicted_assets_count"] == 1
    assert pm["false_positive_asset_count"] == 1
    assert pm["correct_one_to_one_matches"] == 1
    assert pm["physical_pole_recall"] == 1.0
    assert pm["physical_pole_precision"] == 0.5  # 1 / (1 TP + 1 FP on empty frame)
    assert pm["manual_identity_review_rate"] == pytest.approx(1 / 3, rel=1e-3)

    tm = ev1["tracking_metrics"]
    assert tm["ground_truth_identity_coverage"] == 1.0
    assert tm["identity_switches"] == 1
    assert tm["track_fragmentations"] >= 2
    assert tm["track_recoveries"] == 1
    assert tm["cross_clip_identity_continuity"] == 1.0

    # Empty GT and empty predictions edge case (no ZeroDivisionError)
    empty_gt = {"annotation_completeness": {"is_full_survey_complete": False}, "annotations": []}
    ev_empty = evaluate_physical_assets(empty_gt, _artifacts([]))
    assert ev_empty["physical_asset_metrics"]["physical_pole_recall"] is None
    assert ev_empty["physical_asset_metrics"]["physical_pole_precision"] is None
    assert ev_empty["tracking_metrics"]["available"] is False


def test_comparison_report_generation_and_cli_execution(tmp_path: Path) -> None:
    """Tests persisted artifact loading, multi-config benchmark comparison, 8+ reports, and CLI validation."""
    gt_file = tmp_path / "gt.json"
    gt_data = {
        "survey_id": "syn_survey",
        "real_accuracy_measured": False,
        "annotation_completeness": {
            "is_full_survey_complete": True,
            "reviewed_clips": [{"session_id": "session_001", "source_video": "clip_01.mp4", "start_source_frame": 0, "end_source_frame": 10, "exhaustive": True}],
        },
        "annotations": [
            _gt_obs("GT-1", 0, [100, 100, 160, 450]),
            _gt_obs("GT-2", 0, [500, 100, 560, 450]),
        ],
    }
    gt_file.write_text(json.dumps(gt_data, indent=2), encoding="utf-8")

    # Build two mock persisted processed/<id> directories cleanly (baseline misses GT-2; tuned detects both!)
    def _write_run_dir(name: str, assets_data: list[dict], calls: int) -> Path:
        rdir = tmp_path / name
        (rdir / "tracks").mkdir(parents=True)
        (rdir / "detections").mkdir(parents=True)
        (rdir / "assets").mkdir(parents=True)
        (rdir / "tracks" / "session_001_tracks.json").write_text(
            json.dumps([{"track_id": 1, "session_id": "session_001", "observations": a["observations"]} for a in assets_data]),
            encoding="utf-8",
        )
        for a in assets_data:
            adir = rdir / "assets" / a["asset_id"]
            adir.mkdir()
            (adir / "evidence.json").write_text(
                json.dumps({"asset": {k: v for k, v in a.items() if k != "observations"}}),
                encoding="utf-8",
            )
        (rdir / "detections" / "detection_coverage_report.json").write_text(
            json.dumps({
                "effective_model_configuration": {"sampling_mode": "fixed_fps", "imgsz": 1280},
                "observed_measurements": {"successfully_processed_frames": calls, "actual_inference_throughput": {"total_wall_seconds": 1.5}},
                "secondary_inference": {"total_model_calls": calls},
            }),
            encoding="utf-8",
        )
        return rdir

    base_dir = _write_run_dir(
        "run_baseline",
        [_pred_asset("POLE-0001", [("clip_01.mp4", 0, [100, 100, 160, 450], 1)])],
        calls=5,
    )
    # Give tuned run distinct track_ids matching track JSON lookup cleanly
    tuned_assets = [
        {
            **_pred_asset("POLE-0001", [("clip_01.mp4", 0, [100, 100, 160, 450], 1)]),
            "supporting_track_ids": [1],
        },
        {
            **_pred_asset("POLE-0002", [("clip_01.mp4", 0, [500, 100, 560, 450], 2)]),
            "supporting_track_ids": [2],
        },
    ]
    tuned_dir = tmp_path / "run_tuned"
    (tuned_dir / "tracks").mkdir(parents=True)
    (tuned_dir / "detections").mkdir(parents=True)
    (tuned_dir / "assets").mkdir(parents=True)
    (tuned_dir / "tracks" / "session_001_tracks.json").write_text(
        json.dumps([
            {"track_id": 1, "session_id": "session_001", "observations": tuned_assets[0]["observations"]},
            {"track_id": 2, "session_id": "session_001", "observations": tuned_assets[1]["observations"]},
        ]),
        encoding="utf-8",
    )
    for a in tuned_assets:
        adir = tuned_dir / "assets" / a["asset_id"]
        adir.mkdir()
        (adir / "evidence.json").write_text(
            json.dumps({"asset": {k: v for k, v in a.items() if k != "observations"}}),
            encoding="utf-8",
        )
    (tuned_dir / "detections" / "detection_coverage_report.json").write_text(
        json.dumps({
            "effective_model_configuration": {"sampling_mode": "adaptive_fps", "imgsz": 1280},
            "observed_measurements": {"successfully_processed_frames": 8, "actual_inference_throughput": {"total_wall_seconds": 2.4}},
            "secondary_inference": {"total_model_calls": 12},
        }),
        encoding="utf-8",
    )

    out_dir = tmp_path / "eval_out"
    exit_code = eval_cli_main([
        "-g", str(gt_file),
        "-a", str(tuned_dir),
        "--baseline", str(base_dir),
        "--labels", "baseline", "tuned",
        "-o", str(out_dir),
        "--iou-threshold", "0.50",
    ])
    assert exit_code == 0

    for fname in (
        "physical_asset_evaluation.json",
        "physical_asset_evaluation_summary.csv",
        "physical_asset_identity_matches.csv",
        "missed_physical_poles.csv",
        "duplicate_asset_records.csv",
        "incorrect_asset_merges.csv",
        "incorrect_asset_splits.csv",
        "unevaluable_assets.csv",
        "benchmark_comparison.json",
        "benchmark_comparison.csv",
    ):
        assert (out_dir / fname).is_file(), f"Missing expected report {fname}"

    comp = json.loads((out_dir / "benchmark_comparison.json").read_text(encoding="utf-8"))
    assert len(comp["comparisons"]) == 2
    assert comp["comparisons"][0]["physical_pole_recall"] == 0.5
    assert comp["comparisons"][1]["physical_pole_recall"] == 1.0

    # CLI validation errors return non-zero cleanly & --help works
    assert eval_cli_main(["-g", str(tmp_path / "missing.json"), "-a", str(tuned_dir), "-o", str(out_dir)]) == 2
    assert eval_cli_main(["-g", str(gt_file), "-a", str(tuned_dir), "-o", str(out_dir), "--iou-threshold", "1.5"]) == 2
    help_proc = subprocess.run(
        [sys.executable, str(Path("scripts") / "evaluate_physical_assets.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--ground-truth" in help_proc.stdout
