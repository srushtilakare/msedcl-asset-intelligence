"""Phase 6 tests: degradation assessment, classical enhancement, safeguards, integration, and benchmarking."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from backend.app.engines.enhancement.adaptive_enhancer import (
    apply_enhancement_sequence,
    plan_enhancement_operations,
)
from backend.app.engines.enhancement.enhancement_config import resolve_enhancement_config
from backend.app.engines.enhancement.enhancement_evaluator import (
    build_image_enhancement_report,
    collect_benchmark_samples,
    generate_synthetic_degradation_variant,
    run_enhancement_benchmark,
    save_image_enhancement_artifacts,
)
from backend.app.engines.enhancement.enhancement_validator import (
    process_asset_image_enhancement,
    validate_enhanced_candidate,
)
from backend.app.engines.enhancement.image_quality import assess_image_degradation
from backend.app.engines.models.base import ClassificationPrediction
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.tracker import TrackObservation
from backend.app.engines.tracking.view_selector import (
    SelectedView,
    materialize_asset_views,
    select_best_classification_view,
    select_best_top_view,
)


def _draw_crisp_pole(width: int = 160, height: int = 400) -> np.ndarray:
    img = np.full((height, width, 3), 135, dtype=np.uint8)
    for y in range(height):
        val = int(170 - 65 * (y / max(1, height - 1)))
        img[y, :, :] = (val, val - 4, val - 8)
    cx = width // 2
    cv2.rectangle(img, (cx - 10, 28), (cx + 10, height - 24), (62, 66, 72), -1)
    cv2.rectangle(img, (24, 72), (width - 24, 80), (42, 44, 48), -1)
    cv2.rectangle(img, (32, 112), (width - 32, 119), (42, 44, 48), -1)
    for ix in [34, cx, width - 34]:
        cv2.circle(img, (ix, 66), 7, (220, 224, 230), -1)
        cv2.circle(img, (ix, 66), 7, (35, 38, 42), 1)
    return img


def test_image_degradation_categories_and_invalid_handling():
    cfg = resolve_enhancement_config({"image_enhancement_profile": "balanced"})
    crisp = _draw_crisp_pole()

    res_good = assess_image_degradation(crisp, cfg)
    assert res_good["is_valid"] is True
    assert res_good["categories"] == ["good_quality"]

    for mode, expected_cat in [
        ("low_contrast", "low_contrast"),
        ("underexposed", "underexposed"),
        ("overexposed", "overexposed"),
        ("mild_blur", "mild_blur"),
        ("severe_blur", "severe_blur"),
        ("noisy", "noisy"),
        ("low_resolution", "low_resolution"),
    ]:
        variant = generate_synthetic_degradation_variant(crisp, mode)
        res = assess_image_degradation(variant, cfg)
        assert expected_cat in res["categories"], f"Expected {expected_cat} in {res['categories']} for {mode}"

    multi = generate_synthetic_degradation_variant(crisp, "multiple_degradations")
    res_multi = assess_image_degradation(multi, cfg)
    assert "multiple_degradations" in res_multi["categories"]

    res_inv = assess_image_degradation(None, cfg)
    assert res_inv["is_valid"] is False
    assert res_inv["categories"] == ["invalid_image"]


def test_adaptive_techniques_determinism_aspect_ratio_and_max_ops():
    crisp = _draw_crisp_pole()
    cfg = resolve_enhancement_config({"image_enhancement_profile": "balanced", "image_enhancement_max_operations": 2})

    # Good quality bypasses enhancement
    good_plan = plan_enhancement_operations(assess_image_degradation(crisp, cfg), cfg)
    assert good_plan["decision"] == "enhancement_not_required"
    assert good_plan["operations"] == []

    # Underexposed + low contrast capped at max_operations=2 and deterministic
    dark = generate_synthetic_degradation_variant(crisp, "underexposed")
    dark_assess = assess_image_degradation(dark, cfg)
    plan = plan_enhancement_operations(dark_assess, cfg)
    assert plan["decision"] == "apply_enhancement"
    assert len(plan["operations"]) <= 2

    enh1, ops1 = apply_enhancement_sequence(dark, plan["operations"])
    enh2, ops2 = apply_enhancement_sequence(dark, plan["operations"])
    assert np.array_equal(enh1, enh2)
    assert enh1.shape == dark.shape == crisp.shape
    val = validate_enhanced_candidate(dark, enh1, dark_assess, ops1, cfg)
    assert val["accepted"] is True
    assert val["structural_metrics"]["luminance_ssim"] >= cfg["min_ssim"]

    # CLAHE + mild blur sharpening acceptance
    low_c = generate_synthetic_degradation_variant(crisp, "low_contrast")
    lc_assess = assess_image_degradation(low_c, cfg)
    lc_plan = plan_enhancement_operations(lc_assess, cfg)
    lc_enh, lc_ops = apply_enhancement_sequence(low_c, lc_plan["operations"])
    assert validate_enhanced_candidate(low_c, lc_enh, lc_assess, lc_ops, cfg)["accepted"] is True


def test_structural_safeguards_reject_excessive_distortion_and_noise_spike():
    crisp = _draw_crisp_pole()
    low_c = generate_synthetic_degradation_variant(crisp, "low_contrast")
    cfg = resolve_enhancement_config({"image_enhancement_profile": "balanced"})
    assess = assess_image_degradation(low_c, cfg)

    # Excessive fake sharpening + noise amplification must be REJECTED
    rng = np.random.default_rng(7)
    bad_enh = np.clip(
        low_c.astype(np.float32) + rng.normal(0.0, 42.0, size=low_c.shape),
        0.0,
        255.0,
    ).astype(np.uint8)
    val = validate_enhanced_candidate(
        low_c,
        bad_enh,
        assess,
        [{"name": "controlled_unsharp_mask"}],
        cfg,
    )
    assert val["accepted"] is False
    assert any("noise_amplification" in r or "ssim_below_limit" in r for r in val["rejection_reasons"])


def test_severe_blur_alternative_recommendation_and_full_view_preservation(tmp_path: Path):
    crisp = _draw_crisp_pole()
    blur = generate_synthetic_degradation_variant(crisp, "severe_blur")
    good_p = tmp_path / "alt_crisp.jpg"
    blur_p = tmp_path / "sel_blur.jpg"
    cv2.imwrite(str(good_p), crisp)
    cv2.imwrite(str(blur_p), blur)

    obs_blur = TrackObservation(1, 1, 100.0, "00:00:00.100", [400, 100, 560, 500], 0.94, "electrical_pole", "c1.mp4", 1, 1920, 1080, crop_path=str(blur_p), telemetry={"latitude": 19.83, "longitude": 75.86})
    obs_alt = TrackObservation(2, 2, 200.0, "00:00:00.200", [400, 100, 560, 500], 0.85, "electrical_pole", "c1.mp4", 1, 1920, 1080, crop_path=str(good_p), telemetry={"latitude": 19.83, "longitude": 75.86})
    asset = PhysicalPoleAsset(
        internal_asset_id="int_1",
        asset_id="POLE-0001",
        supporting_track_ids=[1],
        observations=[obs_blur, obs_alt],
        association_status="confident",
    )

    assets_root = tmp_path / "assets"
    top_v, top_o = select_best_top_view(asset)
    cls_v, cls_o = select_best_classification_view(asset)
    materialize_asset_views(asset, top_v, top_o, cls_v, cls_o, assets_root)

    # Simulate Phase 5A choosing blurred frame 1 with frame 2 in alternative_candidates
    cv2.imwrite(str(assets_root / "POLE-0001" / "full_view.jpg"), blur)
    cv2.imwrite(str(assets_root / "POLE-0001" / "classification_view.jpg"), blur)
    cls_v.image_path = str(assets_root / "POLE-0001" / "classification_view.jpg")
    cls_v.evidence["alternative_candidates"] = [
        {"rank": 2, "eligible": True, "frame_index": 2, "source_video": "c1.mp4"}
    ]

    full_before = (assets_root / "POLE-0001" / "full_view.jpg").read_bytes()
    out = process_asset_image_enhancement(
        asset=asset,
        classification_view=cls_v,
        assets_root=assets_root,
        config={"image_enhancement_profile": "balanced", "classification_input_policy": "original_only"},
    )
    # Canonical full_view.jpg is strictly untouched, alternative recommended, review flagged!
    assert (assets_root / "POLE-0001" / "full_view.jpg").read_bytes() == full_before
    assert out["outcome"] == "alternative_observation_preferred"
    assert out["recommended_alternative"]["frame_index"] == 2
    assert out["requires_image_quality_review"] is True


def test_policies_original_only_enhanced_if_accepted_and_good_skips_file_writes(tmp_path: Path):
    crisp = _draw_crisp_pole()
    dark = generate_synthetic_degradation_variant(crisp, "underexposed")

    # 1. Good quality image does not create enhanced_view.jpg
    p_good = tmp_path / "good.jpg"
    cv2.imwrite(str(p_good), crisp)
    obs_g = TrackObservation(1, 1, 100.0, "00:00:00.100", [400, 100, 560, 500], 0.95, "electrical_pole", "c1.mp4", 1, 1920, 1080, crop_path=str(p_good), telemetry={"latitude": 19.83, "longitude": 75.86})
    a_g = PhysicalPoleAsset("POLE-G", [1], [obs_g], "confident", internal_asset_id="ig")
    r_g = tmp_path / "assets_g"
    tv, to = select_best_top_view(a_g)
    cv_g, co_g = select_best_classification_view(a_g)
    materialize_asset_views(a_g, tv, to, cv_g, co_g, r_g)

    out_g = process_asset_image_enhancement(
        asset=a_g,
        classification_view=cv_g,
        assets_root=r_g,
        config={"image_enhancement_profile": "balanced", "classification_input_policy": "enhanced_if_accepted"},
    )
    assert out_g["outcome"] == "enhancement_not_required"
    assert out_g["enhanced_image_path"] is None
    assert not (r_g / "POLE-G" / "enhanced_view.jpg").exists()

    # 2. Degraded image under original_only retains enhanced_view.jpg internally while keeping classification on original
    p_dark = tmp_path / "dark.jpg"
    cv2.imwrite(str(p_dark), dark)
    obs_d = TrackObservation(2, 2, 200.0, "00:00:00.200", [400, 100, 560, 500], 0.95, "electrical_pole", "c1.mp4", 1, 1920, 1080, crop_path=str(p_dark), telemetry={"latitude": 19.83, "longitude": 75.86})
    a_d = PhysicalPoleAsset("POLE-D", [1], [obs_d], "confident", internal_asset_id="id")
    r_d = tmp_path / "assets_d"
    tv_d, to_d = select_best_top_view(a_d)
    cv_d, co_d = select_best_classification_view(a_d)
    materialize_asset_views(a_d, tv_d, to_d, cv_d, co_d, r_d)
    full_orig_bytes = (r_d / "POLE-D" / "full_view.jpg").read_bytes()

    out_orig_pol = process_asset_image_enhancement(
        asset=a_d,
        classification_view=cv_d,
        assets_root=r_d,
        config={"image_enhancement_profile": "balanced", "classification_input_policy": "original_only"},
    )
    assert out_orig_pol["outcome"] == "enhancement_accepted"
    assert out_orig_pol["applied_for_classification"] == "original"
    assert (r_d / "POLE-D" / "enhanced_view.jpg").is_file()
    assert (r_d / "POLE-D" / "classification_view.jpg").read_bytes() == full_orig_bytes

    # 3. enhanced_if_accepted switches classification_view.jpg while full_view.jpg stays untouched
    out_enh_pol = process_asset_image_enhancement(
        asset=a_d,
        classification_view=cv_d,
        assets_root=r_d,
        config={"image_enhancement_profile": "balanced", "classification_input_policy": "enhanced_if_accepted"},
    )
    assert out_enh_pol["applied_for_classification"] == "enhanced"
    assert (r_d / "POLE-D" / "full_view.jpg").read_bytes() == full_orig_bytes
    assert (r_d / "POLE-D" / "classification_view.jpg").read_bytes() != full_orig_bytes


def test_offline_benchmark_cli_and_survey_reports(tmp_path: Path):
    crisp = _draw_crisp_pole()
    dark = generate_synthetic_degradation_variant(crisp, "underexposed")
    ds_dir = tmp_path / "dataset"
    for cls_name, img in [("11kv_pole", crisp), ("33kv_pole", dark)]:
        (ds_dir / cls_name).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(ds_dir / cls_name / f"{cls_name}_1.jpg"), img)

    class _DummyAdapter:
        def classify(self, img_bgr, top_bgr=None):
            mean_v = float(np.mean(img_bgr))
            pred = "11kv_pole" if mean_v > 65.0 else "33kv_pole"
            return ClassificationPrediction(
                predicted_class=pred,
                confidence=0.88,
                probabilities={"11kv_pole": 0.5, "33kv_pole": 0.5, "dtc": 0.0, "lt_pole": 0.0},
                model_name="dummy",
                model_version="1.0",
            )

    samples = collect_benchmark_samples(dataset_dir=ds_dir)
    # Use crisp -> 11kv_pole and dark -> 11kv_pole (after brightening > 95, Experiment C recovers 11kv_pole!)
    samples[1]["ground_truth_class"] = "11kv_pole"
    bench_out = tmp_path / "bench_out"
    bench = run_enhancement_benchmark(
        samples,
        profile="balanced",
        classifier_adapter=_DummyAdapter(),
        output_dir=bench_out,
        evaluation_scope="synthetic_test",
    )
    assert bench["classification_available"] is True
    assert bench["experiment_c_validated_fallback"]["accuracy"] == 1.0
    assert bench["prediction_transitions_a_to_c"]["incorrect_to_correct"] == 1
    for fn in [
        "enhancement_benchmark.json",
        "enhancement_benchmark_summary.csv",
        "classification_comparison.csv",
        "per_class_comparison.csv",
        "prediction_changes.csv",
    ]:
        assert (bench_out / fn).is_file()

    # Survey-level report persistence
    rep = build_image_enhancement_report(
        [
            {
                "asset_id": "POLE-1",
                "profile": "balanced",
                "outcome": "enhancement_accepted",
                "applied_for_classification": "original",
                "original_assessment": {"is_valid": True, "categories": ["underexposed"], "overall_quality_score": 0.42},
                "enhanced_assessment": {"is_valid": True, "categories": ["good_quality"], "overall_quality_score": 0.81},
                "applied_operations": [{"name": "adaptive_gamma"}],
                "structural_validation": {"structural_metrics": {"luminance_ssim": 0.91}, "rejection_reasons": []},
                "requires_image_quality_review": False,
                "timings": {"total_s": 0.015},
            }
        ]
    )
    s_arts = save_image_enhancement_artifacts(
        [
            {
                "asset_id": "POLE-1",
                "profile": "balanced",
                "outcome": "enhancement_accepted",
                "applied_for_classification": "original",
                "original_assessment": {"categories": ["underexposed"], "overall_quality_score": 0.42},
                "enhanced_assessment": {"overall_quality_score": 0.81},
                "applied_operations": [{"name": "adaptive_gamma"}],
                "structural_validation": {"structural_metrics": {"luminance_ssim": 0.91}},
                "requires_image_quality_review": False,
                "timings": {"total_s": 0.015},
            }
        ],
        rep,
        tmp_path / "survey_rep",
    )
    assert Path(s_arts["image_enhancement_report_json"]).is_file()
    assert Path(s_arts["image_enhancement_decisions_jsonl"]).is_file()
    assert Path(s_arts["image_quality_summary_csv"]).is_file()

    # CLI execution without server (quality metrics only when weights skipped)
    cli_out = tmp_path / "cli_out"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_image_enhancement.py",
            "--dataset-dir",
            str(ds_dir),
            "--output-dir",
            str(cli_out),
            "--profile",
            "fast",
            "--sample-limit",
            "2",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cli_json = json.loads((cli_out / "enhancement_benchmark.json").read_text(encoding="utf-8"))
    assert cli_json["classification_available"] is False
    assert cli_json["profile"] == "fast"


def test_disabled_profile_and_per_asset_failure_isolation(tmp_path: Path):
    crisp = _draw_crisp_pole()
    p_ok = tmp_path / "ok.jpg"
    cv2.imwrite(str(p_ok), crisp)
    obs = TrackObservation(1, 1, 100.0, "00:00:00.100", [400, 100, 560, 500], 0.95, "electrical_pole", "c1.mp4", 1, 1920, 1080, crop_path=str(p_ok), telemetry={"latitude": 19.83, "longitude": 75.86})
    asset = PhysicalPoleAsset("POLE-ISO", [1], [obs], "confident", internal_asset_id="i_iso")
    tv, to = select_best_top_view(asset)
    cv, co = select_best_classification_view(asset)

    # 1. Disabled profile preserves identical pre-Phase-6 paths and writes zero enhancement files
    out_dis = process_asset_image_enhancement(
        asset=asset,
        classification_view=cv,
        assets_root=tmp_path / "assets_dis",
        config={"image_enhancement_profile": "disabled"},
    )
    assert out_dis["enabled"] is False
    assert out_dis["outcome"] == "disabled"
    assert not (tmp_path / "assets_dis" / "POLE-ISO" / "enhancement_metadata.json").exists()

    # 2. Missing/invalid crop isolates failure cleanly without crashing survey
    cv_missing = SelectedView(
        view_type="classification_view",
        frame_index=1,
        source_frame_index=1,
        timestamp_ms=100.0,
        playback_timestamp="00:00:00.100",
        source_video="c1.mp4",
        bounding_box=[400, 100, 560, 500],
        detection_confidence=0.9,
        suitability_score=0.5,
        selection_method="full_pole_quality_assessment",
        image_path=str(tmp_path / "does_not_exist.jpg"),
        requires_review=False,
    )
    out_missing = process_asset_image_enhancement(
        asset=asset,
        classification_view=cv_missing,
        assets_root=tmp_path / "assets_miss",
        config={"image_enhancement_profile": "balanced"},
    )
    assert out_missing["outcome"] == "insufficient_image_quality"
    assert out_missing["requires_image_quality_review"] is True
