"""Phase 7 tests: multi-observation classification, diversity, fusion, calibration, material, and A-F benchmarking."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from backend.app.engines.classification.attribute_inference import (
    infer_optional_attributes,
    normalize_pole_material_value,
)
from backend.app.engines.classification.calibration import (
    compute_calibration_metrics,
    fit_temperature_calibration,
    load_external_calibration,
)
from backend.app.engines.classification.classification_config import resolve_classification_config
from backend.app.engines.classification.classification_evaluator import (
    build_classification_quality_report,
    load_classification_ground_truth_records,
    run_pole_classification_benchmark,
    save_classification_artifacts,
)
from backend.app.engines.classification.pole_classifier import (
    ClassificationPrediction,
    classify_physical_pole,
)
from backend.app.engines.models.base import AttributePredictionResult
from backend.app.engines.models.config_loader import CalibrationSpec, ModelSpec
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.tracker import TrackObservation
from backend.app.engines.tracking.view_selector import SelectedView


def _pole_crop(variant: int = 0, *, blur: bool = False) -> np.ndarray:
    img = np.full((360, 140, 3), 140 + (variant % 3) * 15, dtype=np.uint8)
    cx = 70 + (variant % 5) * 4 - 8
    cv2.rectangle(img, (cx - 9, 25), (cx + 9, 335), (60, 65, 70), -1)
    arm_y = 65 + (variant % 4) * 12
    cv2.rectangle(img, (22, arm_y), (118, arm_y + 7), (40, 42, 46), -1)
    cv2.circle(img, (32, arm_y - 4), 6, (220, 224, 228), -1)
    cv2.circle(img, (108, arm_y - 4), 6, (220, 224, 228), -1)
    if blur:
        img = cv2.GaussianBlur(img, (15, 15), sigmaX=5.0)
    return img


def _make_obs(
    fidx: int,
    crop_p: str | None,
    *,
    bbox: list[float] | None = None,
    clip_idx: int = 1,
    session_id: str = "sess_1",
    sharp: float = 120.0,
) -> TrackObservation:
    return TrackObservation(
        frame_index=fidx,
        source_frame_index=fidx,
        timestamp_ms=fidx * 200.0,
        playback_timestamp=f"00:00:{fidx * 0.2:06.3f}",
        bounding_box=bbox or [400.0, 100.0, 540.0, 460.0],
        detection_confidence=0.92,
        detected_class="electrical_pole",
        source_video=f"clip{clip_idx}.mp4",
        source_clip_index=clip_idx,
        image_width=1920,
        image_height=1080,
        sharpness_score=sharp,
        crop_path=crop_p,
        session_id=session_id,
        telemetry={"original_recording_timestamp": f"2026-01-01T10:00:{fidx:02d}"},
    )


def _spec(*, cal_enabled: bool = False, temp: float = 1.0) -> ModelSpec:
    return ModelSpec(
        name="pole_classifier",
        task="classification",
        architecture="hierarchical_convnext_tiny",
        format="pt",
        weights_path="models/classification/pole_type/best.pt",
        input_width=384,
        input_height=768,
        class_mapping={0: "11kv_pole", 1: "33kv_pole", 2: "dtc", 3: "lt_pole"},
        calibration=CalibrationSpec(enabled=cal_enabled, temperature=temp),
    )


def test_diversity_top_view_exclusion_and_unrelated_session_filtering(tmp_path: Path):
    p_prim = tmp_path / "p0.jpg"
    p_dup = tmp_path / "p1_dup.jpg"
    p_diff = tmp_path / "p2_diff.jpg"
    p_top = tmp_path / "p3_top.jpg"
    p_other = tmp_path / "p4_other.jpg"

    img0 = _pole_crop(0)
    img_diff = np.ascontiguousarray(np.flip(img0, axis=1))  # Different angle / silhouette
    cv2.rectangle(img_diff, (20, 140), (120, 150), (30, 30, 35), -1)

    cv2.imwrite(str(p_prim), img0)
    cv2.imwrite(str(p_dup), img0)  # Near-identical frame
    cv2.imwrite(str(p_diff), img_diff)
    cv2.imwrite(str(p_top), cv2.resize(img0, (80, 80)))
    cv2.imwrite(str(p_other), img_diff)

    o0 = _make_obs(0, str(p_prim), clip_idx=1)
    o_dup = _make_obs(1, str(p_dup), clip_idx=1)  # too close temporally & identical pixels
    o_diff = _make_obs(20, str(p_diff), clip_idx=2, bbox=[480.0, 120.0, 620.0, 480.0])  # cross-clip diverse view
    o_top = _make_obs(25, str(p_top), clip_idx=2, bbox=[900.0, 490.0, 980.0, 570.0])  # top-view compact square
    o_other = _make_obs(30, str(p_other), clip_idx=3, session_id="wrong_sess")

    asset = PhysicalPoleAsset("POLE-0001", [1, 2], [o0, o_dup, o_diff, o_top, o_other], "confident", session_id="sess_1", internal_asset_id="i1")
    cls_view = SelectedView("classification_view", 0, 0, 0.0, "00:00:00.000", "clip1.mp4", [400, 100, 540, 460], 0.92, 0.90, "phase5a", str(p_prim))

    class _CountingAdapter:
        spec = _spec()
        calls = 0

        def classify(self, full_img, top_img=None):
            self.calls += 1
            return ClassificationPrediction(
                predicted_class="33kv_pole",
                confidence=0.88,
                probabilities={"11kv_pole": 0.08, "33kv_pole": 0.88, "dtc": 0.02, "lt_pole": 0.02},
                model_name="pole_classifier",
                model_version="v1",
                raw_head_outputs={
                    "group_probs": {"ht": 0.96, "dtc": 0.02, "lt_pole": 0.02},
                    "voltage_probs": {"11kv_pole": 0.08, "33kv_pole": 0.92},
                },
            )

    ad = _CountingAdapter()
    res = classify_physical_pole(
        asset,
        cls_view,
        ad,
        classification_config={"classification_profile": "balanced", "multi_observation_classification_enabled": True},
    )
    # Only o0 + cross-clip o_diff used (o_dup suppressed as duplicate, o_top excluded, o_other excluded)
    assert res.observations_used == 2
    assert ad.calls == 2
    reasons = {r["reason"] for r in res.provenance["rejected_candidates"]}
    assert "near_identical_appearance_and_geometry" in reasons
    assert "top_view_only_excluded" in reasons
    assert "unrelated_session_rejected" in reasons
    assert res.hierarchical_diagnostics["hierarchical_heads_available"] is True
    assert res.hierarchical_diagnostics["parent_group_agreement"] is True
    assert res.classification_status == "accepted_prediction"


def test_quality_weighted_fusion_prevents_degraded_high_confidence_dominance_and_isolates_invalid(tmp_path: Path):
    p_sharp = tmp_path / "sharp.jpg"
    p_dim = tmp_path / "dim_mild.jpg"
    img_sharp = _pole_crop(0)
    # Mildly darkened/reduced-contrast diverse crop (not severe_blur) so it passes min_quality but gets smaller weight than img_sharp
    img_dim = np.ascontiguousarray(np.flip(_pole_crop(2), axis=1))
    cv2.rectangle(img_dim, (15, 200), (125, 212), (45, 45, 48), -1)
    cv2.line(img_dim, (35, 110), (105, 110), (95, 95, 95), 1)
    img_dim = np.clip(img_dim.astype(np.float32) * 0.42 + 12.0, 0, 255).astype(np.uint8)
    cv2.imwrite(str(p_sharp), img_sharp)
    cv2.imwrite(str(p_dim), img_dim)

    o_sharp = _make_obs(0, str(p_sharp), clip_idx=1, sharp=180.0)
    o_dim = _make_obs(20, str(p_dim), clip_idx=2, bbox=[480.0, 120.0, 620.0, 480.0], sharp=45.0)
    o_fail = _make_obs(40, str(p_sharp), clip_idx=3, bbox=[520.0, 140.0, 660.0, 500.0], sharp=150.0)

    asset = PhysicalPoleAsset("POLE-0002", [1], [o_sharp, o_dim, o_fail], "confident", session_id="sess_1", internal_asset_id="i2")
    cls_view = SelectedView("classification_view", 0, 0, 0.0, "00:00:00.000", "clip1.mp4", [400, 100, 540, 460], 0.92, 0.90, "phase5a", str(p_sharp))

    class _MixedAdapter:
        spec = _spec()
        idx = 0

        def classify(self, full_img, top_img=None):
            mean_v = float(np.mean(full_img))
            self.idx += 1
            if self.idx == 2:
                # Return invalid NaN on 2nd candidate to verify per-observation error isolation
                return ClassificationPrediction("11kv_pole", float("nan"), {"11kv_pole": float("nan"), "33kv_pole": 0.0, "dtc": 0.0, "lt_pole": 0.0}, "m", "1")
            if mean_v < 110.0:
                return ClassificationPrediction("33kv_pole", 0.99, {"11kv_pole": 0.01, "33kv_pole": 0.99, "dtc": 0.0, "lt_pole": 0.0}, "m", "1")
            return ClassificationPrediction("11kv_pole", 0.90, {"11kv_pole": 0.90, "33kv_pole": 0.10, "dtc": 0.0, "lt_pole": 0.0}, "m", "1")

    res = classify_physical_pole(
        asset,
        cls_view,
        _MixedAdapter(),
        classification_config={
            "classification_profile": "accuracy_priority",
            "multi_observation_classification_enabled": True,
            "classification_fusion_method": "quality_weighted",
            "classification_min_observation_quality": 0.10,
            "classification_min_frame_separation": 1,
        },
    )
    assert res.observations_used == 2  # sharp + dim fused; invalid NaN isolated cleanly
    assert res.predicted_class == "11kv_pole"  # sharp quality-weighted vote outweighs dim high-confidence 0.99
    assert len(res.provenance["failed_predictions"]) == 1


def test_baseline_single_obs_robust_consensus_and_cancellation(tmp_path: Path):
    import pytest

    p1 = tmp_path / "b1.jpg"
    p2 = tmp_path / "b2.jpg"
    img1 = _pole_crop(0)
    img2 = np.ascontiguousarray(np.flip(img1, axis=1))
    cv2.rectangle(img2, (15, 190), (125, 204), (35, 35, 40), -1)
    cv2.imwrite(str(p1), img1)
    cv2.imwrite(str(p2), img2)

    o1 = _make_obs(0, str(p1), clip_idx=1)
    o2 = _make_obs(20, str(p2), clip_idx=2, bbox=[480.0, 120.0, 620.0, 480.0])
    asset = PhysicalPoleAsset("POLE-B", [1], [o1, o2], "confident", session_id="sess_1", internal_asset_id="ib")
    cls_view = SelectedView("classification_view", 0, 0, 0.0, "00:00:00.000", "clip1.mp4", [400, 100, 540, 460], 0.92, 0.90, "phase5a", str(p1))

    class _SplitAdapter:
        spec = _spec()
        calls = 0

        def classify(self, full_img, top_img=None):
            self.calls += 1
            if self.calls % 2 == 1:
                return ClassificationPrediction("11kv_pole", 0.85, {"11kv_pole": 0.85, "33kv_pole": 0.11, "dtc": 0.02, "lt_pole": 0.02}, "m", "1")
            return ClassificationPrediction("33kv_pole", 0.85, {"11kv_pole": 0.11, "33kv_pole": 0.85, "dtc": 0.02, "lt_pole": 0.02}, "m", "1")

    ad_base = _SplitAdapter()
    res_base = classify_physical_pole(asset, cls_view, ad_base)  # Default baseline preserves single-observation behavior
    assert res_base.observations_used == 1
    assert ad_base.calls == 1

    ad_rob = _SplitAdapter()
    res_rob = classify_physical_pole(
        asset,
        cls_view,
        ad_rob,
        classification_config={
            "classification_profile": "balanced",
            "multi_observation_classification_enabled": True,
            "classification_fusion_method": "robust_consensus",
            "classification_min_weighted_agreement": 0.67,
        },
    )
    assert res_rob.observations_used == 2
    assert res_rob.review_required is True
    assert res_rob.classification_status == "observation_disagreement"

    with pytest.raises(RuntimeError, match="cancelled"):
        classify_physical_pole(
            asset,
            cls_view,
            _SplitAdapter(),
            classification_config={"classification_profile": "balanced", "multi_observation_classification_enabled": True},
            cancel_check=lambda: True,
        )


def test_uncertainty_composite_flag_without_fabrication_and_review_preservation(tmp_path: Path):
    p = tmp_path / "c.jpg"
    cv2.imwrite(str(p), _pole_crop(0))
    obs = _make_obs(0, str(p))
    asset = PhysicalPoleAsset("POLE-0003", [1], [obs], "confident", internal_asset_id="i3")
    cls_view = SelectedView("classification_view", 0, 0, 0.0, "00:00:00.000", "clip1.mp4", [400, 100, 540, 460], 0.9, 0.35, "phase5a", str(p), requires_review=True, review_reason="Prior quality review")

    class _AmbAdapter:
        spec = _spec()

        def classify(self, full_img, top_img=None):
            # Mixed HT + LT features -> high entropy, unsupported structure review!
            return ClassificationPrediction(
                predicted_class="11kv_pole",
                confidence=0.40,
                probabilities={"11kv_pole": 0.40, "33kv_pole": 0.10, "dtc": 0.10, "lt_pole": 0.40},
                model_name="pole_classifier",
                model_version="v1",
            )

    res = classify_physical_pole(asset, cls_view, _AmbAdapter())
    # Must NEVER fabricate 'ht_lt_composite' prediction; keeps best known class + review status
    assert res.predicted_class in {"11kv_pole", "lt_pole"}
    assert "ht_lt_composite" not in res.probabilities
    assert res.unsupported_class_suspected is True
    assert res.classification_status == "unsupported_class_suspected"
    assert res.review_required is True
    assert "Prior quality review" in res.review_reason
    assert res.classification_status != "manually_verified"


def test_material_classification_normalization_psc_rsj_and_missing_safe(tmp_path: Path):
    p = tmp_path / "mat.jpg"
    cv2.imwrite(str(p), _pole_crop(0))
    view = SelectedView("classification_view", 0, 0, 0.0, "00:00:00.000", "c.mp4", [0, 0, 140, 360], 0.9, 0.9, "orig", str(p))

    class _MatAdapter:
        spec = ModelSpec(
            name="pole_material",
            task="attribute",
            architecture="classifier",
            format="pth",
            weights_path="w.pth",
            input_width=224,
            input_height=224,
            attribute_name="pole_material",
            class_mapping={0: "rsj", 1: "psc"},
        )

        def __init__(self, val: str = " PSC "):
            self._val = val

        def predict_attribute(self, crop_bgr):
            return AttributePredictionResult("pole_material", self._val, 0.87, "pole_material", "v1", "available")

    res_ok = infer_optional_attributes(view, [_MatAdapter(" PSC ")], None)
    assert res_ok[0].predicted_value == "psc"  # Preserves configs/models.yaml contract
    assert res_ok[0].details == "display_label=PSC"
    assert normalize_pole_material_value("rsj") == ("rsj", "RSJ")

    # Malformed typo spelling such as PSJ must NEVER slip through as a valid prediction
    res_typo = infer_optional_attributes(view, [_MatAdapter("PSJ")], None)
    assert res_typo[0].predicted_value is None
    assert res_typo[0].availability_status == "failed"

    # Missing model weights -> stays unavailable, zero fabricated prediction
    spec_missing = ModelSpec(
        name="pole_material",
        task="attribute",
        architecture="classifier",
        format="pth",
        weights_path="missing.pth",
        input_width=224,
        input_height=224,
        attribute_name="pole_material",
        class_mapping={0: "rsj", 1: "psc"},
    )
    res_miss = infer_optional_attributes(view, [], [spec_missing])
    assert res_miss[0].availability_status == "unavailable"
    assert res_miss[0].predicted_value is None


def test_calibration_fitting_duplicate_prevention_and_offline_ab_benchmark_cli(tmp_path: Path):
    probs = [
        {"11kv_pole": 0.95, "33kv_pole": 0.03, "dtc": 0.01, "lt_pole": 0.01},
        {"11kv_pole": 0.92, "33kv_pole": 0.05, "dtc": 0.02, "lt_pole": 0.01},
    ] * 6
    labels = ["11kv_pole", "33kv_pole"] * 6  # Slightly overconfident when wrong -> temp > 1 reduces NLL
    cal_path = tmp_path / "cal.json"
    fit_res = fit_temperature_calibration(probs, labels, min_samples=10, output_path=cal_path)
    assert fit_res["fitted"] is True
    assert fit_res["metrics_after"]["nll"] <= fit_res["metrics_before"]["nll"]
    assert len(fit_res["metrics_after"]["reliability_bins"]) == 10
    loaded_cal = load_external_calibration(cal_path, expected_model_name="pole_classifier")
    assert loaded_cal is not None

    # Duplicate calibration check: if model spec already has calibration enabled, external calibration is ignored
    p = tmp_path / "c.jpg"
    cv2.imwrite(str(p), _pole_crop(0))
    obs = _make_obs(0, str(p))
    asset = PhysicalPoleAsset("POLE-C", [1], [obs], "confident", internal_asset_id="ic")
    cls_view = SelectedView("classification_view", 0, 0, 0.0, "00:00:00.000", "clip1.mp4", [400, 100, 540, 460], 0.9, 0.9, "phase5a", str(p))

    class _MockAdapter:
        def __init__(self, calibrated_spec: bool):
            self.spec = _spec(cal_enabled=calibrated_spec, temp=1.35 if calibrated_spec else 1.0)

        def classify(self, full_img, top_img=None):
            return ClassificationPrediction("11kv_pole", 0.85, {"11kv_pole": 0.85, "33kv_pole": 0.10, "dtc": 0.03, "lt_pole": 0.02}, "pole_classifier", "v1")

    res_spec_cal = classify_physical_pole(
        asset,
        cls_view,
        _MockAdapter(calibrated_spec=True),
        classification_config={"classification_calibration_path": str(cal_path), "enable_external_calibration": True},
    )
    assert res_spec_cal.calibration_status == "checkpoint_or_spec_calibrated"  # Never applied twice!

    # Offline A-F benchmark on grouped ground-truth manifest (keeps multiple observations of one pole grouped!)
    p1a = tmp_path / "pole1_a.jpg"
    p1b = tmp_path / "pole1_b.jpg"
    p2 = tmp_path / "pole2.jpg"
    p3 = tmp_path / "pole3_comp.jpg"
    cv2.imwrite(str(p1a), _pole_crop(0))
    cv2.imwrite(str(p1b), np.flip(_pole_crop(1), axis=1))
    cv2.imwrite(str(p2), _pole_crop(2))
    cv2.imwrite(str(p3), _pole_crop(3))

    manifest_p = tmp_path / "gt_poles.json"
    manifest_p.write_text(
        json.dumps(
            {
                "poles": [
                    {
                        "ground_truth_pole_id": "GT-1",
                        "verified_electrical_class": "11kv_pole",
                        "observation_image_paths": [str(p1a), str(p1b)],
                    },
                    {
                        "ground_truth_pole_id": "GT-2",
                        "verified_electrical_class": "33kv_pole",
                        "observation_image_paths": [str(p2)],
                    },
                    {
                        "ground_truth_pole_id": "GT-3",
                        "verified_electrical_class": "ht_lt_composite",  # Explicit unsupported class example
                        "observation_image_paths": [str(p3)],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    records = load_classification_ground_truth_records(manifest_path=manifest_p)
    bench_dir = tmp_path / "bench_af"
    bench = run_pole_classification_benchmark(
        records,
        classifier_adapter=_MockAdapter(calibrated_spec=False),
        calibration_path=cal_path,
        output_dir=bench_dir,
        evaluation_scope="synthetic_test",
    )
    assert bench["classification_available"] is True
    assert bench["dataset_summary"]["verified_physical_asset_count"] == 3
    assert bench["dataset_summary"]["observation_count"] == 4
    assert bench["image_level_metrics"]["available"] is True
    assert "experiment_f_uncertainty_review_policy" in bench["physical_asset_experiments"]
    for fn in [
        "pole_classification_benchmark.json",
        "classification_experiment_summary.csv",
        "classification_per_class_metrics.csv",
        "physical_asset_predictions.csv",
        "classification_prediction_changes.csv",
        "classification_review_metrics.csv",
    ]:
        assert (bench_dir / fn).is_file()

    # Survey-level report persistence
    rep = build_classification_quality_report(
        [{"cls_res": res_spec_cal, "attr_results": []}],
        material_model_available=False,
    )
    s_arts = save_classification_artifacts([{"cls_res": res_spec_cal}], rep, tmp_path / "cls_rep")
    assert Path(s_arts["classification_quality_report_json"]).is_file()
    assert Path(s_arts["classification_observation_predictions_jsonl"]).is_file()
    assert Path(s_arts["classification_fusion_decisions_jsonl"]).is_file()
    assert Path(s_arts["classification_review_summary_csv"]).is_file()

    # CLI execution without FastAPI server (gracefully handles missing checkpoint -> classification_available=False)
    cli_out = tmp_path / "cli_out"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_pole_classification.py",
            "--manifest",
            str(manifest_p),
            "--output-dir",
            str(cli_out),
            "--models-config",
            str(tmp_path / "nonexistent_models.yaml"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cli_json = json.loads((cli_out / "pole_classification_benchmark.json").read_text(encoding="utf-8"))
    assert cli_json["classification_available"] is False
