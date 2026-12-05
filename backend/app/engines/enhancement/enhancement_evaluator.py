"""Phase 6: Survey enhancement reporting and paired offline A/B/C classification benchmarking."""

from __future__ import annotations

import csv
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.engines.enhancement.adaptive_enhancer import (
    apply_enhancement_sequence,
    plan_enhancement_operations,
)
from backend.app.engines.enhancement.enhancement_config import resolve_enhancement_config
from backend.app.engines.enhancement.enhancement_validator import validate_enhanced_candidate
from backend.app.engines.enhancement.image_quality import assess_image_degradation


EXPECTED_POLE_CLASSES = ("11kv_pole", "33kv_pole", "dtc", "lt_pole")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _summary_stats(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"min": None, "mean": None, "median": None, "max": None}
    return {
        "min": round(min(vals), 4),
        "mean": round(statistics.mean(vals), 4),
        "median": round(statistics.median(vals), 4),
        "max": round(max(vals), 4),
    }


def build_image_enhancement_report(
    outcomes: list[dict[str, Any]],
    *,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build run/survey-level Phase 6 image enhancement summary report."""
    cfg = resolve_enhancement_config(config)
    total = len(outcomes)
    deg_dist: dict[str, int] = {}
    tech_dist: dict[str, int] = {}
    rej_reasons: dict[str, int] = {}
    orig_scores: list[float] = []
    enh_scores: list[float] = []
    tot_dur = 0.0
    valid_orig = 0
    invalid_missing = 0
    skipped_good = 0
    requiring_enh = 0
    accepted = 0
    rejected = 0
    failed = 0
    alt_rec = 0
    review_req = 0
    used_orig = 0
    used_enh = 0

    for o in outcomes:
        oa = o.get("original_assessment") or {}
        if oa.get("is_valid"):
            valid_orig += 1
            if oa.get("overall_quality_score") is not None:
                orig_scores.append(float(oa["overall_quality_score"]))
        elif o.get("enabled"):
            invalid_missing += 1

        for c in oa.get("categories") or []:
            deg_dist[c] = deg_dist.get(c, 0) + 1
        if "good_quality" not in (oa.get("categories") or ["good_quality"]) and oa.get("is_valid"):
            requiring_enh += 1

        ea = o.get("enhanced_assessment") or {}
        if ea.get("is_valid") and ea.get("overall_quality_score") is not None:
            enh_scores.append(float(ea["overall_quality_score"]))

        for op in o.get("applied_operations") or []:
            nm = str(op.get("name"))
            tech_dist[nm] = tech_dist.get(nm, 0) + 1

        sv = o.get("structural_validation") or {}
        for r in sv.get("rejection_reasons") or []:
            rej_reasons[r] = rej_reasons.get(r, 0) + 1

        oc = o.get("outcome")
        if oc == "enhancement_not_required":
            skipped_good += 1
        elif oc == "enhancement_accepted":
            accepted += 1
        elif oc == "enhancement_rejected":
            rejected += 1
        elif oc == "enhancement_failed":
            failed += 1
        elif oc == "alternative_observation_preferred":
            alt_rec += 1

        if o.get("recommended_alternative") is not None and oc != "alternative_observation_preferred":
            alt_rec += 1
        if o.get("requires_image_quality_review"):
            review_req += 1

        applied_cls = o.get("applied_for_classification")
        if applied_cls == "enhanced":
            used_enh += 1
        elif applied_cls == "original":
            used_orig += 1

        timings = o.get("timings") or {}
        tot_dur += float(timings.get("total_s") or 0.0)

    return {
        "phase": "phase_6_image_enhancement",
        "effective_config": cfg,
        "summary": {
            "total_physical_assets": total,
            "valid_original_images": valid_orig,
            "missing_or_invalid_images": invalid_missing,
            "good_quality_skipped": skipped_good,
            "images_requiring_enhancement": requiring_enh,
            "degradation_category_distribution": deg_dist,
            "enhancement_technique_usage": tech_dist,
            "enhancement_accepted_count": accepted,
            "enhancement_rejected_count": rejected,
            "enhancement_failure_count": failed,
            "alternative_observations_recommended": alt_rec,
            "assets_requiring_image_quality_review": review_req,
            "original_quality_score_stats": _summary_stats(orig_scores),
            "enhanced_quality_score_stats": _summary_stats(enh_scores),
            "structural_preservation_failure_reasons": rej_reasons,
            "classification_input_policy": cfg["classification_input_policy"],
            "classification_original_inputs": used_orig,
            "classification_enhanced_inputs": used_enh,
            "processing_duration_s": round(tot_dur, 4),
            "avg_processing_time_per_asset_s": round(tot_dur / max(1, total), 5),
        },
        "known_limitations": [
            "Classical OpenCV/NumPy enhancement cannot synthesize missing detail from severe motion blur or clipped saturation.",
            "Quality categories and SSIM/gradient safeguards use experimental thresholds and do not prove improved real-world classification accuracy.",
            "Material classification (PSC vs RSJ) retains original unenhanced crops by default.",
        ],
    }


def save_image_enhancement_artifacts(
    outcomes: list[dict[str, Any]],
    report: dict[str, Any],
    output_dir: Path,
) -> dict[str, str]:
    """Persist image_enhancement_report.json, image_enhancement_decisions.jsonl, and image_quality_summary.csv."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "image_enhancement_report.json"
    decisions_path = output_dir / "image_enhancement_decisions.jsonl"
    csv_path = output_dir / "image_quality_summary.csv"

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with decisions_path.open("w", encoding="utf-8") as fh:
        for o in outcomes:
            fh.write(json.dumps(o) + "\n")

    with csv_path.open("w", encoding="utf-8", newline="") as cfh:
        writer = csv.DictWriter(
            cfh,
            fieldnames=[
                "asset_id",
                "profile",
                "outcome",
                "applied_for_classification",
                "original_categories",
                "original_quality_score",
                "enhanced_quality_score",
                "applied_operations",
                "ssim",
                "requires_review",
                "total_duration_s",
            ],
        )
        writer.writeheader()
        for o in outcomes:
            oa = o.get("original_assessment") or {}
            ea = o.get("enhanced_assessment") or {}
            sv = (o.get("structural_validation") or {}).get("structural_metrics") or {}
            writer.writerow(
                {
                    "asset_id": o.get("asset_id"),
                    "profile": o.get("profile"),
                    "outcome": o.get("outcome"),
                    "applied_for_classification": o.get("applied_for_classification"),
                    "original_categories": ";".join(oa.get("categories") or []),
                    "original_quality_score": oa.get("overall_quality_score"),
                    "enhanced_quality_score": ea.get("overall_quality_score"),
                    "applied_operations": ";".join(op["name"] for op in (o.get("applied_operations") or [])),
                    "ssim": sv.get("luminance_ssim"),
                    "requires_review": o.get("requires_image_quality_review"),
                    "total_duration_s": (o.get("timings") or {}).get("total_s"),
                }
            )

    return {
        "image_enhancement_report_json": str(report_path),
        "image_enhancement_decisions_jsonl": str(decisions_path),
        "image_quality_summary_csv": str(csv_path),
    }


def generate_synthetic_degradation_variant(image_bgr: np.ndarray, mode: str) -> np.ndarray:
    """Create controlled synthetically degraded test copies cleanly labeled synthetic."""
    out = image_bgr.copy()
    if mode == "mild_blur":
        return cv2.GaussianBlur(out, (5, 5), sigmaX=0.75)
    if mode == "severe_blur":
        return cv2.GaussianBlur(out, (19, 19), sigmaX=6.5)
    if mode == "underexposed":
        return np.clip(out.astype(np.float32) * 0.32, 0.0, 255.0).astype(np.uint8)
    if mode == "overexposed":
        return np.clip(out.astype(np.float32) * 1.45 + 75.0, 0.0, 255.0).astype(np.uint8)
    if mode == "low_contrast":
        return np.clip((out.astype(np.float32) - 128.0) * 0.28 + 128.0, 0.0, 255.0).astype(np.uint8)
    if mode == "noisy":
        rng = np.random.default_rng(123)
        noise = rng.normal(0.0, 22.0, size=out.shape).astype(np.float32)
        return np.clip(out.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
    if mode == "low_resolution":
        h, w = out.shape[:2]
        small = cv2.resize(out, (max(8, min(24, w // 3)), max(16, min(48, h // 3))), interpolation=cv2.INTER_AREA)
        return small
    if mode == "multiple_degradations":
        dim = np.clip((out.astype(np.float32) * 0.38 - 10.0), 0.0, 255.0).astype(np.uint8)
        return cv2.GaussianBlur(dim, (7, 7), sigmaX=1.6)
    return out


def collect_benchmark_samples(
    *,
    dataset_dir: Path | None = None,
    survey_assets_dir: Path | None = None,
    sample_limit: int | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Collect image samples from labeled class folders and/or persisted asset directories."""
    samples: list[dict[str, Any]] = []
    if dataset_dir is not None and dataset_dir.is_dir():
        for cls_dir in sorted(dataset_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            label = cls_dir.name if cls_dir.name in EXPECTED_POLE_CLASSES else None
            for img_p in sorted(cls_dir.rglob("*")):
                if img_p.is_file() and img_p.suffix.lower() in IMAGE_EXTENSIONS:
                    samples.append(
                        {
                            "sample_id": f"{cls_dir.name}/{img_p.name}",
                            "image_path": str(img_p),
                            "ground_truth_class": label,
                            "source_type": "labeled_dataset" if label else "unlabeled_dataset",
                        }
                    )

    if survey_assets_dir is not None and survey_assets_dir.is_dir():
        for adir in sorted(survey_assets_dir.iterdir()):
            if not adir.is_dir():
                continue
            full_p = adir / "full_view.jpg"
            if full_p.is_file():
                samples.append(
                    {
                        "sample_id": adir.name,
                        "image_path": str(full_p),
                        "ground_truth_class": None,
                        "source_type": "persisted_survey_asset",
                    }
                )

    if sample_limit is not None and len(samples) > int(sample_limit):
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(samples)), int(sample_limit)))
        samples = [samples[i] for i in indices]
    return samples


def _compute_classification_metrics(
    truths: list[str],
    preds: list[str],
    labels: tuple[str, ...] = EXPECTED_POLE_CLASSES,
) -> dict[str, Any]:
    n = len(truths)
    if n == 0:
        return {"available": False, "sample_count": 0}

    cm: dict[str, dict[str, int]] = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(truths, preds):
        if t in cm and p in cm[t]:
            cm[t][p] += 1

    per_class: dict[str, dict[str, Any]] = {}
    f1s: list[float] = []
    precs: list[float] = []
    recs: list[float] = []
    weighted_f1 = 0.0

    for c in labels:
        tp = cm[c][c]
        fp = sum(cm[other][c] for other in labels if other != c)
        fn = sum(cm[c][other] for other in labels if other != c)
        support = sum(cm[c].values())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[c] = {
            "support": support,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        if support > 0 or tp + fp > 0:
            precs.append(prec)
            recs.append(rec)
            f1s.append(f1)
        weighted_f1 += f1 * support

    correct = sum(1 for t, p in zip(truths, preds) if t == p)
    return {
        "available": True,
        "sample_count": n,
        "accuracy": round(correct / n, 4),
        "macro_precision": round(statistics.mean(precs), 4) if precs else 0.0,
        "macro_recall": round(statistics.mean(recs), 4) if recs else 0.0,
        "macro_f1": round(statistics.mean(f1s), 4) if f1s else 0.0,
        "weighted_f1": round(weighted_f1 / n, 4),
        "confusion_11kv_vs_33kv": {
            "11kv_as_33kv": cm["11kv_pole"]["33kv_pole"],
            "33kv_as_11kv": cm["33kv_pole"]["11kv_pole"],
        },
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def run_enhancement_benchmark(
    samples: list[dict[str, Any]],
    *,
    profile: str = "balanced",
    config: dict[str, Any] | None = None,
    classifier_adapter: Any | None = None,
    output_dir: Path | None = None,
    evaluation_scope: str = "labeled_benchmark",
) -> dict[str, Any]:
    """
    Execute paired Experiment A (original), Experiment B (always enhanced when planned),
    and Experiment C (enhanced with structural validation fallback to original).
    """
    cfg = resolve_enhancement_config(
        {
            **(config or {}),
            "image_enhancement_enabled": profile != "disabled",
            "image_enhancement_profile": profile,
        }
    )

    sample_rows: list[dict[str, Any]] = []
    truths_eval: list[str] = []
    preds_a: list[str] = []
    preds_b: list[str] = []
    preds_c: list[str] = []
    conf_deltas_ac: list[float] = []

    t_bench0 = time.perf_counter()
    for item in samples:
        img_p = Path(item["image_path"])
        orig_bgr = cv2.imread(str(img_p)) if img_p.is_file() else None
        assess = assess_image_degradation(orig_bgr, cfg)
        plan = plan_enhancement_operations(assess, cfg)

        t0 = time.perf_counter()
        if orig_bgr is not None and assess["is_valid"] and plan["operations"]:
            enh_bgr, ops = apply_enhancement_sequence(orig_bgr, plan["operations"])
            val = validate_enhanced_candidate(orig_bgr, enh_bgr, assess, ops, cfg)
            accepted = bool(val["accepted"])
            exp_c_bgr = enh_bgr if accepted else orig_bgr
            enh_assess = val.get("enhanced_assessment")
        else:
            enh_bgr = orig_bgr
            exp_c_bgr = orig_bgr
            ops = []
            val = None
            accepted = False
            enh_assess = None
        proc_s = max(0.0, time.perf_counter() - t0)

        gt = item.get("ground_truth_class")
        p_a = p_b = p_c = None
        c_a = c_b = c_c = None
        if classifier_adapter is not None and orig_bgr is not None and assess["is_valid"]:
            pa_obj = classifier_adapter.classify(orig_bgr, None)
            p_a, c_a = pa_obj.predicted_class, float(pa_obj.confidence)
            if plan["operations"] and enh_bgr is not None:
                pb_obj = classifier_adapter.classify(enh_bgr, None)
                p_b, c_b = pb_obj.predicted_class, float(pb_obj.confidence)
                if accepted:
                    p_c, c_c = p_b, c_b
                else:
                    p_c, c_c = p_a, c_a
            else:
                p_b, c_b = p_a, c_a
                p_c, c_c = p_a, c_a

            if gt in EXPECTED_POLE_CLASSES:
                truths_eval.append(str(gt))
                preds_a.append(p_a)
                preds_b.append(p_b)
                preds_c.append(p_c)
                conf_deltas_ac.append(round(float(c_c) - float(c_a), 4))

        transition_ac = None
        if gt in EXPECTED_POLE_CLASSES and p_a is not None and p_c is not None:
            orig_ok = p_a == gt
            enh_ok = p_c == gt
            if orig_ok and enh_ok:
                transition_ac = "unchanged_correct"
            elif orig_ok and not enh_ok:
                transition_ac = "correct_to_incorrect"
            elif not orig_ok and enh_ok:
                transition_ac = "incorrect_to_correct"
            else:
                transition_ac = "unchanged_incorrect"

        sample_rows.append(
            {
                "sample_id": item["sample_id"],
                "ground_truth_class": gt,
                "degradation_categories": assess.get("categories"),
                "original_quality_score": assess.get("overall_quality_score"),
                "enhanced_quality_score": (enh_assess or {}).get("overall_quality_score"),
                "applied_operations": [op["name"] for op in ops],
                "validation_accepted": accepted,
                "pred_exp_a_original": p_a,
                "conf_exp_a": round(c_a, 4) if c_a is not None else None,
                "pred_exp_b_always_enhanced": p_b,
                "conf_exp_b": round(c_b, 4) if c_b is not None else None,
                "pred_exp_c_validated_fallback": p_c,
                "conf_exp_c": round(c_c, 4) if c_c is not None else None,
                "transition_a_to_c": transition_ac,
                "processing_s": round(proc_s, 5),
            }
        )

    tot_bench_s = max(0.0, time.perf_counter() - t_bench0)
    has_cls = classifier_adapter is not None and len(truths_eval) > 0

    exp_a = _compute_classification_metrics(truths_eval, preds_a) if has_cls else {"available": False}
    exp_b = _compute_classification_metrics(truths_eval, preds_b) if has_cls else {"available": False}
    exp_c = _compute_classification_metrics(truths_eval, preds_c) if has_cls else {"available": False}

    transitions = {
        "correct_to_incorrect": sum(1 for r in sample_rows if r["transition_a_to_c"] == "correct_to_incorrect"),
        "incorrect_to_correct": sum(1 for r in sample_rows if r["transition_a_to_c"] == "incorrect_to_correct"),
        "unchanged_correct": sum(1 for r in sample_rows if r["transition_a_to_c"] == "unchanged_correct"),
        "unchanged_incorrect": sum(1 for r in sample_rows if r["transition_a_to_c"] == "unchanged_incorrect"),
    }

    planned_cnt = sum(1 for r in sample_rows if r["applied_operations"])
    accepted_cnt = sum(1 for r in sample_rows if r["validation_accepted"])

    benchmark = {
        "evaluation_scope": evaluation_scope,
        "profile": cfg["profile"],
        "total_samples": len(sample_rows),
        "labeled_evaluated_samples": len(truths_eval),
        "enhancement_planned_count": planned_cnt,
        "enhancement_accepted_count": accepted_cnt,
        "enhancement_acceptance_rate": round(accepted_cnt / max(1, planned_cnt), 4) if planned_cnt else None,
        "mean_confidence_delta_a_to_c": round(statistics.mean(conf_deltas_ac), 4) if conf_deltas_ac else None,
        "total_duration_s": round(tot_bench_s, 4),
        "avg_overhead_per_sample_s": round(tot_bench_s / max(1, len(sample_rows)), 5),
        "classification_available": has_cls,
        "experiment_a_original": exp_a,
        "experiment_b_enhanced": exp_b,
        "experiment_c_validated_fallback": exp_c,
        "prediction_transitions_a_to_c": transitions if has_cls else None,
        "note": (
            "Synthetic benchmark results do not prove field accuracy; confidence shifts alone never prove accuracy gain."
        ),
        "samples": sample_rows,
    }

    if output_dir is not None:
        save_benchmark_artifacts(benchmark, output_dir)

    return benchmark


def save_benchmark_artifacts(benchmark: dict[str, Any], output_dir: Path) -> dict[str, str]:
    """Persist benchmark JSON and CSV tables required by Phase 6 Section 18."""
    output_dir.mkdir(parents=True, exist_ok=True)
    bench_json = output_dir / "enhancement_benchmark.json"
    summary_csv = output_dir / "enhancement_benchmark_summary.csv"
    cls_cmp_csv = output_dir / "classification_comparison.csv"
    per_cls_csv = output_dir / "per_class_comparison.csv"
    pred_chg_csv = output_dir / "prediction_changes.csv"

    bench_json.write_text(json.dumps(benchmark, indent=2), encoding="utf-8")

    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "evaluation_scope",
                "profile",
                "total_samples",
                "labeled_evaluated_samples",
                "enhancement_planned_count",
                "enhancement_accepted_count",
                "enhancement_acceptance_rate",
                "total_duration_s",
            ],
        )
        w.writeheader()
        w.writerow({k: benchmark.get(k) for k in w.fieldnames})

    with cls_cmp_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["experiment", "available", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"],
        )
        w.writeheader()
        for name, key in [
            ("experiment_a_original", "experiment_a_original"),
            ("experiment_b_enhanced", "experiment_b_enhanced"),
            ("experiment_c_validated_fallback", "experiment_c_validated_fallback"),
        ]:
            m = benchmark.get(key) or {}
            w.writerow(
                {
                    "experiment": name,
                    "available": m.get("available"),
                    "accuracy": m.get("accuracy"),
                    "macro_precision": m.get("macro_precision"),
                    "macro_recall": m.get("macro_recall"),
                    "macro_f1": m.get("macro_f1"),
                    "weighted_f1": m.get("weighted_f1"),
                }
            )

    with per_cls_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["experiment", "class_name", "support", "precision", "recall", "f1"])
        w.writeheader()
        for name, key in [
            ("experiment_a_original", "experiment_a_original"),
            ("experiment_c_validated_fallback", "experiment_c_validated_fallback"),
        ]:
            pc = (benchmark.get(key) or {}).get("per_class") or {}
            for cname, cvals in pc.items():
                w.writerow({"experiment": name, "class_name": cname, **cvals})

    with pred_chg_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "ground_truth_class",
                "degradation_categories",
                "validation_accepted",
                "pred_exp_a_original",
                "pred_exp_c_validated_fallback",
                "transition_a_to_c",
            ],
        )
        w.writeheader()
        for r in benchmark.get("samples") or []:
            w.writerow(
                {
                    "sample_id": r["sample_id"],
                    "ground_truth_class": r["ground_truth_class"],
                    "degradation_categories": ";".join(r.get("degradation_categories") or []),
                    "validation_accepted": r["validation_accepted"],
                    "pred_exp_a_original": r["pred_exp_a_original"],
                    "pred_exp_c_validated_fallback": r["pred_exp_c_validated_fallback"],
                    "transition_a_to_c": r["transition_a_to_c"],
                }
            )

    return {
        "enhancement_benchmark_json": str(bench_json),
        "enhancement_benchmark_summary_csv": str(summary_csv),
        "classification_comparison_csv": str(cls_cmp_csv),
        "per_class_comparison_csv": str(per_cls_csv),
        "prediction_changes_csv": str(pred_chg_csv),
    }
