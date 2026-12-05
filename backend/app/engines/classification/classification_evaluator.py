"""Phase 7: Survey classification reports and paired A-F physical-asset benchmarking."""

from __future__ import annotations

import csv
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

import cv2

from backend.app.engines.classification.calibration import CLASSES, compute_calibration_metrics
from backend.app.engines.classification.classification_config import resolve_classification_config
from backend.app.engines.classification.pole_classifier import (
    AssetClassificationResult,
    classify_physical_pole,
)
from backend.app.engines.enhancement.adaptive_enhancer import (
    apply_enhancement_sequence,
    plan_enhancement_operations,
)
from backend.app.engines.enhancement.enhancement_config import resolve_enhancement_config
from backend.app.engines.enhancement.enhancement_validator import validate_enhanced_candidate
from backend.app.engines.enhancement.image_quality import assess_image_degradation
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.full_view_selector import BoundedFrameCache
from backend.app.engines.tracking.tracker import TrackObservation
from backend.app.engines.tracking.view_selector import SelectedView


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _dist_stats(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"min": None, "mean": None, "median": None, "max": None}
    return {
        "min": round(min(vals), 4),
        "mean": round(statistics.mean(vals), 4),
        "median": round(statistics.median(vals), 4),
        "max": round(max(vals), 4),
    }


def build_classification_quality_report(
    bundles: list[dict[str, Any]],
    *,
    classification_config: dict[str, Any] | None = None,
    material_model_available: bool = False,
) -> dict[str, Any]:
    """Build run/survey-level Phase 7 classification quality & provenance report."""
    cls_cfg = resolve_classification_config(classification_config)

    total = len(bundles)
    classified = 0
    review_req = 0
    missing_input = 0
    failed_inf = 0
    class_dist: dict[str, int] = {}
    single_obs_cnt = 0
    multi_obs_cnt = 0
    obs_cnt_dist: dict[str, int] = {}
    fusion_dist: dict[str, int] = {}
    status_dist: dict[str, int] = {}
    reason_dist: dict[str, int] = {}
    cal_dist: dict[str, int] = {}

    confs: list[float] = []
    margins: list[float] = []
    entropies: list[float] = []
    agreements: list[float] = []
    orig_inputs = 0
    enh_inputs = 0
    unsupported_cnt = 0
    mat_preds = 0
    tot_dur = 0.0
    inf_dur = 0.0

    for item in bundles:
        cls_res: AssetClassificationResult = item["cls_res"]
        attrs = item.get("attr_results") or []

        if cls_res.predicted_class is not None:
            classified += 1
            class_dist[cls_res.predicted_class] = class_dist.get(cls_res.predicted_class, 0) + 1
        if cls_res.review_required:
            review_req += 1
        if cls_res.classification_status == "insufficient_image_quality":
            missing_input += 1
        elif cls_res.classification_status == "classification_failed":
            failed_inf += 1
        if cls_res.unsupported_class_suspected:
            unsupported_cnt += 1

        if cls_res.observations_used <= 1:
            single_obs_cnt += 1
        else:
            multi_obs_cnt += 1
        oc_key = str(cls_res.observations_used)
        obs_cnt_dist[oc_key] = obs_cnt_dist.get(oc_key, 0) + 1

        fusion_dist[cls_res.fusion_method] = fusion_dist.get(cls_res.fusion_method, 0) + 1
        status_dist[cls_res.classification_status] = status_dist.get(cls_res.classification_status, 0) + 1
        cal_dist[cls_res.calibration_status] = cal_dist.get(cls_res.calibration_status, 0) + 1

        for rr in cls_res.review_reasons:
            key = rr.split(";")[0].split("(")[0].strip()[:80]
            reason_dist[key] = reason_dist.get(key, 0) + 1

        if cls_res.classification_confidence is not None:
            confs.append(float(cls_res.classification_confidence))
        if cls_res.top2_margin is not None:
            margins.append(float(cls_res.top2_margin))
        if cls_res.entropy is not None:
            entropies.append(float(cls_res.entropy))
        if cls_res.observation_agreement is not None and cls_res.observations_used > 1:
            agreements.append(float(cls_res.observation_agreement))

        for cp in cls_res.candidate_predictions:
            if cp.get("image_variant") == "enhanced":
                enh_inputs += 1
            else:
                orig_inputs += 1

        for ap in attrs:
            if ap.attribute_name == "pole_material" and ap.predicted_value is not None:
                mat_preds += 1

        tot_dur += float(cls_res.inference_duration_s or 0.0)
        inf_dur += float((cls_res.provenance or {}).get("model_inference_duration_s") or 0.0)

    return {
        "phase": "phase_7_pole_classification",
        "effective_config": cls_cfg,
        "summary": {
            "total_physical_assets": total,
            "successfully_classified_assets": classified,
            "assets_requiring_review": review_req,
            "assets_with_missing_input": missing_input,
            "failed_inference_count": failed_inf,
            "electrical_class_distribution": class_dist,
            "material_model_available": material_model_available,
            "material_predictions_count": mat_preds,
            "single_observation_classification_count": single_obs_cnt,
            "multi_observation_classification_count": multi_obs_cnt,
            "observation_count_distribution": obs_cnt_dist,
            "fusion_method_distribution": fusion_dist,
            "classification_status_distribution": status_dist,
            "confidence_stats": _dist_stats(confs),
            "probability_margin_stats": _dist_stats(margins),
            "entropy_stats": _dist_stats(entropies),
            "observation_agreement_stats": _dist_stats(agreements),
            "unsupported_class_review_count": unsupported_cnt,
            "original_inputs_count": orig_inputs,
            "enhanced_inputs_count": enh_inputs,
            "calibration_status_distribution": cal_dist,
            "review_reason_distribution": reason_dist,
            "model_inference_duration_s": round(inf_dur, 4),
            "total_classification_duration_s": round(tot_dur, 4),
            "avg_processing_time_per_asset_s": round(tot_dur / max(1, total), 5),
        },
        "known_limitations": [
            "Existing checkpoint supports only 11kv_pole, 33kv_pole, dtc, and lt_pole; HT-LT composite poles cannot be automatically predicted cleanly and rely on uncertainty review.",
            "Confidence, margin, and entropy reflect model/observation uncertainty and do not measure real-world classification accuracy without verified ground-truth labels.",
            "Optional pole_material predictions require an actual trained weights artifact + compatible loader; missing weights remain unavailable.",
        ],
    }


def save_classification_artifacts(
    bundles: list[dict[str, Any]],
    report: dict[str, Any],
    output_dir: Path,
) -> dict[str, str]:
    """Persist Phase 7 report, observation predictions JSONL, fusion decisions JSONL, and review CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "classification_quality_report.json"
    obs_jsonl = output_dir / "classification_observation_predictions.jsonl"
    fusion_jsonl = output_dir / "classification_fusion_decisions.jsonl"
    review_csv = output_dir / "classification_review_summary.csv"

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with obs_jsonl.open("w", encoding="utf-8") as ofh, fusion_jsonl.open("w", encoding="utf-8") as ffh:
        for item in bundles:
            cls_res: AssetClassificationResult = item["cls_res"]
            for cp in cls_res.candidate_predictions:
                ofh.write(
                    json.dumps(
                        {
                            "asset_id": cls_res.asset_id,
                            "final_predicted_class": cls_res.predicted_class,
                            **cp,
                        }
                    )
                    + "\n"
                )
            ffh.write(
                json.dumps(
                    {
                        "asset_id": cls_res.asset_id,
                        "predicted_class": cls_res.predicted_class,
                        "second_best_class": cls_res.second_best_class,
                        "classification_confidence": cls_res.classification_confidence,
                        "top2_margin": cls_res.top2_margin,
                        "entropy": cls_res.entropy,
                        "observation_agreement": cls_res.observation_agreement,
                        "observations_used": cls_res.observations_used,
                        "fusion_method": cls_res.fusion_method,
                        "classification_status": cls_res.classification_status,
                        "calibration_status": cls_res.calibration_status,
                        "unsupported_class_suspected": cls_res.unsupported_class_suspected,
                        "probabilities": cls_res.probabilities,
                        "hierarchical_diagnostics": cls_res.hierarchical_diagnostics,
                        "review_required": cls_res.review_required,
                        "review_reason": cls_res.review_reason,
                        "provenance": cls_res.provenance,
                    }
                )
                + "\n"
            )

    with review_csv.open("w", encoding="utf-8", newline="") as cfh:
        w = csv.DictWriter(
            cfh,
            fieldnames=[
                "asset_id",
                "predicted_class",
                "classification_confidence",
                "second_best_class",
                "top2_margin",
                "entropy",
                "observations_used",
                "observation_agreement",
                "fusion_method",
                "classification_status",
                "unsupported_class_suspected",
                "review_required",
                "review_reason",
            ],
        )
        w.writeheader()
        for item in bundles:
            c = item["cls_res"]
            w.writerow(
                {
                    "asset_id": c.asset_id,
                    "predicted_class": c.predicted_class,
                    "classification_confidence": c.classification_confidence,
                    "second_best_class": c.second_best_class,
                    "top2_margin": c.top2_margin,
                    "entropy": c.entropy,
                    "observations_used": c.observations_used,
                    "observation_agreement": c.observation_agreement,
                    "fusion_method": c.fusion_method,
                    "classification_status": c.classification_status,
                    "unsupported_class_suspected": c.unsupported_class_suspected,
                    "review_required": c.review_required,
                    "review_reason": c.review_reason,
                }
            )

    return {
        "classification_quality_report_json": str(report_path),
        "classification_observation_predictions_jsonl": str(obs_jsonl),
        "classification_fusion_decisions_jsonl": str(fusion_jsonl),
        "classification_review_summary_csv": str(review_csv),
    }


def load_classification_ground_truth_records(
    *,
    dataset_dir: Path | None = None,
    manifest_path: Path | None = None,
    sample_limit: int | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Load grouped physical pole records from a ground-truth JSON manifest or labeled image folder.

    Ensures multiple observations of a single pole remain grouped under one `pole_gt_id`.
    """
    records: list[dict[str, Any]] = []

    if manifest_path is not None and manifest_path.is_file():
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = raw.get("poles") or raw.get("assets") or (raw if isinstance(raw, list) else [])
        for idx, e in enumerate(entries):
            pid = str(e.get("ground_truth_pole_id") or e.get("pole_id") or f"GT_POLE_{idx:04d}")
            obs_paths = [str(p) for p in (e.get("observation_image_paths") or []) if p]
            if not obs_paths and e.get("asset_dir"):
                adir = Path(e["asset_dir"])
                for fname in ("full_view.jpg", "classification_view.jpg"):
                    if (adir / fname).is_file():
                        obs_paths.append(str(adir / fname))
                        break
            records.append(
                {
                    "ground_truth_pole_id": pid,
                    "verified_electrical_class": e.get("verified_electrical_class"),
                    "verified_material_class": e.get("verified_material_class"),
                    "observation_image_paths": obs_paths,
                    "source_recording_id": e.get("source_recording_id"),
                    "verification_status": e.get("verification_status", "unverified"),
                    "notes": e.get("notes"),
                }
            )

    if dataset_dir is not None and dataset_dir.is_dir():
        for cls_dir in sorted(dataset_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            gt_cls = cls_dir.name
            for img_p in sorted(cls_dir.rglob("*")):
                if img_p.is_file() and img_p.suffix.lower() in IMAGE_EXTENSIONS:
                    records.append(
                        {
                            "ground_truth_pole_id": f"DS_{cls_dir.name}_{img_p.stem}",
                            "verified_electrical_class": gt_cls,
                            "verified_material_class": None,
                            "observation_image_paths": [str(img_p)],
                            "source_recording_id": None,
                            "verification_status": "dataset_folder_label",
                            "notes": None,
                        }
                    )

    if sample_limit is not None and len(records) > int(sample_limit):
        rng = random.Random(seed)
        picks = sorted(rng.sample(range(len(records)), int(sample_limit)))
        records = [records[i] for i in picks]

    return records


def _compute_metrics_and_selective_risk(
    eval_items: list[dict[str, Any]],
    *,
    classes: tuple[str, ...] = CLASSES,
) -> dict[str, Any]:
    known_items = [r for r in eval_items if r.get("ground_truth_class") in classes]
    unsupported_items = [
        r
        for r in eval_items
        if r.get("ground_truth_class") is not None and r.get("ground_truth_class") not in classes
    ]
    if not known_items:
        return {
            "available": False,
            "known_class_count": 0,
            "unsupported_class_count": len(unsupported_items),
        }

    pred_known = [r for r in known_items if r.get("predicted_class") in classes]
    missing_preds = len(known_items) - len(pred_known)
    truths = [str(r["ground_truth_class"]) for r in pred_known]
    preds = [str(r["predicted_class"]) for r in pred_known]
    probs_list = [r["probabilities"] for r in pred_known if r.get("probabilities")]

    cm: dict[str, dict[str, int]] = {t: {p: 0 for p in classes} for t in classes}
    for t, p in zip(truths, preds):
        cm[t][p] += 1

    per_class: dict[str, dict[str, Any]] = {}
    precs: list[float] = []
    recs: list[float] = []
    f1s: list[float] = []
    weighted_f1 = 0.0
    n_tot = len(known_items)

    for c in classes:
        tp = cm[c][c]
        fp = sum(cm[o][c] for o in classes if o != c)
        # False negatives include missed predictions on this ground-truth class!
        support = sum(1 for r in known_items if r["ground_truth_class"] == c)
        fn = max(0, support - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / support if support > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[c] = {
            "support": support,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        if support > 0 or (tp + fp) > 0:
            precs.append(prec)
            recs.append(rec)
            f1s.append(f1)
        weighted_f1 += f1 * support

    correct_all = sum(1 for t, p in zip(truths, preds) if t == p)
    overall_acc = correct_all / n_tot
    balanced_acc = statistics.mean([per_class[c]["recall"] for c in classes if per_class[c]["support"] > 0]) if any(per_class[c]["support"] > 0 for c in classes) else 0.0

    # Calibration metrics over predicted probabilities
    cal_metrics = compute_calibration_metrics(probs_list, truths[: len(probs_list)], classes=classes)

    # Selective classification metrics (Section 25)
    auto_accepted = [r for r in known_items if not r.get("review_required") and r.get("predicted_class") in classes]
    flagged_review = [r for r in known_items if r.get("review_required")]
    acc_auto = (
        sum(1 for r in auto_accepted if r["predicted_class"] == r["ground_truth_class"]) / len(auto_accepted)
        if auto_accepted
        else None
    )
    wrong_flagged = sum(1 for r in flagged_review if r.get("predicted_class") != r.get("ground_truth_class"))
    wrong_accepted = sum(1 for r in auto_accepted if r["predicted_class"] != r["ground_truth_class"])
    correct_flagged = sum(1 for r in flagged_review if r.get("predicted_class") == r.get("ground_truth_class"))

    unsup_flagged = sum(1 for r in unsupported_items if r.get("review_required"))

    return {
        "available": True,
        "known_class_count": n_tot,
        "evaluated_with_prediction_count": len(pred_known),
        "missing_or_failed_prediction_count": missing_preds,
        "overall_accuracy": round(overall_acc, 4),
        "balanced_accuracy": round(balanced_acc, 4),
        "macro_precision": round(statistics.mean(precs), 4) if precs else 0.0,
        "macro_recall": round(statistics.mean(recs), 4) if recs else 0.0,
        "macro_f1": round(statistics.mean(f1s), 4) if f1s else 0.0,
        "weighted_f1": round(weighted_f1 / max(1, n_tot), 4),
        "confusion_11kv_to_33kv": cm["11kv_pole"]["33kv_pole"],
        "confusion_33kv_to_11kv": cm["33kv_pole"]["11kv_pole"],
        "dtc_errors": sum(v for k, v in cm["dtc"].items() if k != "dtc"),
        "lt_errors": sum(v for k, v in cm["lt_pole"].items() if k != "lt_pole"),
        "per_class": per_class,
        "confusion_matrix": cm,
        "calibration": cal_metrics,
        "selective_classification": {
            "total_evaluated": n_tot,
            "auto_accepted_count": len(auto_accepted),
            "manual_review_count": len(flagged_review),
            "auto_acceptance_rate": round(len(auto_accepted) / n_tot, 4),
            "manual_review_rate": round(len(flagged_review) / n_tot, 4),
            "accepted_accuracy": round(acc_auto, 4) if acc_auto is not None else None,
            "accepted_error_rate": round(1.0 - acc_auto, 4) if acc_auto is not None else None,
            "incorrect_predictions_flagged_for_review": wrong_flagged,
            "incorrect_predictions_auto_accepted": wrong_accepted,
            "correct_predictions_flagged_for_review": correct_flagged,
            "unsupported_class_count": len(unsupported_items),
            "unsupported_class_flagged_for_review": unsup_flagged,
        },
    }


def _build_synthetic_asset_from_record(
    rec: dict[str, Any],
    *,
    frame_cache: BoundedFrameCache,
    enh_cfg: dict[str, Any] | None = None,
) -> tuple[PhysicalPoleAsset, SelectedView, list[dict[str, Any]]]:
    pid = rec["ground_truth_pole_id"]
    paths = [p for p in (rec.get("observation_image_paths") or []) if Path(p).is_file()]
    obs_list: list[TrackObservation] = []
    image_level_entries: list[dict[str, Any]] = []

    best_idx = 0
    best_q = -1.0
    for idx, p_str in enumerate(paths):
        img = cv2.imread(p_str)
        if img is None or img.size == 0:
            continue
        h, w = img.shape[:2]
        q = assess_image_degradation(img, enh_cfg)
        q_score = float(q.get("overall_quality_score") or 0.0)
        if q_score > best_q:
            best_q = q_score
            best_idx = len(obs_list)

        use_path = p_str
        if enh_cfg and enh_cfg.get("enabled") and enh_cfg.get("classification_input_policy") == "enhanced_if_accepted":
            plan = plan_enhancement_operations(q, enh_cfg)
            if plan.get("operations"):
                enh_img, ops = apply_enhancement_sequence(img, plan["operations"])
                val = validate_enhanced_candidate(img, enh_img, q, ops, enh_cfg)
                if val.get("accepted"):
                    image_level_entries.append({"image_path": p_str, "image_bgr": enh_img, "gt": rec.get("verified_electrical_class")})
                else:
                    image_level_entries.append({"image_path": p_str, "image_bgr": img, "gt": rec.get("verified_electrical_class")})
            else:
                image_level_entries.append({"image_path": p_str, "image_bgr": img, "gt": rec.get("verified_electrical_class")})
        else:
            image_level_entries.append({"image_path": p_str, "image_bgr": img, "gt": rec.get("verified_electrical_class")})

        obs_list.append(
            TrackObservation(
                frame_index=idx * 5,
                source_frame_index=idx * 5,
                timestamp_ms=idx * 500.0,
                playback_timestamp=f"00:00:{idx * 0.5:06.3f}",
                bounding_box=[0.0, 0.0, float(w), float(h)],
                detection_confidence=0.92,
                detected_class="electrical_pole",
                source_video=rec.get("source_recording_id") or f"{pid}_clip.mp4",
                source_clip_index=idx + 1,
                image_width=w,
                image_height=h,
                sharpness_score=float((q.get("metrics") or {}).get("effective_laplacian_variance") or 50.0),
                crop_path=use_path,
                telemetry={"original_recording_timestamp": f"2026-01-01T10:00:{idx:02d}"},
            )
        )

    if not obs_list:
        dummy_obs = TrackObservation(0, 0, 0.0, "00:00:00.000", [0, 0, 10, 10], 0.5, "electrical_pole", "missing.mp4", 1, 100, 100, crop_path=None)
        asset = PhysicalPoleAsset(pid, [1], [dummy_obs], "confident", internal_asset_id=f"int_{pid}")
        view = SelectedView("classification_view", 0, 0, 0.0, "00:00:00.000", "missing.mp4", [0, 0, 10, 10], 0.5, 0.0, "missing", None, requires_review=True)
        return asset, view, image_level_entries

    asset = PhysicalPoleAsset(pid, [1], obs_list, "confident", internal_asset_id=f"int_{pid}")
    sel_obs = obs_list[best_idx]
    view = SelectedView(
        view_type="classification_view",
        frame_index=sel_obs.frame_index,
        source_frame_index=sel_obs.source_frame_index,
        timestamp_ms=sel_obs.timestamp_ms,
        playback_timestamp=sel_obs.playback_timestamp,
        source_video=sel_obs.source_video,
        bounding_box=list(sel_obs.bounding_box),
        detection_confidence=sel_obs.detection_confidence,
        suitability_score=max(0.0, best_q),
        selection_method="offline_eval_full_view",
        image_path=sel_obs.crop_path,
        requires_review=best_q < 0.45,
    )
    return asset, view, image_level_entries


def run_pole_classification_benchmark(
    records: list[dict[str, Any]],
    *,
    classifier_adapter: Any | None = None,
    calibration_path: Path | None = None,
    output_dir: Path | None = None,
    evaluation_scope: str = "offline_benchmark",
    sample_limit_note: str | None = None,
) -> dict[str, Any]:
    """
    Run paired classification Experiments A–F on identical physical assets and ground truth.

    Reports both physical-asset metrics and image-level metrics cleanly without leakage.
    """
    t0 = time.perf_counter()
    cache = BoundedFrameCache(max_entries=16)
    enh_on_cfg = resolve_enhancement_config(
        {"image_enhancement_profile": "balanced", "classification_input_policy": "enhanced_if_accepted"}
    )

    experiments_cfg = {
        "experiment_a_single_original": (
            {"classification_profile": "baseline", "multi_observation_classification_enabled": False},
            None,
        ),
        "experiment_b_single_enhanced": (
            {"classification_profile": "baseline", "multi_observation_classification_enabled": False},
            enh_on_cfg,
        ),
        "experiment_c_multi_uniform_original": (
            {
                "classification_profile": "accuracy_priority",
                "multi_observation_classification_enabled": True,
                "classification_fusion_method": "uniform_average",
                "classification_min_frame_separation": 1,
                "classification_similarity_max_corr": 0.995,
            },
            None,
        ),
        "experiment_d_multi_quality_weighted_original": (
            {
                "classification_profile": "accuracy_priority",
                "multi_observation_classification_enabled": True,
                "classification_fusion_method": "quality_weighted",
                "classification_min_frame_separation": 1,
                "classification_similarity_max_corr": 0.995,
            },
            None,
        ),
        "experiment_e_multi_quality_weighted_enhanced": (
            {
                "classification_profile": "accuracy_priority",
                "multi_observation_classification_enabled": True,
                "classification_fusion_method": "quality_weighted",
                "classification_min_frame_separation": 1,
                "classification_similarity_max_corr": 0.995,
            },
            enh_on_cfg,
        ),
        "experiment_f_uncertainty_review_policy": (
            {
                "classification_profile": "accuracy_priority",
                "multi_observation_classification_enabled": True,
                "classification_fusion_method": "robust_consensus",
                "classification_confidence_threshold": 0.75,
                "classification_low_margin_threshold": 0.15,
                "classification_min_weighted_agreement": 0.67,
                "classification_min_frame_separation": 1,
                "classification_similarity_max_corr": 0.995,
                "classification_calibration_path": str(calibration_path) if calibration_path else None,
                "enable_external_calibration": bool(calibration_path),
            },
            None,
        ),
    }

    exp_results: dict[str, Any] = {}
    asset_rows_per_exp: dict[str, dict[str, dict[str, Any]]] = {}
    image_level_eval_items: list[dict[str, Any]] = []

    if classifier_adapter is None:
        unavailable = {
            "evaluation_scope": evaluation_scope,
            "classification_available": False,
            "reason": "No classifier adapter or weights available; classification accuracy metrics reported unavailable.",
            "verified_physical_asset_count": len(records),
            "observation_count": sum(len(r.get("observation_image_paths") or []) for r in records),
            "experiments": {k: {"available": False} for k in experiments_cfg},
        }
        if output_dir is not None:
            save_classification_benchmark_artifacts(unavailable, output_dir)
        return unavailable

    # Image-level baseline across every individual observation image separately
    for rec in records:
        gt = rec.get("verified_electrical_class")
        for p_str in rec.get("observation_image_paths") or []:
            if not Path(p_str).is_file():
                continue
            img = cv2.imread(p_str)
            if img is None or img.size == 0:
                continue
            pr = classifier_adapter.classify(img, None)
            image_level_eval_items.append(
                {
                    "ground_truth_class": gt,
                    "predicted_class": pr.predicted_class,
                    "probabilities": pr.probabilities,
                    "review_required": float(pr.confidence) < 0.75,
                }
            )

    for exp_name, (cls_cfg, enh_cfg) in experiments_cfg.items():
        items_for_eval: list[dict[str, Any]] = []
        per_id: dict[str, dict[str, Any]] = {}
        for rec in records:
            pid = rec["ground_truth_pole_id"]
            gt = rec.get("verified_electrical_class")
            asset, view, _ = _build_synthetic_asset_from_record(rec, frame_cache=cache, enh_cfg=enh_cfg)
            res = classify_physical_pole(
                asset=asset,
                classification_view=view,
                classifier_adapter=classifier_adapter,
                classification_config=cls_cfg,
                enhancement_config=enh_cfg,
                frame_cache=cache,
            )
            row = {
                "pole_id": pid,
                "ground_truth_class": gt,
                "predicted_class": res.predicted_class,
                "confidence": res.classification_confidence,
                "probabilities": res.probabilities,
                "classification_status": res.classification_status,
                "review_required": res.review_required,
                "observations_used": res.observations_used,
            }
            items_for_eval.append(row)
            per_id[pid] = row

        metrics = _compute_metrics_and_selective_risk(items_for_eval)
        metrics["config"] = cls_cfg
        exp_results[exp_name] = metrics
        asset_rows_per_exp[exp_name] = per_id

    # Prediction changes from Experiment A (baseline) to Experiment D & F
    changes_rows: list[dict[str, Any]] = []
    exp_a_map = asset_rows_per_exp["experiment_a_single_original"]
    exp_d_map = asset_rows_per_exp["experiment_d_multi_quality_weighted_original"]
    exp_f_map = asset_rows_per_exp["experiment_f_uncertainty_review_policy"]

    transitions_a_to_d = {"correct_to_incorrect": 0, "incorrect_to_correct": 0, "unchanged_correct": 0, "unchanged_incorrect": 0}
    for pid, ra in exp_a_map.items():
        gt = ra.get("ground_truth_class")
        rd = exp_d_map[pid]
        rf = exp_f_map[pid]
        trans = None
        if gt in CLASSES:
            a_ok = ra.get("predicted_class") == gt
            d_ok = rd.get("predicted_class") == gt
            if a_ok and d_ok:
                trans = "unchanged_correct"
            elif a_ok and not d_ok:
                trans = "correct_to_incorrect"
            elif not a_ok and d_ok:
                trans = "incorrect_to_correct"
            else:
                trans = "unchanged_incorrect"
            transitions_a_to_d[trans] += 1
        changes_rows.append(
            {
                "pole_id": pid,
                "ground_truth_class": gt,
                "exp_a_pred": ra.get("predicted_class"),
                "exp_a_conf": ra.get("confidence"),
                "exp_d_pred": rd.get("predicted_class"),
                "exp_d_conf": rd.get("confidence"),
                "exp_f_pred": rf.get("predicted_class"),
                "exp_f_status": rf.get("classification_status"),
                "exp_f_review_required": rf.get("review_required"),
                "transition_a_to_d": trans,
            }
        )

    img_metrics = _compute_metrics_and_selective_risk(image_level_eval_items)
    total_s = round(max(0.0, time.perf_counter() - t0), 4)

    spec = getattr(classifier_adapter, "spec", None)
    benchmark = {
        "evaluation_scope": evaluation_scope,
        "classification_available": True,
        "dataset_summary": {
            "verified_physical_asset_count": len(records),
            "observation_count": sum(len(r.get("observation_image_paths") or []) for r in records),
            "sample_limit_note": sample_limit_note,
        },
        "model_info": {
            "model_name": getattr(spec, "name", "pole_classifier"),
            "model_version": getattr(spec, "model_version", "unknown"),
        },
        "total_duration_s": total_s,
        "image_level_metrics": img_metrics,
        "physical_asset_experiments": exp_results,
        "transitions_a_to_d": transitions_a_to_d,
        "prediction_changes": changes_rows,
        "evaluation_limitations": [
            "Image-level and physical-asset-level metrics are separated strictly; multiple crops from the same pole are never treated as independent physical assets.",
            "Selective risk acceptance accuracy reflects the evaluated population only; never treat high accuracy on a small subset as overall model accuracy.",
            "Synthetic benchmark runs validate software correctness and must never be reported as field model accuracy.",
        ],
    }

    if output_dir is not None:
        save_classification_benchmark_artifacts(benchmark, output_dir)

    return benchmark


def save_classification_benchmark_artifacts(
    benchmark: dict[str, Any],
    output_dir: Path,
) -> dict[str, str]:
    """Persist Phase 7 benchmark JSON and CSV files matching Section 27 requirements."""
    output_dir.mkdir(parents=True, exist_ok=True)
    bench_json = output_dir / "pole_classification_benchmark.json"
    exp_csv = output_dir / "classification_experiment_summary.csv"
    per_cls_csv = output_dir / "classification_per_class_metrics.csv"
    pred_csv = output_dir / "physical_asset_predictions.csv"
    chg_csv = output_dir / "classification_prediction_changes.csv"
    rev_csv = output_dir / "classification_review_metrics.csv"

    bench_json.write_text(json.dumps(benchmark, indent=2), encoding="utf-8")

    exps = benchmark.get("physical_asset_experiments") or benchmark.get("experiments") or {}
    with exp_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "experiment",
                "available",
                "known_class_count",
                "overall_accuracy",
                "balanced_accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_f1",
                "confusion_11kv_to_33kv",
                "confusion_33kv_to_11kv",
            ],
        )
        w.writeheader()
        for ename, evals in exps.items():
            w.writerow({"experiment": ename, **{k: evals.get(k) for k in w.fieldnames if k != "experiment"}})

    with per_cls_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["experiment", "class_name", "support", "precision", "recall", "f1"])
        w.writeheader()
        for ename, evals in exps.items():
            pc = evals.get("per_class") or {}
            for cname, cvals in pc.items():
                w.writerow({"experiment": ename, "class_name": cname, **cvals})

    with rev_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "experiment",
                "auto_acceptance_rate",
                "manual_review_rate",
                "accepted_accuracy",
                "accepted_error_rate",
                "incorrect_predictions_flagged_for_review",
                "incorrect_predictions_auto_accepted",
                "unsupported_class_flagged_for_review",
            ],
        )
        w.writeheader()
        for ename, evals in exps.items():
            sc = evals.get("selective_classification") or {}
            w.writerow({"experiment": ename, **{k: sc.get(k) for k in w.fieldnames if k != "experiment"}})

    changes = benchmark.get("prediction_changes") or []
    with pred_csv.open("w", encoding="utf-8", newline="") as fp, chg_csv.open("w", encoding="utf-8", newline="") as fc:
        wp = csv.DictWriter(
            fp,
            fieldnames=["pole_id", "ground_truth_class", "exp_a_pred", "exp_a_conf", "exp_d_pred", "exp_d_conf", "exp_f_pred", "exp_f_status", "exp_f_review_required"],
        )
        wc = csv.DictWriter(
            fc,
            fieldnames=["pole_id", "ground_truth_class", "exp_a_pred", "exp_d_pred", "transition_a_to_d"],
        )
        wp.writeheader()
        wc.writeheader()
        for row in changes:
            wp.writerow({k: row.get(k) for k in wp.fieldnames})
            wc.writerow({k: row.get(k) for k in wc.fieldnames})

    return {
        "pole_classification_benchmark_json": str(bench_json),
        "classification_experiment_summary_csv": str(exp_csv),
        "classification_per_class_metrics_csv": str(per_cls_csv),
        "physical_asset_predictions_csv": str(pred_csv),
        "classification_prediction_changes_csv": str(chg_csv),
        "classification_review_metrics_csv": str(rev_csv),
    }
