"""Phase 7: Multi-observation electrical pole classification, uncertainty assessment, and provenance."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from backend.app.core.config import settings
from backend.app.engines.classification.calibration import (
    CLASSES,
    apply_temperature_to_probabilities,
    load_external_calibration,
)
from backend.app.engines.classification.classification_config import resolve_classification_config
from backend.app.engines.classification.multi_observation_selector import (
    select_diverse_classification_observations,
)
from backend.app.engines.models.base import BaseClassifierAdapter, ClassificationPrediction
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.full_view_selector import BoundedFrameCache
from backend.app.engines.tracking.view_selector import SelectedView


SUPPORTED_CLASSES = CLASSES


@dataclass
class AssetClassificationResult:
    """Structured classification output with confidence, calibration, uncertainty, and review flags."""

    asset_id: str
    predicted_class: str | None
    classification_confidence: float | None
    probabilities: dict[str, float]
    model_name: str
    model_version: str
    used_top_region: bool
    observations_used: int
    network_type_context: str | None
    contextual_mismatch: bool
    review_required: bool
    review_reason: str | None
    raw_head_outputs: dict[str, Any] = field(default_factory=dict)
    classification_status: str = "accepted_prediction"
    second_best_class: str | None = None
    top2_margin: float | None = None
    entropy: float | None = None
    observation_agreement: float | None = None
    fusion_method: str = "primary_only"
    calibration_status: str = "unavailable_or_uncalibrated"
    unsupported_class_suspected: bool = False
    review_reasons: list[str] = field(default_factory=list)
    candidate_predictions: list[dict[str, Any]] = field(default_factory=list)
    hierarchical_diagnostics: dict[str, Any] = field(default_factory=dict)
    inference_duration_s: float = 0.0
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_crop_bgr(image_path: str | None) -> np.ndarray | None:
    if not image_path:
        return None
    p = Path(image_path)
    if not p.exists():
        return None
    img = cv2.imread(str(p))
    if img is None or img.size == 0:
        return None
    return img


def _check_network_context_mismatch(
    predicted_class: str,
    network_type: str | None,
) -> tuple[bool, str | None]:
    """Check HT/LT workspace context without overriding the actual model prediction."""
    if not network_type:
        return False, None
    net = network_type.upper()
    if net == "HT" and predicted_class == "lt_pole":
        return (
            True,
            "Model predicted 'lt_pole' inside an HT workspace; requires human verification.",
        )
    if net == "LT" and predicted_class in {"11kv_pole", "33kv_pole"}:
        return (
            True,
            f"Model predicted '{predicted_class}' inside an LT workspace; requires human verification.",
        )
    return False, None


def validate_and_normalize_prediction(
    pred: ClassificationPrediction,
    *,
    expected_classes: tuple[str, ...] = SUPPORTED_CLASSES,
) -> tuple[dict[str, float] | None, str | None]:
    """Verify valid probability keys, finite non-negative range, and sum-to-one normalization."""
    if pred is None or not isinstance(pred.probabilities, dict) or not pred.probabilities:
        return None, "missing_or_empty_probability_dict"

    expected_set = set(expected_classes)
    for k in pred.probabilities:
        if k not in expected_set:
            return None, f"unexpected_class_probability:{k}"

    cleaned: dict[str, float] = {}
    for cls_name in expected_classes:
        val = pred.probabilities.get(cls_name, 0.0)
        if val is None or isinstance(val, bool):
            return None, f"missing_class_probability:{cls_name}"
        try:
            f = float(val)
        except (TypeError, ValueError):
            return None, f"non_numeric_probability:{cls_name}"
        if not math.isfinite(f) or f < -1e-6 or f > 1.0001:
            return None, f"out_of_range_probability:{cls_name}={f}"
        cleaned[cls_name] = max(0.0, f)

    total = sum(cleaned.values())
    if not math.isfinite(total) or total <= 1e-6:
        return None, "zero_or_non_finite_probability_sum"

    normalized = {k: float(v / total) for k, v in cleaned.items()}
    return normalized, None


def _normalized_entropy(probs: dict[str, float]) -> float:
    k = max(2, len(probs))
    ent = 0.0
    for p in probs.values():
        fp = float(p)
        if fp > 1e-12:
            ent -= fp * math.log(fp)
    return max(0.0, min(1.0, ent / math.log(float(k))))


def _assess_hierarchical_diagnostics(
    obs_records: list[dict[str, Any]],
    fused_probs: dict[str, float],
) -> dict[str, Any]:
    """
    Inspect parent group (`ht`, `dtc`, `lt_pole`) and conditional HT voltage (`11kv_pole`, `33kv_pole`)
    head outputs ONLY when genuinely exposed by the classifier without fabricating unavailable heads.
    """
    parent_preds: list[str] = []
    child_preds: list[str] = []
    ambiguous_parent = False
    ambiguous_child = False
    has_heads = False

    for rec in obs_records:
        raw = rec.get("raw_head_outputs") or {}
        gp = raw.get("group_probs")
        vp = raw.get("voltage_probs")
        if isinstance(gp, dict) and gp:
            has_heads = True
            sorted_gp = sorted(gp.items(), key=lambda x: float(x[1]), reverse=True)
            parent_preds.append(str(sorted_gp[0][0]))
            if len(sorted_gp) >= 2 and (float(sorted_gp[0][1]) - float(sorted_gp[1][1])) < 0.15:
                ambiguous_parent = True
            p_ht = float(gp.get("ht", 0.0))
        else:
            p_ht = float(fused_probs.get("11kv_pole", 0.0)) + float(fused_probs.get("33kv_pole", 0.0))

        if isinstance(vp, dict) and vp:
            has_heads = True
            sorted_vp = sorted(vp.items(), key=lambda x: float(x[1]), reverse=True)
            if p_ht >= 0.25:
                child_preds.append(str(sorted_vp[0][0]))
                if len(sorted_vp) >= 2 and abs(float(sorted_vp[0][1]) - float(sorted_vp[1][1])) < 0.15:
                    ambiguous_child = True

    if not has_heads:
        return {"hierarchical_heads_available": False}

    parent_unique = set(parent_preds)
    child_unique = set(child_preds)
    parent_agree = (len(parent_unique) == 1) if parent_preds else True
    child_agree = (len(child_unique) <= 1) if child_preds else True

    return {
        "hierarchical_heads_available": True,
        "parent_group_agreement": parent_agree,
        "parent_groups_seen": sorted(parent_unique),
        "child_voltage_agreement": child_agree,
        "child_voltages_seen": sorted(child_unique),
        "ambiguous_parent_decision": ambiguous_parent or not parent_agree,
        "ambiguous_child_decision": ambiguous_child or not child_agree,
        "conflicting_hierarchical_evidence": (not parent_agree) or (not child_agree),
    }


def fuse_observation_probabilities(
    obs_predictions: list[dict[str, Any]],
    *,
    fusion_method: str = "quality_weighted",
) -> dict[str, Any]:
    """
    Fuse valid normalized 4-class distributions across selected asset observations.

    Supports `primary_only`, `uniform_average`, `quality_weighted`, and `robust_consensus`.
    Never assigns positive weight to failed predictions and never uses softmax confidence alone
    as the weighting criterion.
    """
    n = len(obs_predictions)
    if n == 0:
        return {"probabilities": {}, "weights": [], "observation_agreement": 0.0}

    if fusion_method == "primary_only" or n == 1:
        weights = [1.0] + [0.0] * (n - 1)
    elif fusion_method == "uniform_average":
        weights = [1.0 / n] * n
    else:
        # quality_weighted or robust_consensus: strictly quality/completeness/diversity weighted
        raw_w = [max(1e-4, float(r.get("raw_weight") or 0.1)) for r in obs_predictions]
        sum_w = sum(raw_w)
        weights = [w / sum_w for w in raw_w]

    fused: dict[str, float] = {cls_name: 0.0 for cls_name in SUPPORTED_CLASSES}
    for rec, w in zip(obs_predictions, weights):
        if w <= 0.0:
            continue
        probs = rec["probabilities"]
        for cls_name in SUPPORTED_CLASSES:
            fused[cls_name] += w * float(probs.get(cls_name, 0.0))

    total = sum(fused.values())
    if total > 0.0 and math.isfinite(total):
        fused = {k: float(v / total) for k, v in fused.items()}

    pred_class = max(SUPPORTED_CLASSES, key=lambda k: fused[k])
    weighted_agreement = sum(
        w for rec, w in zip(obs_predictions, weights) if rec.get("predicted_class") == pred_class
    )
    distinct_preds = {rec.get("predicted_class") for rec, w in zip(obs_predictions, weights) if w > 0.0}

    return {
        "probabilities": fused,
        "weights": [round(w, 4) for w in weights],
        "observation_agreement": round(weighted_agreement, 4),
        "disagreement_present": len(distinct_preds) > 1,
        "distinct_predicted_classes": sorted(c for c in distinct_preds if c is not None),
    }


def classify_physical_pole(
    asset: PhysicalPoleAsset,
    classification_view: SelectedView,
    classifier_adapter: BaseClassifierAdapter,
    top_view: SelectedView | None = None,
    network_type: str | None = None,
    min_confidence: float | None = None,
    low_margin_threshold: float | None = None,
    multi_observation_k: int = 1,
    *,
    classification_config: dict[str, Any] | None = None,
    enhancement_config: dict[str, Any] | None = None,
    frame_cache: BoundedFrameCache | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> AssetClassificationResult:
    """
    Classify a physical pole using its selected full-pole image and optional diverse
    eligible multi-observation probability fusion, preserving provenance and uncertainty.
    """
    t0 = time.perf_counter()

    cfg_input = dict(classification_config or {})
    if min_confidence is not None and "classification_confidence_threshold" not in cfg_input:
        cfg_input["classification_confidence_threshold"] = min_confidence
    if low_margin_threshold is not None and "classification_low_margin_threshold" not in cfg_input:
        cfg_input["classification_low_margin_threshold"] = low_margin_threshold
    if multi_observation_k > 1 and "multi_observation_classification_enabled" not in cfg_input:
        cfg_input["multi_observation_classification_enabled"] = True
        cfg_input["classification_max_observations"] = multi_observation_k
        if "classification_profile" not in cfg_input:
            cfg_input["classification_profile"] = "balanced"

    cls_cfg = resolve_classification_config(cfg_input)
    eff_min_conf = float(cls_cfg["min_confidence"])
    eff_min_margin = float(cls_cfg["low_margin_threshold"])

    # Determine calibration configuration without ever applying duplicate calibration
    spec = getattr(classifier_adapter, "spec", None)
    spec_cal = getattr(spec, "calibration", None)
    already_calibrated = bool(
        spec_cal is not None and getattr(spec_cal, "enabled", False) and abs(float(getattr(spec_cal, "temperature", 1.0)) - 1.0) > 1e-5
    )
    ext_cal = None
    if already_calibrated:
        calibration_status = "checkpoint_or_spec_calibrated"
    elif cls_cfg["enable_external_calibration"] and cls_cfg["calibration_path"]:
        ext_cal = load_external_calibration(
            cls_cfg["calibration_path"],
            expected_model_name=getattr(spec, "name", None),
        )
        calibration_status = (
            "external_temperature_calibrated" if ext_cal is not None else "unavailable_or_uncalibrated"
        )
    else:
        calibration_status = "unavailable_or_uncalibrated"

    # Candidate selection (reusing Phase 5A/6 bounded diversity checks cleanly)
    cand_bundle = select_diverse_classification_observations(
        asset=asset,
        classification_view=classification_view,
        cls_cfg=cls_cfg,
        enh_cfg=enhancement_config,
        frame_cache=frame_cache,
    )
    selected_cands = cand_bundle["selected"]
    rejected_cands = cand_bundle["rejected"]

    model_name = getattr(spec, "name", "pole_classifier")
    model_version = getattr(spec, "model_version", "unknown")

    if not selected_cands:
        t_tot = max(0.0, time.perf_counter() - t0)
        return AssetClassificationResult(
            asset_id=asset.asset_id,
            predicted_class=None,
            classification_confidence=None,
            probabilities={},
            model_name=model_name,
            model_version=model_version,
            used_top_region=False,
            observations_used=0,
            network_type_context=network_type,
            contextual_mismatch=False,
            review_required=True,
            review_reason="Classification crop image unavailable on disk.",
            classification_status="insufficient_image_quality",
            fusion_method=cls_cfg["fusion_method"],
            calibration_status=calibration_status,
            review_reasons=["Classification crop image unavailable on disk."],
            inference_duration_s=round(t_tot, 5),
            provenance={"rejected_candidates": rejected_cands, "effective_config": cls_cfg},
        )

    top_crop = _load_crop_bgr(top_view.image_path) if top_view else None
    max_calls = min(int(cls_cfg["max_calls_per_asset"]), len(selected_cands))

    valid_obs_preds: list[dict[str, Any]] = []
    failed_obs_preds: list[dict[str, Any]] = []
    t_inf_total = 0.0

    for entry in selected_cands[:max_calls]:
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Classification cancelled during multi-observation inference.")

        t_obs0 = time.perf_counter()
        try:
            raw_pred: ClassificationPrediction = classifier_adapter.classify(
                entry["classifier_input_bgr"],
                top_crop,
            )
            dt_obs = max(0.0, time.perf_counter() - t_obs0)
            t_inf_total += dt_obs

            norm_probs, err = validate_and_normalize_prediction(raw_pred)
            if err is not None or norm_probs is None:
                failed_obs_preds.append(
                    {
                        "frame_index": entry["frame_index"],
                        "source_video": entry["source_video"],
                        "error": err or "invalid_model_output",
                    }
                )
                continue

            final_obs_probs = (
                apply_temperature_to_probabilities(norm_probs, float(ext_cal["temperature"]))
                if ext_cal is not None
                else norm_probs
            )
            obs_pred_label = max(SUPPORTED_CLASSES, key=lambda k: final_obs_probs[k])
            obs_conf = final_obs_probs[obs_pred_label]

            valid_obs_preds.append(
                {
                    "role": entry["role"],
                    "frame_index": entry["frame_index"],
                    "source_frame_index": entry["source_frame_index"],
                    "source_video": entry["source_video"],
                    "source_clip_index": entry["source_clip_index"],
                    "playback_timestamp": entry["playback_timestamp"],
                    "original_recording_timestamp": entry["original_recording_timestamp"],
                    "image_path": entry["image_path"],
                    "image_variant": entry["image_variant"],
                    "quality_score": entry["quality_score"],
                    "diversity_score": entry["diversity_score"],
                    "degradation_categories": entry["degradation_categories"],
                    "raw_weight": entry["raw_weight"],
                    "predicted_class": obs_pred_label,
                    "confidence": round(obs_conf, 5),
                    "probabilities": {k: round(v, 5) for k, v in final_obs_probs.items()},
                    "used_top_region": bool(raw_pred.used_top_region),
                    "raw_head_outputs": dict(raw_pred.raw_head_outputs or {}),
                    "inference_duration_s": round(dt_obs, 5),
                    "model_name": raw_pred.model_name,
                    "model_version": raw_pred.model_version,
                }
            )
        except Exception as exc:
            failed_obs_preds.append(
                {
                    "frame_index": entry["frame_index"],
                    "source_video": entry["source_video"],
                    "error": str(exc),
                }
            )

    if not valid_obs_preds:
        t_tot = max(0.0, time.perf_counter() - t0)
        return AssetClassificationResult(
            asset_id=asset.asset_id,
            predicted_class=None,
            classification_confidence=None,
            probabilities={},
            model_name=model_name,
            model_version=model_version,
            used_top_region=False,
            observations_used=0,
            network_type_context=network_type,
            contextual_mismatch=False,
            review_required=True,
            review_reason="All classification inference attempts failed or returned invalid outputs.",
            classification_status="classification_failed",
            fusion_method=cls_cfg["fusion_method"],
            calibration_status=calibration_status,
            review_reasons=["classification_failed"],
            candidate_predictions=failed_obs_preds,
            inference_duration_s=round(t_tot, 5),
            provenance={"rejected_candidates": rejected_cands, "effective_config": cls_cfg},
        )

    eff_fusion = "primary_only" if len(valid_obs_preds) == 1 else cls_cfg["fusion_method"]
    fused_res = fuse_observation_probabilities(valid_obs_preds, fusion_method=eff_fusion)
    probs = fused_res["probabilities"]
    weights = fused_res["weights"]
    obs_agreement = float(fused_res["observation_agreement"])

    for rec, w in zip(valid_obs_preds, weights):
        rec["fusion_weight"] = w

    ranked_classes = sorted(SUPPORTED_CLASSES, key=lambda c: probs[c], reverse=True)
    pred_class = ranked_classes[0]
    second_class = ranked_classes[1] if len(ranked_classes) >= 2 else None
    conf = float(probs[pred_class])
    second_prob = float(probs[second_class]) if second_class is not None else 0.0
    margin = conf - second_prob
    entropy = _normalized_entropy(probs)
    used_top = any(p["used_top_region"] for p in valid_obs_preds)

    hier_diag = _assess_hierarchical_diagnostics(valid_obs_preds, probs)

    # Evaluate uncertainty & acceptance/review criteria (never overriding model predictions)
    review_reasons: list[str] = []
    if conf < eff_min_conf:
        review_reasons.append(
            f"Classification confidence {conf:.3f} below threshold {eff_min_conf:.3f}."
        )
    if margin < eff_min_margin:
        review_reasons.append(
            f"Low top-2 class probability margin ({margin:.3f} < {eff_min_margin:.3f})."
        )
    if len(valid_obs_preds) > 1 and obs_agreement < float(cls_cfg["min_weighted_agreement"]):
        review_reasons.append(
            f"Observation prediction disagreement (weighted agreement {obs_agreement:.3f} < {cls_cfg['min_weighted_agreement']:.2f})."
        )
    if entropy > float(cls_cfg["max_entropy_threshold"]):
        review_reasons.append(
            f"High predictive entropy ({entropy:.3f} > {cls_cfg['max_entropy_threshold']:.2f})."
        )
    if hier_diag.get("conflicting_hierarchical_evidence"):
        review_reasons.append("Conflicting parent/child hierarchical probabilities across observations.")
    if classification_view.requires_review:
        review_reasons.append(
            classification_view.review_reason or "Low classification-view crop quality."
        )

    mismatch, mismatch_reason = _check_network_context_mismatch(pred_class, network_type)
    if mismatch and mismatch_reason:
        review_reasons.append(mismatch_reason)

    # Conservative unsupported-structure uncertainty flag (NEVER fabricates an HT-LT prediction!)
    p_ht = probs.get("11kv_pole", 0.0) + probs.get("33kv_pole", 0.0)
    p_lt = probs.get("lt_pole", 0.0)
    unsupported_suspected = bool(
        (p_ht >= 0.25 and p_lt >= 0.25 and entropy >= 0.72)
        or (mismatch and conf < 0.70 and entropy >= 0.70)
    )
    if unsupported_suspected:
        review_reasons.append(
            "Uncertainty spread between HT and LT features; possible composite/unsupported structure for manual verification."
        )

    # Determine status hierarchy cleanly
    if unsupported_suspected:
        cls_status = "unsupported_class_suspected"
    elif len(valid_obs_preds) > 1 and obs_agreement < float(cls_cfg["min_weighted_agreement"]):
        cls_status = "observation_disagreement"
    elif classification_view.requires_review and conf < eff_min_conf:
        cls_status = "insufficient_image_quality"
    elif conf < eff_min_conf:
        cls_status = "low_confidence"
    elif margin < eff_min_margin:
        cls_status = "low_probability_margin"
    elif entropy > float(cls_cfg["max_entropy_threshold"]):
        cls_status = "high_prediction_entropy"
    elif review_reasons:
        cls_status = "requires_classification_review"
    else:
        cls_status = "accepted_prediction"

    raw_heads_summary = (
        dict(valid_obs_preds[0]["raw_head_outputs"])
        if len(valid_obs_preds) == 1
        else {
            "aggregated_predictions": len(valid_obs_preds),
            "fusion_method": eff_fusion,
            "hierarchical_diagnostics": hier_diag,
        }
    )

    t_tot = max(0.0, time.perf_counter() - t0)
    return AssetClassificationResult(
        asset_id=asset.asset_id,
        predicted_class=pred_class,
        classification_confidence=round(conf, 5),
        probabilities={k: round(v, 5) for k, v in probs.items()},
        model_name=valid_obs_preds[0]["model_name"],
        model_version=valid_obs_preds[0]["model_version"],
        used_top_region=used_top,
        observations_used=len(valid_obs_preds),
        network_type_context=network_type,
        contextual_mismatch=mismatch,
        review_required=bool(review_reasons),
        review_reason="; ".join(dict.fromkeys(review_reasons)) if review_reasons else None,
        raw_head_outputs=raw_heads_summary,
        classification_status=cls_status,
        second_best_class=second_class,
        top2_margin=round(margin, 5),
        entropy=round(entropy, 5),
        observation_agreement=obs_agreement,
        fusion_method=eff_fusion,
        calibration_status=calibration_status,
        unsupported_class_suspected=unsupported_suspected,
        review_reasons=list(dict.fromkeys(review_reasons)),
        candidate_predictions=[
            {k: v for k, v in rec.items() if k not in {"original_bgr", "classifier_input_bgr", "raw_head_outputs"}}
            for rec in valid_obs_preds
        ],
        hierarchical_diagnostics=hier_diag,
        inference_duration_s=round(t_tot, 5),
        provenance={
            "physical_asset_id": asset.asset_id,
            "internal_asset_id": asset.internal_asset_id,
            "supporting_track_ids": list(asset.supporting_track_ids),
            "primary_frame_index": classification_view.frame_index,
            "candidates_checked": cand_bundle["total_candidates_checked"],
            "selected_observations_count": len(selected_cands),
            "failed_predictions": failed_obs_preds,
            "rejected_candidates": rejected_cands,
            "model_inference_duration_s": round(t_inf_total, 5),
            "effective_config": cls_cfg,
            "unsupported_class_note": (
                "Uncertainty checks are not a validated OOD detector; HT-LT composite is never fabricated by model output."
            ),
        },
    )
