"""Electrical pole classification engine using hierarchical ConvNeXt-Tiny adapter."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.core.config import settings
from backend.app.engines.models.base import BaseClassifierAdapter, ClassificationPrediction
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.view_selector import SelectedView


@dataclass
class AssetClassificationResult:
    """Structured classification output with confidence, calibration, and review flags."""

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


def classify_physical_pole(
    asset: PhysicalPoleAsset,
    classification_view: SelectedView,
    classifier_adapter: BaseClassifierAdapter,
    top_view: SelectedView | None = None,
    network_type: str | None = None,
    min_confidence: float | None = None,
    low_margin_threshold: float | None = None,
    multi_observation_k: int = 1,
) -> AssetClassificationResult:
    """
    Classify a physical pole from its selected classification view (and optional multi-view aggregation).

    Never overrides genuine model predictions with workspace heuristics; instead flags
    contextual mismatches or low confidence for manual review.
    """
    min_conf = (
        min_confidence
        if min_confidence is not None
        else settings.classification_min_confidence
    )
    min_margin = (
        low_margin_threshold
        if low_margin_threshold is not None
        else settings.classification_low_margin_threshold
    )

    primary_crop = _load_crop_bgr(classification_view.image_path)
    top_crop = _load_crop_bgr(top_view.image_path) if top_view else None

    crops_to_run: list[tuple[np.ndarray, np.ndarray | None]] = []
    if primary_crop is not None:
        crops_to_run.append((primary_crop, top_crop))

    if multi_observation_k > 1:
        ranked_obs = sorted(
            asset.observations,
            key=lambda o: (o.sharpness_score or 0.0, o.detection_confidence),
            reverse=True,
        )
        for obs in ranked_obs:
            if len(crops_to_run) >= multi_observation_k:
                break
            if obs.frame_index == classification_view.frame_index:
                continue
            extra = _load_crop_bgr(obs.crop_path)
            if extra is not None:
                crops_to_run.append((extra, top_crop))

    if not crops_to_run:
        return AssetClassificationResult(
            asset_id=asset.asset_id,
            predicted_class=None,
            classification_confidence=None,
            probabilities={},
            model_name=classifier_adapter.spec.name,
            model_version=classifier_adapter.spec.model_version,
            used_top_region=False,
            observations_used=0,
            network_type_context=network_type,
            contextual_mismatch=False,
            review_required=True,
            review_reason="Classification crop image unavailable on disk.",
        )

    preds: list[ClassificationPrediction] = [
        classifier_adapter.classify(full_img, t_img)
        for full_img, t_img in crops_to_run
    ]

    if len(preds) == 1:
        final_pred = preds[0]
        probs = dict(final_pred.probabilities)
        pred_class = final_pred.predicted_class
        conf = final_pred.confidence
        used_top = final_pred.used_top_region
        raw_heads = final_pred.raw_head_outputs
    else:
        keys = list(preds[0].probabilities.keys())
        probs = {
            k: round(sum(p.probabilities[k] for p in preds) / len(preds), 6)
            for k in keys
        }
        pred_class = max(probs, key=lambda k: probs[k])
        conf = probs[pred_class]
        used_top = any(p.used_top_region for p in preds)
        raw_heads = {"aggregated_predictions": len(preds)}

    sorted_probs = sorted(probs.values(), reverse=True)
    margin = (sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) >= 2 else 1.0

    review_reasons: list[str] = []
    if conf < min_conf:
        review_reasons.append(
            f"Classification confidence {conf:.3f} below threshold {min_conf:.3f}."
        )
    if margin < min_margin:
        review_reasons.append(
            f"Low top-2 class probability margin ({margin:.3f} < {min_margin:.3f})."
        )
    if classification_view.requires_review:
        review_reasons.append(
            classification_view.review_reason or "Low classification-view crop quality."
        )

    mismatch, mismatch_reason = _check_network_context_mismatch(pred_class, network_type)
    if mismatch and mismatch_reason:
        review_reasons.append(mismatch_reason)

    return AssetClassificationResult(
        asset_id=asset.asset_id,
        predicted_class=pred_class,
        classification_confidence=round(conf, 5),
        probabilities={k: round(v, 5) for k, v in probs.items()},
        model_name=preds[0].model_name,
        model_version=preds[0].model_version,
        used_top_region=used_top,
        observations_used=len(preds),
        network_type_context=network_type,
        contextual_mismatch=mismatch,
        review_required=bool(review_reasons),
        review_reason="; ".join(review_reasons) if review_reasons else None,
        raw_head_outputs=raw_heads,
    )
