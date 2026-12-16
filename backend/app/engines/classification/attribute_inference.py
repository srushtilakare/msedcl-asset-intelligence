"""Extensible optional asset attribute inference stage."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2

from backend.app.engines.models.base import AttributePredictionResult, BaseAttributeAdapter
from backend.app.engines.models.config_loader import ModelSpec
from backend.app.engines.tracking.view_selector import SelectedView

logger = logging.getLogger(__name__)


def normalize_pole_material_value(value: str | None) -> tuple[str | None, str | None]:
    """
    Validate and normalize optional pole material classes (`psc`/`rsj`).

    Preserves lowercase trained `configs/models.yaml` contract (`psc`, `rsj`) alongside
    uppercase display value (`PSC`, `RSJ`), while blocking malformed typos like `PSJ`.
    """
    if value is None:
        return None, None
    cleaned = str(value).strip().lower()
    if cleaned in {"psc", "rsj"}:
        return cleaned, cleaned.upper()
    return None, None


def infer_optional_attributes(
    classification_view: SelectedView,
    available_adapters: list[BaseAttributeAdapter],
    configured_attribute_specs: list[ModelSpec] | None = None,
) -> list[AttributePredictionResult]:
    """
    Run any available optional attribute models and explicitly record unavailable ones.

    Never fails or blocks core pipeline execution when optional attribute models are absent.
    """
    results: list[AttributePredictionResult] = []
    handled_names: set[str] = set()

    crop_bgr = None
    if classification_view.image_path and Path(classification_view.image_path).exists():
        crop_bgr = cv2.imread(classification_view.image_path)

    for adapter in available_adapters:
        handled_names.add(adapter.spec.name)
        attr_name = adapter.spec.attribute_name or adapter.spec.name
        if crop_bgr is None or crop_bgr.size == 0:
            results.append(
                AttributePredictionResult(
                    attribute_name=attr_name,
                    predicted_value=None,
                    confidence=None,
                    model_name=adapter.spec.name,
                    model_version=adapter.spec.model_version,
                    availability_status="unavailable",
                    details="Classification view image crop unavailable.",
                )
            )
            continue

        try:
            pred = adapter.predict_attribute(crop_bgr)
            if attr_name == "pole_material" and pred.predicted_value is not None:
                norm_val, display_val = normalize_pole_material_value(pred.predicted_value)
                if norm_val is None:
                    results.append(
                        AttributePredictionResult(
                            attribute_name=attr_name,
                            predicted_value=None,
                            confidence=None,
                            model_name=adapter.spec.name,
                            model_version=adapter.spec.model_version,
                            availability_status="failed",
                            details=f"Invalid or unsupported pole_material value: {pred.predicted_value!r}",
                        )
                    )
                    continue
                if pred.confidence is not None and float(pred.confidence) < float(adapter.spec.confidence_threshold):
                    results.append(
                        AttributePredictionResult(
                            attribute_name=attr_name,
                            predicted_value=None,
                            confidence=float(pred.confidence),
                            model_name=adapter.spec.name,
                            model_version=adapter.spec.model_version,
                            availability_status="uncertain",
                            details=(
                                f"Uncertain pole_material prediction ({float(pred.confidence):.3f} < "
                                f"{float(adapter.spec.confidence_threshold):.2f}); left blank for VLM/manual review."
                            ),
                            mapping_verified=bool(getattr(pred, "mapping_verified", True)),
                        )
                    )
                    continue
                pred.predicted_value = norm_val
                if not getattr(pred, "mapping_verified", True):
                    pred.details = f"display_label={display_val}; unverified_class_mapping"
                elif not pred.details:
                    pred.details = f"display_label={display_val}"
            results.append(pred)
        except Exception as exc:
            logger.warning("Optional attribute inference '%s' failed: %s", adapter.spec.name, exc)
            results.append(
                AttributePredictionResult(
                    attribute_name=attr_name,
                    predicted_value=None,
                    confidence=None,
                    model_name=adapter.spec.name,
                    model_version=adapter.spec.model_version,
                    availability_status="failed",
                    details=str(exc),
                )
            )

    for spec in configured_attribute_specs or []:
        if spec.name in handled_names:
            continue
        results.append(
            AttributePredictionResult(
                attribute_name=spec.attribute_name or spec.name,
                predicted_value=None,
                confidence=None,
                model_name=spec.name,
                model_version=spec.model_version,
                availability_status="unavailable",
                details=f"Optional model weights not available at {spec.weights_path}.",
            )
        )

    return results
