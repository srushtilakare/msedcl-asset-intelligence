"""Configuration and profile resolution for Phase 7 pole classification."""

from __future__ import annotations

from typing import Any

from backend.app.core.config import settings


CLASSIFICATION_PROFILES = ("baseline", "fast", "balanced", "accuracy_priority")
FUSION_METHODS = ("primary_only", "uniform_average", "quality_weighted", "robust_consensus")


def resolve_classification_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Resolve backward-compatible Phase 7 multi-observation classification parameters.

    `baseline` preserves existing single-observation behavior as conservative default.
    Threshold defaults for multi-observation profiles are experimental initial values
    and should be tuned only on held-out calibration/validation splits.
    """
    cfg = dict(config or {})

    raw_profile = (
        cfg.get("classification_profile")
        if cfg.get("classification_profile") is not None
        else cfg.get("profile")
    )
    if raw_profile is None:
        raw_profile = settings.classification_profile
    profile = str(raw_profile or "baseline").strip().lower()
    if profile not in CLASSIFICATION_PROFILES:
        profile = "baseline"

    raw_multi = (
        cfg.get("multi_observation_classification_enabled")
        if cfg.get("multi_observation_classification_enabled") is not None
        else cfg.get("multi_observation_enabled")
    )
    if raw_multi is None:
        multi_enabled = bool(settings.multi_observation_classification_enabled) or (profile != "baseline")
    else:
        multi_enabled = bool(raw_multi)

    if not multi_enabled or profile == "baseline":
        multi_enabled = False
        profile = "baseline"
    elif profile == "baseline":
        profile = "balanced"

    profile_max_obs = {
        "baseline": 1,
        "fast": 2,
        "balanced": 3,
        "accuracy_priority": 5,
    }[profile]

    raw_max_obs = (
        cfg.get("classification_max_observations")
        if cfg.get("classification_max_observations") is not None
        else cfg.get("max_observations")
    )
    if raw_max_obs is not None:
        max_obs = max(1, min(10, int(raw_max_obs)))
    elif multi_enabled:
        max_obs = profile_max_obs
    else:
        max_obs = 1

    raw_max_calls = cfg.get("classification_max_calls_per_asset")
    max_calls = max(
        max_obs,
        int(raw_max_calls if raw_max_calls is not None else settings.classification_max_calls_per_asset),
    )

    raw_fusion = (
        cfg.get("classification_fusion_method")
        if cfg.get("classification_fusion_method") is not None
        else cfg.get("fusion_method")
    )
    if not multi_enabled:
        fusion_method = "primary_only"
    else:
        fusion_method = str(
            raw_fusion if raw_fusion is not None else settings.classification_fusion_method
        ).strip().lower()
        if fusion_method not in FUSION_METHODS:
            fusion_method = "quality_weighted"

    # Baseline keeps settings.classification_min_confidence (0.60); multi-obs experimental default 0.75 unless explicitly passed
    raw_min_conf = (
        cfg.get("classification_confidence_threshold")
        if cfg.get("classification_confidence_threshold") is not None
        else cfg.get("classification_min_confidence")
    )
    if raw_min_conf is not None:
        min_conf = float(raw_min_conf)
    elif multi_enabled:
        min_conf = float(settings.classification_experimental_min_confidence)
    else:
        min_conf = float(settings.classification_min_confidence)

    raw_margin = cfg.get("classification_low_margin_threshold")
    low_margin = float(
        raw_margin if raw_margin is not None else settings.classification_low_margin_threshold
    )

    return {
        "profile": profile,
        "multi_observation_enabled": multi_enabled,
        "max_observations": max_obs,
        "max_calls_per_asset": max_calls,
        "fusion_method": fusion_method,
        "min_confidence": max(0.0, min(1.0, min_conf)),
        "low_margin_threshold": max(0.0, min(1.0, low_margin)),
        "min_weighted_agreement": max(
            0.0,
            min(
                1.0,
                float(
                    cfg.get("classification_min_weighted_agreement")
                    if cfg.get("classification_min_weighted_agreement") is not None
                    else settings.classification_min_weighted_agreement
                ),
            ),
        ),
        "max_entropy_threshold": max(
            0.1,
            min(
                1.0,
                float(
                    cfg.get("classification_max_entropy_threshold")
                    if cfg.get("classification_max_entropy_threshold") is not None
                    else settings.classification_max_entropy_threshold
                ),
            ),
        ),
        "min_observation_quality": float(
            cfg.get("classification_min_observation_quality")
            if cfg.get("classification_min_observation_quality") is not None
            else settings.classification_min_observation_quality
        ),
        "min_temporal_separation_ms": float(
            cfg.get("classification_min_temporal_separation_ms")
            if cfg.get("classification_min_temporal_separation_ms") is not None
            else settings.classification_min_temporal_separation_ms
        ),
        "min_frame_separation": int(
            cfg.get("classification_min_frame_separation")
            if cfg.get("classification_min_frame_separation") is not None
            else settings.classification_min_frame_separation
        ),
        "similarity_max_corr": float(
            cfg.get("classification_similarity_max_corr")
            if cfg.get("classification_similarity_max_corr") is not None
            else settings.classification_similarity_max_corr
        ),
        "calibration_path": (
            str(cfg["classification_calibration_path"])
            if cfg.get("classification_calibration_path")
            else (str(settings.classification_calibration_path) if settings.classification_calibration_path else None)
        ),
        "enable_external_calibration": bool(cfg.get("enable_external_calibration", False)),
        "calibration_status": "experimental_initial_defaults",
    }
