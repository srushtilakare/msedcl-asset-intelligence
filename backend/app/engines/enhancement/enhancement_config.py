"""Configuration and profile resolution for Phase 6 adaptive image enhancement."""

from __future__ import annotations

from typing import Any

from backend.app.core.config import settings


ENHANCEMENT_PROFILES = ("disabled", "fast", "balanced", "quality_priority")
CLASSIFICATION_INPUT_POLICIES = (
    "original_only",
    "enhanced_if_accepted",
    "benchmark_original_and_enhanced",
)


def resolve_enhancement_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Resolve backward-compatible Phase 6 enhancement parameters and profile defaults.

    All thresholds and strength values are experimental initial defaults pending
    field validation on labeled DJI drone survey pole crops.
    """
    cfg = dict(config or {})

    raw_profile = (
        cfg.get("image_enhancement_profile")
        if cfg.get("image_enhancement_profile") is not None
        else cfg.get("profile")
    )
    if raw_profile is None:
        raw_profile = settings.image_enhancement_profile
    profile = str(raw_profile or "disabled").strip().lower()
    if profile not in ENHANCEMENT_PROFILES:
        profile = "disabled"

    raw_enabled = (
        cfg.get("image_enhancement_enabled")
        if cfg.get("image_enhancement_enabled") is not None
        else cfg.get("enabled")
    )
    if raw_enabled is None:
        enabled = bool(settings.image_enhancement_enabled) or (profile != "disabled")
    else:
        enabled = bool(raw_enabled)

    if not enabled or profile == "disabled":
        enabled = False
        profile = "disabled"
    elif profile == "disabled":
        profile = "balanced"

    raw_policy = cfg.get("classification_input_policy")
    if raw_policy is None:
        raw_policy = settings.classification_input_policy
    policy = str(raw_policy or "original_only").strip().lower()
    if policy not in CLASSIFICATION_INPUT_POLICIES:
        policy = "original_only"

    raw_max_ops = (
        cfg.get("image_enhancement_max_operations")
        if cfg.get("image_enhancement_max_operations") is not None
        else cfg.get("max_operations")
    )
    default_max_ops = int(
        raw_max_ops if raw_max_ops is not None else settings.image_enhancement_max_operations
    )
    if profile == "fast":
        eff_max_ops = min(2, max(1, default_max_ops))
        allow_denoising = False
        denoise_method = "none"
        evaluate_alternatives = False
    elif profile == "quality_priority":
        eff_max_ops = max(default_max_ops, 4)
        allow_denoising = True
        denoise_method = "nlmeans_light"
        evaluate_alternatives = True
    elif profile == "balanced":
        eff_max_ops = max(1, default_max_ops)
        allow_denoising = True
        denoise_method = "bilateral"
        evaluate_alternatives = True
    else:
        eff_max_ops = 0
        allow_denoising = False
        denoise_method = "none"
        evaluate_alternatives = False

    retain_artifacts = bool(
        cfg.get("image_enhancement_retain_artifacts")
        if cfg.get("image_enhancement_retain_artifacts") is not None
        else settings.image_enhancement_retain_artifacts
    )

    return {
        "enabled": enabled,
        "profile": profile,
        "classification_input_policy": policy,
        "retain_artifacts": retain_artifacts,
        "max_operations": eff_max_ops,
        "allow_denoising": allow_denoising,
        "denoise_method": denoise_method,
        "evaluate_alternatives": evaluate_alternatives,
        "mild_blur_laplacian": float(
            cfg.get("mild_blur_laplacian", settings.image_enhancement_mild_blur_laplacian)
        ),
        "severe_blur_laplacian": float(
            cfg.get("severe_blur_laplacian", settings.image_enhancement_severe_blur_laplacian)
        ),
        "min_source_width": int(
            cfg.get("min_source_width", settings.image_enhancement_min_source_width)
        ),
        "min_source_height": int(
            cfg.get("min_source_height", settings.image_enhancement_min_source_height)
        ),
        "low_contrast_span": float(
            cfg.get("low_contrast_span", settings.image_enhancement_low_contrast_span)
        ),
        "underexposed_luma": float(
            cfg.get("underexposed_luma", settings.image_enhancement_underexposed_luma)
        ),
        "overexposed_luma": float(
            cfg.get("overexposed_luma", settings.image_enhancement_overexposed_luma)
        ),
        "noise_sigma_threshold": float(
            cfg.get("noise_sigma_threshold", settings.image_enhancement_noise_sigma_threshold)
        ),
        "compression_blockiness_threshold": float(
            cfg.get(
                "compression_blockiness_threshold",
                settings.image_enhancement_blockiness_threshold,
            )
        ),
        "clahe_clip_limit": float(
            cfg.get("clahe_clip_limit", settings.image_enhancement_clahe_clip_limit)
        ),
        "clahe_tile_grid_size": max(
            2,
            int(cfg.get("clahe_tile_grid_size", settings.image_enhancement_clahe_tile_grid_size)),
        ),
        "clahe_blend_strength": max(
            0.1,
            min(
                1.0,
                float(
                    cfg.get("clahe_blend_strength", settings.image_enhancement_clahe_blend_strength)
                ),
            ),
        ),
        "gamma_min": float(cfg.get("gamma_min", settings.image_enhancement_gamma_min)),
        "gamma_max": float(cfg.get("gamma_max", settings.image_enhancement_gamma_max)),
        "denoise_strength": max(
            0.1,
            min(
                1.0,
                float(cfg.get("denoise_strength", settings.image_enhancement_denoise_strength)),
            ),
        ),
        "sharpen_strength": max(
            0.05,
            min(
                1.2,
                float(cfg.get("sharpen_strength", settings.image_enhancement_sharpen_strength)),
            ),
        ),
        "min_ssim": float(cfg.get("min_ssim", settings.image_enhancement_min_ssim)),
        "max_mean_abs_diff": float(
            cfg.get("max_mean_abs_diff", settings.image_enhancement_max_mean_abs_diff)
        ),
        "max_luma_shift": float(
            cfg.get("max_luma_shift", settings.image_enhancement_max_luma_shift)
        ),
        "max_color_shift": float(
            cfg.get("max_color_shift", settings.image_enhancement_max_color_shift)
        ),
        "max_noise_increase": float(
            cfg.get("max_noise_increase", settings.image_enhancement_max_noise_increase)
        ),
        "max_clipping_increase": float(
            cfg.get("max_clipping_increase", settings.image_enhancement_max_clipping_increase)
        ),
        "max_alternatives": max(
            0,
            int(cfg.get("max_alternatives", settings.image_enhancement_max_alternatives)),
        ),
        "calibration_status": "experimental_initial_defaults",
    }
