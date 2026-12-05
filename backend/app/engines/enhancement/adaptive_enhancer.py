"""Phase 6: Classical, bounded, CPU-compatible adaptive enhancement operations."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from backend.app.engines.enhancement.enhancement_config import resolve_enhancement_config


def plan_enhancement_operations(
    assessment: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Decide conservatively whether enhancement is needed and select up to `max_operations`.
    """
    cfg = resolve_enhancement_config(config)
    if not cfg["enabled"] or cfg["profile"] == "disabled":
        return {
            "decision": "disabled",
            "operations": [],
            "reason": "Enhancement is disabled by configuration.",
        }

    if not assessment.get("is_valid"):
        return {
            "decision": "insufficient_image_quality",
            "operations": [],
            "reason": "Input image is invalid or unreadable.",
        }

    cats = set(assessment.get("categories") or [])
    if cats == {"good_quality"}:
        return {
            "decision": "enhancement_not_required",
            "operations": [],
            "reason": "Original image passed all experimental quality checks.",
        }

    if "severe_blur" in cats:
        return {
            "decision": "severe_blur_avoid_restoration",
            "operations": [],
            "reason": "Severe blur detected; prefer better alternative observation or retain original for review rather than forcing restoration.",
        }

    planned: list[dict[str, Any]] = []
    metrics = assessment.get("metrics") or {}

    # 1. Edge-preserving denoising first when noisy or compression-blocked (skipped in fast profile)
    if ("noisy" in cats or "compression_degraded" in cats) and cfg["allow_denoising"]:
        planned.append(
            {
                "name": "edge_preserving_denoise",
                "method": cfg["denoise_method"],
                "strength": cfg["denoise_strength"],
            }
        )

    # 2. Bounded exposure correction (underexposed / overexposed)
    if "underexposed" in cats:
        med = max(12.0, min(220.0, float(metrics.get("median_luminance") or 45.0)))
        target = 115.0
        raw_gamma = math.log(target / 255.0) / math.log(med / 255.0)
        gamma = round(max(cfg["gamma_min"], min(0.92, raw_gamma)), 3)
        planned.append({"name": "adaptive_gamma", "direction": "brighten", "gamma": gamma})
    elif "overexposed" in cats:
        med = max(150.0, min(246.0, float(metrics.get("median_luminance") or 220.0)))
        target = 165.0
        raw_gamma = math.log(target / 255.0) / math.log(med / 255.0)
        gamma = round(min(cfg["gamma_max"], max(1.08, raw_gamma)), 3)
        planned.append(
            {
                "name": "adaptive_gamma",
                "direction": "darken_tonal_recovery",
                "gamma": gamma,
                "caveat": "clipped_highlights_cannot_be_recovered",
            }
        )

    # 3. Local luminance contrast enhancement (CLAHE) when low contrast
    if "low_contrast" in cats or "underexposed" in cats:
        planned.append(
            {
                "name": "clahe_luminance",
                "clip_limit": cfg["clahe_clip_limit"],
                "tile_grid_size": cfg["clahe_tile_grid_size"],
                "blend_strength": cfg["clahe_blend_strength"],
            }
        )

    # 4. Controlled noise-aware unsharp masking when mildly blurry
    if "mild_blur" in cats:
        # Reduce sharpening strength slightly if image is also noisy
        strength = cfg["sharpen_strength"] * (0.65 if "noisy" in cats else 1.0)
        planned.append(
            {
                "name": "controlled_unsharp_mask",
                "strength": round(strength, 3),
                "sigma": 1.2,
                "max_delta_overshoot": 36.0,
            }
        )

    # Respect maximum operation cap cleanly
    max_ops = max(0, int(cfg["max_operations"]))
    limited = planned[:max_ops]

    if not limited:
        # E.g. low_resolution alone or compression_degraded under fast profile -> preserve native crop
        return {
            "decision": "preserve_native_resolution",
            "operations": [],
            "reason": (
                f"Detected {', '.join(sorted(cats))} without safe enhancement intervention under profile '{cfg['profile']}'."
            ),
        }

    return {
        "decision": "apply_enhancement",
        "operations": limited,
        "truncated_operations": max(0, len(planned) - len(limited)),
        "reason": f"Selected {len(limited)} bounded operation(s) for {', '.join(sorted(cats))}.",
    }


def _apply_denoise(img: np.ndarray, op: dict[str, Any]) -> np.ndarray:
    strength = float(op.get("strength", 0.6))
    method = str(op.get("method", "bilateral"))
    if method == "nlmeans_light":
        h_val = round(3.0 + 3.5 * strength, 2)
        den = cv2.fastNlMeansDenoisingColored(img, None, h_val, h_val, 5, 13)
    else:
        sigma_color = round(20.0 + 25.0 * strength, 1)
        den = cv2.bilateralFilter(img, d=5, sigmaColor=sigma_color, sigmaSpace=25.0)
    blend = max(0.25, min(0.85, strength))
    return cv2.addWeighted(den, blend, img, 1.0 - blend, 0.0)


def _apply_adaptive_gamma(img: np.ndarray, op: dict[str, Any]) -> np.ndarray:
    gamma = float(op.get("gamma", 1.0))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    norm_l = np.clip(gray / 255.0, 1e-4, 1.0)
    gamma_l = np.power(norm_l, gamma) * 255.0
    # Preserve relative BGR color channels smoothly without blowing saturation
    gain = gamma_l / np.maximum(gray, 4.0)
    gain = np.clip(gain, 0.35, 3.2)[..., None]
    out = np.clip(img.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)
    return out


def _apply_clahe_luminance(img: np.ndarray, op: dict[str, Any]) -> np.ndarray:
    clip = max(1.0, float(op.get("clip_limit", 2.0)))
    g = max(2, int(op.get("tile_grid_size", 8)))
    blend = max(0.1, min(1.0, float(op.get("blend_strength", 0.7))))

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(g, g))
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge((l_eq, a_chan, b_chan))
    eq_bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return cv2.addWeighted(eq_bgr, blend, img, 1.0 - blend, 0.0)


def _apply_controlled_unsharp_mask(img: np.ndarray, op: dict[str, Any]) -> np.ndarray:
    strength = float(op.get("strength", 0.45))
    sigma = float(op.get("sigma", 1.2))
    max_delta = float(op.get("max_delta_overshoot", 36.0))

    f = img.astype(np.float32)
    blurred = cv2.GaussianBlur(f, (0, 0), sigmaX=sigma)
    detail = f - blurred

    # Dampen tiny sub-threshold noise while keeping genuine edges crisp (halo protection)
    abs_detail = np.abs(detail)
    mask = np.clip((abs_detail - 3.0) / 8.0, 0.0, 1.0)
    delta = np.clip(detail * strength * mask, -max_delta, max_delta)
    return np.clip(f + delta, 0.0, 255.0).astype(np.uint8)


def apply_enhancement_sequence(
    image_bgr: np.ndarray,
    operations: list[dict[str, Any]],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Apply planned classical operations deterministically while preserving shape and dtype."""
    work = image_bgr.copy()
    applied: list[dict[str, Any]] = []

    for op in operations:
        name = op["name"]
        if name == "edge_preserving_denoise":
            work = _apply_denoise(work, op)
        elif name == "adaptive_gamma":
            work = _apply_adaptive_gamma(work, op)
        elif name == "clahe_luminance":
            work = _apply_clahe_luminance(work, op)
        elif name == "controlled_unsharp_mask":
            work = _apply_controlled_unsharp_mask(work, op)
        applied.append(dict(op))

    return work, applied
