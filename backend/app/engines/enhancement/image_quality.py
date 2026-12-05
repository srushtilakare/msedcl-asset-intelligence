"""Phase 6: Image degradation assessment reusing Phase 5A quality primitives."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from backend.app.engines.enhancement.enhancement_config import resolve_enhancement_config
from backend.app.engines.tracking.full_view_selector import assess_crop_image_metrics


DEGRADATION_CATEGORIES = (
    "good_quality",
    "low_contrast",
    "underexposed",
    "overexposed",
    "noisy",
    "mild_blur",
    "severe_blur",
    "low_resolution",
    "compression_degraded",
    "multiple_degradations",
    "invalid_image",
)


def _estimate_smooth_region_noise_sigma(gray: np.ndarray) -> float:
    """
    Estimate additive high-frequency noise on smooth low-gradient pixels only.

    Restricts residual measurement to the lowest-gradient 45% of pixels so dense
    pole crossarms, insulators, and concrete ribs are not mistaken for sensor noise.
    """
    h, w = gray.shape[:2]
    if h < 6 or w < 6:
        return 0.0

    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    grad = gx + gy
    thresh = float(np.percentile(grad, 45.0))
    smooth_mask = grad <= thresh

    median = cv2.medianBlur(gray, 3)
    residual = np.abs(gray.astype(np.float32) - median.astype(np.float32))
    smooth_res = residual[smooth_mask]
    if smooth_res.size == 0:
        return 0.0
    # Consistent Gaussian-like scale factor relative to median residual
    mad = float(np.median(smooth_res))
    if mad > 0.0:
        return round(mad * 1.4826, 3)
    return round(float(np.mean(smooth_res)) * 1.2533, 3)


def _estimate_compression_blockiness(gray: np.ndarray) -> float:
    """
    Conservative 8x8 block-boundary discontinuity ratio vs interior adjacent steps.

    Heuristic indicator only; does not establish exact codec provenance.
    """
    h, w = gray.shape[:2]
    if h < 24 or w < 24:
        return 1.0

    f = gray.astype(np.float32)
    dx = np.abs(f[:, 1:] - f[:, :-1])
    dy = np.abs(f[1:, :] - f[:-1, :])

    bx_cols = [c - 1 for c in range(8, w, 8) if 0 <= c - 1 < dx.shape[1]]
    ix_cols = [c for c in range(dx.shape[1]) if (c + 1) % 8 != 0]
    by_rows = [r - 1 for r in range(8, h, 8) if 0 <= r - 1 < dy.shape[0]]
    iy_rows = [r for r in range(dy.shape[0]) if (r + 1) % 8 != 0]

    ratios: list[float] = []
    if bx_cols and ix_cols:
        b_mean = float(np.mean(dx[:, bx_cols]))
        i_mean = float(np.mean(dx[:, ix_cols]))
        if i_mean > 0.8:
            ratios.append(b_mean / i_mean)
    if by_rows and iy_rows:
        b_mean = float(np.mean(dy[by_rows, :]))
        i_mean = float(np.mean(dy[iy_rows, :]))
        if i_mean > 0.8:
            ratios.append(b_mean / i_mean)

    if not ratios:
        return 1.0
    return round(max(ratios), 3)


def _estimate_local_contrast(gray: np.ndarray) -> float:
    h, w = gray.shape[:2]
    if h < 8 or w < 8:
        return float(np.std(gray))
    gh = max(4, h // 4)
    gw = max(4, w // 4)
    spans: list[float] = []
    for y in range(0, h, gh):
        for x in range(0, w, gw):
            patch = gray[y : min(h, y + gh), x : min(w, x + gw)]
            if patch.size >= 9:
                p5, p95 = np.percentile(patch, [5, 95])
                spans.append(float(p95 - p5))
    return round(float(np.mean(spans)) if spans else float(np.std(gray)), 2)


def assess_image_degradation(
    image_bgr: np.ndarray | None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Evaluate image blur, resolution, exposure, contrast, noise, compression artifacts,
    and heuristic structural visibility without duplicating Phase 5A metrics.
    """
    cfg = resolve_enhancement_config(config)
    if (
        image_bgr is None
        or not isinstance(image_bgr, np.ndarray)
        or image_bgr.size == 0
        or image_bgr.ndim not in {2, 3}
        or image_bgr.shape[0] < 4
        or image_bgr.shape[1] < 4
    ):
        return {
            "is_valid": False,
            "categories": ["invalid_image"],
            "primary_degradation": "invalid_image",
            "overall_quality_score": 0.0,
            "metrics": {},
            "calibration_status": cfg["calibration_status"],
        }

    base = assess_crop_image_metrics(image_bgr)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    ch, cw = gray.shape[:2]

    median_luma = float(np.median(gray))
    global_std = float(np.std(gray))
    local_contrast = _estimate_local_contrast(gray)
    noise_sigma = _estimate_smooth_region_noise_sigma(gray)
    blockiness = _estimate_compression_blockiness(gray)

    upper_h = max(4, int(round(ch * 0.38)))
    up_p5, up_p95 = np.percentile(gray[:upper_h, :], [5, 95])
    upper_contrast = round(float(up_p95 - up_p5), 2)

    eff_lap = float(base["effective_laplacian_variance"])
    tenengrad = float(base["tenengrad_energy"])
    mean_luma = float(base["mean_luminance"])
    contrast_span = float(base["contrast_span_p95_p5"])
    dark_clip = float(base["dark_clip_ratio"])
    bright_clip = float(base["bright_clip_ratio"])

    issues: list[str] = []
    if cw < cfg["min_source_width"] or ch < cfg["min_source_height"]:
        issues.append("low_resolution")

    # Normalize Laplacian sharpness against contrast span so crisp dark/low-contrast
    # images are not mislabeled as optical/motion blur.
    contrast_scale = max(0.20, min(1.25, contrast_span / 90.0))
    contrast_adj_lap = eff_lap / (contrast_scale * contrast_scale)
    if contrast_adj_lap < cfg["severe_blur_laplacian"] or eff_lap < max(6.0, cfg["severe_blur_laplacian"] * 0.45):
        issues.append("severe_blur")
    elif contrast_adj_lap < cfg["mild_blur_laplacian"]:
        issues.append("mild_blur")

    if mean_luma < cfg["underexposed_luma"] or dark_clip > 0.35:
        issues.append("underexposed")
    elif mean_luma > cfg["overexposed_luma"] or bright_clip > 0.35:
        issues.append("overexposed")

    if contrast_span < cfg["low_contrast_span"] and "underexposed" not in issues and "overexposed" not in issues:
        issues.append("low_contrast")
    elif contrast_span < max(24.0, cfg["low_contrast_span"] * 0.65) and "low_contrast" not in issues:
        issues.append("low_contrast")

    if noise_sigma > cfg["noise_sigma_threshold"] or bool(base.get("noise_spike_suspected")):
        issues.append("noisy")

    # Only flag compression_degraded when blockiness ratio strongly spikes alongside weak detail
    if blockiness > cfg["compression_blockiness_threshold"] and eff_lap < cfg["mild_blur_laplacian"] * 1.4:
        issues.append("compression_degraded")

    if not issues:
        categories = ["good_quality"]
        primary = "good_quality"
    else:
        categories = list(issues)
        primary = issues[0]
        if len(issues) >= 2:
            categories.append("multiple_degradations")

    # Summary normalized quality indicator in 0..1 (reuses Phase 5A metrics)
    sharp_s = float(base["sharpness_score"])
    expo_s = float(base["exposure_score"])
    struct_s = float(base["heuristic_upper_structure_pixel_score"])
    res_s = min(1.0, (min(1.0, cw / 128.0) * 0.4 + min(1.0, ch / 320.0) * 0.6))
    noise_pen = max(0.0, 1.0 - max(0.0, noise_sigma - 6.0) / 24.0)
    overall = max(
        0.0,
        min(
            1.0,
            0.32 * sharp_s + 0.24 * expo_s + 0.18 * res_s + 0.14 * struct_s + 0.12 * noise_pen,
        ),
    )

    metrics = {
        **base,
        "original_area_px": int(cw * ch),
        "upper_region_width_px": int(cw),
        "upper_region_height_px": int(upper_h),
        "median_luminance": round(median_luma, 2),
        "global_luminance_std": round(global_std, 2),
        "local_contrast_span": local_contrast,
        "upper_contrast_span": upper_contrast,
        "noise_sigma_est": noise_sigma,
        "compression_blockiness_ratio": blockiness,
        "resolution_note": "measured_source_crop_dimensions_not_upscaled",
        "structural_visibility_note": "heuristic_gradient_contrast_not_semantic_component_detection",
    }

    return {
        "is_valid": True,
        "categories": categories,
        "primary_degradation": primary,
        "overall_quality_score": round(overall, 4),
        "metrics": metrics,
        "calibration_status": cfg["calibration_status"],
    }
