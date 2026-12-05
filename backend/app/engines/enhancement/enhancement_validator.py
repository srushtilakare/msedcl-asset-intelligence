"""Phase 6: Structural preservation safeguards, original-vs-enhanced validation, and per-asset orchestration."""

from __future__ import annotations

import json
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
from backend.app.engines.enhancement.image_quality import assess_image_degradation
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.full_view_selector import (
    BoundedFrameCache,
    load_unannotated_observation_crop,
)
from backend.app.engines.tracking.view_selector import SelectedView


def _compute_luminance_ssim(gray1: np.ndarray, gray2: np.ndarray) -> float:
    """Compute Wang et al. SSIM cleanly using OpenCV GaussianBlur (CPU lightweight, no extra deps)."""
    h, w = gray1.shape[:2]
    k = min(11, h if h % 2 == 1 else h - 1, w if w % 2 == 1 else w - 1)
    if k < 3:
        return 1.0 if np.array_equal(gray1, gray2) else 0.0

    img1 = gray1.astype(np.float64)
    img2 = gray2.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = cv2.GaussianBlur(img1, (k, k), 1.5)
    mu2 = cv2.GaussianBlur(img2, (k, k), 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(img1 * img1, (k, k), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2 * img2, (k, k), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1 * img2, (k, k), 1.5) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    return round(float(np.clip(np.mean(ssim_map), -1.0, 1.0)), 4)


def validate_enhanced_candidate(
    original_bgr: np.ndarray,
    enhanced_bgr: np.ndarray,
    orig_assessment: dict[str, Any],
    applied_operations: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Compare enhanced image against original across quality & structural safety checks.

    Never accepts solely because Laplacian variance rose; requires targeted improvement
    without unacceptable noise, haloing, color drift, clipping, or structural distortion.
    """
    cfg = resolve_enhancement_config(config)
    if enhanced_bgr is None or enhanced_bgr.shape != original_bgr.shape:
        return {
            "accepted": False,
            "rejection_reasons": ["dimension_or_aspect_mismatch"],
            "enhanced_assessment": None,
            "structural_metrics": {},
        }

    enh_assessment = assess_image_degradation(enhanced_bgr, cfg)
    if not enh_assessment.get("is_valid"):
        return {
            "accepted": False,
            "rejection_reasons": ["enhanced_image_invalid"],
            "enhanced_assessment": enh_assessment,
            "structural_metrics": {},
        }

    orig_g = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)
    enh_g = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2GRAY)

    orig_f = original_bgr.astype(np.float32)
    enh_f = enhanced_bgr.astype(np.float32)
    mad = float(np.mean(np.abs(enh_f - orig_f)))
    # Mean-centered structural MAD separates non-uniform distortion from intentional gamma brightening
    mad_structure = float(
        np.mean(
            np.abs(
                (enh_f - np.mean(enh_f, axis=(0, 1), keepdims=True))
                - (orig_f - np.mean(orig_f, axis=(0, 1), keepdims=True))
            )
        )
    )
    diff_bgr = enh_f - orig_f
    mean_d = np.mean(diff_bgr, axis=(0, 1))
    # Cross-channel differential shift detects unnatural hue tinting
    color_drift = float(abs(mean_d[0] - mean_d[1]) + abs(mean_d[1] - mean_d[2])) / 2.0
    ssim = _compute_luminance_ssim(orig_g, enh_g)

    om = orig_assessment["metrics"]
    em = enh_assessment["metrics"]
    luma_shift = abs(float(em["mean_luminance"]) - float(om["mean_luminance"]))
    grad_ratio = float(em["tenengrad_energy"]) / max(1e-3, float(om["tenengrad_energy"]))
    # Contrast/luminance-normalized gradient magnitude ratio avoids penalizing benign brightness scaling
    norm_grad_orig = (float(om["tenengrad_energy"]) ** 0.5) / max(15.0, float(om["mean_luminance"]))
    norm_grad_enh = (float(em["tenengrad_energy"]) ** 0.5) / max(15.0, float(em["mean_luminance"]))
    norm_grad_ratio = norm_grad_enh / max(1e-4, norm_grad_orig)
    lap_ratio = float(em["effective_laplacian_variance"]) / max(1e-3, float(om["effective_laplacian_variance"]))
    noise_delta = float(em["noise_sigma_est"]) - float(om["noise_sigma_est"])
    clip_orig = float(om["dark_clip_ratio"]) + float(om["bright_clip_ratio"])
    clip_enh = float(em["dark_clip_ratio"]) + float(em["bright_clip_ratio"])
    clip_delta = clip_enh - clip_orig

    op_names = {op["name"] for op in applied_operations}
    has_gamma_op = "adaptive_gamma" in op_names
    eff_max_mad = max(cfg["max_mean_abs_diff"], 80.0) if has_gamma_op else cfg["max_mean_abs_diff"]
    eff_max_luma = max(cfg["max_luma_shift"], 80.0) if has_gamma_op else cfg["max_luma_shift"]

    reasons: list[str] = []
    if ssim < cfg["min_ssim"]:
        reasons.append(f"ssim_below_limit:{ssim:.3f}<{cfg['min_ssim']:.2f}")
    if mad_structure > cfg["max_mean_abs_diff"] or mad > eff_max_mad:
        reasons.append(f"mean_abs_diff_exceeded:{mad_structure:.2f}>{cfg['max_mean_abs_diff']:.1f}")
    if luma_shift > eff_max_luma:
        reasons.append(f"luminance_shift_exceeded:{luma_shift:.2f}>{eff_max_luma:.1f}")
    if color_drift > cfg["max_color_shift"]:
        reasons.append(f"color_shift_exceeded:{color_drift:.2f}>{cfg['max_color_shift']:.1f}")
    if noise_delta > cfg["max_noise_increase"]:
        reasons.append(f"noise_amplification_exceeded:+{noise_delta:.2f}>{cfg['max_noise_increase']:.1f}")
    if clip_delta > cfg["max_clipping_increase"]:
        reasons.append(f"clipping_increase_exceeded:+{clip_delta:.3f}>{cfg['max_clipping_increase']:.2f}")
    if norm_grad_ratio < 0.65:
        reasons.append(f"excessive_edge_loss:norm_grad_ratio={norm_grad_ratio:.2f}")
    if norm_grad_ratio > 2.25 or ((not has_gamma_op) and lap_ratio > 3.2):
        reasons.append(f"excessive_edge_or_halo_amplification:norm_grad={norm_grad_ratio:.2f},lap={lap_ratio:.2f}")

    # Verify targeted degradation actually improved when corresponding operation ran
    orig_cats = set(orig_assessment.get("categories") or [])
    targeted_ok = True
    if "clahe_luminance" in op_names and "low_contrast" in orig_cats:
        c_gain = float(em["contrast_span_p95_p5"]) - float(om["contrast_span_p95_p5"])
        lc_gain = float(em["local_contrast_span"]) - float(om["local_contrast_span"])
        if c_gain < 2.0 and lc_gain < 1.5:
            targeted_ok = False
            reasons.append("no_contrast_improvement_achieved")
    if "adaptive_gamma" in op_names and "underexposed" in orig_cats:
        if float(em["mean_luminance"]) <= float(om["mean_luminance"]) + 4.0:
            targeted_ok = False
            reasons.append("no_underexposure_recovery")
    if "controlled_unsharp_mask" in op_names and "mild_blur" in orig_cats:
        if grad_ratio <= 1.02 and lap_ratio <= 1.02:
            targeted_ok = False
            reasons.append("no_sharpness_improvement_achieved")

    structural_metrics = {
        "luminance_ssim": ssim,
        "mean_abs_diff": round(mad, 3),
        "luminance_shift": round(luma_shift, 3),
        "color_channel_drift": round(color_drift, 3),
        "gradient_energy_ratio": round(grad_ratio, 3),
        "laplacian_ratio": round(lap_ratio, 3),
        "noise_sigma_delta": round(noise_delta, 3),
        "clipping_ratio_delta": round(clip_delta, 4),
        "structural_check_note": "pixel_ssim_and_gradient_checks_do_not_prove_semantic_electrical_preservation",
    }

    return {
        "accepted": bool(len(reasons) == 0 and targeted_ok),
        "rejection_reasons": reasons,
        "enhanced_assessment": enh_assessment,
        "structural_metrics": structural_metrics,
    }


def _evaluate_alternative_full_views(
    asset: PhysicalPoleAsset,
    cls_view: SelectedView,
    orig_assessment: dict[str, Any],
    cfg: dict[str, Any],
    frame_cache: BoundedFrameCache | None,
) -> dict[str, Any] | None:
    """
    Inspect bounded alternative observations strictly from the SAME physical asset when
    the selected image is severely degraded, never selecting top-view-only crops.
    """
    ev = cls_view.evidence if isinstance(cls_view.evidence, dict) else {}
    alt_refs = list(ev.get("alternative_candidates") or [])[: cfg["max_alternatives"]]
    if not alt_refs:
        return None

    orig_score = float(orig_assessment.get("overall_quality_score") or 0.0)
    orig_lap = float((orig_assessment.get("metrics") or {}).get("effective_laplacian_variance") or 0.0)
    best_alt: dict[str, Any] | None = None

    for ref in alt_refs:
        if not ref.get("eligible", True):
            continue
        fidx = ref.get("frame_index")
        s_vid = ref.get("source_video")
        matched_obs = next(
            (
                o
                for o in asset.observations
                if o.frame_index == fidx and str(o.source_video) == str(s_vid)
            ),
            None,
        )
        if matched_obs is None:
            continue
        x1, y1, x2, y2 = [float(v) for v in matched_obs.bounding_box]
        if (y2 - y1) / max(1.0, x2 - x1) < 1.15:
            # Never substitute compact top-view-only frame as full-pole view
            continue
        alt_crop, _ = load_unannotated_observation_crop(matched_obs, frame_cache=frame_cache)
        if alt_crop is None:
            continue
        alt_assess = assess_image_degradation(alt_crop, cfg)
        if not alt_assess.get("is_valid"):
            continue
        alt_cats = set(alt_assess.get("categories") or [])
        alt_score = float(alt_assess.get("overall_quality_score") or 0.0)
        alt_lap = float((alt_assess.get("metrics") or {}).get("effective_laplacian_variance") or 0.0)
        if "severe_blur" in alt_cats:
            continue
        if alt_score >= orig_score + 0.05 or alt_lap >= orig_lap * 1.35:
            if best_alt is None or alt_score > best_alt["overall_quality_score"]:
                best_alt = {
                    "frame_index": matched_obs.frame_index,
                    "source_frame_index": matched_obs.source_frame_index,
                    "source_video": matched_obs.source_video,
                    "source_clip_index": matched_obs.source_clip_index,
                    "playback_timestamp": matched_obs.playback_timestamp,
                    "overall_quality_score": alt_score,
                    "categories": list(alt_assess["categories"]),
                    "reason": "Naturally clearer eligible full-pole alternative observation within same physical asset.",
                }
    return best_alt


def process_asset_image_enhancement(
    *,
    asset: PhysicalPoleAsset,
    classification_view: SelectedView,
    assets_root: Path | None = None,
    config: dict[str, Any] | None = None,
    frame_cache: BoundedFrameCache | None = None,
) -> dict[str, Any]:
    """
    Execute the complete Phase 6 per-asset workflow cleanly and safely.

    Canonical `full_view.jpg` is NEVER overwritten. Failure for a single asset
    degrades cleanly to original evidence + review flag without halting a survey.
    """
    t0 = time.perf_counter()
    cfg = resolve_enhancement_config(config)

    asset_dir = (assets_root / asset.asset_id) if assets_root is not None else None
    orig_path_str = classification_view.image_path
    full_view_canonical = (
        str(asset_dir / "full_view.jpg")
        if asset_dir is not None and (asset_dir / "full_view.jpg").is_file()
        else orig_path_str
    )

    if not cfg["enabled"] or cfg["profile"] == "disabled":
        return {
            "asset_id": asset.asset_id,
            "enabled": False,
            "profile": "disabled",
            "classification_input_policy": cfg["classification_input_policy"],
            "outcome": "disabled",
            "applied_for_classification": "original",
            "original_image_path": full_view_canonical,
            "classification_input_path": classification_view.image_path,
            "enhanced_image_path": None,
            "original_assessment": None,
            "enhanced_assessment": None,
            "applied_operations": [],
            "structural_validation": None,
            "recommended_alternative": None,
            "requires_image_quality_review": bool(classification_view.requires_review),
            "review_reason": classification_view.review_reason,
            "timings": {"assessment_s": 0.0, "enhancement_s": 0.0, "validation_s": 0.0, "total_s": 0.0},
        }

    try:
        t_a0 = time.perf_counter()
        orig_bgr = (
            cv2.imread(str(full_view_canonical))
            if full_view_canonical and Path(full_view_canonical).is_file()
            else None
        )
        orig_assess = assess_image_degradation(orig_bgr, cfg)
        t_assess_s = max(0.0, time.perf_counter() - t_a0)

        if not orig_assess["is_valid"] or orig_bgr is None:
            t_tot = max(0.0, time.perf_counter() - t0)
            res = {
                "asset_id": asset.asset_id,
                "enabled": True,
                "profile": cfg["profile"],
                "classification_input_policy": cfg["classification_input_policy"],
                "outcome": "insufficient_image_quality",
                "applied_for_classification": "unavailable",
                "original_image_path": full_view_canonical,
                "classification_input_path": classification_view.image_path,
                "enhanced_image_path": None,
                "original_assessment": orig_assess,
                "enhanced_assessment": None,
                "applied_operations": [],
                "structural_validation": None,
                "recommended_alternative": None,
                "requires_image_quality_review": True,
                "review_reason": "Original full-pole crop image missing or invalid for enhancement.",
                "timings": {
                    "assessment_s": round(t_assess_s, 5),
                    "enhancement_s": 0.0,
                    "validation_s": 0.0,
                    "total_s": round(t_tot, 5),
                },
            }
            if asset_dir is not None:
                asset_dir.mkdir(parents=True, exist_ok=True)
                (asset_dir / "enhancement_metadata.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
            return res

        plan = plan_enhancement_operations(orig_assess, cfg)
        decision = plan["decision"]
        enhanced_path_str: str | None = None
        enh_assess: dict[str, Any] | None = None
        validation_res: dict[str, Any] | None = None
        applied_ops: list[dict[str, Any]] = []
        recommended_alt: dict[str, Any] | None = None
        t_enh_s = 0.0
        t_val_s = 0.0
        requires_review = bool(classification_view.requires_review)
        review_reason = classification_view.review_reason
        actual_input_kind = "original"
        actual_input_path = classification_view.image_path

        if decision == "enhancement_not_required":
            outcome = "enhancement_not_required"
        elif decision == "severe_blur_avoid_restoration":
            if cfg["evaluate_alternatives"]:
                recommended_alt = _evaluate_alternative_full_views(
                    asset, classification_view, orig_assess, cfg, frame_cache
                )
            outcome = (
                "alternative_observation_preferred"
                if recommended_alt is not None
                else "requires_image_quality_review"
            )
            requires_review = True
            review_reason = (
                f"{plan['reason']} Alternative recommended (frame {recommended_alt['frame_index']})."
                if recommended_alt is not None
                else plan["reason"]
            )
        elif decision == "preserve_native_resolution":
            outcome = "requires_image_quality_review" if "low_resolution" in orig_assess["categories"] else "enhancement_not_required"
            if "low_resolution" in orig_assess["categories"]:
                requires_review = True
                review_reason = plan["reason"]
        else:
            # Apply classical bounded operations + validate structural preservation
            t_e0 = time.perf_counter()
            enh_bgr, applied_ops = apply_enhancement_sequence(orig_bgr, plan["operations"])
            t_enh_s = max(0.0, time.perf_counter() - t_e0)

            t_v0 = time.perf_counter()
            validation_res = validate_enhanced_candidate(
                orig_bgr, enh_bgr, orig_assess, applied_ops, cfg
            )
            t_val_s = max(0.0, time.perf_counter() - t_v0)
            enh_assess = validation_res.get("enhanced_assessment")

            if validation_res["accepted"]:
                outcome = "enhancement_accepted"
                if asset_dir is not None and cfg["retain_artifacts"]:
                    asset_dir.mkdir(parents=True, exist_ok=True)
                    enh_dest = asset_dir / "enhanced_view.jpg"
                    if cv2.imwrite(str(enh_dest), enh_bgr) and enh_dest.stat().st_size > 0:
                        enhanced_path_str = str(enh_dest)
                # Switch classification input ONLY when policy authorizes it!
                if cfg["classification_input_policy"] == "enhanced_if_accepted":
                    if asset_dir is not None:
                        cls_dest = asset_dir / "classification_view.jpg"
                        if cv2.imwrite(str(cls_dest), enh_bgr) and cls_dest.stat().st_size > 0:
                            classification_view.image_path = str(cls_dest)
                            actual_input_path = str(cls_dest)
                    actual_input_kind = "enhanced"
            else:
                outcome = "enhancement_rejected"
                if cfg["evaluate_alternatives"]:
                    recommended_alt = _evaluate_alternative_full_views(
                        asset, classification_view, orig_assess, cfg, frame_cache
                    )
                    if recommended_alt is not None:
                        outcome = "alternative_observation_preferred"
                requires_review = True
                rej_str = ", ".join(validation_res.get("rejection_reasons") or [])
                review_reason = (
                    f"Enhancement rejected by structural preservation checks ({rej_str}); using original full-pole image."
                )

        t_tot = max(0.0, time.perf_counter() - t0)
        result = {
            "asset_id": asset.asset_id,
            "enabled": True,
            "profile": cfg["profile"],
            "classification_input_policy": cfg["classification_input_policy"],
            "outcome": outcome,
            "applied_for_classification": actual_input_kind,
            "original_image_path": full_view_canonical,
            "classification_input_path": actual_input_path,
            "enhanced_image_path": enhanced_path_str,
            "original_assessment": orig_assess,
            "enhanced_assessment": enh_assess,
            "decision_plan": plan,
            "applied_operations": applied_ops,
            "structural_validation": validation_res,
            "recommended_alternative": recommended_alt,
            "requires_image_quality_review": requires_review,
            "review_reason": review_reason,
            "timings": {
                "assessment_s": round(t_assess_s, 5),
                "enhancement_s": round(t_enh_s, 5),
                "validation_s": round(t_val_s, 5),
                "total_s": round(t_tot, 5),
            },
        }
        if asset_dir is not None:
            asset_dir.mkdir(parents=True, exist_ok=True)
            (asset_dir / "enhancement_metadata.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    except Exception as exc:
        t_tot = max(0.0, time.perf_counter() - t0)
        res = {
            "asset_id": asset.asset_id,
            "enabled": True,
            "profile": cfg["profile"],
            "classification_input_policy": cfg["classification_input_policy"],
            "outcome": "enhancement_failed",
            "applied_for_classification": "original",
            "original_image_path": full_view_canonical,
            "classification_input_path": classification_view.image_path,
            "enhanced_image_path": None,
            "original_assessment": None,
            "enhanced_assessment": None,
            "applied_operations": [],
            "structural_validation": None,
            "recommended_alternative": None,
            "requires_image_quality_review": True,
            "review_reason": f"Enhancement processing error isolated cleanly: {exc}",
            "timings": {"assessment_s": 0.0, "enhancement_s": 0.0, "validation_s": 0.0, "total_s": round(t_tot, 5)},
        }
        if asset_dir is not None:
            asset_dir.mkdir(parents=True, exist_ok=True)
            (asset_dir / "enhancement_metadata.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res
