"""Phase 5A: Best full-pole observation selection and multi-factor image quality assessment."""

from __future__ import annotations

import json
import math
import statistics
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.core.config import settings
from backend.app.engines.detection.pole_detector import (
    compute_laplacian_sharpness,
    crop_pole_region,
)
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.tracker import TrackObservation


_DEFAULT_WEIGHTS: dict[str, float] = {
    "sharpness": 0.24,
    "resolution": 0.20,
    "completeness": 0.22,
    "exposure": 0.10,
    "structure": 0.12,
    "confidence": 0.12,
}


class BoundedFrameCache:
    """Bounded LRU cache for unannotated source video/evidence frames."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max(1, int(max_entries))
        self._cache: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()

    def get(self, key: tuple[str, int]) -> np.ndarray | None:
        frame = self._cache.get(key)
        if frame is not None:
            self._cache.move_to_end(key)
        return frame

    def put(self, key: tuple[str, int], frame: np.ndarray) -> None:
        self._cache[key] = frame
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)


def resolve_full_view_selection_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Resolve and validate full-pole view selection parameters and normalized factor weights.

    Weight values are experimental starting defaults and should be calibrated once
    manually labeled pole classification and quality data is available.
    """
    cfg = dict(config or {})

    raw_weights = {
        "sharpness": float(
            cfg.get("full_view_weight_sharpness")
            if cfg.get("full_view_weight_sharpness") is not None
            else settings.full_view_weight_sharpness
        ),
        "resolution": float(
            cfg.get("full_view_weight_resolution")
            if cfg.get("full_view_weight_resolution") is not None
            else settings.full_view_weight_resolution
        ),
        "completeness": float(
            cfg.get("full_view_weight_completeness")
            if cfg.get("full_view_weight_completeness") is not None
            else settings.full_view_weight_completeness
        ),
        "exposure": float(
            cfg.get("full_view_weight_exposure")
            if cfg.get("full_view_weight_exposure") is not None
            else settings.full_view_weight_exposure
        ),
        "structure": float(
            cfg.get("full_view_weight_structure")
            if cfg.get("full_view_weight_structure") is not None
            else settings.full_view_weight_structure
        ),
        "confidence": float(
            cfg.get("full_view_weight_confidence")
            if cfg.get("full_view_weight_confidence") is not None
            else settings.full_view_weight_confidence
        ),
    }

    clamped = {k: max(0.0, float(v)) for k, v in raw_weights.items()}
    total_w = sum(clamped.values())
    if total_w <= 1e-9:
        normalized_weights = dict(_DEFAULT_WEIGHTS)
    else:
        normalized_weights = {k: round(v / total_w, 6) for k, v in clamped.items()}

    return {
        "min_quality_score": max(
            0.0,
            min(
                1.0,
                float(
                    cfg.get("full_view_min_quality_score")
                    if cfg.get("full_view_min_quality_score") is not None
                    else settings.full_view_min_quality_score
                ),
            ),
        ),
        "min_crop_width": max(
            4,
            int(
                cfg.get("full_view_min_crop_width")
                if cfg.get("full_view_min_crop_width") is not None
                else settings.full_view_min_crop_width
            ),
        ),
        "min_crop_height": max(
            4,
            int(
                cfg.get("full_view_min_crop_height")
                if cfg.get("full_view_min_crop_height") is not None
                else settings.full_view_min_crop_height
            ),
        ),
        "min_sharpness": max(
            0.0,
            float(
                cfg.get("full_view_min_sharpness")
                if cfg.get("full_view_min_sharpness") is not None
                else settings.full_view_min_sharpness
            ),
        ),
        "crop_padding": max(
            0.0,
            min(
                0.5,
                float(
                    cfg.get("full_view_crop_padding")
                    if cfg.get("full_view_crop_padding") is not None
                    else settings.full_view_crop_padding
                ),
            ),
        ),
        "max_alternatives": max(
            0,
            min(
                10,
                int(
                    cfg.get("full_view_max_alternatives")
                    if cfg.get("full_view_max_alternatives") is not None
                    else settings.full_view_max_alternatives
                ),
            ),
        ),
        "weights": normalized_weights,
        "calibration_status": "experimental_initial_defaults",
    }


def _is_annotated_path(path_str: str | None) -> bool:
    if not path_str:
        return False
    name = Path(path_str).name.lower()
    return "annotated" in name


def load_unannotated_source_frame(
    obs: TrackObservation,
    frame_cache: BoundedFrameCache | None = None,
) -> tuple[np.ndarray | None, str]:
    """
    Load an unannotated original-resolution frame for the given observation.

    Never reads annotated preview images or resized derivatives.
    """
    if (
        obs.evidence_frame_path
        and not _is_annotated_path(obs.evidence_frame_path)
        and Path(obs.evidence_frame_path).exists()
    ):
        ev_key = (str(obs.evidence_frame_path), int(obs.source_frame_index))
        if frame_cache is not None:
            cached = frame_cache.get(ev_key)
            if cached is not None:
                return cached, "evidence_frame"
        frame = cv2.imread(obs.evidence_frame_path)
        if frame is not None and frame.size > 0 and frame.shape[0] >= 2 and frame.shape[1] >= 2:
            if frame_cache is not None:
                frame_cache.put(ev_key, frame)
            return frame, "evidence_frame"

    src_video = str(obs.source_video or "")
    if src_video and not _is_annotated_path(src_video) and Path(src_video).exists():
        vid_key = (src_video, int(obs.source_frame_index))
        if frame_cache is not None:
            cached = frame_cache.get(vid_key)
            if cached is not None:
                return cached, "source_video_frame"
        cap = cv2.VideoCapture(src_video)
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(obs.source_frame_index)))
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0 and frame.shape[0] >= 2 and frame.shape[1] >= 2:
                if frame_cache is not None:
                    frame_cache.put(vid_key, frame)
                return frame, "source_video_frame"
        finally:
            cap.release()

    return None, "unavailable"


def load_unannotated_observation_crop(
    obs: TrackObservation,
    *,
    crop_padding: float = 0.06,
    frame_cache: BoundedFrameCache | None = None,
) -> tuple[np.ndarray | None, str]:
    """
    Obtain an unannotated native-resolution BGR crop for candidate evaluation.

    Reads `obs.crop_path` when valid, otherwise crops directly from the original
    source video frame or saved original evidence frame without aspect distortion.
    """
    if obs.crop_path and not _is_annotated_path(obs.crop_path):
        crop_p = Path(obs.crop_path)
        if crop_p.exists():
            img = cv2.imread(str(crop_p))
            if img is not None and img.size > 0 and img.shape[0] >= 2 and img.shape[1] >= 2:
                return img, "crop_file"

    frame, frame_source = load_unannotated_source_frame(obs, frame_cache=frame_cache)
    if frame is None:
        return None, "unavailable"

    x1, y1, x2, y2 = [float(v) for v in obs.bounding_box]
    if x2 <= x1 or y2 <= y1:
        return None, "invalid_bbox"

    crop = crop_pole_region(frame, obs.bounding_box, pad_ratio=crop_padding)
    if crop is None or crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
        return None, "invalid_crop_region"
    return crop, frame_source


def assess_crop_image_metrics(crop_bgr: np.ndarray) -> dict[str, Any]:
    """
    Compute reproducible sharpness, exposure/contrast, and heuristic visibility signals
    from actual BGR crop pixels.
    """
    ch, cw = crop_bgr.shape[:2]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr

    raw_laplacian = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    filtered_gray = cv2.medianBlur(gray, 3) if min(ch, cw) >= 5 else gray
    filtered_laplacian = float(cv2.Laplacian(filtered_gray, cv2.CV_64F).var())

    # Noise-spike protection: high-frequency impulse noise spikes raw Laplacian much more than median-filtered Laplacian.
    noise_ratio = raw_laplacian / max(1.0, filtered_laplacian)
    if noise_ratio > 5.0:
        effective_laplacian = min(raw_laplacian, max(filtered_laplacian * 2.5, 1.0))
        noise_spike_suspected = True
    else:
        effective_laplacian = raw_laplacian
        noise_spike_suspected = False

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy))

    # Calibrated saturation curve so blurred sets do not auto-normalize to 1.0
    lap_norm = 1.0 - math.exp(-effective_laplacian / 140.0)
    ten_norm = 1.0 - math.exp(-tenengrad / 2800.0)
    size_relief = min(1.0, min(ch, cw) / 48.0)
    sharpness_score = max(0.0, min(1.0, (0.55 * lap_norm + 0.45 * ten_norm) * (0.4 + 0.6 * size_relief)))

    # Exposure, contrast, clipping
    mean_luma = float(np.mean(gray))
    p5, p95 = np.percentile(gray, [5, 95])
    contrast_span = float(p95 - p5)
    dark_clip_ratio = float(np.mean(gray <= 12))
    bright_clip_ratio = float(np.mean(gray >= 245))

    luma_score = 1.0 - min(1.0, abs(mean_luma - 125.0) / 115.0)
    contrast_score = min(1.0, contrast_span / 95.0)
    clip_penalty = min(0.8, dark_clip_ratio * 0.9 + bright_clip_ratio * 0.9)
    exposure_score = max(0.0, min(1.0, 0.45 * luma_score + 0.55 * contrast_score - clip_penalty))

    exposure_flags: list[str] = []
    if mean_luma < 42.0 or dark_clip_ratio > 0.45:
        exposure_flags.append("underexposed")
    if mean_luma > 220.0 or bright_clip_ratio > 0.45:
        exposure_flags.append("overexposed")
    if contrast_span < 25.0:
        exposure_flags.append("low_contrast")
    if exposure_score < 0.28:
        exposure_flags.append("severe_exposure_issue")

    # Heuristic upper-pole structure visibility (upper 38% vertical slice: crossarms/insulators create rich horizontal/vertical gradients)
    upper_end = max(4, int(round(ch * 0.38)))
    upper_gray = gray[:upper_end, :]
    up_gx = np.abs(cv2.Sobel(upper_gray, cv2.CV_64F, 1, 0, ksize=3))
    up_gy = np.abs(cv2.Sobel(upper_gray, cv2.CV_64F, 0, 1, ksize=3))
    up_p5, up_p95 = np.percentile(upper_gray, [5, 95])
    upper_contrast = min(1.0, float(up_p95 - up_p5) / 85.0)
    upper_grad_energy = float(np.mean(up_gx + up_gy))
    upper_grad_score = 1.0 - math.exp(-upper_grad_energy / 48.0)
    heuristic_upper_structure = max(0.0, min(1.0, 0.55 * upper_grad_score + 0.45 * upper_contrast))

    # Heuristic visibility/contrast continuity inside center band vs hazy/washed-out occlusion
    mid_x1 = max(0, int(cw * 0.2))
    mid_x2 = max(mid_x1 + 1, int(cw * 0.8))
    center_band = gray[:, mid_x1:mid_x2]
    cb_p10, cb_p90 = np.percentile(center_band, [10, 90])
    heuristic_interior_visibility = max(0.0, min(1.0, float(cb_p90 - cb_p10) / 80.0))

    return {
        "crop_width_px": int(cw),
        "crop_height_px": int(ch),
        "raw_laplacian_variance": round(raw_laplacian, 3),
        "filtered_laplacian_variance": round(filtered_laplacian, 3),
        "effective_laplacian_variance": round(effective_laplacian, 3),
        "noise_spike_suspected": noise_spike_suspected,
        "tenengrad_energy": round(tenengrad, 3),
        "sharpness_score": round(sharpness_score, 4),
        "mean_luminance": round(mean_luma, 2),
        "contrast_span_p95_p5": round(contrast_span, 2),
        "dark_clip_ratio": round(dark_clip_ratio, 4),
        "bright_clip_ratio": round(bright_clip_ratio, 4),
        "exposure_score": round(exposure_score, 4),
        "exposure_flags": exposure_flags,
        "heuristic_upper_structure_pixel_score": round(heuristic_upper_structure, 4),
        "heuristic_interior_visibility_score": round(heuristic_interior_visibility, 4),
    }


@dataclass
class CandidateQualityAssessment:
    """Detailed evaluation and provenance for a single full-pole candidate observation."""

    observation: TrackObservation
    candidate_index: int
    quality_score: float
    eligible: bool
    hard_rejection_reasons: list[str] = field(default_factory=list)
    soft_warning_reasons: list[str] = field(default_factory=list)
    image_available: bool = False
    image_source_kind: str = "unavailable"
    measurement_mode: str = "metadata_only_no_image"
    factor_scores: dict[str, float] = field(default_factory=dict)
    measured_metrics: dict[str, Any] = field(default_factory=dict)
    heuristics: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "candidate_index": self.candidate_index,
            "quality_score": round(self.quality_score, 4),
            "eligible": self.eligible,
            "hard_rejection_reasons": list(self.hard_rejection_reasons),
            "soft_warning_reasons": list(self.soft_warning_reasons),
            "image_available": self.image_available,
            "image_source_kind": self.image_source_kind,
            "measurement_mode": self.measurement_mode,
            "factor_scores": {k: round(float(v), 4) for k, v in self.factor_scores.items()},
            "measured_metrics": dict(self.measured_metrics),
            "heuristics": dict(self.heuristics),
            "provenance": dict(self.provenance),
        }


def _border_margins_and_clips(obs: TrackObservation, edge_px: float = 4.0) -> dict[str, Any]:
    iw = max(1.0, float(obs.image_width))
    ih = max(1.0, float(obs.image_height))
    x1, y1, x2, y2 = [float(v) for v in obs.bounding_box]

    left_margin = max(0.0, x1)
    top_margin = max(0.0, y1)
    right_margin = max(0.0, iw - x2)
    bottom_margin = max(0.0, ih - y2)

    top_clipped = top_margin <= edge_px
    bottom_clipped = bottom_margin <= edge_px
    left_clipped = left_margin <= edge_px
    right_clipped = right_margin <= edge_px

    min_rel_margin = min(
        left_margin / iw,
        right_margin / iw,
        top_margin / ih,
        bottom_margin / ih,
    )
    clearance_score = min(1.0, min_rel_margin / 0.04) if min_rel_margin > 0.0 else 0.0
    if top_clipped:
        clearance_score *= 0.45
    if bottom_clipped:
        clearance_score *= 0.65
    if left_clipped or right_clipped:
        clearance_score *= 0.70

    return {
        "clearance_score": max(0.0, min(1.0, clearance_score)),
        "top_clipped": top_clipped,
        "bottom_clipped": bottom_clipped,
        "left_clipped": left_clipped,
        "right_clipped": right_clipped,
        "edge_clip_count": int(top_clipped) + int(bottom_clipped) + int(left_clipped) + int(right_clipped),
    }


def assess_observation_candidate(
    obs: TrackObservation,
    asset: PhysicalPoleAsset,
    cfg: dict[str, Any],
    *,
    candidate_index: int,
    max_area_px: float,
    frame_cache: BoundedFrameCache | None = None,
) -> CandidateQualityAssessment:
    """Assess a single observation as a full-pole visual candidate."""
    iw = max(1, int(obs.image_width or 1))
    ih = max(1, int(obs.image_height or 1))
    x1, y1, x2, y2 = [float(v) for v in obs.bounding_box]
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    bbox_area = bw * bh
    aspect_ratio = (bh / bw) if bw > 1e-6 else 0.0

    telemetry = obs.telemetry if isinstance(obs.telemetry, dict) else {}
    truncated_at_tile = bool(telemetry.get("truncated_at_tile_edge", False))
    reconciliation_status = str(telemetry.get("reconciliation_status") or "")
    detection_method = telemetry.get("detection_method")
    inference_pass = telemetry.get("inference_pass")
    orig_ts = telemetry.get("original_recording_timestamp")

    provenance = {
        "asset_id": asset.asset_id,
        "internal_asset_id": asset.internal_asset_id,
        "source_video": obs.source_video,
        "source_clip_index": obs.source_clip_index,
        "source_frame_index": obs.source_frame_index,
        "frame_index": obs.frame_index,
        "playback_timestamp": obs.playback_timestamp,
        "timestamp_ms": round(float(obs.timestamp_ms), 3),
        "original_recording_timestamp": orig_ts,
        "bounding_box": [round(float(v), 2) for v in obs.bounding_box],
        "detection_confidence": round(float(obs.detection_confidence), 4),
        "detection_method": detection_method,
        "inference_pass": inference_pass,
        "truncated_at_tile_edge": truncated_at_tile,
        "crop_path": obs.crop_path,
        "evidence_frame_path": obs.evidence_frame_path,
    }

    hard_rejections: list[str] = []
    soft_warnings: list[str] = []

    if bw < 2.0 or bh < 2.0:
        hard_rejections.append("invalid_or_empty_crop")

    crop_bgr, image_source_kind = (
        load_unannotated_observation_crop(
            obs,
            crop_padding=float(cfg["crop_padding"]),
            frame_cache=frame_cache,
        )
        if "invalid_or_empty_crop" not in hard_rejections
        else (None, "invalid_bbox")
    )

    image_available = crop_bgr is not None
    measurement_mode = "image_and_metadata" if image_available else "metadata_only_no_image"

    if not image_available:
        hard_rejections.append("missing_source_image")

    if image_available and crop_bgr is not None:
        img_metrics = assess_crop_image_metrics(crop_bgr)
        eff_w = int(img_metrics["crop_width_px"])
        eff_h = int(img_metrics["crop_height_px"])
        eff_lap = float(img_metrics["effective_laplacian_variance"])
        sharpness_factor = float(img_metrics["sharpness_score"])
        exposure_factor = float(img_metrics["exposure_score"])
        for eflag in img_metrics["exposure_flags"]:
            if eflag not in soft_warnings:
                soft_warnings.append(eflag)
        upper_pixel_struct = float(img_metrics["heuristic_upper_structure_pixel_score"])
        interior_vis = float(img_metrics["heuristic_interior_visibility_score"])
    else:
        eff_w = int(round(bw))
        eff_h = int(round(bh))
        pre_sharp = float(obs.sharpness_score) if obs.sharpness_score is not None else 0.0
        eff_lap = pre_sharp
        # Conservative metadata-only sharpness credit only if precomputed, strictly zero for pixel-only signals
        sharpness_factor = (
            min(0.65, 1.0 - math.exp(-pre_sharp / 140.0)) if obs.sharpness_score is not None else 0.0
        )
        exposure_factor = 0.0
        upper_pixel_struct = 0.0
        interior_vis = 0.0
        img_metrics = {
            "crop_width_px": eff_w,
            "crop_height_px": eff_h,
            "raw_laplacian_variance": round(pre_sharp, 3) if obs.sharpness_score is not None else None,
            "effective_laplacian_variance": round(eff_lap, 3) if obs.sharpness_score is not None else None,
            "precomputed_sharpness_only": obs.sharpness_score is not None,
            "sharpness_score": round(sharpness_factor, 4),
            "exposure_score": 0.0,
            "exposure_flags": ["unmeasured_no_image"],
        }

    # Resolution checks use actual bbox size primarily (padding shouldn't mask tiny poles)
    if bw < float(cfg["min_crop_width"]) or bh < float(cfg["min_crop_height"]):
        hard_rejections.append("below_min_resolution")

    if eff_lap < float(cfg["min_sharpness"]) and (image_available or obs.sharpness_score is not None):
        hard_rejections.append("severe_motion_blur")

    if truncated_at_tile or reconciliation_status == "truncated_tile_fragment":
        hard_rejections.append("internal_tile_edge_fragment")

    # Resolution factor: rewards tall clear pole crops plus within-asset relative scale
    abs_h_score = min(1.0, bh / 320.0)
    abs_w_score = min(1.0, bw / 140.0)
    rel_area_score = min(1.0, bbox_area / max(1.0, max_area_px))
    resolution_factor = max(0.0, min(1.0, 0.50 * abs_h_score + 0.20 * abs_w_score + 0.30 * rel_area_score))
    if "below_min_resolution" in hard_rejections:
        resolution_factor = min(resolution_factor, 0.15)

    # Border truncation & completeness (heuristic)
    border_info = _border_margins_and_clips(obs)
    if border_info["top_clipped"]:
        soft_warnings.append("border_top_clipped")
    if border_info["bottom_clipped"]:
        soft_warnings.append("border_bottom_clipped")
    if border_info["left_clipped"] or border_info["right_clipped"]:
        soft_warnings.append("border_side_clipped")
    if border_info["edge_clip_count"] >= 2 or (border_info["top_clipped"] and bh < ih * 0.45):
        soft_warnings.append("severe_boundary_truncation")

    # Vertical framing ratio distinguishes full-pole views (tall) vs overhead/top views (square/compact)
    vertical_aspect_score = min(1.0, aspect_ratio / 2.2) if aspect_ratio >= 1.1 else 0.35 * min(1.0, aspect_ratio)
    is_top_view_compact = aspect_ratio < 1.15 and bh < ih * 0.32
    if is_top_view_compact:
        hard_rejections.append("likely_top_view_only")

    tile_penalty = 0.45 if truncated_at_tile else 1.0
    completeness_factor = max(
        0.0,
        min(
            1.0,
            (0.55 * border_info["clearance_score"] + 0.45 * vertical_aspect_score) * tile_penalty,
        ),
    )

    # Structure factor: combines tall vertical aspect with pixel upper-pole detail when pixels exist
    if image_available:
        structure_factor = max(0.0, min(1.0, 0.50 * upper_pixel_struct + 0.50 * vertical_aspect_score))
    else:
        structure_factor = round(0.50 * vertical_aspect_score, 4)

    # Detection confidence & mild heuristic occlusion adjustment
    conf = max(0.0, min(1.0, float(obs.detection_confidence)))
    if conf < 0.40:
        soft_warnings.append("low_detection_confidence")
    if image_available:
        conf_vis_factor = max(0.0, min(1.0, 0.70 * conf + 0.30 * interior_vis))
    else:
        conf_vis_factor = round(0.70 * conf, 4)

    weights = cfg["weights"]
    weighted_total = (
        weights["sharpness"] * sharpness_factor
        + weights["resolution"] * resolution_factor
        + weights["completeness"] * completeness_factor
        + weights["exposure"] * exposure_factor
        + weights["structure"] * structure_factor
        + weights["confidence"] * conf_vis_factor
    )

    # Penalize missing source imagery cleanly so pixel-verified candidates outrank missing files
    if not image_available:
        weighted_total *= 0.65

    # Soft truncation / exposure penalties
    if "severe_boundary_truncation" in soft_warnings:
        weighted_total *= 0.75
    if "severe_exposure_issue" in soft_warnings:
        weighted_total *= 0.80

    if getattr(asset, "review_required", False):
        soft_warnings.append("ambiguous_asset_identity")

    quality_score = max(0.0, min(1.0, weighted_total))
    eligible = len(hard_rejections) == 0

    return CandidateQualityAssessment(
        observation=obs,
        candidate_index=candidate_index,
        quality_score=quality_score,
        eligible=eligible,
        hard_rejection_reasons=hard_rejections,
        soft_warning_reasons=soft_warnings,
        image_available=image_available,
        image_source_kind=image_source_kind,
        measurement_mode=measurement_mode,
        factor_scores={
            "sharpness": sharpness_factor,
            "resolution": resolution_factor,
            "completeness_heuristic": completeness_factor,
            "exposure": exposure_factor,
            "upper_structure_heuristic": structure_factor,
            "confidence_visibility": conf_vis_factor,
        },
        measured_metrics={
            "bbox_width_px": round(bw, 1),
            "bbox_height_px": round(bh, 1),
            "bbox_area_px": round(bbox_area, 1),
            "aspect_ratio_h_over_w": round(aspect_ratio, 3),
            **img_metrics,
        },
        heuristics={
            "border_info": border_info,
            "likely_top_view_compact": is_top_view_compact,
            "completeness_note": "heuristic_edge_clearance_and_vertical_aspect_estimate",
            "upper_structure_note": "heuristic_upper_region_gradient_estimate",
            "occlusion_note": "heuristic_confidence_and_interior_contrast_estimate",
        },
        provenance=provenance,
    )


def _rank_key(c: CandidateQualityAssessment) -> tuple:
    eff_h = float(c.measured_metrics.get("bbox_height_px") or 0.0)
    eff_lap = float(c.measured_metrics.get("effective_laplacian_variance") or 0.0)
    conf = float(c.observation.detection_confidence)
    return (
        1 if c.image_available else 0,
        round(c.quality_score, 6),
        round(eff_h, 2),
        round(eff_lap, 2),
        round(conf, 4),
        -int(c.observation.frame_index),
        -int(c.candidate_index),
    )


def _deduplicate_observations(observations: list[TrackObservation]) -> list[TrackObservation]:
    seen: set[tuple] = set()
    unique: list[TrackObservation] = []
    for obs in observations:
        key = (
            str(obs.source_video),
            int(obs.source_frame_index),
            int(obs.frame_index),
            tuple(round(float(v), 1) for v in obs.bounding_box),
        )
        if key not in seen:
            seen.add(key)
            unique.append(obs)
    return unique


def select_best_full_pole_observation(
    asset: PhysicalPoleAsset,
    *,
    config: dict[str, Any] | None = None,
    frame_cache: BoundedFrameCache | None = None,
) -> dict[str, Any]:
    """
    Evaluate all candidate observations of a resolved PhysicalPoleAsset and select
    the best full-pole observation with quality scoring, fallback handling, and provenance.
    """
    cfg = resolve_full_view_selection_config(config)
    cache = frame_cache if frame_cache is not None else BoundedFrameCache(max_entries=16)

    candidates_raw = _deduplicate_observations(list(asset.observations))
    if not candidates_raw:
        raise ValueError(f"PhysicalPoleAsset {asset.asset_id} has zero observations for full-pole selection.")

    areas = [
        max(1.0, (float(o.bounding_box[2]) - float(o.bounding_box[0])) * (float(o.bounding_box[3]) - float(o.bounding_box[1])))
        for o in candidates_raw
    ]
    max_area_px = max(areas) if areas else 1.0

    assessments = [
        assess_observation_candidate(
            obs,
            asset,
            cfg,
            candidate_index=idx,
            max_area_px=max_area_px,
            frame_cache=cache,
        )
        for idx, obs in enumerate(candidates_raw)
    ]

    eligible = [a for a in assessments if a.eligible]
    rejected = [a for a in assessments if not a.eligible]

    eligible.sort(key=_rank_key, reverse=True)
    rejected.sort(key=_rank_key, reverse=True)

    is_fallback = False
    if eligible:
        selected = eligible[0]
        ordered_pool = eligible + rejected
    else:
        # Prefer non-corrupt candidates over invalid bboxes during fallback
        non_corrupt = [a for a in rejected if "invalid_or_empty_crop" not in a.hard_rejection_reasons]
        selected = (non_corrupt[0] if non_corrupt else rejected[0])
        is_fallback = True
        ordered_pool = rejected

    low_quality = selected.quality_score < float(cfg["min_quality_score"])
    critical_warnings = [
        w
        for w in selected.soft_warning_reasons
        if w in {"severe_boundary_truncation", "severe_exposure_issue", "ambiguous_asset_identity"}
    ]
    requires_full_view_review = bool(is_fallback or low_quality or critical_warnings or not selected.image_available)

    review_reasons: list[str] = []
    if is_fallback:
        rejection_union = sorted({r for a in assessments for r in a.hard_rejection_reasons})
        review_reasons.append(
            f"No eligible full-pole candidate passed hard quality gates ({', '.join(rejection_union) or 'fallback'}); selected best fallback."
        )
    if not selected.image_available:
        review_reasons.append("Source crop or unannotated frame was unavailable on disk during quality assessment.")
    if low_quality:
        review_reasons.append(
            f"Full-pole quality score {selected.quality_score:.3f} is below configured minimum {cfg['min_quality_score']:.2f}."
        )
    for w in critical_warnings:
        review_reasons.append(f"Selected full-pole candidate carries warning: {w}.")

    if is_fallback:
        selection_status = "fallback_selected_needs_review"
    elif requires_full_view_review:
        selection_status = "selected_low_quality_needs_review"
    else:
        selection_status = "selected_eligible"

    max_alts = int(cfg["max_alternatives"])
    alternatives = [
        {
            "rank": rank_idx,
            "quality_score": round(a.quality_score, 4),
            "eligible": a.eligible,
            "hard_rejection_reasons": list(a.hard_rejection_reasons),
            "soft_warning_reasons": list(a.soft_warning_reasons),
            "measurement_mode": a.measurement_mode,
            "frame_index": a.observation.frame_index,
            "source_frame_index": a.observation.source_frame_index,
            "source_video": a.observation.source_video,
            "source_clip_index": a.observation.source_clip_index,
            "playback_timestamp": a.observation.playback_timestamp,
            "bounding_box": [round(float(v), 2) for v in a.observation.bounding_box],
        }
        for rank_idx, a in enumerate(ordered_pool[1 : 1 + max_alts], start=2)
    ]

    rejection_reason_counts: dict[str, int] = {}
    for a in assessments:
        for reason in a.hard_rejection_reasons:
            rejection_reason_counts[reason] = rejection_reason_counts.get(reason, 0) + 1

    return {
        "asset_id": asset.asset_id,
        "internal_asset_id": asset.internal_asset_id,
        "selected_observation": selected.observation,
        "selected_assessment": selected,
        "quality_score": round(selected.quality_score, 4),
        "selection_status": selection_status,
        "is_fallback": is_fallback,
        "requires_full_view_review": requires_full_view_review,
        "review_reason": " ".join(review_reasons) if review_reasons else None,
        "total_candidates_evaluated": len(assessments),
        "eligible_candidates_count": len(eligible),
        "rejected_candidates_count": len(rejected),
        "rejection_reason_counts": rejection_reason_counts,
        "alternative_candidates": alternatives,
        "all_candidates": [a.to_summary_dict() for a in assessments],
        "config_used": cfg,
    }


def build_full_view_selection_report(
    outcomes: list[dict[str, Any]],
    *,
    config: dict[str, Any] | None = None,
    processing_duration_s: float = 0.0,
) -> dict[str, Any]:
    """Build session/run-level Phase 5A full-pole selection diagnostics report."""
    cfg = resolve_full_view_selection_config(config)
    scores = [float(o.get("quality_score") or 0.0) for o in outcomes]
    agg_rejections: dict[str, int] = {}
    for o in outcomes:
        for reason, cnt in (o.get("rejection_reason_counts") or {}).items():
            agg_rejections[reason] = agg_rejections.get(reason, 0) + int(cnt)

    total_assets = len(outcomes)
    eligible_selected = sum(1 for o in outcomes if o.get("selection_status") == "selected_eligible")
    low_quality_selected = sum(
        1 for o in outcomes if o.get("selection_status") == "selected_low_quality_needs_review"
    )
    fallback_selected = sum(1 for o in outcomes if o.get("selection_status") == "fallback_selected_needs_review")
    review_flagged = sum(1 for o in outcomes if o.get("requires_full_view_review"))
    image_verified = sum(
        1 for o in outcomes if (o.get("selected_assessment") and o["selected_assessment"].image_available)
        or o.get("selected_image_available")
    )

    return {
        "phase": "phase_5a_full_pole_selection",
        "config": cfg,
        "summary": {
            "total_assets": total_assets,
            "selected_eligible_count": eligible_selected,
            "selected_low_quality_review_count": low_quality_selected,
            "fallback_selected_count": fallback_selected,
            "requires_full_view_review_count": review_flagged,
            "image_verified_selection_count": image_verified,
            "total_candidates_evaluated": sum(int(o.get("total_candidates_evaluated") or 0) for o in outcomes),
            "total_eligible_candidates": sum(int(o.get("eligible_candidates_count") or 0) for o in outcomes),
            "total_rejected_candidates": sum(int(o.get("rejected_candidates_count") or 0) for o in outcomes),
            "candidate_rejection_counts": agg_rejections,
            "quality_score_stats": {
                "min": round(min(scores), 4) if scores else None,
                "mean": round(statistics.mean(scores), 4) if scores else None,
                "median": round(statistics.median(scores), 4) if scores else None,
                "max": round(max(scores), 4) if scores else None,
            },
            "processing_duration_s": round(max(0.0, float(processing_duration_s)), 4),
        },
        "assets": [
            {
                "asset_id": o.get("asset_id"),
                "internal_asset_id": o.get("internal_asset_id"),
                "selection_status": o.get("selection_status"),
                "quality_score": o.get("quality_score"),
                "is_fallback": bool(o.get("is_fallback")),
                "requires_full_view_review": bool(o.get("requires_full_view_review")),
                "review_reason": o.get("review_reason"),
                "total_candidates_evaluated": o.get("total_candidates_evaluated"),
                "eligible_candidates_count": o.get("eligible_candidates_count"),
                "selected_provenance": (
                    o["selected_assessment"].provenance
                    if o.get("selected_assessment") is not None
                    else o.get("selected_provenance")
                ),
                "alternative_candidates": o.get("alternative_candidates") or [],
            }
            for o in outcomes
        ],
        "metrics_scope_note": (
            "Quality scores measure image sharpness, exposure, crop resolution, and heuristic framing/structure "
            "completeness using experimental initial weights. They do not measure or guarantee true classification accuracy."
        ),
    }


def save_full_view_selection_artifacts(
    outcomes: list[dict[str, Any]],
    report: dict[str, Any],
    output_dir: Path,
) -> dict[str, str]:
    """Persist full_view_selection_report.json and full_view_candidates.jsonl under output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "full_view_selection_report.json"
    candidates_path = output_dir / "full_view_candidates.jsonl"

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with candidates_path.open("w", encoding="utf-8") as fh:
        for o in outcomes:
            aid = o.get("asset_id")
            status = o.get("selection_status")
            selected_idx = (
                o["selected_assessment"].candidate_index
                if o.get("selected_assessment") is not None
                else None
            )
            for cand in o.get("all_candidates") or []:
                row = {
                    "asset_id": aid,
                    "internal_asset_id": o.get("internal_asset_id"),
                    "selection_status": status,
                    "is_selected": cand.get("candidate_index") == selected_idx,
                    **cand,
                }
                fh.write(json.dumps(row) + "\n")

    return {
        "full_view_selection_report_json": str(report_path),
        "full_view_candidates_jsonl": str(candidates_path),
    }
