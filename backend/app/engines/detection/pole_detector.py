"""Electrical pole detection engine with validation, NMS, and optional tiling."""

from __future__ import annotations

import inspect
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.core.config import settings
from backend.app.engines.models.base import BaseDetectorAdapter, RawDetection


@dataclass
class PoleDetectionRecord:
    """Validated electrical pole detection associated with a video frame."""

    detection_id: str
    frame_index: int
    source_frame_index: int
    timestamp_ms: float
    playback_timestamp: str
    bounding_box: list[float]  # [x1, y1, x2, y2] in original frame coordinates
    detection_confidence: float
    detected_class: str
    source_video: str
    source_clip_index: int
    image_width: int
    image_height: int
    sharpness_score: float | None = None
    crop_path: str | None = None
    evidence_frame_path: str | None = None
    source_video_filename: str | None = None
    source_playback_timestamp: str | None = None
    master_playback_timestamp: str | None = None
    effective_inference_resolution: str | None = None
    detection_method: str | None = None
    inference_duration_ms: float | None = None
    synchronization_status: str | None = None
    candidate_quality: str | None = None
    inference_pass: str = "primary"
    recovery_trigger_reason: str | None = None
    recovery_window_id: str | None = None
    reconciliation_status: str | None = None
    source_pass_types: list[str] | None = None
    tile_id: str | None = None
    tile_bounds: list[int] | None = None
    truncated_at_tile_edge: bool = False
    raw_candidate_count: int = 1
    acceptance_status: str = "accepted"
    threshold_applied: float | None = None
    confidence_tier: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def classify_detection_confidence_tier(
    confidence: float,
    *,
    acceptance_threshold: float = 0.50,
    strong_threshold: float = 0.70,
    collection_threshold: float = 0.25,
    support_threshold: float = 0.35,
    filtering_mode: str = "two_stage_collect",
) -> dict[str, Any]:
    """
    Categorize a detection confidence score into explicit experimental tiers.

    Tiers (experimental starting thresholds):
    - strong_candidate (>= strong_threshold, e.g. 0.70): normal tracking, still requires verification
    - moderate_candidate (acceptance <= conf < strong, e.g. 0.50..0.70): preserved for tracking & review
    - weak_support_candidate / weak_recovery_candidate (collection <= conf < acceptance, e.g. 0.25..0.50):
      collected in two-stage/recovery modes; may support established tracks (>= support_threshold)
      but never independently creates normal accepted assets without qualifying evidence
    - ignored (< collection_threshold, e.g. 0.25): ignored by default
    """
    c = float(confidence)
    if c >= float(strong_threshold):
        tier = "strong_candidate"
        band = "strong"
    elif c >= float(acceptance_threshold):
        tier = "moderate_candidate"
        band = "moderate"
    elif c >= float(support_threshold):
        tier = "weak_support_candidate"
        band = "weak"
    elif c >= float(collection_threshold):
        tier = "weak_recovery_candidate"
        band = "weak"
    else:
        tier = "ignored"
        band = "ignored"

    is_two_stage = (filtering_mode or "two_stage_collect").strip().lower() == "two_stage_collect"
    return {
        "confidence": round(c, 5),
        "confidence_tier": tier,
        "confidence_band": band,
        "eligible_for_normal_tracking": c >= float(acceptance_threshold),
        "eligible_for_track_support": bool(is_two_stage and c >= float(support_threshold)),
        "eligible_for_recovery_review": bool(c >= float(collection_threshold) and c < float(acceptance_threshold)),
        "requires_verification": True,
    }


def diagnose_and_clip_bbox(
    bbox: list[float] | tuple[float, float, float, float],
    image_width: int,
    image_height: int,
    min_size_px: float = 2.0,
) -> tuple[list[float] | None, str | None]:
    """Validate, clip to image boundaries, and return (clipped_box, rejection_reason)."""
    if len(bbox) != 4:
        return None, "invalid_bbox_length"
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None, "non_numeric_coords"
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None, "non_finite_coords"
    if x2 <= x1 or y2 <= y1:
        return None, "zero_or_negative_area"

    cx1 = max(0.0, min(float(image_width), x1))
    cy1 = max(0.0, min(float(image_height), y1))
    cx2 = max(0.0, min(float(image_width), x2))
    cy2 = max(0.0, min(float(image_height), y2))

    if cx2 <= cx1 or cy2 <= cy1:
        return None, "out_of_bounds"
    if cx2 - cx1 < min_size_px or cy2 - cy1 < min_size_px:
        return None, "below_min_size"

    return [round(cx1, 2), round(cy1, 2), round(cx2, 2), round(cy2, 2)], None


def resolve_supported_pole_classes(adapter_spec: Any | None = None) -> set[str]:
    """Return normalized supported detector class names from adapter spec."""
    if adapter_spec is not None:
        supp = getattr(adapter_spec, "supported_classes", None)
        if supp:
            cleaned = {str(v).strip().lower() for v in supp if str(v).strip()}
            if cleaned:
                return cleaned
        cmap = getattr(adapter_spec, "class_mapping", None)
        if isinstance(cmap, dict) and cmap:
            cleaned = {str(v).strip().lower() for v in cmap.values() if str(v).strip()}
            if cleaned:
                return cleaned
    return {"electrical_pole"}


def is_supported_pole_class(
    class_id: int | None,
    class_name: str | None,
    adapter_spec: Any | None = None,
) -> bool:
    """Validate detector class ID and label against configured electrical pole mapping."""
    allowed_names = resolve_supported_pole_classes(adapter_spec)
    cname = str(class_name or "").strip().lower()
    if adapter_spec is not None:
        cmap = getattr(adapter_spec, "class_mapping", None)
        if isinstance(cmap, dict) and cmap and class_id is not None:
            try:
                cid = int(class_id)
            except (TypeError, ValueError):
                return False
            if cid not in {int(k) for k in cmap.keys()}:
                return False
    return bool(cname and cname in allowed_names)


def validate_raw_detection_candidate(
    det: RawDetection,
    *,
    min_confidence: float,
    adapter_spec: Any | None = None,
    orig_width: int,
    orig_height: int,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> tuple[list[float] | None, str | None]:
    """Defensively validate confidence, detector class mapping, and bounding box bounds."""
    try:
        conf_val = float(det.confidence)
    except (TypeError, ValueError):
        return None, "invalid_detection"
    if not math.isfinite(conf_val) or conf_val < 0.0 or conf_val > 1.0:
        return None, "non_finite_confidence" if not math.isfinite(conf_val) else "invalid_detection"

    if not is_supported_pole_class(getattr(det, "class_id", None), getattr(det, "class_name", None), adapter_spec):
        return None, "unsupported_detection_class"

    if conf_val < float(min_confidence):
        return None, "below_confidence_threshold"

    bbox = getattr(det, "bounding_box", None)
    if bbox is None or len(bbox) != 4:
        return None, "invalid_bbox_length"
    try:
        bx = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None, "non_finite_coords"
    if not all(math.isfinite(v) for v in bx):
        return None, "non_finite_coords"

    scaled_box = [
        bx[0] * float(scale_x),
        bx[1] * float(scale_y),
        bx[2] * float(scale_x),
        bx[3] * float(scale_y),
    ]
    return diagnose_and_clip_bbox(scaled_box, orig_width, orig_height)


def validate_and_clip_bbox(
    bbox: list[float] | tuple[float, float, float, float],
    image_width: int,
    image_height: int,
    min_size_px: float = 2.0,
) -> list[float] | None:
    """Clip a [x1, y1, x2, y2] bounding box to image boundaries and validate non-zero area."""
    clipped, _ = diagnose_and_clip_bbox(bbox, image_width, image_height, min_size_px=min_size_px)
    return clipped


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute Intersection over Union between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def apply_nms(
    detections: list[RawDetection],
    iou_threshold: float,
) -> list[RawDetection]:
    """Apply class-agnostic Non-Maximum Suppression across raw detections."""
    if len(detections) <= 1:
        return detections
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[RawDetection] = []
    for cand in ordered:
        if all(compute_iou(cand.bounding_box, k.bounding_box) < iou_threshold for k in kept):
            kept.append(cand)
    return kept


def compute_laplacian_sharpness(image_bgr: np.ndarray) -> float:
    """Estimate crop sharpness via variance of the Laplacian (higher = sharper)."""
    if image_bgr is None or image_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def crop_pole_region(
    image_bgr: np.ndarray,
    bbox: list[float],
    pad_ratio: float = 0.05,
) -> np.ndarray:
    """Crop a detected pole region from the frame with small optional padding."""
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    px = bw * pad_ratio
    py = bh * pad_ratio
    ix1 = max(0, int(math.floor(x1 - px)))
    iy1 = max(0, int(math.floor(y1 - py)))
    ix2 = min(w, int(math.ceil(x2 + px)))
    iy2 = min(h, int(math.ceil(y2 + py)))
    return image_bgr[iy1:iy2, ix1:ix2]


def get_detector_capabilities(adapter: BaseDetectorAdapter) -> dict[str, Any]:
    """Inspect adapter capabilities for detection configuration validation."""
    if hasattr(adapter, "get_capabilities") and callable(adapter.get_capabilities):
        return dict(adapter.get_capabilities())
    arch = (getattr(adapter.spec, "architecture", "") or "").strip().lower()
    is_rtdetr = arch == "rtdetr"
    try:
        sig = inspect.signature(adapter.detect)
        params = set(sig.parameters.keys())
    except (TypeError, ValueError):
        params = set()
    return {
        "architecture": adapter.spec.architecture,
        "active_runtime": getattr(adapter, "active_runtime", "custom"),
        "resolved_device": getattr(adapter, "resolved_device", "cpu"),
        "supports_conf_threshold": "conf_threshold" in params,
        "supports_imgsz": "imgsz" in params,
        "supports_max_det": "max_det" in params,
        "supports_iou_nms": ("iou_threshold" in params) and not is_rtdetr,
        "supports_batch_inference": False,
        "max_batch_size": 1,
        "default_imgsz": max(adapter.spec.input_width, adapter.spec.input_height),
        "default_conf_threshold": adapter.spec.confidence_threshold,
        "supported_devices": ["cpu", "cuda"],
    }


def validate_detection_configuration(
    adapter: BaseDetectorAdapter,
    conf_threshold: float | None = None,
    iou_threshold: float | None = None,
    imgsz: int | None = None,
    max_det: int | None = None,
    batch_size: int | None = None,
    sampling_mode: str | None = None,
    target_sampling_fps: float | None = None,
    *,
    collection_threshold: float | None = None,
    strong_threshold: float | None = None,
    support_threshold: float | None = None,
    filtering_mode: str | None = None,
    allow_low_confidence_new_tracks: bool | None = None,
) -> dict[str, Any]:
    """Validate requested detection parameters against actual adapter capabilities."""
    caps = get_detector_capabilities(adapter)
    arch = (getattr(adapter.spec, "architecture", "") or "").strip().lower()
    is_rtdetr = arch == "rtdetr"

    eff_conf = (
        float(conf_threshold)
        if conf_threshold is not None
        else float(settings.detection_confidence_threshold)
    )
    eff_filt_mode = (filtering_mode or settings.detection_filtering_mode or "two_stage_collect").strip().lower()
    eff_collect = (
        float(collection_threshold)
        if collection_threshold is not None
        else float(settings.detection_candidate_collection_threshold)
    )
    eff_strong = (
        float(strong_threshold)
        if strong_threshold is not None
        else float(getattr(settings, "detection_strong_confidence_threshold", 0.70))
    )
    eff_support = (
        float(support_threshold)
        if support_threshold is not None
        else float(settings.tracker_low_conf_threshold)
    )
    eff_allow_low_new = (
        bool(allow_low_confidence_new_tracks)
        if allow_low_confidence_new_tracks is not None
        else bool(settings.tracker_allow_low_confidence_new_tracks)
    )
    eff_model_infer_conf = (
        min(eff_collect, eff_conf)
        if eff_filt_mode == "two_stage_collect" and eff_collect < eff_conf
        else eff_conf
    )
    eff_imgsz = int(imgsz) if imgsz is not None else int(caps["default_imgsz"])
    eff_max_det = int(max_det) if max_det is not None else settings.detection_max_detections
    eff_batch = int(batch_size) if batch_size is not None else int(getattr(adapter.spec, "batch_size", 1) or 1)

    unsupported_options: list[dict[str, Any]] = []
    warnings: list[str] = []

    if eff_conf < 0.0 or eff_conf > 1.0:
        raise ValueError(f"detection_confidence_threshold must be within [0.0, 1.0], got {eff_conf}")
    if eff_imgsz < 128:
        raise ValueError(f"detection_image_size must be >= 128, got {eff_imgsz}")
    if eff_max_det is not None and eff_max_det < 1:
        raise ValueError(f"detection_max_detections must be >= 1, got {eff_max_det}")

    if iou_threshold is not None and is_rtdetr:
        unsupported_options.append(
            {
                "option": "iou_threshold",
                "requested_value": iou_threshold,
                "reason": "RT-DETR is an end-to-end NMS-free detector; YOLO IoU NMS threshold is not applied to full-frame RT-DETR detections.",
            }
        )
        warnings.append(
            f"iou_threshold={iou_threshold} ignored for full-frame RT-DETR inference (NMS-free architecture)."
        )

    if imgsz is not None and not caps.get("supports_imgsz"):
        unsupported_options.append(
            {
                "option": "detection_image_size",
                "requested_value": imgsz,
                "reason": f"Adapter '{type(adapter).__name__}' does not accept dynamic imgsz.",
            }
        )
        warnings.append(f"detection_image_size={imgsz} is unsupported by {type(adapter).__name__}.")

    if eff_max_det is not None and not caps.get("supports_max_det"):
        unsupported_options.append(
            {
                "option": "detection_max_detections",
                "requested_value": eff_max_det,
                "reason": f"Adapter '{type(adapter).__name__}' does not expose max_det parameter.",
            }
        )
        warnings.append(f"detection_max_detections={eff_max_det} is unsupported by {type(adapter).__name__}.")

    if eff_batch > 1 and not caps.get("supports_batch_inference"):
        unsupported_options.append(
            {
                "option": "detection_batch_size",
                "requested_value": eff_batch,
                "reason": "Current frame-by-frame detection loop supports batch_size=1 only; falling back to batch_size=1.",
            }
        )
        warnings.append(f"Requested batch_size={eff_batch} exceeds max_batch_size=1; using batch_size=1.")
        eff_batch = 1

    return {
        "capabilities": caps,
        "effective_config": {
            "architecture": adapter.spec.architecture,
            "model_name": adapter.spec.name,
            "model_version": adapter.spec.model_version,
            "active_runtime": caps.get("active_runtime"),
            "device": caps.get("resolved_device"),
            "confidence_threshold": eff_conf,
            "acceptance_confidence_threshold": eff_conf,
            "model_inference_confidence_threshold": eff_model_infer_conf,
            "candidate_collection_threshold": eff_collect if eff_filt_mode == "two_stage_collect" else eff_conf,
            "strong_candidate_threshold": eff_strong,
            "existing_track_support_threshold": eff_support if eff_filt_mode == "two_stage_collect" else eff_conf,
            "allow_low_confidence_new_tracks": eff_allow_low_new,
            "filtering_mode": eff_filt_mode,
            "inference_strategy": (
                "Strategy B: Two-Stage Collection"
                if eff_filt_mode == "two_stage_collect"
                else "Strategy A: Strict Inference"
            ),
            "sub_acceptance_candidates_available_from_primary": eff_filt_mode == "two_stage_collect",
            "thresholds_experimental_note": "Experimental starting thresholds; not yet validated production thresholds.",
            "iou_threshold": None if is_rtdetr else (iou_threshold if iou_threshold is not None else settings.detection_iou_threshold),
            "imgsz": eff_imgsz,
            "max_det": eff_max_det if caps.get("supports_max_det") else None,
            "batch_size": eff_batch,
            "sampling_mode": sampling_mode,
            "target_sampling_fps": target_sampling_fps,
        },
        "unsupported_options": unsupported_options,
        "warnings": warnings,
    }


class PoleDetectorEngine:
    """Runs electrical pole detection via a registered BaseDetectorAdapter."""

    def __init__(
        self,
        adapter: BaseDetectorAdapter,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
        tile_size: int | None = None,
        tile_overlap: float | None = None,
        imgsz: int | None = None,
        crop_padding: float = 0.05,
        max_det: int | None = None,
        batch_size: int | None = None,
        *,
        acceptance_threshold: float | None = None,
        strong_threshold: float | None = None,
        candidate_collection_threshold: float | None = None,
        support_threshold: float | None = None,
        filtering_mode: str | None = None,
    ) -> None:
        self.adapter = adapter
        self._is_rtdetr = (getattr(adapter.spec, "architecture", "") or "").strip().lower() == "rtdetr"
        eff_accept = (
            float(acceptance_threshold)
            if acceptance_threshold is not None
            else (float(conf_threshold) if conf_threshold is not None else float(settings.detection_confidence_threshold))
        )
        self.acceptance_conf_threshold = eff_accept
        self.strong_conf_threshold = float(
            strong_threshold
            if strong_threshold is not None
            else getattr(settings, "detection_strong_confidence_threshold", 0.70)
        )
        if self.strong_conf_threshold < self.acceptance_conf_threshold:
            self.strong_conf_threshold = self.acceptance_conf_threshold
        self.collection_conf_threshold = float(
            candidate_collection_threshold
            if candidate_collection_threshold is not None
            else settings.detection_candidate_collection_threshold
        )
        self.filtering_mode = (filtering_mode or "strict_inference").strip().lower()
        if (
            self.filtering_mode == "two_stage_collect"
            and candidate_collection_threshold is not None
            and float(candidate_collection_threshold) < eff_accept
        ):
            self.inference_conf_threshold = float(candidate_collection_threshold)
            self.support_conf_threshold = (
                float(support_threshold) if support_threshold is not None else float(candidate_collection_threshold)
            )
            if self.support_conf_threshold > eff_accept:
                self.support_conf_threshold = eff_accept
        else:
            self.filtering_mode = "strict_inference"
            self.inference_conf_threshold = eff_accept
            self.support_conf_threshold = eff_accept
        self.conf_threshold = self.acceptance_conf_threshold
        self.iou_threshold = (
            iou_threshold
            if iou_threshold is not None
            else settings.detection_iou_threshold
        )
        self.tile_size = (
            tile_size
            if tile_size is not None
            else settings.detection_tile_size
        )
        self.tile_overlap = (
            tile_overlap
            if tile_overlap is not None
            else settings.detection_tile_overlap
        )
        self.imgsz = imgsz
        self.max_det = max_det if max_det is not None else settings.detection_max_detections
        self.batch_size = batch_size
        self.crop_padding = max(0.0, min(0.5, float(crop_padding)))
        self._created_dirs: set[Path] = set()
        self.last_rejected_candidates: list[dict[str, Any]] = []
        self.last_frame_timings: dict[str, float] = {
            "preprocess_s": 0.0,
            "inference_s": 0.0,
            "postprocess_s": 0.0,
            "crop_gen_s": 0.0,
            "crop_save_s": 0.0,
        }
        try:
            sig = inspect.signature(adapter.detect)
            self._supports_imgsz = "imgsz" in sig.parameters
            self._supports_max_det = "max_det" in sig.parameters
        except (TypeError, ValueError):
            self._supports_imgsz = False
            self._supports_max_det = False

        self.config_validation = validate_detection_configuration(
            adapter,
            conf_threshold=self.conf_threshold,
            iou_threshold=iou_threshold,
            imgsz=imgsz,
            max_det=self.max_det,
            batch_size=batch_size,
            collection_threshold=self.collection_conf_threshold,
            strong_threshold=self.strong_conf_threshold,
            support_threshold=self.support_conf_threshold,
            filtering_mode=self.filtering_mode,
        )

    def _ensure_dir(self, path: Path) -> None:
        if path not in self._created_dirs:
            path.mkdir(parents=True, exist_ok=True)
            self._created_dirs.add(path)

    def _call_adapter_detect(self, image_bgr: np.ndarray) -> list[RawDetection]:
        kwargs: dict[str, Any] = {
            "conf_threshold": self.inference_conf_threshold,
        }
        if not self._is_rtdetr:
            kwargs["iou_threshold"] = self.iou_threshold
        if self._supports_imgsz and self.imgsz is not None:
            kwargs["imgsz"] = self.imgsz
        if self._supports_max_det and self.max_det is not None:
            kwargs["max_det"] = self.max_det
        return self.adapter.detect(image_bgr, **kwargs)

    def _detect_raw(self, image_bgr: np.ndarray) -> tuple[list[RawDetection], str]:
        h, w = image_bgr.shape[:2]
        arch = (getattr(self.adapter.spec, "architecture", "") or "detector").strip().lower()
        if self.tile_size is None or (w <= self.tile_size and h <= self.tile_size):
            return self._call_adapter_detect(image_bgr), f"{arch}_full_frame"

        # Optional tiled inference for high-resolution frames
        step = max(1, int(round(self.tile_size * (1.0 - self.tile_overlap))))
        raw_all: list[RawDetection] = []
        y_starts = list(range(0, max(1, h - self.tile_size + 1), step))
        if y_starts[-1] + self.tile_size < h:
            y_starts.append(max(0, h - self.tile_size))
        x_starts = list(range(0, max(1, w - self.tile_size + 1), step))
        if x_starts[-1] + self.tile_size < w:
            x_starts.append(max(0, w - self.tile_size))

        for y0 in y_starts:
            y1 = min(h, y0 + self.tile_size)
            for x0 in x_starts:
                x1 = min(w, x0 + self.tile_size)
                tile = image_bgr[y0:y1, x0:x1]
                tile_dets = self._call_adapter_detect(tile)
                for det in tile_dets:
                    bx1, by1, bx2, by2 = det.bounding_box
                    raw_all.append(
                        RawDetection(
                            bounding_box=[bx1 + x0, by1 + y0, bx2 + x0, by2 + y0],
                            confidence=det.confidence,
                            class_id=det.class_id,
                            class_name=det.class_name,
                        )
                    )
        return apply_nms(raw_all, self.iou_threshold), f"{arch}_tiled"

    def detect_frame(
        self,
        image_bgr: np.ndarray,
        global_frame_index: int,
        source_frame_index: int,
        timestamp_ms: float,
        playback_timestamp: str,
        source_video: str,
        source_clip_index: int = 1,
        original_width: int | None = None,
        original_height: int | None = None,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        crops_dir: Path | None = None,
        evidence_dir: Path | None = None,
        original_image_bgr: np.ndarray | None = None,
        source_playback_timestamp: str | None = None,
        master_playback_timestamp: str | None = None,
        synchronization_status: str | None = None,
        inference_pass: str = "primary",
        recovery_trigger_reason: str | None = None,
        recovery_window_id: str | None = None,
    ) -> list[PoleDetectionRecord]:
        """Detect poles in a decoded frame and return validated PoleDetectionRecords."""
        img_h, img_w = image_bgr.shape[:2]
        crop_source = original_image_bgr if original_image_bgr is not None else image_bgr
        orig_h, orig_w = (
            (original_height, original_width)
            if (original_width and original_height)
            else (crop_source.shape[0], crop_source.shape[1])
        )
        eff_scale_x = (
            orig_w / float(img_w)
            if (scale_x == 1.0 and orig_w != img_w and img_w > 0)
            else float(scale_x)
        )
        eff_scale_y = (
            orig_h / float(img_h)
            if (scale_y == 1.0 and orig_h != img_h and img_h > 0)
            else float(scale_y)
        )

        t_raw0 = time.perf_counter()
        raw, detection_method = self._detect_raw(image_bgr)
        t_raw1 = time.perf_counter()
        adapter_timings = getattr(self.adapter, "last_infer_timings", None)
        if isinstance(adapter_timings, dict) and (
            adapter_timings.get("inference_s", 0.0) > 0.0
            or adapter_timings.get("preprocess_s", 0.0) > 0.0
        ):
            preprocess_s = float(adapter_timings.get("preprocess_s", 0.0))
            inference_s = float(adapter_timings.get("inference_s", 0.0))
            postprocess_s = float(adapter_timings.get("postprocess_s", 0.0))
        else:
            preprocess_s = 0.0
            inference_s = max(0.0, t_raw1 - t_raw0)
            postprocess_s = 0.0

        t_post0 = time.perf_counter()
        rejected: list[dict[str, Any]] = []
        valid_pairs: list[tuple[RawDetection, list[float]]] = []
        min_keep_conf = (
            self.support_conf_threshold
            if self.filtering_mode == "two_stage_collect"
            else self.acceptance_conf_threshold
        )
        for d in raw:
            clipped_orig, reject_reason = validate_raw_detection_candidate(
                d,
                min_confidence=min_keep_conf,
                adapter_spec=getattr(self.adapter, "spec", None),
                orig_width=orig_w,
                orig_height=orig_h,
                scale_x=eff_scale_x,
                scale_y=eff_scale_y,
            )
            if clipped_orig is None:
                try:
                    raw_c = round(float(d.confidence), 5) if math.isfinite(float(d.confidence)) else None
                except (TypeError, ValueError):
                    raw_c = None
                rejected.append(
                    {
                        "reason": reject_reason or "invalid_detection",
                        "confidence": raw_c,
                        "detected_class": getattr(d, "class_name", None),
                        "class_id": getattr(d, "class_id", None),
                        "bounding_box": list(d.bounding_box) if getattr(d, "bounding_box", None) is not None else [],
                        "source": inference_pass,
                    }
                )
                continue
            valid_pairs.append((d, clipped_orig))

        # Preserve overlapping/nearby RT-DETR predictions; only apply YOLO IoU NMS on non-RT-DETR full-frame detectors
        if not self._is_rtdetr and detection_method.endswith("_full_frame") and len(valid_pairs) > 1:
            raw_for_nms = [
                RawDetection(
                    bounding_box=box,
                    confidence=det.confidence,
                    class_id=det.class_id,
                    class_name=det.class_name,
                )
                for det, box in valid_pairs
            ]
            kept_nms = apply_nms(raw_for_nms, self.iou_threshold)
            kept_set = {(tuple(k.bounding_box), round(float(k.confidence), 6)) for k in kept_nms}
            before_nms = len(valid_pairs)
            valid_pairs = [
                (det, box)
                for det, box in valid_pairs
                if (tuple(box), round(float(det.confidence), 6)) in kept_set
            ]
            if len(valid_pairs) < before_nms:
                rejected.append(
                    {
                        "reason": "suppressed_by_yolo_nms",
                        "suppressed_count": before_nms - len(valid_pairs),
                    }
                )
        postprocess_s += max(0.0, time.perf_counter() - t_post0)

        crop_gen_s = 0.0
        crop_save_s = 0.0
        records: list[PoleDetectionRecord] = []
        evidence_path_str: str | None = None

        eff_res_val = getattr(self.adapter, "last_effective_imgsz", None) or self.imgsz
        eff_res_str = (
            f"{eff_res_val}x{eff_res_val}"
            if eff_res_val is not None
            else f"{img_w}x{img_h}"
        )
        infer_dur_ms = round((preprocess_s + inference_s + postprocess_s) * 1000.0, 3)
        low_conf_cutoff = max(self.acceptance_conf_threshold, 0.35)
        src_video_name = Path(source_video).name if source_video else None
        master_ts = master_playback_timestamp or playback_timestamp

        valid_boxes_for_ev = list(valid_pairs)

        accepted_for_ev = [
            pair for pair in valid_boxes_for_ev if float(pair[0].confidence) >= self.acceptance_conf_threshold
        ]
        if accepted_for_ev and evidence_dir is not None:
            t_ev0 = time.perf_counter()
            self._ensure_dir(evidence_dir)
            ev_path = evidence_dir / f"frame_{global_frame_index:07d}.jpg"
            if not ev_path.exists():
                cv2.imwrite(str(ev_path), crop_source, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            evidence_path_str = str(ev_path)
            crop_save_s += max(0.0, time.perf_counter() - t_ev0)

        for idx, (det, clipped_orig) in enumerate(valid_boxes_for_ev, start=1):
            t_cg0 = time.perf_counter()
            conf_val = round(float(det.confidence), 5)
            is_accepted = conf_val >= self.acceptance_conf_threshold
            # Never crop or create heavy visual assets for unaccepted support-only candidates
            if is_accepted:
                crop_bgr = crop_pole_region(crop_source, clipped_orig, pad_ratio=self.crop_padding)
                if crop_bgr is None or crop_bgr.size == 0:
                    rejected.append(
                        {
                            "reason": "empty_crop",
                            "bounding_box": clipped_orig,
                            "confidence": conf_val,
                        }
                    )
                    crop_gen_s += max(0.0, time.perf_counter() - t_cg0)
                    continue
                sharpness = compute_laplacian_sharpness(crop_bgr)
            else:
                crop_bgr = None
                sharpness = None
            crop_gen_s += max(0.0, time.perf_counter() - t_cg0)

            det_id = f"det_{global_frame_index:07d}_{idx:02d}"
            crop_path_str: str | None = None
            if is_accepted and crop_bgr is not None and crops_dir is not None:
                t_cs0 = time.perf_counter()
                self._ensure_dir(crops_dir)
                c_path = crops_dir / f"{det_id}.jpg"
                if cv2.imwrite(str(c_path), crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95]) and c_path.stat().st_size > 0:
                    crop_path_str = str(c_path)
                crop_save_s += max(0.0, time.perf_counter() - t_cs0)

            cand_tier = classify_detection_confidence_tier(
                conf_val,
                acceptance_threshold=self.acceptance_conf_threshold,
                strong_threshold=self.strong_conf_threshold,
                collection_threshold=self.collection_conf_threshold,
                support_threshold=self.support_conf_threshold,
                filtering_mode=self.filtering_mode,
            )
            cand_quality = (
                "low_confidence_support_candidate"
                if not is_accepted
                else (
                    "low_confidence_candidate"
                    if conf_val < low_conf_cutoff
                    else ("moderate_confidence_candidate" if conf_val < self.strong_conf_threshold else "strong_candidate")
                )
            )

            records.append(
                PoleDetectionRecord(
                    detection_id=det_id,
                    frame_index=global_frame_index,
                    source_frame_index=source_frame_index,
                    timestamp_ms=round(timestamp_ms, 3),
                    playback_timestamp=playback_timestamp,
                    bounding_box=clipped_orig,
                    detection_confidence=conf_val,
                    detected_class=det.class_name,
                    source_video=source_video,
                    source_clip_index=source_clip_index,
                    image_width=orig_w,
                    image_height=orig_h,
                    sharpness_score=round(sharpness, 3) if sharpness is not None else None,
                    crop_path=crop_path_str,
                    evidence_frame_path=evidence_path_str if is_accepted else None,
                    source_video_filename=src_video_name,
                    source_playback_timestamp=source_playback_timestamp,
                    master_playback_timestamp=master_ts,
                    effective_inference_resolution=eff_res_str,
                    detection_method=detection_method,
                    inference_duration_ms=infer_dur_ms,
                    synchronization_status=synchronization_status,
                    candidate_quality=cand_quality,
                    inference_pass=inference_pass,
                    recovery_trigger_reason=recovery_trigger_reason,
                    recovery_window_id=recovery_window_id,
                    acceptance_status="accepted" if is_accepted else "support_candidate",
                    threshold_applied=self.acceptance_conf_threshold,
                    confidence_tier=cand_tier["confidence_tier"],
                )
            )

        self.last_rejected_candidates = rejected
        self.last_frame_timings = {
            "preprocess_s": preprocess_s,
            "inference_s": inference_s,
            "postprocess_s": postprocess_s,
            "crop_gen_s": crop_gen_s,
            "crop_save_s": crop_save_s,
        }
        return records

    def detect_high_res_raw(
        self,
        original_image_bgr: np.ndarray,
        imgsz: int,
        conf_threshold: float | None = None,
        call_id: str = "high_res_0",
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, float]]:
        """
        Run higher-resolution full-frame inference on the untouched original frame using
        the existing loaded adapter without double-scaling coordinates.
        """
        orig_h, orig_w = original_image_bgr.shape[:2]
        arch = (getattr(self.adapter.spec, "architecture", "") or "detector").strip().lower()
        eff_accept = self.acceptance_conf_threshold if conf_threshold is None else float(conf_threshold)
        eff_infer_conf = (
            min(self.inference_conf_threshold, eff_accept)
            if self.filtering_mode == "two_stage_collect"
            else eff_accept
        )
        eff_min_keep = (
            min(self.support_conf_threshold, eff_accept)
            if self.filtering_mode == "two_stage_collect"
            else eff_accept
        )

        kwargs: dict[str, Any] = {"conf_threshold": eff_infer_conf}
        if not self._is_rtdetr:
            kwargs["iou_threshold"] = self.iou_threshold
        if self._supports_imgsz:
            kwargs["imgsz"] = int(imgsz)
        if self._supports_max_det and self.max_det is not None:
            kwargs["max_det"] = self.max_det

        t0 = time.perf_counter()
        raw = self.adapter.detect(original_image_bgr, **kwargs)
        wall_s = max(0.0, time.perf_counter() - t0)
        timings = getattr(self.adapter, "last_infer_timings", None)
        if isinstance(timings, dict) and (timings.get("inference_s", 0.0) > 0.0 or timings.get("preprocess_s", 0.0) > 0.0):
            t_summary = {
                "preprocess_s": float(timings.get("preprocess_s", 0.0)),
                "inference_s": float(timings.get("inference_s", 0.0)),
                "postprocess_s": float(timings.get("postprocess_s", 0.0)),
            }
        else:
            t_summary = {"preprocess_s": 0.0, "inference_s": wall_s, "postprocess_s": 0.0}

        rejected: list[dict[str, Any]] = []
        candidates: list[dict[str, Any]] = []
        eff_res_val = getattr(self.adapter, "last_effective_imgsz", None) or int(imgsz)
        eff_res_str = f"{eff_res_val}x{eff_res_val}"

        # Ultralytics and compliant adapters return xyxy directly in original_image_bgr coords -> scale = 1.0
        for det in raw:
            clipped, reason = validate_raw_detection_candidate(
                det,
                min_confidence=eff_min_keep,
                adapter_spec=getattr(self.adapter, "spec", None),
                orig_width=orig_w,
                orig_height=orig_h,
            )
            if clipped is None:
                rejected.append(
                    {
                        "reason": reason or "invalid_detection",
                        "source": "high_res",
                        "confidence": round(float(det.confidence), 5) if isinstance(det.confidence, (int, float)) and math.isfinite(float(det.confidence)) else None,
                        "detected_class": getattr(det, "class_name", None),
                    }
                )
                continue
            candidates.append(
                {
                    "bounding_box": clipped,
                    "confidence": float(det.confidence),
                    "class_name": det.class_name,
                    "class_id": int(det.class_id),
                    "acceptance_status": "accepted" if float(det.confidence) >= eff_accept else "support_candidate",
                    "source_pass_type": "high_res_full_frame",
                    "detection_method": f"{arch}_high_res_full_frame",
                    "effective_inference_resolution": eff_res_str,
                    "inference_pass": "secondary_high_res",
                    "inference_call_id": call_id,
                    "tile_id": None,
                    "tile_bounds": None,
                    "truncated_at_tile_edge": False,
                    "truncated_edges": [],
                    "inference_duration_ms": round(sum(t_summary.values()) * 1000.0, 3),
                }
            )
        return candidates, rejected, t_summary

    def detect_tiled_raw(
        self,
        original_image_bgr: np.ndarray,
        tile_width: int = 1280,
        tile_height: int = 1280,
        overlap_x: float = 0.20,
        overlap_y: float = 0.20,
        tile_conf_threshold: float | None = None,
        tile_imgsz: int | None = None,
        max_tiles: int | None = None,
        max_calls_remaining: int | None = None,
        priority_boxes: list[list[float]] | None = None,
        cancel_check: Any | None = None,
        call_prefix: str = "tiled",
    ) -> dict[str, Any]:
        """
        Execute SAHI-style sequential overlapping tiled inference on the untouched original frame.

        Performs cancellation checks between tile calls, clips boxes strictly, prevents double
        scaling, and preserves tile provenance and internal boundary-truncation flags.
        """
        from backend.app.engines.detection.selective_inference import (
            generate_tile_grid,
            map_tile_box_to_original_frame,
            select_tiles_for_frame,
        )

        orig_h, orig_w = original_image_bgr.shape[:2]
        arch = (getattr(self.adapter.spec, "architecture", "") or "detector").strip().lower()
        eff_accept = self.acceptance_conf_threshold if tile_conf_threshold is None else float(tile_conf_threshold)
        eff_infer_conf = (
            min(self.inference_conf_threshold, eff_accept)
            if self.filtering_mode == "two_stage_collect"
            else eff_accept
        )
        eff_min_keep = (
            min(self.support_conf_threshold, eff_accept)
            if self.filtering_mode == "two_stage_collect"
            else eff_accept
        )

        full_grid = generate_tile_grid(
            frame_width=orig_w,
            frame_height=orig_h,
            tile_width=tile_width,
            tile_height=tile_height,
            overlap_x=overlap_x,
            overlap_y=overlap_y,
        )
        eff_tile_cap = max_tiles
        if max_calls_remaining is not None:
            eff_tile_cap = (
                int(max_calls_remaining)
                if eff_tile_cap is None
                else min(int(eff_tile_cap), int(max_calls_remaining))
            )
        selected_tiles, complete_coverage = select_tiles_for_frame(
            full_grid,
            max_tiles=eff_tile_cap,
            priority_boxes=priority_boxes,
        )

        candidates: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        tiles_processed = 0
        cancelled = False
        timings_total = {"preprocess_s": 0.0, "inference_s": 0.0, "postprocess_s": 0.0}

        for tile in selected_tiles:
            if cancel_check and cancel_check():
                cancelled = True
                break
            x1, y1, x2, y2 = tile["x1"], tile["y1"], tile["x2"], tile["y2"]
            tile_view = original_image_bgr[y1:y2, x1:x2]
            if tile_view.size == 0:
                continue

            kwargs: dict[str, Any] = {"conf_threshold": eff_infer_conf}
            if not self._is_rtdetr:
                kwargs["iou_threshold"] = self.iou_threshold
            if self._supports_imgsz:
                # Never upscale small tiles unnecessarily beyond configured adapter imgsz
                req_imgsz = tile_imgsz or self.imgsz or max(self.adapter.spec.input_width, self.adapter.spec.input_height)
                kwargs["imgsz"] = int(req_imgsz)
            if self._supports_max_det and self.max_det is not None:
                kwargs["max_det"] = self.max_det

            t0 = time.perf_counter()
            raw_tile = self.adapter.detect(tile_view, **kwargs)
            wall_s = max(0.0, time.perf_counter() - t0)
            tiles_processed += 1

            at = getattr(self.adapter, "last_infer_timings", None)
            if isinstance(at, dict) and (at.get("inference_s", 0.0) > 0.0 or at.get("preprocess_s", 0.0) > 0.0):
                t_pre = float(at.get("preprocess_s", 0.0))
                t_inf = float(at.get("inference_s", 0.0))
                t_post = float(at.get("postprocess_s", 0.0))
            else:
                t_pre, t_inf, t_post = 0.0, wall_s, 0.0
            timings_total["preprocess_s"] += t_pre
            timings_total["inference_s"] += t_inf
            timings_total["postprocess_s"] += t_post

            eff_res_val = getattr(self.adapter, "last_effective_imgsz", None) or kwargs.get("imgsz") or max(tile["width"], tile["height"])
            eff_res_str = f"{eff_res_val}x{eff_res_val}"
            call_id = f"{call_prefix}_{tile['tile_id']}"

            for det in raw_tile:
                try:
                    c_f = float(det.confidence)
                except (TypeError, ValueError):
                    rejected.append({"reason": "invalid_detection", "source": "tiled", "tile_id": tile["tile_id"]})
                    continue
                if not math.isfinite(c_f) or c_f < 0.0 or c_f > 1.0:
                    rejected.append({"reason": "non_finite_confidence" if not math.isfinite(c_f) else "invalid_detection", "source": "tiled", "tile_id": tile["tile_id"]})
                    continue
                if not is_supported_pole_class(getattr(det, "class_id", None), getattr(det, "class_name", None), getattr(self.adapter, "spec", None)):
                    rejected.append({"reason": "unsupported_detection_class", "source": "tiled", "tile_id": tile["tile_id"], "detected_class": getattr(det, "class_name", None)})
                    continue
                if c_f < eff_min_keep:
                    rejected.append({"reason": "below_confidence_threshold", "source": "tiled", "tile_id": tile["tile_id"], "confidence": round(c_f, 5)})
                    continue

                mapped = map_tile_box_to_original_frame(
                    det.bounding_box,
                    tile=tile,
                    frame_width=orig_w,
                    frame_height=orig_h,
                )
                if not mapped["valid"]:
                    rejected.append(
                        {
                            "reason": mapped["reason"] or "invalid_tile_bbox",
                            "source": "tiled",
                            "tile_id": tile["tile_id"],
                        }
                    )
                    continue

                candidates.append(
                    {
                        "bounding_box": mapped["bounding_box"],
                        "confidence": c_f,
                        "class_name": det.class_name,
                        "class_id": int(det.class_id),
                        "acceptance_status": "accepted" if c_f >= eff_accept else "support_candidate",
                        "source_pass_type": "tiled",
                        "detection_method": f"{arch}_sahi_tiled",
                        "effective_inference_resolution": eff_res_str,
                        "inference_pass": "secondary_tiled",
                        "inference_call_id": call_id,
                        "tile_id": tile["tile_id"],
                        "tile_bounds": [x1, y1, x2, y2],
                        "truncated_at_tile_edge": bool(mapped["truncated_at_tile_edge"]),
                        "truncated_edges": list(mapped["truncated_edges"]),
                        "inference_duration_ms": round((t_pre + t_inf + t_post) * 1000.0, 3),
                    }
                )

        return {
            "candidates": candidates,
            "rejected": rejected,
            "tiles_generated": len(full_grid),
            "tiles_selected": len(selected_tiles),
            "tiles_processed": tiles_processed,
            "complete_grid_coverage": complete_coverage and not cancelled,
            "cancelled": cancelled,
            "timings": timings_total,
        }

    def materialize_reconciled_records(
        self,
        original_image_bgr: np.ndarray,
        consolidated_candidates: list[dict[str, Any]],
        *,
        global_frame_index: int,
        source_frame_index: int,
        timestamp_ms: float,
        playback_timestamp: str,
        source_video: str,
        source_clip_index: int = 1,
        crops_dir: Path | None = None,
        evidence_dir: Path | None = None,
        source_playback_timestamp: str | None = None,
        master_playback_timestamp: str | None = None,
        synchronization_status: str | None = None,
        recovery_trigger_reason: str | None = None,
        recovery_window_id: str | None = None,
    ) -> list[PoleDetectionRecord]:
        """
        Convert consolidated same-frame candidates into validated `PoleDetectionRecord` objects,
        extracting original-resolution unannotated crops and evidence frames once per final detection.
        """
        orig_h, orig_w = original_image_bgr.shape[:2]
        src_video_name = Path(source_video).name if source_video else None
        master_ts = master_playback_timestamp or playback_timestamp
        low_conf_cutoff = max(self.acceptance_conf_threshold, 0.35)
        min_keep_conf = (
            self.support_conf_threshold
            if self.filtering_mode == "two_stage_collect"
            else self.acceptance_conf_threshold
        )

        if crops_dir is not None and crops_dir.is_dir():
            for stale in crops_dir.glob(f"det_{global_frame_index:07d}_*.jpg"):
                try:
                    stale.unlink()
                except OSError:
                    pass

        valid_entries: list[tuple[dict[str, Any], list[float]]] = []
        mat_rejected: list[dict[str, Any]] = []
        for cand in consolidated_candidates:
            c_raw = cand.get("confidence", cand.get("detection_confidence", 0.0))
            try:
                c_val = float(c_raw)
            except (TypeError, ValueError):
                mat_rejected.append({"reason": "invalid_detection", "source": "reconciled"})
                continue
            if not math.isfinite(c_val) or c_val < 0.0 or c_val > 1.0:
                mat_rejected.append({"reason": "non_finite_confidence" if not math.isfinite(c_val) else "invalid_detection", "source": "reconciled"})
                continue
            cname = str(cand.get("class_name", cand.get("detected_class", "electrical_pole")))
            cid = cand.get("class_id")
            if not is_supported_pole_class(cid, cname, getattr(self.adapter, "spec", None)):
                mat_rejected.append({"reason": "unsupported_detection_class", "source": "reconciled", "detected_class": cname})
                continue
            if c_val < min_keep_conf:
                mat_rejected.append({"reason": "below_confidence_threshold", "source": "reconciled", "confidence": round(c_val, 5)})
                continue
            clipped, reason = diagnose_and_clip_bbox(cand["bounding_box"], orig_w, orig_h)
            if clipped is None:
                mat_rejected.append({"reason": reason or "invalid_bbox", "source": "reconciled"})
                continue
            valid_entries.append((cand, clipped))
        self.last_rejected_candidates = mat_rejected

        evidence_path_str: str | None = None
        if any(float(c.get("confidence", c.get("detection_confidence", 0.0))) >= self.acceptance_conf_threshold for c, _ in valid_entries) and evidence_dir is not None:
            self._ensure_dir(evidence_dir)
            ev_path = evidence_dir / f"frame_{global_frame_index:07d}.jpg"
            if not ev_path.exists():
                cv2.imwrite(str(ev_path), original_image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            evidence_path_str = str(ev_path)

        records: list[PoleDetectionRecord] = []
        for idx, (cand, clipped_orig) in enumerate(valid_entries, start=1):
            conf_val = round(float(cand.get("confidence", cand.get("detection_confidence", 0.0))), 5)
            is_accepted = conf_val >= self.acceptance_conf_threshold
            if is_accepted:
                crop_bgr = crop_pole_region(original_image_bgr, clipped_orig, pad_ratio=self.crop_padding)
                if crop_bgr is None or crop_bgr.size == 0:
                    continue
                sharpness = compute_laplacian_sharpness(crop_bgr)
            else:
                crop_bgr = None
                sharpness = None

            det_id = f"det_{global_frame_index:07d}_{idx:02d}"
            crop_path_str: str | None = None
            if is_accepted and crop_bgr is not None and crops_dir is not None:
                self._ensure_dir(crops_dir)
                c_path = crops_dir / f"{det_id}.jpg"
                if cv2.imwrite(str(c_path), crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95]) and c_path.stat().st_size > 0:
                    crop_path_str = str(c_path)

            cand_tier = classify_detection_confidence_tier(
                conf_val,
                acceptance_threshold=self.acceptance_conf_threshold,
                strong_threshold=self.strong_conf_threshold,
                collection_threshold=self.collection_conf_threshold,
                support_threshold=self.support_conf_threshold,
                filtering_mode=self.filtering_mode,
            )
            rec_status = cand.get("reconciliation_status")
            if not is_accepted:
                cand_quality = "low_confidence_support_candidate"
            elif rec_status == "ambiguous_candidate":
                cand_quality = "ambiguous_reconciliation"
            elif conf_val < low_conf_cutoff:
                cand_quality = "low_confidence_candidate"
            elif conf_val < self.strong_conf_threshold:
                cand_quality = "moderate_confidence_candidate"
            else:
                cand_quality = "strong_candidate"

            records.append(
                PoleDetectionRecord(
                    detection_id=det_id,
                    frame_index=global_frame_index,
                    source_frame_index=source_frame_index,
                    timestamp_ms=round(timestamp_ms, 3),
                    playback_timestamp=playback_timestamp,
                    bounding_box=clipped_orig,
                    detection_confidence=conf_val,
                    detected_class=str(cand.get("class_name", cand.get("detected_class", "electrical_pole"))),
                    source_video=source_video,
                    source_clip_index=source_clip_index,
                    image_width=orig_w,
                    image_height=orig_h,
                    sharpness_score=round(sharpness, 3) if sharpness is not None else None,
                    crop_path=crop_path_str,
                    evidence_frame_path=evidence_path_str if is_accepted else None,
                    source_video_filename=src_video_name,
                    source_playback_timestamp=source_playback_timestamp,
                    master_playback_timestamp=master_ts,
                    effective_inference_resolution=cand.get("effective_inference_resolution"),
                    detection_method=cand.get("detection_method"),
                    inference_duration_ms=cand.get("inference_duration_ms"),
                    synchronization_status=synchronization_status,
                    candidate_quality=cand_quality,
                    inference_pass=str(cand.get("inference_pass") or "consolidated"),
                    recovery_trigger_reason=recovery_trigger_reason or cand.get("recovery_trigger_reason"),
                    recovery_window_id=recovery_window_id or cand.get("recovery_window_id"),
                    reconciliation_status=rec_status,
                    source_pass_types=list(cand.get("source_pass_types") or []),
                    tile_id=cand.get("tile_id"),
                    tile_bounds=list(cand["tile_bounds"]) if cand.get("tile_bounds") is not None else None,
                    truncated_at_tile_edge=bool(cand.get("truncated_at_tile_edge", False)),
                    raw_candidate_count=int(cand.get("raw_candidate_count", 1)),
                    acceptance_status="accepted" if is_accepted else "support_candidate",
                    threshold_applied=self.acceptance_conf_threshold,
                    confidence_tier=cand_tier["confidence_tier"],
                )
            )

        return records
