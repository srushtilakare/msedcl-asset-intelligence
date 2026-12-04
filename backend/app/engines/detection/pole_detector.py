"""Electrical pole detection engine with validation, NMS, and optional tiling."""

from __future__ import annotations

import inspect
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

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

    def to_dict(self) -> dict:
        return asdict(self)


def validate_and_clip_bbox(
    bbox: list[float] | tuple[float, float, float, float],
    image_width: int,
    image_height: int,
    min_size_px: float = 2.0,
) -> list[float] | None:
    """Clip a [x1, y1, x2, y2] bounding box to image boundaries and validate non-zero area."""
    if len(bbox) != 4:
        return None
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None

    cx1 = max(0.0, min(float(image_width), x1))
    cy1 = max(0.0, min(float(image_height), y1))
    cx2 = max(0.0, min(float(image_width), x2))
    cy2 = max(0.0, min(float(image_height), y2))

    if cx2 - cx1 < min_size_px or cy2 - cy1 < min_size_px:
        return None

    return [round(cx1, 2), round(cy1, 2), round(cx2, 2), round(cy2, 2)]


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
    ) -> None:
        self.adapter = adapter
        self.conf_threshold = (
            conf_threshold
            if conf_threshold is not None
            else settings.detection_confidence_threshold
        )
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
        self.crop_padding = max(0.0, min(0.5, float(crop_padding)))
        self._created_dirs: set[Path] = set()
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
        except (TypeError, ValueError):
            self._supports_imgsz = False

    def _ensure_dir(self, path: Path) -> None:
        if path not in self._created_dirs:
            path.mkdir(parents=True, exist_ok=True)
            self._created_dirs.add(path)

    def _call_adapter_detect(self, image_bgr: np.ndarray) -> list[RawDetection]:
        if self._supports_imgsz and self.imgsz is not None:
            return self.adapter.detect(
                image_bgr,
                conf_threshold=self.conf_threshold,
                iou_threshold=self.iou_threshold,
                imgsz=self.imgsz,
            )
        return self.adapter.detect(
            image_bgr,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
        )

    def _detect_raw(self, image_bgr: np.ndarray) -> list[RawDetection]:
        h, w = image_bgr.shape[:2]
        if self.tile_size is None or (w <= self.tile_size and h <= self.tile_size):
            return self._call_adapter_detect(image_bgr)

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
        return apply_nms(raw_all, self.iou_threshold)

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
    ) -> list[PoleDetectionRecord]:
        """Detect poles in a decoded frame and return validated PoleDetectionRecords."""
        img_h, img_w = image_bgr.shape[:2]
        crop_source = original_image_bgr if original_image_bgr is not None else image_bgr
        orig_h, orig_w = (
            (original_height, original_width)
            if (original_width and original_height)
            else (crop_source.shape[0], crop_source.shape[1])
        )

        t_raw0 = time.perf_counter()
        raw = self._detect_raw(image_bgr)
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
        filtered = [d for d in raw if d.confidence >= self.conf_threshold]
        filtered = apply_nms(filtered, self.iou_threshold)
        postprocess_s += max(0.0, time.perf_counter() - t_post0)

        crop_gen_s = 0.0
        crop_save_s = 0.0
        records: list[PoleDetectionRecord] = []
        evidence_path_str: str | None = None

        if filtered and evidence_dir is not None:
            t_ev0 = time.perf_counter()
            self._ensure_dir(evidence_dir)
            ev_path = evidence_dir / f"frame_{global_frame_index:07d}.jpg"
            if not ev_path.exists():
                cv2.imwrite(str(ev_path), crop_source, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            evidence_path_str = str(ev_path)
            crop_save_s += max(0.0, time.perf_counter() - t_ev0)

        for idx, det in enumerate(filtered, start=1):
            t_cg0 = time.perf_counter()
            # Scale back to original frame dimensions if inference ran on resized frame
            scaled_box = [
                det.bounding_box[0] * scale_x,
                det.bounding_box[1] * scale_y,
                det.bounding_box[2] * scale_x,
                det.bounding_box[3] * scale_y,
            ]
            clipped_orig = validate_and_clip_bbox(scaled_box, orig_w, orig_h)
            if clipped_orig is None:
                crop_gen_s += max(0.0, time.perf_counter() - t_cg0)
                continue

            # Always generate crops from the original-resolution frame (never resized inference input)
            crop_bgr = crop_pole_region(crop_source, clipped_orig, pad_ratio=self.crop_padding)
            if crop_bgr is None or crop_bgr.size == 0:
                crop_gen_s += max(0.0, time.perf_counter() - t_cg0)
                continue
            sharpness = compute_laplacian_sharpness(crop_bgr)
            crop_gen_s += max(0.0, time.perf_counter() - t_cg0)

            det_id = f"det_{global_frame_index:07d}_{idx:02d}"
            crop_path_str: str | None = None
            if crops_dir is not None:
                t_cs0 = time.perf_counter()
                self._ensure_dir(crops_dir)
                c_path = crops_dir / f"{det_id}.jpg"
                if cv2.imwrite(str(c_path), crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95]) and c_path.stat().st_size > 0:
                    crop_path_str = str(c_path)
                crop_save_s += max(0.0, time.perf_counter() - t_cs0)

            records.append(
                PoleDetectionRecord(
                    detection_id=det_id,
                    frame_index=global_frame_index,
                    source_frame_index=source_frame_index,
                    timestamp_ms=round(timestamp_ms, 3),
                    playback_timestamp=playback_timestamp,
                    bounding_box=clipped_orig,
                    detection_confidence=round(float(det.confidence), 5),
                    detected_class=det.class_name,
                    source_video=source_video,
                    source_clip_index=source_clip_index,
                    image_width=orig_w,
                    image_height=orig_h,
                    sharpness_score=round(sharpness, 3) if sharpness is not None else None,
                    crop_path=crop_path_str,
                    evidence_frame_path=evidence_path_str,
                )
            )

        self.last_frame_timings = {
            "preprocess_s": preprocess_s,
            "inference_s": inference_s,
            "postprocess_s": postprocess_s,
            "crop_gen_s": crop_gen_s,
            "crop_save_s": crop_save_s,
        }
        return records
