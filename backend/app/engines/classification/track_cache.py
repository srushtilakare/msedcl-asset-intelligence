"""Bounded track-level prediction cache for live multi-model pole classification."""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from backend.app.engines.classification.attribute_inference import normalize_pole_material_value
from backend.app.engines.classification.pole_classifier import validate_and_normalize_prediction
from backend.app.engines.detection.pole_detector import crop_pole_region
from backend.app.engines.models.base import (
    AttributePredictionResult,
    BaseAttributeAdapter,
    BaseClassifierAdapter,
)
from backend.app.engines.tracking.full_view_selector import assess_crop_image_metrics

logger = logging.getLogger(__name__)


@dataclass
class TrackPredictionEntry:
    """Cached live multi-model predictions scoped strictly to one (survey, job, session, track_id)."""

    survey_run_id: str
    job_id: str
    session_id: str
    track_id: int
    electrical_status: str = "pending"  # pending | classified | needs_review | unavailable | failed
    predicted_class: str | None = None
    classification_confidence: float | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    electrical_model_name: str | None = None
    electrical_model_version: str | None = None
    material_status: str = "pending"  # pending | classified | unverified | uncertain | unavailable | failed
    pole_material: str | None = None
    material_confidence: float | None = None
    material_mapping_verified: bool = True
    material_model_name: str | None = None
    material_model_version: str | None = None
    best_quality_score: float = 0.0
    source_frame_index: int | None = None
    global_frame_index: int | None = None
    classification_count: int = 0
    last_classified_frame_index: int | None = None
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_live_crop_quality(
    crop_bgr: np.ndarray,
    bbox: list[float],
    frame_width: int,
    frame_height: int,
    detection_confidence: float,
) -> tuple[bool, float, str | None]:
    """
    Fast quality & completeness check for live track-level classification crops.

    Rejects empty, tiny, edge-only, or severely blurred crops so low-quality
    observations stay Pending until a usable view arrives.
    """
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.ndim != 3:
        return False, 0.0, "empty_crop"
    ch, cw = crop_bgr.shape[:2]
    if cw < 20 or ch < 28:
        return False, 0.0, "crop_too_small"

    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    aspect = bh / bw
    # Avoid classifying compact top-view-only crops if pole silhouette is not visible
    if aspect < 1.05 and bh < max(1.0, float(frame_height)) * 0.28:
        return False, 0.05, "top_view_compact"

    metrics = assess_crop_image_metrics(crop_bgr)
    eff_lap = float(metrics.get("effective_laplacian_variance") or 0.0)
    if eff_lap < 8.0:
        return False, 0.05, "severe_blur"

    sharpness = float(metrics.get("sharpness_score") or 0.0)
    exposure = float(metrics.get("exposure_score") or 0.0)

    iw = max(1.0, float(frame_width))
    ih = max(1.0, float(frame_height))
    min_rel_margin = min(
        max(0.0, x1) / iw,
        max(0.0, y1) / ih,
        max(0.0, iw - x2) / iw,
        max(0.0, ih - y2) / ih,
    )
    clearance = min(1.0, min_rel_margin / 0.03) if min_rel_margin > 0.0 else 0.15
    res_score = min(1.0, 0.65 * min(1.0, bh / 320.0) + 0.35 * min(1.0, bw / 120.0))
    vertical_score = min(1.0, aspect / 2.2)

    quality = max(
        0.0,
        min(
            1.0,
            0.30 * sharpness
            + 0.25 * res_score
            + 0.20 * clearance
            + 0.15 * vertical_score
            + 0.10 * max(0.0, min(1.0, float(detection_confidence)))
            + 0.0 * exposure,  # kept in metrics without over-penalizing overcast field lighting
        ),
    )
    if exposure < 0.20:
        quality *= 0.80
    return True, round(quality, 4), None


class TrackPredictionCache:
    """
    Bounded LRU cache storing track-level live electrical & material predictions.

    Scoped strictly by (survey_run_id, job_id, session_id, track_id) so stale
    predictions never leak across tracks, sessions, or survey runs.
    """

    def __init__(
        self,
        *,
        survey_run_id: str,
        job_id: str,
        max_entries: int = 512,
        max_classifications_per_frame: int = 4,
        max_classifications_per_track: int = 2,
        reclassify_quality_delta: float = 0.15,
        reclassify_min_frame_gap: int = 3,
        min_live_quality: float = 0.25,
        acceptance_threshold: float = 0.50,
        strong_threshold: float = 0.70,
        min_electrical_confidence: float = 0.60,
        crop_padding: float = 0.05,
        enable_live_classification: bool = True,
    ) -> None:
        self.survey_run_id = str(survey_run_id)
        self.job_id = str(job_id)
        self.max_entries = max(16, int(max_entries))
        self.max_classifications_per_frame = max(1, int(max_classifications_per_frame))
        self.max_classifications_per_track = max(1, int(max_classifications_per_track))
        self.reclassify_quality_delta = max(0.05, float(reclassify_quality_delta))
        self.reclassify_min_frame_gap = max(1, int(reclassify_min_frame_gap))
        self.min_live_quality = max(0.05, float(min_live_quality))
        self.acceptance_threshold = float(acceptance_threshold)
        self.strong_threshold = float(strong_threshold)
        self.min_electrical_confidence = float(min_electrical_confidence)
        self.crop_padding = float(crop_padding)
        self.enable_live_classification = bool(enable_live_classification)

        self._entries: OrderedDict[tuple[str, int], TrackPredictionEntry] = OrderedDict()

        # Measured invocation & cache reuse statistics (Phase 8)
        self.electrical_invocations: int = 0
        self.material_invocations: int = 0
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.reclassifications: int = 0
        self.electrical_failures: int = 0
        self.material_failures: int = 0
        self.total_classification_duration_s: float = 0.0

    def clear(self) -> None:
        self._entries.clear()

    def _get_entry(self, session_id: str, track_id: int) -> TrackPredictionEntry | None:
        key = (str(session_id), int(track_id))
        entry = self._entries.get(key)
        if entry is not None:
            if entry.survey_run_id != self.survey_run_id or entry.job_id != self.job_id:
                self._entries.pop(key, None)
                return None
            self._entries.move_to_end(key)
        return entry

    def _put_entry(self, entry: TrackPredictionEntry) -> None:
        key = (str(entry.session_id), int(entry.track_id))
        self._entries[key] = entry
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def get(self, session_id: str, track_id: int) -> TrackPredictionEntry | None:
        return self._get_entry(session_id, track_id)

    def _is_track_reliable_for_live_cls(
        self,
        det_conf: float,
        track_hits: int | None,
        is_confirmed: bool | None,
    ) -> bool:
        if det_conf < self.acceptance_threshold:
            return False
        if is_confirmed:
            return True
        if det_conf >= self.strong_threshold:
            return True
        if track_hits is not None and int(track_hits) >= 2:
            return True
        return False

    def process_frame_tracks(
        self,
        *,
        session_id: str,
        frame_bgr: np.ndarray,
        global_frame_index: int,
        source_frame_index: int,
        frame_detections: list[dict[str, Any]],
        track_states: dict[int, dict[str, Any]] | None = None,
        classifier_adapter: BaseClassifierAdapter | None = None,
        material_adapter: BaseAttributeAdapter | None = None,
    ) -> list[dict[str, Any]]:
        """
        Schedule bounded track-level classification for reliable tracks in the frame,
        reuse cached predictions for existing tracks, and return enriched detection dicts.
        """
        if not frame_detections:
            return frame_detections

        elec_available = bool(
            self.enable_live_classification
            and classifier_adapter is not None
            and getattr(classifier_adapter, "is_loaded", False)
        )
        mat_available = bool(
            self.enable_live_classification
            and material_adapter is not None
            and getattr(material_adapter, "is_loaded", False)
        )

        img_h, img_w = frame_bgr.shape[:2]
        to_classify: list[dict[str, Any]] = []

        for det in frame_detections:
            tid_raw = det.get("track_id")
            if tid_raw is None:
                continue
            tid = int(tid_raw)
            entry = self._get_entry(session_id, tid)
            t_info = (track_states or {}).get(tid) or {}
            det_conf = float(det.get("detection_confidence") or 0.0)
            track_hits = t_info.get("hits")
            is_confirmed = t_info.get("is_confirmed")

            # If neither classifier is available (e.g., detect_only mode), record unavailable once without invoking models
            if not elec_available and not mat_available:
                if entry is None:
                    entry = TrackPredictionEntry(
                        survey_run_id=self.survey_run_id,
                        job_id=self.job_id,
                        session_id=str(session_id),
                        track_id=tid,
                        electrical_status="unavailable",
                        material_status="unavailable",
                        source_frame_index=source_frame_index,
                        global_frame_index=global_frame_index,
                    )
                    self._put_entry(entry)
                continue

            if not self._is_track_reliable_for_live_cls(det_conf, track_hits, is_confirmed):
                continue

            # Determine if this track already has a cached prediction or needs classification/reclassification
            already_classified = entry is not None and entry.classification_count > 0
            if already_classified and entry is not None:
                # Re-use cached prediction unless cooldown passed AND track is within max_classifications_per_track
                can_consider_reclass = (
                    entry.classification_count < self.max_classifications_per_track
                    and entry.last_classified_frame_index is not None
                    and (global_frame_index - entry.last_classified_frame_index) >= self.reclassify_min_frame_gap
                )
                if not can_consider_reclass:
                    self.cache_hits += 1
                    continue

            if len(to_classify) >= self.max_classifications_per_frame:
                if already_classified:
                    self.cache_hits += 1
                continue

            bbox = det.get("bounding_box") or []
            if len(bbox) != 4:
                continue
            crop_bgr = crop_pole_region(frame_bgr, bbox, pad_ratio=self.crop_padding)
            eligible, q_score, _rej = evaluate_live_crop_quality(
                crop_bgr,
                bbox,
                frame_width=img_w,
                frame_height=img_h,
                detection_confidence=det_conf,
            )
            if not eligible or q_score < self.min_live_quality:
                if already_classified:
                    self.cache_hits += 1
                continue

            if already_classified and entry is not None:
                if q_score < (entry.best_quality_score + self.reclassify_quality_delta):
                    self.cache_hits += 1
                    continue
                is_reclass = True
            else:
                is_reclass = False
                self.cache_misses += 1

            to_classify.append(
                {
                    "track_id": tid,
                    "entry": entry,
                    "crop_bgr": crop_bgr,
                    "quality": q_score,
                    "is_reclass": is_reclass,
                }
            )

        if to_classify:
            t0 = time.perf_counter()
            crops = [item["crop_bgr"] for item in to_classify]

            # 1. Batched Electrical Classification
            elec_preds: list[Any] = [None] * len(to_classify)
            if elec_available and classifier_adapter is not None:
                try:
                    if hasattr(classifier_adapter, "classify_batch"):
                        elec_preds = list(classifier_adapter.classify_batch(crops))
                    else:
                        elec_preds = [classifier_adapter.classify(c) for c in crops]
                    self.electrical_invocations += len(crops)
                except Exception as exc:
                    logger.warning("Live electrical classification batch failed: %s", exc)
                    self.electrical_failures += len(crops)
                    elec_preds = [None] * len(to_classify)

            # 2. Batched Material Classification (isolated from electrical)
            mat_preds: list[AttributePredictionResult | None] = [None] * len(to_classify)
            if mat_available and material_adapter is not None:
                try:
                    if hasattr(material_adapter, "predict_attribute_batch"):
                        mat_preds = list(material_adapter.predict_attribute_batch(crops))
                    else:
                        mat_preds = [material_adapter.predict_attribute(c) for c in crops]
                    self.material_invocations += len(crops)
                except Exception as exc:
                    logger.warning("Live material classification batch failed: %s", exc)
                    self.material_failures += len(crops)
                    mat_preds = [None] * len(to_classify)

            dt = max(0.0, time.perf_counter() - t0)
            self.total_classification_duration_s += dt

            for idx, item in enumerate(to_classify):
                tid = item["track_id"]
                q_score = float(item["quality"])
                is_reclass = bool(item["is_reclass"])
                entry = item["entry"] or TrackPredictionEntry(
                    survey_run_id=self.survey_run_id,
                    job_id=self.job_id,
                    session_id=str(session_id),
                    track_id=tid,
                )

                if is_reclass:
                    self.reclassifications += 1

                # Apply electrical prediction with anti-flicker guard
                if elec_available:
                    raw_ep = elec_preds[idx] if idx < len(elec_preds) else None
                    if raw_ep is None:
                        if entry.predicted_class is None:
                            entry.electrical_status = "failed"
                    else:
                        norm_probs, err = validate_and_normalize_prediction(raw_ep)
                        if err is not None or norm_probs is None:
                            if entry.predicted_class is None:
                                entry.electrical_status = "failed"
                            self.electrical_failures += 1
                        else:
                            pred_cls = max(norm_probs, key=lambda k: norm_probs[k])
                            pred_conf = float(norm_probs[pred_cls])
                            should_update = (
                                entry.predicted_class is None
                                or q_score >= entry.best_quality_score + self.reclassify_quality_delta
                                and (
                                    pred_cls == entry.predicted_class
                                    or pred_conf >= float(entry.classification_confidence or 0.0)
                                    or q_score >= entry.best_quality_score + 0.25
                                )
                            )
                            if should_update:
                                entry.predicted_class = pred_cls
                                entry.classification_confidence = round(pred_conf, 5)
                                entry.probabilities = {k: round(v, 5) for k, v in norm_probs.items()}
                                entry.electrical_model_name = getattr(raw_ep, "model_name", "pole_classifier")
                                entry.electrical_model_version = getattr(raw_ep, "model_version", None)
                                entry.electrical_status = (
                                    "needs_review"
                                    if pred_conf < self.min_electrical_confidence
                                    else "classified"
                                )
                else:
                    entry.electrical_status = "unavailable"

                # Apply material prediction with validation & anti-flicker guard
                if mat_available:
                    raw_mp = mat_preds[idx] if idx < len(mat_preds) else None
                    if raw_mp is None:
                        if entry.pole_material is None:
                            entry.material_status = "failed"
                    else:
                        entry.material_model_name = raw_mp.model_name
                        entry.material_model_version = raw_mp.model_version
                        entry.material_mapping_verified = bool(getattr(raw_mp, "mapping_verified", True))
                        norm_val, _disp = normalize_pole_material_value(raw_mp.predicted_value)
                        mat_thresh = float(getattr(material_adapter.spec, "confidence_threshold", 0.50))  # type: ignore[union-attr]
                        if raw_mp.availability_status == "unavailable":
                            if entry.pole_material is None:
                                entry.material_status = "unavailable"
                        elif norm_val is None:
                            if entry.pole_material is None:
                                entry.material_status = "failed"
                        elif raw_mp.confidence is not None and float(raw_mp.confidence) < mat_thresh:
                            if entry.pole_material is None:
                                entry.material_status = "uncertain"
                                entry.material_confidence = round(float(raw_mp.confidence), 5)
                        else:
                            mat_conf = round(float(raw_mp.confidence), 5) if raw_mp.confidence is not None else None
                            should_update_mat = (
                                entry.pole_material is None
                                or (
                                    q_score >= entry.best_quality_score + self.reclassify_quality_delta
                                    and (
                                        norm_val == entry.pole_material
                                        or float(mat_conf or 0.0) >= float(entry.material_confidence or 0.0)
                                    )
                                )
                            )
                            if should_update_mat:
                                entry.pole_material = norm_val
                                entry.material_confidence = mat_conf
                                entry.material_status = (
                                    "classified" if entry.material_mapping_verified else "unverified"
                                )
                else:
                    entry.material_status = "unavailable"

                entry.best_quality_score = max(entry.best_quality_score, q_score)
                entry.source_frame_index = int(source_frame_index)
                entry.global_frame_index = int(global_frame_index)
                entry.classification_count += 1
                entry.last_classified_frame_index = int(global_frame_index)
                entry.updated_at = time.time()
                self._put_entry(entry)

        return self.enrich_detection_dicts(session_id, frame_detections, elec_available=elec_available, mat_available=mat_available)

    def enrich_detection_dicts(
        self,
        session_id: str,
        detections: list[dict[str, Any]],
        *,
        elec_available: bool = True,
        mat_available: bool = True,
    ) -> list[dict[str, Any]]:
        """Attach cached track-level live predictions to frame detection records without altering detection boxes."""
        for det in detections:
            tid_raw = det.get("track_id")
            entry = self._get_entry(session_id, int(tid_raw)) if tid_raw is not None else None
            if entry is not None:
                det["predicted_class"] = entry.predicted_class
                det["classification_confidence"] = entry.classification_confidence
                det["classification_status"] = entry.electrical_status
                det["pole_material"] = entry.pole_material
                det["material_confidence"] = entry.material_confidence
                det["material_status"] = entry.material_status
                det["material_mapping_verified"] = entry.material_mapping_verified
                det["prediction_stage"] = "live_preliminary"
            else:
                det.setdefault("predicted_class", None)
                det.setdefault("classification_confidence", None)
                det.setdefault(
                    "classification_status",
                    "pending" if elec_available else "unavailable",
                )
                det.setdefault("pole_material", None)
                det.setdefault("material_confidence", None)
                det.setdefault(
                    "material_status",
                    "pending" if mat_available else "unavailable",
                )
                det.setdefault("material_mapping_verified", True)
                det.setdefault("prediction_stage", "live_preliminary")
        return detections

    def get_stats(self) -> dict[str, Any]:
        total_lookups = self.cache_hits + self.cache_misses
        return {
            "cached_tracks": len(self._entries),
            "max_entries": self.max_entries,
            "electrical_invocations": self.electrical_invocations,
            "material_invocations": self.material_invocations,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_reuse_ratio": round(self.cache_hits / float(total_lookups), 4) if total_lookups > 0 else 0.0,
            "reclassifications": self.reclassifications,
            "electrical_failures": self.electrical_failures,
            "material_failures": self.material_failures,
            "total_classification_duration_s": round(self.total_classification_duration_s, 4),
        }
