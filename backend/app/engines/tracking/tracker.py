"""Timestamp-aware ByteTrack-inspired temporal tracker and tracking quality diagnostics."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.core.config import settings
from backend.app.engines.detection.pole_detector import PoleDetectionRecord, compute_iou


@dataclass
class TrackObservation:
    """Single detection linked to a track and synchronized telemetry."""

    frame_index: int
    source_frame_index: int
    timestamp_ms: float
    playback_timestamp: str
    bounding_box: list[float]
    detection_confidence: float
    detected_class: str
    source_video: str
    source_clip_index: int
    image_width: int
    image_height: int
    sharpness_score: float | None = None
    crop_path: str | None = None
    evidence_frame_path: str | None = None
    telemetry: dict = field(default_factory=dict)
    session_id: str | None = None
    association_method: str | None = None
    association_score: float | None = None
    elapsed_from_prev_ms: float | None = None
    ambiguity_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PoleTrack:
    """Tracked pole sequence within a single recording clip."""

    track_id: int
    start_frame: int
    end_frame: int
    start_timestamp_ms: float
    end_timestamp_ms: float
    source_clip_indices: list[int]
    observations: list[TrackObservation] = field(default_factory=list)
    mean_confidence: float = 0.0
    max_confidence: float = 0.0
    hit_count: int = 0
    is_confirmed: bool = False
    session_id: str | None = None
    min_confidence: float = 0.0
    duration_ms: float = 0.0
    missed_observation_duration_ms: float = 0.0
    missed_intervals_count: int = 0
    recovered_count: int = 0
    lifecycle_state: str = "tentative"
    lifecycle_history: list[str] = field(default_factory=list)
    terminated_by_timeout: bool = False
    ambiguous_association_reasons: list[str] = field(default_factory=list)
    candidate_review_status: str = "approved_track"
    requires_review: bool = False

    def to_dict(self) -> dict:
        confs = [float(o.detection_confidence) for o in self.observations]
        min_c = min(confs) if confs else self.min_confidence
        return {
            "track_id": self.track_id,
            "session_id": self.session_id,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_timestamp_ms": round(self.start_timestamp_ms, 3),
            "end_timestamp_ms": round(self.end_timestamp_ms, 3),
            "duration_ms": round(max(0.0, self.duration_ms), 3),
            "source_clip_indices": self.source_clip_indices,
            "min_confidence": round(min_c, 4),
            "mean_confidence": round(self.mean_confidence, 4),
            "max_confidence": round(self.max_confidence, 4),
            "confidence_stats": {
                "min": round(min_c, 4),
                "mean": round(self.mean_confidence, 4),
                "max": round(self.max_confidence, 4),
            },
            "hit_count": self.hit_count,
            "is_confirmed": self.is_confirmed,
            "missed_observation_duration_ms": round(self.missed_observation_duration_ms, 3),
            "missed_intervals_count": self.missed_intervals_count,
            "recovered_count": self.recovered_count,
            "lifecycle_state": self.lifecycle_state,
            "lifecycle_history": list(self.lifecycle_history),
            "terminated_by_timeout": self.terminated_by_timeout,
            "ambiguous_association_reasons": list(self.ambiguous_association_reasons),
            "candidate_review_status": self.candidate_review_status,
            "requires_review": self.requires_review,
            "bounding_box_history": [list(o.bounding_box) for o in self.observations],
            "observations": [obs.to_dict() for obs in self.observations],
        }


def _bbox_cxcywh(box: list[float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (float(v) for v in box)
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return 0.5 * (x1 + x2), 0.5 * (y1 + y2), w, h


def _cxcywh_to_xyxy(cx: float, cy: float, w: float, h: float) -> list[float]:
    hw = 0.5 * max(1.0, w)
    hh = 0.5 * max(1.0, h)
    return [cx - hw, cy - hh, cx + hw, cy + hh]


class _ActiveTrack:
    def __init__(
        self,
        track_id: int,
        obs: TrackObservation,
        *,
        is_low_conf_start: bool = False,
        initial_confirmed: bool = False,
    ) -> None:
        self.track_id = track_id
        self.observations: list[TrackObservation] = [obs]
        self.last_bbox: list[float] = list(obs.bounding_box)
        self.velocity_ms: list[float] = [0.0, 0.0, 0.0, 0.0]  # [vx_cx, vy_cy, vw, vh] in px/ms
        self.last_frame_index: int = obs.frame_index
        self.last_timestamp_ms: float = float(obs.timestamp_ms)
        self.last_clip_index: int = int(obs.source_clip_index)
        self.age_since_update: int = 0
        self.missed_duration_ms: float = 0.0
        self.max_missed_duration_ms: float = 0.0
        self.missed_intervals_count: int = 0
        self.recovered_count: int = 0
        self.hits: int = 1
        self.has_high_conf: bool = not is_low_conf_start
        self.was_recovered: bool = False
        self.ambiguous_reasons: list[str] = list(obs.ambiguity_reasons)
        self.requires_review: bool = is_low_conf_start or bool(obs.ambiguity_reasons)

        if initial_confirmed and self.has_high_conf:
            self.lifecycle_state = "confirmed"
        elif is_low_conf_start:
            self.lifecycle_state = "requires_review"
        else:
            self.lifecycle_state = "tentative"
        self.lifecycle_history: list[str] = [self.lifecycle_state]

    def _record_state(self, state: str) -> None:
        if state != self.lifecycle_state:
            self.lifecycle_state = state
            self.lifecycle_history.append(state)

    def mark_missed(self, frame_index: int, current_ts_ms: float) -> None:
        self.age_since_update = max(0, frame_index - self.last_frame_index)
        self.missed_duration_ms = max(0.0, float(current_ts_ms) - self.last_timestamp_ms)
        self.max_missed_duration_ms = max(self.max_missed_duration_ms, self.missed_duration_ms)
        if self.lifecycle_state != "temporarily_lost":
            self.missed_intervals_count += 1
            self._record_state("temporarily_lost")

    def predict_bbox(
        self,
        current_frame_index: int,
        current_ts_ms: float | None = None,
        sample_interval: int = 1,
        camera_shift: tuple[float, float] = (0.0, 0.0),
    ) -> list[float]:
        cx, cy, w, h = _bbox_cxcywh(self.last_bbox)
        if current_ts_ms is not None and math.isfinite(current_ts_ms):
            dt_ms = max(0.0, float(current_ts_ms) - self.last_timestamp_ms)
        else:
            step = max(1, sample_interval)
            dt_ms = max(0.0, (current_frame_index - self.last_frame_index) / float(step)) * 33.333

        if dt_ms <= 0.0:
            return list(self.last_bbox)

        if self.hits < 2:
            # First-hit track has zero self-velocity; borrow global camera shift if available
            return _cxcywh_to_xyxy(cx + camera_shift[0], cy + camera_shift[1], w, h)

        # Damped linear velocity extrapolation bounded to <= 1.5s to prevent runaway boxes
        damp = 0.85 ** max(0.0, (dt_ms - 100.0) / 500.0)
        dt_eff = min(dt_ms, 1500.0) * damp
        px = cx + self.velocity_ms[0] * dt_eff
        py = cy + self.velocity_ms[1] * dt_eff
        pw = max(2.0, w + self.velocity_ms[2] * min(dt_eff, 500.0))
        ph = max(2.0, h + self.velocity_ms[3] * min(dt_eff, 500.0))
        return _cxcywh_to_xyxy(px, py, pw, ph)

    def update(
        self,
        obs: TrackObservation,
        *,
        is_high_conf: bool,
        min_hits: int,
    ) -> None:
        dt_ms = max(1.0, float(obs.timestamp_ms) - self.last_timestamp_ms)
        old_cx, old_cy, old_w, old_h = _bbox_cxcywh(self.last_bbox)
        new_cx, new_cy, new_w, new_h = _bbox_cxcywh(obs.bounding_box)

        if math.isfinite(dt_ms) and dt_ms > 0.0:
            inst_vx = (new_cx - old_cx) / dt_ms
            inst_vy = (new_cy - old_cy) / dt_ms
            inst_vw = (new_w - old_w) / dt_ms
            inst_vh = (new_h - old_h) / dt_ms
            alpha = 0.6 if self.hits >= 2 else 1.0
            self.velocity_ms = [
                alpha * inst_vx + (1.0 - alpha) * self.velocity_ms[0],
                alpha * inst_vy + (1.0 - alpha) * self.velocity_ms[1],
                alpha * inst_vw + (1.0 - alpha) * self.velocity_ms[2],
                alpha * inst_vh + (1.0 - alpha) * self.velocity_ms[3],
            ]

        was_lost = self.lifecycle_state == "temporarily_lost"
        self.last_bbox = list(obs.bounding_box)
        self.last_frame_index = obs.frame_index
        self.last_timestamp_ms = float(obs.timestamp_ms)
        self.last_clip_index = int(obs.source_clip_index)
        self.age_since_update = 0
        self.missed_duration_ms = 0.0
        self.hits += 1
        if is_high_conf:
            self.has_high_conf = True
        if obs.ambiguity_reasons:
            for r in obs.ambiguity_reasons:
                if r not in self.ambiguous_reasons:
                    self.ambiguous_reasons.append(r)
            self.requires_review = True
        self.observations.append(obs)

        if was_lost:
            self.was_recovered = True
            self.recovered_count += 1
            self._record_state("recovered")
        if self.hits >= min_hits and self.has_high_conf:
            self._record_state("confirmed")


def _hungarian_min_cost(cost_matrix: np.ndarray) -> list[tuple[int, int]]:
    """
    Exact O(n^3) Hungarian / Kuhn-Munkres assignment for small rectangular cost matrices.
    Returns list of (row_idx, col_idx) pairs minimizing total cost.
    """
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return []
    transposed = False
    mat = cost_matrix
    if n_rows > n_cols:
        mat = cost_matrix.T
        n_rows, n_cols = mat.shape
        transposed = True

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = float(mat[i0 - 1, j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            r, c = int(p[j] - 1), j - 1
            pairs.append((c, r) if transposed else (r, c))
    return pairs


def _score_pair(
    track: _ActiveTrack,
    pred_box: list[float],
    det: PoleDetectionRecord,
    *,
    iou_threshold: float,
    max_center_distance_ratio: float,
    same_clip_only: bool,
    local_dist_ratio_limit: float = 2.4,
    spatial_min_score: float = 0.45,
    min_scale_similarity: float = 0.45,
) -> tuple[bool, float, float, str, str | None]:
    """
    Evaluate conservative multi-factor compatibility between `track` and `det`.

    Returns `(eligible, score, best_iou, association_method, rejection_reason)`.
    """
    if same_clip_only and int(det.source_clip_index) != track.last_clip_index:
        return False, 0.0, 0.0, "rejected", "cross_clip_boundary"

    det_box = det.bounding_box
    iou_pred = compute_iou(pred_box, det_box)
    iou_last = compute_iou(track.last_bbox, det_box)
    best_iou = max(iou_pred, iou_last)

    pcx, pcy, pw, ph = _bbox_cxcywh(pred_box)
    lcx, lcy, lw, lh = _bbox_cxcywh(track.last_bbox)
    dcx, dcy, dw, dh = _bbox_cxcywh(det_box)

    img_w = max(1.0, float(det.image_width or 1920))
    img_h = max(1.0, float(det.image_height or 1080))
    diag = max(1.0, math.hypot(img_w, img_h))

    dist_pred = math.hypot(dcx - pcx, dcy - pcy)
    dist_last = math.hypot(dcx - lcx, dcy - lcy)
    min_dist = min(dist_pred, dist_last)
    min_dist_norm = min_dist / diag

    local_scale = max(24.0, max(lw, dw), 0.35 * max(lh, dh))
    local_dist_ratio = min_dist / local_scale

    scale_w = min(dw, lw) / max(1.0, max(dw, lw))
    scale_h = min(dh, lh) / max(1.0, max(dh, lh))
    scale_sim = 0.5 * (scale_w + scale_h)

    aspect_d = dh / max(1.0, dw)
    aspect_l = lh / max(1.0, lw)
    aspect_sim = min(aspect_d, aspect_l) / max(1e-3, max(aspect_d, aspect_l))

    center_score = max(0.0, 1.0 - (min_dist_norm / max(1e-3, max_center_distance_ratio)))
    geom_score = 0.5 * scale_sim + 0.5 * aspect_sim

    # Path 1: Direct IoU overlap path
    if best_iou >= iou_threshold:
        if scale_sim < 0.25:
            return False, 0.0, best_iou, "rejected", "scale_or_aspect_mismatch"
        score = min(1.0, 0.55 * best_iou + 0.25 * center_score + 0.20 * geom_score)
        return True, round(score, 4), best_iou, "iou_and_motion", None

    # Path 2: Spatial + geometry continuation (e.g., fast drone camera pan or sparse sampling)
    if scale_sim < min_scale_similarity or aspect_sim < min_scale_similarity:
        return False, 0.0, best_iou, "rejected", "scale_or_aspect_mismatch"

    if min_dist_norm <= max_center_distance_ratio and local_dist_ratio <= local_dist_ratio_limit:
        score = 0.25 * best_iou + 0.45 * center_score + 0.30 * geom_score
        # Cap pure spatial match below 0.85 so direct IoU matches naturally take precedence
        score = min(0.84, score)
        if score >= spatial_min_score:
            return True, round(score, 4), best_iou, "spatial_motion_continuation", None

    return False, round(best_iou, 4), best_iou, "rejected", "iou_and_spatial_gate_failed"


class ByteTrackStyleTracker:
    """
    Timestamp-aware ByteTrack-inspired two-stage multi-object tracker.

    - Separates reliable high-confidence tracking from low-confidence continuation & isolated candidates.
    - Enforces strict 1-to-1 per-frame assignment so co-occurring distinct poles never collapse.
    - Uses presentation timestamps (when available) + explicit fallback for irregular / sparse sampling.
    - Preserves per-observation association provenance, lifecycle states, and ambiguity flags.
    """

    def __init__(
        self,
        high_conf_threshold: float | None = None,
        low_conf_threshold: float | None = None,
        iou_threshold: float | None = None,
        max_age_frames: int | None = None,
        min_hits: int | None = None,
        sample_interval: int = 1,
        *,
        session_id: str | None = None,
        max_age_seconds: float | None = None,
        candidate_min_confidence: float | None = None,
        max_center_distance_ratio: float | None = None,
        ambiguity_margin: float | None = None,
        same_clip_only: bool = True,
        local_dist_ratio_limit: float = 2.4,
        spatial_min_score: float = 0.45,
        min_scale_similarity: float = 0.45,
        enable_camera_motion_compensation: bool = False,
        suppress_same_frame_duplicates: bool = False,
        same_frame_iou_threshold: float = 0.50,
        allow_low_confidence_new_tracks: bool = True,
    ) -> None:
        self.session_id = session_id
        self.high_conf_threshold = float(
            high_conf_threshold if high_conf_threshold is not None else settings.tracker_high_conf_threshold
        )
        self.low_conf_threshold = float(
            low_conf_threshold
            if low_conf_threshold is not None
            else (
                settings.tracker_low_conf_threshold
                if not allow_low_confidence_new_tracks
                else min(0.15, settings.tracker_low_conf_threshold)
            )
        )
        self.candidate_min_confidence = (
            float(candidate_min_confidence)
            if candidate_min_confidence is not None
            else settings.tracker_candidate_min_confidence
        )
        self.sample_interval = max(1, int(sample_interval or 1))
        self.iou_threshold = float(
            iou_threshold if iou_threshold is not None else settings.tracker_iou_threshold
        )
        self._raw_max_age_frames = int(
            max_age_frames if max_age_frames is not None else settings.tracker_max_age_frames
        )
        # Scale fallback frame limit cleanly for legacy sample_interval runs
        self.max_age_frames = max(self._raw_max_age_frames, self._raw_max_age_frames * self.sample_interval)
        self.max_age_ms = float(
            max_age_seconds if max_age_seconds is not None else settings.tracker_max_age_seconds
        ) * 1000.0
        self.min_hits = int(min_hits if min_hits is not None else settings.tracker_min_hits)
        self.max_center_distance_ratio = float(
            max_center_distance_ratio
            if max_center_distance_ratio is not None
            else settings.tracker_max_center_distance_ratio
        )
        self.ambiguity_margin = float(
            ambiguity_margin if ambiguity_margin is not None else settings.tracker_ambiguity_margin
        )
        self.same_clip_only = bool(same_clip_only)
        self.local_dist_ratio_limit = float(local_dist_ratio_limit)
        self.spatial_min_score = float(spatial_min_score)
        self.min_scale_similarity = float(min_scale_similarity)
        self.enable_camera_motion_compensation = bool(enable_camera_motion_compensation)
        self.suppress_same_frame_duplicates = bool(suppress_same_frame_duplicates)
        self.same_frame_iou_threshold = float(same_frame_iou_threshold)
        self.allow_low_confidence_new_tracks = bool(allow_low_confidence_new_tracks)

        self._next_track_id = 1
        self._active_tracks: list[_ActiveTrack] = []
        self._finished_tracks: list[PoleTrack] = []

        self._last_frame_idx: int | None = None
        self._last_frame_ts_ms: float | None = None
        self._last_camera_shift: tuple[float, float] = (0.0, 0.0)
        self._step_dts_ms: list[float] = []
        self._total_detections_consumed = 0
        self._suppressed_same_frame_duplicates = 0
        self._low_conf_support_used_count = 0
        self._filtered_low_conf_unmatched_count = 0
        self._filtered_low_conf_candidates: list[dict[str, Any]] = []
        self._timestamp_fallback_frames = 0
        self._ambiguous_events: list[dict[str, Any]] = []
        self._rejected_reasons: Counter[str] = Counter()

    @property
    def active_track_count(self) -> int:
        return len(self._active_tracks)

    def _resolve_frame_timestamp_ms(
        self,
        frame_index: int,
        detections: list[PoleDetectionRecord],
        telemetry: dict | None,
        frame_timestamp_ms: float | None,
    ) -> tuple[float, bool]:
        if frame_timestamp_ms is not None and math.isfinite(float(frame_timestamp_ms)) and float(frame_timestamp_ms) >= 0.0:
            return float(frame_timestamp_ms), False
        if telemetry and telemetry.get("global_pts_ms") is not None:
            pts = float(telemetry["global_pts_ms"])
            if math.isfinite(pts) and pts >= 0.0:
                return pts, False
        for d in detections:
            if d.timestamp_ms is not None and math.isfinite(float(d.timestamp_ms)) and float(d.timestamp_ms) >= 0.0:
                return float(d.timestamp_ms), False

        self._timestamp_fallback_frames += 1
        if self._last_frame_ts_ms is not None and self._last_frame_idx is not None:
            df = max(1, frame_index - self._last_frame_idx)
            return self._last_frame_ts_ms + (df * (1000.0 / 30.0)), True
        return float(frame_index) * (1000.0 / 30.0), True

    def _effective_max_age_ms(self) -> float:
        if not self._step_dts_ms:
            return self.max_age_ms
        median_dt = float(np.median(self._step_dts_ms))
        if self.sample_interval > 1:
            return max(self.max_age_ms, median_dt * float(max(2, self._raw_max_age_frames)))
        return max(self.max_age_ms, median_dt * 1.5)

    def _estimate_camera_shift(
        self,
        tracks: list[_ActiveTrack],
        high_dets: list[PoleDetectionRecord],
    ) -> tuple[float, float]:
        shifts_x: list[float] = []
        shifts_y: list[float] = []
        for tr in tracks:
            if tr.hits < 2:
                continue
            lcx, lcy, _, _ = _bbox_cxcywh(tr.last_bbox)
            for det in high_dets:
                if self.same_clip_only and int(det.source_clip_index) != tr.last_clip_index:
                    continue
                if compute_iou(tr.last_bbox, det.bounding_box) >= 0.25:
                    dcx, dcy, _, _ = _bbox_cxcywh(det.bounding_box)
                    shifts_x.append(dcx - lcx)
                    shifts_y.append(dcy - lcy)

        if not shifts_x and self.enable_camera_motion_compensation and tracks and high_dets:
            # Also estimate median frame-to-frame camera translation from unambiguous geometry-consistent pairs
            for tr in tracks:
                lcx, lcy, lw, lh = _bbox_cxcywh(tr.last_bbox)
                cand_shifts: list[tuple[float, float, float]] = []
                for det in high_dets:
                    if self.same_clip_only and int(det.source_clip_index) != tr.last_clip_index:
                        continue
                    dcx, dcy, dw, dh = _bbox_cxcywh(det.bounding_box)
                    scale_w = min(dw, lw) / max(1.0, max(dw, lw))
                    scale_h = min(dh, lh) / max(1.0, max(dh, lh))
                    if scale_w < 0.65 or scale_h < 0.60:
                        continue
                    diag = max(1.0, math.hypot(float(det.image_width or 1920), float(det.image_height or 1080)))
                    dist = math.hypot(dcx - lcx, dcy - lcy)
                    if dist <= self.max_center_distance_ratio * diag:
                        cand_shifts.append((dist, dcx - lcx, dcy - lcy))
                if len(cand_shifts) == 1:
                    _, sx, sy = cand_shifts[0]
                    shifts_x.append(sx)
                    shifts_y.append(sy)

        if shifts_x:
            shift = (float(np.median(shifts_x)), float(np.median(shifts_y)))
            self._last_camera_shift = shift
            return shift
        if self.enable_camera_motion_compensation and tracks and any(tr.last_clip_index == int(high_dets[0].source_clip_index) for tr in tracks if high_dets):
            return self._last_camera_shift
        return 0.0, 0.0

    def _match_stage(
        self,
        tracks: list[_ActiveTrack],
        pred_boxes: list[list[float]],
        dets: list[PoleDetectionRecord],
        *,
        method_override: str | None = None,
        frame_index: int = 0,
    ) -> tuple[list[tuple[int, int, float, str, list[str]]], list[int], list[int]]:
        """Run deterministic 1-to-1 Hungarian assignment over gated multi-factor scores."""
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))

        n_t = len(tracks)
        n_d = len(dets)
        score_mat = np.full((n_t, n_d), -1.0, dtype=np.float64)
        iou_mat = np.zeros((n_t, n_d), dtype=np.float64)
        cost_mat = np.full((n_t, n_d), 100.0, dtype=np.float64)
        method_mat: list[list[str]] = [["rejected"] * n_d for _ in range(n_t)]

        for ti, (tr, pbox) in enumerate(zip(tracks, pred_boxes)):
            for di, det in enumerate(dets):
                ok, score, pair_iou, method, rej_reason = _score_pair(
                    tr,
                    pbox,
                    det,
                    iou_threshold=self.iou_threshold,
                    max_center_distance_ratio=self.max_center_distance_ratio,
                    same_clip_only=self.same_clip_only,
                    local_dist_ratio_limit=self.local_dist_ratio_limit,
                    spatial_min_score=self.spatial_min_score,
                    min_scale_similarity=self.min_scale_similarity,
                )
                iou_mat[ti, di] = pair_iou
                if ok:
                    score_mat[ti, di] = score
                    cost_mat[ti, di] = 1.0 - score
                    method_mat[ti][di] = method_override or method
                elif rej_reason:
                    self._rejected_reasons[rej_reason] += 1

        raw_pairs = _hungarian_min_cost(cost_mat)
        matches: list[tuple[int, int, float, str, list[str]]] = []
        used_t: set[int] = set()
        used_d: set[int] = set()

        for ti, di in raw_pairs:
            best_score = float(score_mat[ti, di])
            if best_score < 0.0:
                continue
            best_iou = float(iou_mat[ti, di])
            ambig_notes: list[str] = []
            # Check competing track or competing detection without spurious alerts when direct IoU clearly dominates
            for alt_ti in range(n_t):
                if alt_ti == ti:
                    continue
                alt_s = float(score_mat[alt_ti, di])
                alt_iou = float(iou_mat[alt_ti, di])
                if alt_s >= 0.0 and (best_score - alt_s) <= self.ambiguity_margin and (best_iou - alt_iou) < 0.25:
                    msg = (
                        f"frame={frame_index}: detection competed with track_id={tracks[alt_ti].track_id} "
                        f"(score_diff={best_score - alt_s:.3f})"
                    )
                    ambig_notes.append(msg)
                    self._ambiguous_events.append(
                        {
                            "frame_index": frame_index,
                            "assigned_track_id": tracks[ti].track_id,
                            "competing_track_id": tracks[alt_ti].track_id,
                            "best_score": round(best_score, 4),
                            "competing_score": round(alt_s, 4),
                        }
                    )
            for alt_di in range(n_d):
                if alt_di == di:
                    continue
                alt_s = float(score_mat[ti, alt_di])
                alt_iou = float(iou_mat[ti, alt_di])
                if alt_s >= 0.0 and (best_score - alt_s) <= self.ambiguity_margin and (best_iou - alt_iou) < 0.25:
                    msg = (
                        f"frame={frame_index}: track_id={tracks[ti].track_id} had competing detection "
                        f"candidate (score_diff={best_score - alt_s:.3f})"
                    )
                    ambig_notes.append(msg)
                    self._ambiguous_events.append(
                        {
                            "frame_index": frame_index,
                            "assigned_track_id": tracks[ti].track_id,
                            "competing_detection_index": alt_di,
                            "best_score": round(best_score, 4),
                            "competing_score": round(alt_s, 4),
                        }
                    )

            matches.append((ti, di, best_score, method_mat[ti][di], ambig_notes))
            used_t.add(ti)
            used_d.add(di)

        unmatched_t = [i for i in range(n_t) if i not in used_t]
        unmatched_d = [i for i in range(n_d) if i not in used_d]
        return matches, unmatched_t, unmatched_d

    def update(
        self,
        frame_index: int,
        detections: list[PoleDetectionRecord],
        telemetry: dict | None = None,
        frame_timestamp_ms: float | None = None,
    ) -> list[tuple[int, PoleDetectionRecord]]:
        """Update tracker chronologically for one sampled frame and return unique `(track_id, det)` pairs."""
        telem_snapshot = dict(telemetry) if telemetry else {}
        current_ts_ms, _ = self._resolve_frame_timestamp_ms(
            frame_index, detections, telem_snapshot, frame_timestamp_ms
        )
        if self._last_frame_ts_ms is not None and current_ts_ms > self._last_frame_ts_ms:
            self._step_dts_ms.append(current_ts_ms - self._last_frame_ts_ms)

        self._total_detections_consumed += len(detections)
        assigned: list[tuple[int, PoleDetectionRecord]] = []

        if self.suppress_same_frame_duplicates and len(detections) > 1:
            from backend.app.engines.tracking.candidate_verifier import (
                suppress_same_frame_duplicate_detections,
            )

            filtered_dets, sup_ev = suppress_same_frame_duplicate_detections(
                detections,
                iou_threshold=self.same_frame_iou_threshold,
            )
            self._suppressed_same_frame_duplicates += len(sup_ev)
            self._rejected_reasons["same_frame_duplicate_box"] += len(sup_ev)
        else:
            filtered_dets = detections

        cand_floor = (
            min(self.low_conf_threshold, self.candidate_min_confidence)
            if self.candidate_min_confidence is not None
            else self.low_conf_threshold
        )

        high_dets: list[PoleDetectionRecord] = []
        low_dets: list[PoleDetectionRecord] = []
        for det in filtered_dets:
            conf = float(det.detection_confidence)
            if conf >= self.high_conf_threshold:
                high_dets.append(det)
            elif conf >= cand_floor:
                low_dets.append(det)
            else:
                self._rejected_reasons["below_candidate_confidence"] += 1

        cam_shift = self._estimate_camera_shift(self._active_tracks, high_dets)
        pred_boxes = [
            tr.predict_bbox(
                frame_index,
                current_ts_ms=current_ts_ms,
                sample_interval=self.sample_interval,
                camera_shift=cam_shift,
            )
            for tr in self._active_tracks
        ]

        # Stage 1: match active tracks against reliable high-confidence detections (1-to-1)
        matches_high, unmatched_track_idxs, unmatched_high_idxs = self._match_stage(
            self._active_tracks,
            pred_boxes,
            high_dets,
            frame_index=frame_index,
        )
        matched_track_set: set[int] = set()
        for ti, di, score, method, ambig_notes in matches_high:
            det = high_dets[di]
            tr = self._active_tracks[ti]
            elapsed_ms = max(0.0, current_ts_ms - tr.last_timestamp_ms)
            obs = self._to_observation(
                det,
                telem_snapshot,
                timestamp_ms=current_ts_ms,
                association_method=method,
                association_score=score,
                elapsed_from_prev_ms=elapsed_ms,
                ambiguity_reasons=ambig_notes,
            )
            tr.update(obs, is_high_conf=True, min_hits=self.min_hits)
            matched_track_set.add(ti)
            assigned.append((tr.track_id, det))

        # Stage 2: recover remaining tracks using lower-confidence detections (1-to-1)
        # Never allow low-confidence detections to attach to unconfirmed low-conf starts or weak proximity alone.
        stage2_tracks: list[_ActiveTrack] = []
        stage2_orig_idxs: list[int] = []
        stage2_pred_boxes: list[list[float]] = []
        for ti in unmatched_track_idxs:
            tr = self._active_tracks[ti]
            if not self.allow_low_confidence_new_tracks and not tr.has_high_conf:
                continue
            stage2_tracks.append(tr)
            stage2_orig_idxs.append(ti)
            stage2_pred_boxes.append(pred_boxes[ti])

        matches_low, _, unmatched_stage2_low_idxs = self._match_stage(
            stage2_tracks,
            stage2_pred_boxes,
            low_dets,
            method_override="low_conf_recovery",
            frame_index=frame_index,
        )
        matched_low_det_idxs: set[int] = set()
        for rel_ti, di, score, method, ambig_notes in matches_low:
            det = low_dets[di]
            tr = stage2_tracks[rel_ti]
            if not self.allow_low_confidence_new_tracks:
                # Require stronger spatio-temporal evidence for low-confidence support on an established track
                pair_iou = max(compute_iou(stage2_pred_boxes[rel_ti], det.bounding_box), compute_iou(tr.last_bbox, det.bounding_box))
                if pair_iou < self.iou_threshold and score < 0.55:
                    self._rejected_reasons["low_conf_support_insufficient_evidence"] += 1
                    continue
            matched_low_det_idxs.add(di)
            self._low_conf_support_used_count += 1
            elapsed_ms = max(0.0, current_ts_ms - tr.last_timestamp_ms)
            obs = self._to_observation(
                det,
                telem_snapshot,
                timestamp_ms=current_ts_ms,
                association_method=method,
                association_score=score,
                elapsed_from_prev_ms=elapsed_ms,
                ambiguity_reasons=ambig_notes,
            )
            tr.update(obs, is_high_conf=False, min_hits=self.min_hits)
            orig_ti = stage2_orig_idxs[rel_ti]
            matched_track_set.add(orig_ti)
            assigned.append((tr.track_id, det))
        unmatched_low_idxs = [i for i in range(len(low_dets)) if i not in matched_low_det_idxs]

        # Age unmatched tracks using timestamp duration and frame-gap guard
        eff_max_age_ms = self._effective_max_age_ms()
        max_frame_guard = max(self.max_age_frames, int(math.ceil(eff_max_age_ms / 16.0)))
        surviving: list[_ActiveTrack] = []
        for idx, track in enumerate(self._active_tracks):
            if idx not in matched_track_set:
                track.mark_missed(frame_index, current_ts_ms)
                expired = (track.missed_duration_ms > eff_max_age_ms) or (
                    track.age_since_update > max_frame_guard
                )
                if expired:
                    self._finished_tracks.append(
                        self._finalize_track(track, terminated_by_timeout=True)
                    )
                    continue
            surviving.append(track)
        self._active_tracks = surviving

        # Start new tentative tracks for unmatched high-confidence detections
        for di in unmatched_high_idxs:
            det = high_dets[di]
            tid = self._next_track_id
            self._next_track_id += 1
            obs = self._to_observation(
                det,
                telem_snapshot,
                timestamp_ms=current_ts_ms,
                association_method="new_track",
                association_score=1.0,
                elapsed_from_prev_ms=0.0,
            )
            self._active_tracks.append(
                _ActiveTrack(
                    tid,
                    obs,
                    is_low_conf_start=False,
                    initial_confirmed=(self.min_hits <= 1),
                )
            )
            assigned.append((tid, det))

        # Unsupported low-confidence detections cannot initialize new tracks unless explicitly permitted.
        for di in unmatched_low_idxs:
            det = low_dets[di]
            if not self.allow_low_confidence_new_tracks:
                self._filtered_low_conf_unmatched_count += 1
                self._rejected_reasons["unsupported_low_conf_no_existing_track"] += 1
                if len(self._filtered_low_conf_candidates) < 2000:
                    self._filtered_low_conf_candidates.append(
                        {
                            "reason": "unsupported_low_conf_no_existing_track",
                            "frame_index": frame_index,
                            "source_video": det.source_video,
                            "confidence": round(float(det.detection_confidence), 5),
                            "detected_class": det.detected_class,
                            "bounding_box": list(det.bounding_box),
                        }
                    )
                continue
            tid = self._next_track_id
            self._next_track_id += 1
            obs = self._to_observation(
                det,
                telem_snapshot,
                timestamp_ms=current_ts_ms,
                association_method="new_low_conf_candidate",
                association_score=round(float(det.detection_confidence), 4),
                elapsed_from_prev_ms=0.0,
                ambiguity_reasons=[
                    f"isolated_low_confidence_candidate (conf={det.detection_confidence:.3f} < {self.high_conf_threshold:.2f})"
                ],
            )
            self._active_tracks.append(
                _ActiveTrack(
                    tid,
                    obs,
                    is_low_conf_start=True,
                    initial_confirmed=False,
                )
            )
            assigned.append((tid, det))

        self._last_frame_idx = frame_index
        self._last_frame_ts_ms = current_ts_ms
        return assigned

    def finalize_all(self) -> list[PoleTrack]:
        """Flush all remaining active tracks and return every PoleTrack sorted by track_id."""
        for track in self._active_tracks:
            self._finished_tracks.append(self._finalize_track(track, terminated_by_timeout=False))
        self._active_tracks = []
        return sorted(self._finished_tracks, key=lambda t: t.track_id)

    def get_tracking_diagnostics(self) -> dict[str, Any]:
        """Return internal association, rejection, and ambiguity counters."""
        return {
            "total_detections_consumed": self._total_detections_consumed,
            "low_conf_support_used_count": self._low_conf_support_used_count,
            "filtered_low_conf_unmatched_count": self._filtered_low_conf_unmatched_count,
            "allow_low_confidence_new_tracks": self.allow_low_confidence_new_tracks,
            "new_track_confidence_threshold": self.high_conf_threshold,
            "existing_track_support_threshold": self.low_conf_threshold,
            "timestamp_fallback_frames": self._timestamp_fallback_frames,
            "ambiguous_associations_count": len(self._ambiguous_events),
            "ambiguous_association_events": self._ambiguous_events[:200],
            "rejected_associations_count": sum(self._rejected_reasons.values()),
            "rejected_reasons_breakdown": dict(self._rejected_reasons),
        }

    def _to_observation(
        self,
        det: PoleDetectionRecord,
        telemetry: dict,
        *,
        timestamp_ms: float,
        association_method: str,
        association_score: float,
        elapsed_from_prev_ms: float | None,
        ambiguity_reasons: list[str] | None = None,
    ) -> TrackObservation:
        obs_telemetry = dict(telemetry or {})
        if det.detection_method is not None:
            obs_telemetry.setdefault("detection_method", det.detection_method)
        if det.inference_pass is not None:
            obs_telemetry.setdefault("inference_pass", det.inference_pass)
        if det.reconciliation_status is not None:
            obs_telemetry.setdefault("reconciliation_status", det.reconciliation_status)
        if det.tile_id is not None:
            obs_telemetry.setdefault("tile_id", det.tile_id)
        if getattr(det, "tile_bounds", None) is not None:
            obs_telemetry.setdefault("tile_bounds", list(det.tile_bounds))
        if getattr(det, "truncated_at_tile_edge", False):
            obs_telemetry["truncated_at_tile_edge"] = True
        return TrackObservation(
            frame_index=det.frame_index,
            source_frame_index=det.source_frame_index,
            timestamp_ms=float(timestamp_ms),
            playback_timestamp=det.playback_timestamp,
            bounding_box=list(det.bounding_box),
            detection_confidence=det.detection_confidence,
            detected_class=det.detected_class,
            source_video=det.source_video,
            source_clip_index=det.source_clip_index,
            image_width=det.image_width,
            image_height=det.image_height,
            sharpness_score=det.sharpness_score,
            crop_path=det.crop_path,
            evidence_frame_path=det.evidence_frame_path,
            telemetry=obs_telemetry,
            session_id=self.session_id,
            association_method=association_method,
            association_score=round(float(association_score), 4),
            elapsed_from_prev_ms=round(float(elapsed_from_prev_ms), 3) if elapsed_from_prev_ms is not None else None,
            ambiguity_reasons=list(ambiguity_reasons or []),
        )

    def _finalize_track(self, track: _ActiveTrack, *, terminated_by_timeout: bool) -> PoleTrack:
        confs = [float(o.detection_confidence) for o in track.observations]
        clips = sorted({int(o.source_clip_index) for o in track.observations})
        start_ts = float(track.observations[0].timestamp_ms)
        end_ts = float(track.observations[-1].timestamp_ms)
        dur_ms = max(0.0, end_ts - start_ts)

        # Isolated low-confidence detections NEVER become confirmed unless backed by reliable observations
        is_confirmed = bool(track.hits >= self.min_hits and track.has_high_conf)
        reasons = list(track.ambiguous_reasons)
        requires_review = bool(track.requires_review or not is_confirmed or track.hits == 1)

        if track.hits == 1 and not track.has_high_conf:
            cand_status = "isolated_low_confidence"
        elif track.hits == 1:
            cand_status = "single_observation"
            if "single_observation_track" not in reasons:
                reasons.append("single_observation_track")
        elif requires_review or not is_confirmed:
            cand_status = "requires_review"
        else:
            cand_status = "approved_track"

        history = list(track.lifecycle_history)
        if terminated_by_timeout and "terminated" not in history:
            history.append("terminated")

        if requires_review and not is_confirmed:
            final_state = "requires_review" if not track.has_high_conf else "tentative"
        elif track.ambiguous_reasons:
            final_state = "requires_review"
        elif track.was_recovered and is_confirmed:
            final_state = "recovered"
        elif is_confirmed:
            final_state = "confirmed"
        else:
            final_state = "tentative"

        return PoleTrack(
            track_id=track.track_id,
            start_frame=track.observations[0].frame_index,
            end_frame=track.observations[-1].frame_index,
            start_timestamp_ms=start_ts,
            end_timestamp_ms=end_ts,
            source_clip_indices=clips,
            observations=track.observations,
            mean_confidence=sum(confs) / len(confs),
            max_confidence=max(confs),
            hit_count=len(track.observations),
            is_confirmed=is_confirmed,
            session_id=self.session_id,
            min_confidence=min(confs),
            duration_ms=dur_ms,
            missed_observation_duration_ms=track.max_missed_duration_ms,
            missed_intervals_count=track.missed_intervals_count,
            recovered_count=track.recovered_count,
            lifecycle_state=final_state,
            lifecycle_history=history,
            terminated_by_timeout=terminated_by_timeout,
            ambiguous_association_reasons=reasons,
            candidate_review_status=cand_status,
            requires_review=requires_review,
        )


def _dist_summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "mean": None, "median": None, "p95": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": round(float(np.min(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
        "median": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def build_tracking_quality_report(
    tracks: list[PoleTrack],
    *,
    session_diagnostics: list[dict[str, Any]] | None = None,
    processing_duration_s: float = 0.0,
) -> dict[str, Any]:
    """
    Build structured `tracking_quality_report.json` diagnostics across all survey tracks.

    Explicitly separates temporal track counts from unique physical pole counts and avoids
    claiming identity-switch accuracy without manually annotated ground-truth track IDs.
    """
    diag_list = session_diagnostics or []
    total_dets_consumed = sum(int(d.get("total_detections_consumed") or 0) for d in diag_list)
    if total_dets_consumed == 0 and tracks:
        total_dets_consumed = sum(t.hit_count for t in tracks)

    total_tracks = len(tracks)
    confirmed_cnt = sum(1 for t in tracks if t.is_confirmed)
    tentative_cnt = total_tracks - confirmed_cnt
    single_obs_cnt = sum(1 for t in tracks if t.hit_count == 1)
    low_conf_isolated_cnt = sum(1 for t in tracks if t.candidate_review_status == "isolated_low_confidence")
    temp_lost_cnt = sum(1 for t in tracks if t.missed_intervals_count > 0)
    recovered_cnt = sum(1 for t in tracks if t.recovered_count > 0)
    terminated_cnt = sum(1 for t in tracks if t.terminated_by_timeout)
    review_cnt = sum(1 for t in tracks if t.requires_review)

    durations = [float(t.duration_ms) for t in tracks]
    obs_counts = [float(t.hit_count) for t in tracks]

    ambig_total = sum(int(d.get("ambiguous_associations_count") or 0) for d in diag_list)
    ambig_events: list[dict[str, Any]] = []
    rej_counter: Counter[str] = Counter()
    fallback_frames = 0
    for d in diag_list:
        ambig_events.extend(d.get("ambiguous_association_events") or [])
        fallback_frames += int(d.get("timestamp_fallback_frames") or 0)
        for rk, rv in (d.get("rejected_reasons_breakdown") or {}).items():
            rej_counter[rk] += int(rv)

    frag_risks: list[str] = []
    if total_tracks > 0 and single_obs_cnt / total_tracks > 0.35:
        frag_risks.append(
            f"{single_obs_cnt}/{total_tracks} tracks have only 1 observation; check sampling density or short appearances."
        )
    if temp_lost_cnt > 0 and recovered_cnt < temp_lost_cnt:
        frag_risks.append(
            f"{temp_lost_cnt - recovered_cnt} temporarily lost track(s) did not recover before expiring or clip end."
        )
    if ambig_total > 0:
        frag_risks.append(
            f"{ambig_total} ambiguous association competition event(s) observed between nearby poles/candidates."
        )
    if fallback_frames > 0:
        frag_risks.append(
            f"{fallback_frames} frame(s) lacked valid timestamps and used estimated 30-FPS step fallback."
        )

    return {
        "report_type": "tracking_quality_report",
        "terminology_note": (
            "Temporal track counts are NOT unique physical pole counts (cross-clip breaks or temporary losses "
            "can produce multiple tracks for one physical pole). Identity-switch / MOTA metrics require "
            "manually annotated ground-truth track identities."
        ),
        "ground_truth_metrics": {
            "status": "not_evaluated",
            "identity_switch_accuracy_measured": False,
        },
        "summary": {
            "total_detections_consumed": total_dets_consumed,
            "tracks_created": total_tracks,
            "confirmed_tracks": confirmed_cnt,
            "tentative_tracks": tentative_cnt,
            "single_observation_tracks": single_obs_cnt,
            "isolated_low_confidence_tracks": low_conf_isolated_cnt,
            "temporarily_lost_tracks": temp_lost_cnt,
            "recovered_tracks": recovered_cnt,
            "terminated_by_timeout_tracks": terminated_cnt,
            "requires_review_tracks": review_cnt,
            "ambiguous_associations_count": ambig_total,
            "rejected_associations_count": sum(rej_counter.values()),
            "timestamp_fallback_frames": fallback_frames,
            "processing_duration_s": round(processing_duration_s, 4),
        },
        "distributions": {
            "track_duration_ms": _dist_summary(durations),
            "observations_per_track": _dist_summary(obs_counts),
        },
        "diagnostics": {
            "rejected_reasons_breakdown": dict(rej_counter),
            "ambiguous_association_events": ambig_events[:100],
            "potential_fragmentation_risks": frag_risks,
        },
    }


def save_tracking_quality_report(report: dict[str, Any], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def reconstruct_tracks_from_detections_jsonl(
    detections_jsonl_path: str | Path,
    *,
    frame_mapping_path: str | Path | None = None,
    session_id: str | None = None,
    iou_threshold: float | None = None,
    max_age_frames: int | None = None,
    max_age_seconds: float | None = None,
    min_hits: int | None = None,
    high_conf_threshold: float | None = None,
    low_conf_threshold: float | None = None,
    candidate_min_confidence: float | None = None,
    sample_interval: int = 1,
) -> list[PoleTrack]:
    """
    Reconstruct deterministic chronological `PoleTrack` histories directly from
    persisted `{session}_detections.jsonl` without repeating model inference.
    """
    det_path = Path(detections_jsonl_path).resolve()
    if not det_path.is_file():
        return []

    telemetry_by_frame: dict[int, dict] = {}
    if frame_mapping_path is not None:
        fmap = Path(frame_mapping_path).resolve()
        if fmap.is_file():
            for line in fmap.read_text(encoding="utf-8").splitlines():
                text = line.strip()
                if text:
                    rec = json.loads(text)
                    telemetry_by_frame[int(rec["global_frame_index"])] = rec

    dets_by_frame: dict[int, list[PoleDetectionRecord]] = {}
    for line in det_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        raw = json.loads(text)
        gidx = int(raw["frame_index"])
        record = PoleDetectionRecord(
            detection_id=str(raw["detection_id"]),
            frame_index=gidx,
            source_frame_index=int(raw.get("source_frame_index", gidx)),
            timestamp_ms=float(raw.get("timestamp_ms", 0.0)),
            playback_timestamp=str(raw.get("playback_timestamp", "00:00:00.000")),
            bounding_box=[float(v) for v in raw["bounding_box"]],
            detection_confidence=float(raw["detection_confidence"]),
            detected_class=str(raw.get("detected_class", "electrical_pole")),
            source_video=str(raw.get("source_video", "")),
            source_clip_index=int(raw.get("source_clip_index", 1)),
            image_width=int(raw.get("image_width", 1920)),
            image_height=int(raw.get("image_height", 1080)),
            sharpness_score=raw.get("sharpness_score"),
            crop_path=raw.get("crop_path"),
            evidence_frame_path=raw.get("evidence_frame_path"),
            source_video_filename=raw.get("source_video_filename"),
            source_playback_timestamp=raw.get("source_playback_timestamp"),
            master_playback_timestamp=raw.get("master_playback_timestamp"),
            effective_inference_resolution=raw.get("effective_inference_resolution"),
            detection_method=raw.get("detection_method"),
            inference_duration_ms=raw.get("inference_duration_ms"),
            synchronization_status=raw.get("synchronization_status"),
            candidate_quality=raw.get("candidate_quality"),
            inference_pass=str(raw.get("inference_pass") or "consolidated"),
            recovery_trigger_reason=raw.get("recovery_trigger_reason"),
            recovery_window_id=raw.get("recovery_window_id"),
            reconciliation_status=raw.get("reconciliation_status"),
            source_pass_types=raw.get("source_pass_types"),
            tile_id=raw.get("tile_id"),
            tile_bounds=raw.get("tile_bounds"),
            truncated_at_tile_edge=bool(raw.get("truncated_at_tile_edge", False)),
            raw_candidate_count=int(raw.get("raw_candidate_count", 1)),
        )
        dets_by_frame.setdefault(gidx, []).append(record)

    tracker = ByteTrackStyleTracker(
        high_conf_threshold=high_conf_threshold,
        low_conf_threshold=low_conf_threshold,
        iou_threshold=iou_threshold,
        max_age_frames=max_age_frames,
        min_hits=min_hits,
        sample_interval=sample_interval,
        session_id=session_id,
        max_age_seconds=max_age_seconds,
        candidate_min_confidence=candidate_min_confidence,
    )
    for gidx in sorted(dets_by_frame.keys()):
        dets = dets_by_frame[gidx]
        tele = telemetry_by_frame.get(gidx)
        f_ts = tele.get("global_pts_ms") if tele and tele.get("global_pts_ms") is not None else (
            dets[0].timestamp_ms if dets else None
        )
        tracker.update(gidx, dets, telemetry=tele, frame_timestamp_ms=f_ts)
    return tracker.finalize_all()
