"""ByteTrack-style multi-object tracker for electrical pole detections."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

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

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PoleTrack:
    """Tracked pole sequence within or across consecutive video frames."""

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

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_timestamp_ms": self.start_timestamp_ms,
            "end_timestamp_ms": self.end_timestamp_ms,
            "source_clip_indices": self.source_clip_indices,
            "mean_confidence": round(self.mean_confidence, 4),
            "max_confidence": round(self.max_confidence, 4),
            "hit_count": self.hit_count,
            "is_confirmed": self.is_confirmed,
            "observations": [obs.to_dict() for obs in self.observations],
        }


class _ActiveTrack:
    def __init__(self, track_id: int, obs: TrackObservation) -> None:
        self.track_id = track_id
        self.observations: list[TrackObservation] = [obs]
        self.last_bbox: list[float] = list(obs.bounding_box)
        self.velocity: list[float] = [0.0, 0.0, 0.0, 0.0]
        self.last_frame_index: int = obs.frame_index
        self.age_since_update: int = 0
        self.hits: int = 1

    def predict_bbox(self, current_frame_index: int, sample_interval: int = 1) -> list[float]:
        step = max(1, sample_interval)
        dt = max(1.0, (current_frame_index - self.last_frame_index) / float(step))
        # Damp velocity over longer gaps to avoid runaway drift
        damp = 0.8 ** max(0.0, dt - 1.0)
        return [
            self.last_bbox[i] + self.velocity[i] * min(dt, 3.0) * damp
            for i in range(4)
        ]

    def update(self, obs: TrackObservation, sample_interval: int = 1) -> None:
        step = max(1, sample_interval)
        dt = max(1.0, (obs.frame_index - self.last_frame_index) / float(step))
        alpha = 0.6
        for i in range(4):
            inst_v = (obs.bounding_box[i] - self.last_bbox[i]) / dt
            self.velocity[i] = alpha * inst_v + (1.0 - alpha) * self.velocity[i]
        self.last_bbox = list(obs.bounding_box)
        self.last_frame_index = obs.frame_index
        self.age_since_update = 0
        self.hits += 1
        self.observations.append(obs)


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


def _match_greedy_iou(
    predicted_boxes: list[list[float]],
    detection_boxes: list[list[float]],
    iou_threshold: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Optimal bipartite IoU matching using Hungarian assignment filtered by iou_threshold."""
    if not predicted_boxes or not detection_boxes:
        return [], list(range(len(predicted_boxes))), list(range(len(detection_boxes)))

    iou_matrix = np.zeros((len(predicted_boxes), len(detection_boxes)), dtype=np.float64)
    for ti, tbox in enumerate(predicted_boxes):
        for di, dbox in enumerate(detection_boxes):
            iou_matrix[ti, di] = compute_iou(tbox, dbox)

    cost_matrix = 1.0 - iou_matrix
    raw_pairs = _hungarian_min_cost(cost_matrix)

    matches: list[tuple[int, int]] = []
    used_tracks: set[int] = set()
    used_dets: set[int] = set()
    for ti, di in raw_pairs:
        if float(iou_matrix[ti, di]) >= iou_threshold:
            matches.append((ti, di))
            used_tracks.add(ti)
            used_dets.add(di)

    unmatched_tracks = [i for i in range(len(predicted_boxes)) if i not in used_tracks]
    unmatched_dets = [i for i in range(len(detection_boxes)) if i not in used_dets]
    return matches, unmatched_tracks, unmatched_dets


class ByteTrackStyleTracker:
    """
    Two-stage IoU + constant-velocity tracker modeled on ByteTrack.

    Handles temporary missed detections, multiple poles in a single frame,
    and preserves full observation histories across frames.
    """

    def __init__(
        self,
        high_conf_threshold: float = 0.45,
        low_conf_threshold: float = 0.15,
        iou_threshold: float | None = None,
        max_age_frames: int | None = None,
        min_hits: int | None = None,
        sample_interval: int = 1,
    ) -> None:
        self.high_conf_threshold = high_conf_threshold
        self.low_conf_threshold = low_conf_threshold
        self.sample_interval = max(1, sample_interval)
        self.iou_threshold = (
            iou_threshold if iou_threshold is not None else settings.tracker_iou_threshold
        )
        raw_max_age = max_age_frames if max_age_frames is not None else settings.tracker_max_age_frames
        # Scale track retention cleanly when sparse frame sampling is used
        self.max_age_frames = max(raw_max_age, raw_max_age * self.sample_interval)
        self.min_hits = min_hits if min_hits is not None else settings.tracker_min_hits
        self._next_track_id = 1
        self._active_tracks: list[_ActiveTrack] = []
        self._finished_tracks: list[PoleTrack] = []

    @property
    def active_track_count(self) -> int:
        return len(self._active_tracks)

    def update(
        self,
        frame_index: int,
        detections: list[PoleDetectionRecord],
        telemetry: dict | None = None,
    ) -> list[tuple[int, PoleDetectionRecord]]:
        """Update tracker with detections for a single frame and return (track_id, det) pairs."""
        telem_snapshot = dict(telemetry) if telemetry else {}
        assigned: list[tuple[int, PoleDetectionRecord]] = []

        high_dets: list[PoleDetectionRecord] = []
        low_dets: list[PoleDetectionRecord] = []
        for det in detections:
            if det.detection_confidence >= self.high_conf_threshold:
                high_dets.append(det)
            elif det.detection_confidence >= self.low_conf_threshold:
                low_dets.append(det)

        pred_boxes = [t.predict_bbox(frame_index, self.sample_interval) for t in self._active_tracks]
        high_boxes = [d.bounding_box for d in high_dets]

        # Stage 1: match active tracks against high-confidence detections
        matches_high, unmatched_track_idxs, unmatched_high_idxs = _match_greedy_iou(
            pred_boxes, high_boxes, self.iou_threshold
        )
        matched_track_set: set[int] = set()
        for ti, di in matches_high:
            det = high_dets[di]
            obs = self._to_observation(det, telem_snapshot)
            self._active_tracks[ti].update(obs, self.sample_interval)
            matched_track_set.add(ti)
            assigned.append((self._active_tracks[ti].track_id, det))

        # Stage 2: recover remaining tracks using low-confidence detections
        rem_tracks = [self._active_tracks[ti] for ti in unmatched_track_idxs]
        rem_pred_boxes = [t.predict_bbox(frame_index, self.sample_interval) for t in rem_tracks]
        low_boxes = [d.bounding_box for d in low_dets]
        matches_low, still_unmatched_rel, _ = _match_greedy_iou(
            rem_pred_boxes, low_boxes, self.iou_threshold
        )
        for rel_ti, di in matches_low:
            det = low_dets[di]
            obs = self._to_observation(det, telem_snapshot)
            rem_tracks[rel_ti].update(obs, self.sample_interval)
            orig_ti = unmatched_track_idxs[rel_ti]
            matched_track_set.add(orig_ti)
            assigned.append((rem_tracks[rel_ti].track_id, det))

        # Age unmatched active tracks
        surviving: list[_ActiveTrack] = []
        for idx, track in enumerate(self._active_tracks):
            if idx not in matched_track_set:
                track.age_since_update = frame_index - track.last_frame_index
            if track.age_since_update > self.max_age_frames:
                self._finished_tracks.append(self._finalize_track(track))
            else:
                surviving.append(track)
        self._active_tracks = surviving

        # Start new tracks for unmatched high-confidence detections
        for di in unmatched_high_idxs:
            det = high_dets[di]
            obs = self._to_observation(det, telem_snapshot)
            tid = self._next_track_id
            self._next_track_id += 1
            self._active_tracks.append(_ActiveTrack(tid, obs))
            assigned.append((tid, det))

        return assigned

    def finalize_all(self) -> list[PoleTrack]:
        """Flush all remaining active tracks and return every PoleTrack sorted by track_id."""
        for track in self._active_tracks:
            self._finished_tracks.append(self._finalize_track(track))
        self._active_tracks = []
        tracks = sorted(self._finished_tracks, key=lambda t: t.track_id)
        return tracks

    def _to_observation(self, det: PoleDetectionRecord, telemetry: dict) -> TrackObservation:
        return TrackObservation(
            frame_index=det.frame_index,
            source_frame_index=det.source_frame_index,
            timestamp_ms=det.timestamp_ms,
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
            telemetry=telemetry,
        )

    def _finalize_track(self, track: _ActiveTrack) -> PoleTrack:
        confs = [o.detection_confidence for o in track.observations]
        clips = sorted({o.source_clip_index for o in track.observations})
        return PoleTrack(
            track_id=track.track_id,
            start_frame=track.observations[0].frame_index,
            end_frame=track.observations[-1].frame_index,
            start_timestamp_ms=track.observations[0].timestamp_ms,
            end_timestamp_ms=track.observations[-1].timestamp_ms,
            source_clip_indices=clips,
            observations=track.observations,
            mean_confidence=sum(confs) / len(confs),
            max_confidence=max(confs),
            hit_count=len(track.observations),
            is_confirmed=len(track.observations) >= self.min_hits,
        )
