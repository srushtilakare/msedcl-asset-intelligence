"""Thread-safe bounded buffer for non-blocking live inference visualization."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class LiveInferenceSession:
    survey_run_id: str
    job_id: str
    status: str = "idle"
    stage: str | None = None
    device: str = "cpu"
    progress_percent: float = 0.0
    current_source_video: str | None = None
    current_frame_index: int | None = None
    source_frame_index: int | None = None
    total_sampled_frames: int | None = None
    current_timestamp: str | None = None
    status_message: str | None = None
    frames_processed: int = 0
    processing_fps: float = 0.0
    source_video_fps: float | None = None
    target_sampling_fps: float | None = None
    sampling_mode: str | None = None
    detection_runtime: str | None = None
    detection_image_size: int | None = None
    elapsed_seconds: float = 0.0
    eta_seconds: float | None = None
    annotated_segments_count: int = 0
    partial_video_available: bool = False
    annotated_video_available: bool = False
    total_detections: int = 0
    active_tracks: int = 0
    estimated_assets: int = 0
    selected_crops: int = 0
    frame_seq: int = 0
    latest_detections: list[dict[str, Any]] = field(default_factory=list)
    recent_crops: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=12))
    latest_frame_jpeg: bytes | None = None
    last_preview_ts: float = 0.0
    updated_at: float = field(default_factory=time.time)

    def to_status_dict(self) -> dict[str, Any]:
        return {
            "survey_run_id": self.survey_run_id,
            "job_id": self.job_id,
            "status": self.status,
            "stage": self.stage,
            "device": self.device,
            "progress_percent": round(self.progress_percent, 2),
            "current_source_video": self.current_source_video,
            "current_frame_index": self.current_frame_index,
            "source_frame_index": self.source_frame_index,
            "total_sampled_frames": self.total_sampled_frames,
            "current_timestamp": self.current_timestamp,
            "status_message": self.status_message,
            "frames_processed": self.frames_processed,
            "processing_fps": round(self.processing_fps, 3),
            "source_video_fps": self.source_video_fps,
            "target_sampling_fps": self.target_sampling_fps,
            "sampling_mode": self.sampling_mode,
            "detection_runtime": self.detection_runtime,
            "detection_image_size": self.detection_image_size,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "eta_seconds": round(self.eta_seconds, 1) if self.eta_seconds is not None else None,
            "annotated_segments_count": self.annotated_segments_count,
            "partial_video_available": self.partial_video_available,
            "annotated_video_available": self.annotated_video_available,
            "total_detections": self.total_detections,
            "active_tracks": self.active_tracks,
            "estimated_assets": self.estimated_assets,
            "selected_crops": self.selected_crops,
            "frame_seq": self.frame_seq,
            "has_preview_frame": self.latest_frame_jpeg is not None,
            "latest_detections": self.latest_detections,
            "recent_crops": list(self.recent_crops),
            "updated_at": self.updated_at,
        }


def _encode_annotated_preview(
    frame_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    max_width: int = 960,
) -> bytes | None:
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    h, w = frame_bgr.shape[:2]
    scale = min(1.0, max_width / float(max(1, w)))
    if scale < 1.0:
        preview = cv2.resize(
            frame_bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        preview = frame_bgr.copy()

    ph, pw = preview.shape[:2]
    sx = pw / float(max(1, w))
    sy = ph / float(max(1, h))
    # Draw detections using scaled boxes if detections carry original coordinates
    for d in detections:
        bbox = d.get("bounding_box") or []
        if len(bbox) != 4:
            continue
        x1 = max(0, min(pw - 1, int(round(bbox[0] * sx))))
        y1 = max(0, min(ph - 1, int(round(bbox[1] * sy))))
        x2 = max(x1 + 1, min(pw, int(round(bbox[2] * sx))))
        y2 = max(y1 + 1, min(ph, int(round(bbox[3] * sy))))
        tid = d.get("track_id")
        aid = d.get("asset_id")
        conf = float(d.get("detection_confidence") or 0.0)
        label_parts = []
        if aid:
            label_parts.append(str(aid))
        elif tid is not None:
            label_parts.append(f"T{tid}")
        else:
            label_parts.append(str(d.get("detected_class") or "pole"))
        label_parts.append(f"{conf:.2f}")
        label = " ".join(label_parts)
        cv2.rectangle(preview, (x1, y1), (x2, y2), (34, 197, 94), 2)
        ty = max(18, y1 - 6)
        cv2.rectangle(preview, (x1, ty - 16), (min(pw, x1 + 190), ty + 4), (15, 23, 42), -1)
        cv2.putText(preview, label, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    ok, encoded = cv2.imencode(".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    return encoded.tobytes() if ok else None


class LiveInferenceStore:
    """In-memory latest-frame store with throttled disk snapshot fallback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, LiveInferenceSession] = {}
        self._preview_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-preview")
        self._pending_preview: dict[str, Future] = {}

    def start_session(
        self,
        survey_run_id: str,
        job_id: str,
        device: str,
        stage: str = "detection_and_tracking",
        status_message: str = "Loading detection model and starting stream...",
        total_sampled_frames: int | None = None,
        source_video_fps: float | None = None,
        target_sampling_fps: float | None = None,
        sampling_mode: str | None = None,
        detection_runtime: str | None = None,
        detection_image_size: int | None = None,
    ) -> None:
        with self._lock:
            self._sessions[survey_run_id] = LiveInferenceSession(
                survey_run_id=survey_run_id,
                job_id=job_id,
                status="running",
                stage=stage,
                device=device,
                status_message=status_message,
                total_sampled_frames=total_sampled_frames,
                source_video_fps=source_video_fps,
                target_sampling_fps=target_sampling_fps,
                sampling_mode=sampling_mode,
                detection_runtime=detection_runtime,
                detection_image_size=detection_image_size,
            )

    def _encode_and_store(
        self,
        survey_run_id: str,
        job_id: str,
        frame_bgr_copy: np.ndarray,
        source_video: str,
        frame_index: int,
        source_frame_index: int | None,
        playback_timestamp: str,
        detections: list[dict[str, Any]],
        reports_dir: Path | None,
        encode_ts: float,
    ) -> None:
        jpeg_bytes = _encode_annotated_preview(frame_bgr_copy, detections)
        if jpeg_bytes is None:
            return
        with self._lock:
            sess = self._sessions.get(survey_run_id)
            if sess is not None and sess.job_id == job_id:
                sess.current_source_video = Path(source_video).name
                sess.current_frame_index = frame_index
                sess.source_frame_index = source_frame_index
                sess.current_timestamp = playback_timestamp
                sess.latest_detections = list(detections)
                sess.latest_frame_jpeg = jpeg_bytes
                sess.frame_seq += 1
                sess.last_preview_ts = encode_ts
                snapshot_dict = sess.to_status_dict()
            else:
                snapshot_dict = None
        if reports_dir is not None and snapshot_dict is not None:
            try:
                reports_dir.mkdir(parents=True, exist_ok=True)
                (reports_dir / "live_preview.jpg").write_bytes(jpeg_bytes)
                (reports_dir / "live_status.json").write_text(
                    json.dumps(snapshot_dict, indent=2), encoding="utf-8"
                )
            except Exception:
                pass

    def flush_preview(self, survey_run_id: str, timeout: float = 5.0) -> None:
        with self._lock:
            fut = self._pending_preview.get(survey_run_id)
        if fut is not None:
            try:
                fut.result(timeout=timeout)
            except Exception:
                pass

    def publish_frame(
        self,
        survey_run_id: str,
        job_id: str,
        frame_bgr_orig: np.ndarray,
        source_video: str,
        frame_index: int,
        playback_timestamp: str,
        frames_processed: int,
        processing_fps: float,
        total_detections: int,
        active_tracks: int,
        estimated_assets: int,
        selected_crops: int,
        progress_percent: float,
        detections: list[dict[str, Any]],
        reports_dir: Path | None = None,
        min_interval_ms: int = 500,
        force_encode: bool = False,
        source_frame_index: int | None = None,
        total_sampled_frames: int | None = None,
        status_message: str | None = None,
        elapsed_seconds: float | None = None,
        eta_seconds: float | None = None,
        annotated_segments_count: int | None = None,
        partial_video_available: bool | None = None,
        annotated_video_available: bool | None = None,
        non_blocking: bool = True,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            sess = self._sessions.get(survey_run_id)
            if sess is None or sess.job_id != job_id:
                sess = LiveInferenceSession(survey_run_id=survey_run_id, job_id=job_id, status="running")
                self._sessions[survey_run_id] = sess

            pending_fut = self._pending_preview.get(survey_run_id)
            encoder_busy = pending_fut is not None and not pending_fut.done()
            should_encode = (
                force_encode
                or sess.latest_frame_jpeg is None
                or (not encoder_busy and (now - sess.last_preview_ts) * 1000.0 >= max(100, min_interval_ms))
            )

            sess.status = "running"
            sess.stage = "detection_and_tracking"
            sess.progress_percent = progress_percent
            if total_sampled_frames is not None:
                sess.total_sampled_frames = total_sampled_frames
            sess.status_message = status_message or (
                f"{len(detections)} detection(s) in frame #{frame_index}"
                if detections
                else f"No detections in frame #{frame_index}"
            )
            sess.frames_processed = frames_processed
            sess.processing_fps = processing_fps
            if elapsed_seconds is not None:
                sess.elapsed_seconds = elapsed_seconds
            if eta_seconds is not None:
                sess.eta_seconds = eta_seconds
            if annotated_segments_count is not None:
                sess.annotated_segments_count = annotated_segments_count
            if partial_video_available is not None:
                sess.partial_video_available = partial_video_available
            if annotated_video_available is not None:
                sess.annotated_video_available = annotated_video_available
            sess.total_detections = total_detections
            sess.active_tracks = active_tracks
            sess.estimated_assets = estimated_assets
            sess.selected_crops = selected_crops
            sess.updated_at = time.time()

            for d in detections:
                if d.get("crop_path"):
                    sess.recent_crops.appendleft(
                        {
                            "detection_id": d.get("detection_id"),
                            "frame_index": d.get("frame_index"),
                            "track_id": d.get("track_id"),
                            "asset_id": d.get("asset_id"),
                            "confidence": d.get("detection_confidence"),
                            "class_name": d.get("detected_class"),
                            "crop_path": d.get("crop_path"),
                        }
                    )

        if should_encode and frame_bgr_orig is not None and frame_bgr_orig.size > 0:
            if non_blocking and not force_encode:
                frame_copy = frame_bgr_orig.copy()
                fut = self._preview_executor.submit(
                    self._encode_and_store,
                    survey_run_id,
                    job_id,
                    frame_copy,
                    source_video,
                    frame_index,
                    source_frame_index,
                    playback_timestamp,
                    list(detections),
                    reports_dir,
                    now,
                )
                with self._lock:
                    self._pending_preview[survey_run_id] = fut
            else:
                self._encode_and_store(
                    survey_run_id,
                    job_id,
                    frame_bgr_orig,
                    source_video,
                    frame_index,
                    source_frame_index,
                    playback_timestamp,
                    list(detections),
                    reports_dir,
                    now,
                )

    def update_summary(
        self,
        survey_run_id: str,
        status: str | None = None,
        stage: str | None = None,
        estimated_assets: int | None = None,
        selected_crops: int | None = None,
        progress_percent: float | None = None,
        status_message: str | None = None,
        annotated_segments_count: int | None = None,
        partial_video_available: bool | None = None,
        annotated_video_available: bool | None = None,
        reports_dir: Path | None = None,
    ) -> None:
        self.flush_preview(survey_run_id)
        with self._lock:
            sess = self._sessions.get(survey_run_id)
            if sess is None:
                return
            if status is not None:
                sess.status = status
            if stage is not None:
                sess.stage = stage
            if estimated_assets is not None:
                sess.estimated_assets = estimated_assets
            if selected_crops is not None:
                sess.selected_crops = selected_crops
            if progress_percent is not None:
                sess.progress_percent = progress_percent
            if annotated_segments_count is not None:
                sess.annotated_segments_count = annotated_segments_count
            if partial_video_available is not None:
                sess.partial_video_available = partial_video_available
            if annotated_video_available is not None:
                sess.annotated_video_available = annotated_video_available
            if status_message is not None:
                sess.status_message = status_message
            elif status == "completed":
                sess.status_message = "Detection and pipeline processing completed"
            elif status == "cancelled":
                sess.status_message = "Processing cancelled by user"
            sess.updated_at = time.time()
            snapshot = sess.to_status_dict()

        if reports_dir is not None:
            try:
                reports_dir.mkdir(parents=True, exist_ok=True)
                (reports_dir / "live_status.json").write_text(
                    json.dumps(snapshot, indent=2), encoding="utf-8"
                )
            except Exception:
                pass

    def update_custom_state(self, survey_run_id: str, payload: dict[str, Any]) -> None:
        with self._lock:
            if not hasattr(self, "_custom_states"):
                self._custom_states: dict[str, dict[str, Any]] = {}
            self._custom_states[survey_run_id] = dict(payload)

    def get_status(self, survey_run_id: str, reports_dir: Path | None = None) -> dict[str, Any]:
        with self._lock:
            if hasattr(self, "_custom_states") and survey_run_id in self._custom_states:
                return dict(self._custom_states[survey_run_id])
            sess = self._sessions.get(survey_run_id)
            if sess is not None:
                return sess.to_status_dict()
        if reports_dir is not None:
            status_file = reports_dir / "live_status.json"
            if status_file.is_file():
                try:
                    return json.loads(status_file.read_text(encoding="utf-8"))
                except Exception:
                    pass
        return {
            "survey_run_id": survey_run_id,
            "job_id": None,
            "status": "idle",
            "stage": None,
            "device": "cpu",
            "progress_percent": 0.0,
            "current_source_video": None,
            "current_frame_index": None,
            "source_frame_index": None,
            "total_sampled_frames": None,
            "current_timestamp": None,
            "status_message": "Idle",
            "frames_processed": 0,
            "processing_fps": 0.0,
            "total_detections": 0,
            "active_tracks": 0,
            "estimated_assets": 0,
            "selected_crops": 0,
            "frame_seq": 0,
            "has_preview_frame": False,
            "latest_detections": [],
            "recent_crops": [],
        }

    def get_preview_frame_jpeg(self, survey_run_id: str, reports_dir: Path | None = None) -> bytes | None:
        with self._lock:
            sess = self._sessions.get(survey_run_id)
            if sess is not None and sess.latest_frame_jpeg is not None:
                return sess.latest_frame_jpeg
        if reports_dir is not None:
            preview_file = reports_dir / "live_preview.jpg"
            if preview_file.is_file():
                return preview_file.read_bytes()
        return None


live_inference_store = LiveInferenceStore()
