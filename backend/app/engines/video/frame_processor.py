"""Memory-efficient sequential video frame reader with timestamp-based sampling and cancellation."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Iterator

import cv2
import numpy as np

from backend.app.core.config import settings

logger = logging.getLogger(__name__)


@dataclass
class DecodedFrame:
    """Single decoded video frame paired with synchronization metadata."""

    global_frame_index: int
    source_frame_index: int
    source_video: str
    source_clip_index: int
    global_pts_ms: float
    global_playback_timestamp: str
    image_bgr: np.ndarray
    original_width: int
    original_height: int
    scale_x: float
    scale_y: float
    telemetry: dict
    original_bgr: np.ndarray | None = None


class AdaptiveSamplingController:
    """
    Experimental adaptive sampling controller that increases sampling density around
    detected poles and uses a lower base rate elsewhere.
    """

    def __init__(
        self,
        base_fps: float,
        boost_fps: float = 5.0,
        cooldown_ms: float = 2000.0,
    ) -> None:
        self.base_fps = max(0.25, float(base_fps))
        self.boost_fps = max(self.base_fps, float(boost_fps))
        self.cooldown_ms = max(250.0, float(cooldown_ms))
        self.boost_until_pts_ms: float = -1.0

    def observe(self, pts_ms: float, detection_count: int) -> None:
        if detection_count > 0:
            self.boost_until_pts_ms = max(self.boost_until_pts_ms, pts_ms + self.cooldown_ms)

    def current_step_ms(self, pts_ms: float) -> float:
        fps = self.boost_fps if pts_ms <= self.boost_until_pts_ms else self.base_fps
        return 1000.0 / max(0.1, fps)


def parse_fps_string(rate_str: str | None) -> float | None:
    if not rate_str or rate_str in {"0/0", "N/A"}:
        return None
    try:
        frac = Fraction(rate_str)
        if frac.denominator == 0:
            return None
        return float(frac)
    except (ValueError, ZeroDivisionError):
        try:
            return float(rate_str)
        except ValueError:
            return None


def resolve_session_source_fps(session: dict, merge_report: dict | None = None) -> float:
    """Resolve authoritative source video FPS from clip metadata or duration/frame_count."""
    clips = session.get("clips") or []
    for clip in clips:
        fps = parse_fps_string(clip.get("r_frame_rate"))
        if fps and fps > 0:
            return round(fps, 4)
    if merge_report:
        for off in merge_report.get("clip_offsets") or []:
            fps = parse_fps_string(off.get("r_frame_rate"))
            if fps and fps > 0:
                return round(fps, 4)
    total_frames = float(session.get("total_frames") or 0)
    total_dur = float(session.get("total_duration_seconds") or 0)
    if total_frames > 0 and total_dur > 0:
        return round(total_frames / total_dur, 4)
    return 30.0


def _load_frame_mapping_index(frame_mapping_path: Path) -> dict[tuple[str, int], dict]:
    """Load synchronized frame mapping keyed by (resolved_source_video, source_frame_index)."""
    mapping: dict[tuple[str, int], dict] = {}
    with frame_mapping_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            rec = json.loads(text)
            key = (str(Path(rec["source_video"]).resolve()), int(rec["source_frame_index"]))
            mapping[key] = rec
    return mapping


def _load_global_frame_mapping(frame_mapping_path: Path) -> dict[int, dict]:
    mapping: dict[int, dict] = {}
    with frame_mapping_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            rec = json.loads(text)
            mapping[int(rec["global_frame_index"])] = rec
    return mapping


def compute_sampled_indices_from_timestamps(
    frame_records: list[dict],
    target_sampling_fps: float | None = None,
    sampling_mode: str = "fixed_fps",
    sample_interval: int = 1,
    max_duration_seconds: float | None = None,
    max_frames: int | None = None,
) -> list[int]:
    """Compute exact selected global_frame_index values from frame_mapping records."""
    if not frame_records:
        return []
    max_pts_ms = (max_duration_seconds * 1000.0) if max_duration_seconds else None
    selected: list[int] = []

    if sampling_mode == "all_frames" or (
        sampling_mode in {"fixed_fps", "adaptive_fps"} and target_sampling_fps is not None and target_sampling_fps <= 0
    ):
        for rec in frame_records:
            pts_ms = float(rec.get("global_pts_ms", 0.0))
            if max_pts_ms is not None and selected and pts_ms > max_pts_ms:
                break
            selected.append(int(rec["global_frame_index"]))
            if max_frames is not None and len(selected) >= max_frames:
                break
        return selected

    if sampling_mode in {"fixed_fps", "adaptive_fps"} and target_sampling_fps and target_sampling_fps > 0:
        period_ms = 1000.0 / float(target_sampling_fps)
        base_pts_ms: float | None = None
        step_k = 0
        next_target_ms: float | None = None
        for rec in frame_records:
            pts_ms = float(rec.get("global_pts_ms", 0.0))
            if max_pts_ms is not None and selected and pts_ms > max_pts_ms:
                break
            if base_pts_ms is None:
                base_pts_ms = pts_ms
                next_target_ms = pts_ms
            if pts_ms + 1e-3 >= (next_target_ms if next_target_ms is not None else pts_ms):
                selected.append(int(rec["global_frame_index"]))
                if max_frames is not None and len(selected) >= max_frames:
                    break
                if sampling_mode == "fixed_fps":
                    while base_pts_ms + step_k * period_ms <= pts_ms + 1e-3:
                        step_k += 1
                    next_target_ms = base_pts_ms + step_k * period_ms
                else:
                    while (next_target_ms or 0.0) <= pts_ms + 1e-3:
                        next_target_ms = (next_target_ms or 0.0) + period_ms
        return selected

    interval = max(1, int(sample_interval or 1))
    for rec in frame_records:
        g_idx = int(rec["global_frame_index"])
        pts_ms = float(rec.get("global_pts_ms", 0.0))
        if max_pts_ms is not None and selected and pts_ms > max_pts_ms:
            break
        if g_idx % interval == 0:
            selected.append(g_idx)
            if max_frames is not None and len(selected) >= max_frames:
                break
    return selected


def estimate_sampled_frames(
    sessions: list[dict],
    sync_reports: dict[str, dict] | None = None,
    target_sampling_fps: float | None = None,
    sampling_mode: str = "fixed_fps",
    sample_interval: int = 1,
    max_duration_seconds: float | None = None,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """
    Estimate total sampled frame count from synchronized frame_mapping timestamps if present,
    or from session duration & FPS metadata otherwise.
    """
    total_source_frames = 0
    total_duration_s = 0.0
    estimated_sampled = 0
    source_fps_vals: list[float] = []

    for sess in sessions:
        sid = sess["session_id"]
        s_frames = int(sess.get("total_frames") or 0)
        s_dur = float(sess.get("total_duration_seconds") or 0.0)
        total_source_frames += s_frames
        total_duration_s += s_dur
        source_fps_vals.append(resolve_session_source_fps(sess))

        mapping_path = (
            Path(sync_reports[sid]["frame_mapping_path"])
            if sync_reports and sid in sync_reports and sync_reports[sid].get("frame_mapping_path")
            else None
        )
        if mapping_path and mapping_path.is_file():
            records = [
                json.loads(line)
                for line in mapping_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            chosen = compute_sampled_indices_from_timestamps(
                records,
                target_sampling_fps=target_sampling_fps,
                sampling_mode=sampling_mode,
                sample_interval=sample_interval,
                max_duration_seconds=max_duration_seconds,
                max_frames=None,
            )
            estimated_sampled += len(chosen)
        else:
            eff_dur = min(s_dur, max_duration_seconds) if max_duration_seconds else s_dur
            src_fps = source_fps_vals[-1] if source_fps_vals else 30.0
            eff_frames = int(round(eff_dur * src_fps)) if max_duration_seconds and s_dur > 0 else s_frames
            if sampling_mode == "all_frames":
                estimated_sampled += max(1, eff_frames)
            elif sampling_mode in {"fixed_fps", "adaptive_fps"} and target_sampling_fps and target_sampling_fps > 0:
                if eff_dur > 0:
                    estimated_sampled += max(1, int(eff_dur * target_sampling_fps) + 1)
                else:
                    estimated_sampled += max(1, eff_frames)
            else:
                iv = max(1, int(sample_interval or 1))
                estimated_sampled += max(1, (max(1, eff_frames) + iv - 1) // iv)

    if max_frames is not None:
        estimated_sampled = min(estimated_sampled, int(max_frames))

    avg_source_fps = round(sum(source_fps_vals) / len(source_fps_vals), 3) if source_fps_vals else 30.0
    return {
        "total_source_frames": total_source_frames,
        "total_duration_seconds": round(total_duration_s, 3),
        "source_video_fps": avg_source_fps,
        "estimated_sampled_frames": max(0, estimated_sampled),
    }


def _should_select_frame(
    global_idx: int,
    pts_ms: float,
    sampling_mode: str,
    interval: int,
    target_sampling_fps: float | None,
    sampling_state: dict[str, float | int | None] | float | None,
    adaptive_controller: AdaptiveSamplingController | None,
) -> tuple[bool, dict[str, float | int | None] | float | None]:
    """Decide whether to decode & infer the current frame without accumulated sampling drift."""
    if sampling_mode == "all_frames":
        return True, sampling_state

    if sampling_mode in {"fixed_fps", "adaptive_fps"} and target_sampling_fps and target_sampling_fps > 0:
        if isinstance(sampling_state, dict):
            base_pts = sampling_state.get("base_pts_ms")
            step_k = int(sampling_state.get("step_k") or 0)
            target = sampling_state.get("next_target_ms")
        else:
            base_pts = None
            step_k = 0
            target = sampling_state

        if base_pts is None:
            base_pts = pts_ms
        if target is None:
            target = pts_ms

        if pts_ms + 1e-3 >= float(target):
            if sampling_mode == "adaptive_fps" and adaptive_controller is not None:
                step_ms = adaptive_controller.current_step_ms(pts_ms)
                nxt = float(target)
                while nxt <= pts_ms + 1e-3:
                    nxt += step_ms
                return True, {"base_pts_ms": float(base_pts), "step_k": step_k + 1, "next_target_ms": nxt}

            period_ms = 1000.0 / float(target_sampling_fps)
            while float(base_pts) + step_k * period_ms <= pts_ms + 1e-3:
                step_k += 1
            nxt = float(base_pts) + step_k * period_ms
            return True, {"base_pts_ms": float(base_pts), "step_k": step_k, "next_target_ms": nxt}
        return False, {"base_pts_ms": float(base_pts), "step_k": step_k, "next_target_ms": float(target)}

    return (global_idx % interval == 0), sampling_state


def iter_session_frames(
    session: dict,
    merge_report: dict,
    frame_mapping_path: str | Path,
    sample_interval: int | None = None,
    resize_width: int | None = None,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    max_duration_seconds: float | None = None,
    max_frames: int | None = None,
    target_sampling_fps: float | None = None,
    sampling_mode: str = "legacy_interval",
    adaptive_controller: AdaptiveSamplingController | None = None,
    profiler: Any | None = None,
) -> Iterator[DecodedFrame]:
    """
    Sequentially yield decoded frames from a session without loading video into RAM.

    Supports both legacy frame-interval sampling and timestamp-driven target FPS
    (0.5, 1, 2, 3, 5, 10 FPS, All frames, or experimental Adaptive FPS).
    """
    interval = max(1, sample_interval or settings.frame_sample_interval)
    target_width = resize_width if resize_width is not None else settings.inference_resize_width
    mapping_path = Path(frame_mapping_path).resolve()

    reencoded = bool(merge_report.get("reencoded"))
    merged_video = merge_report.get("merged_video_path")
    yielded_count = 0
    max_pts_ms = (max_duration_seconds * 1000.0) if max_duration_seconds else None
    next_target_pts_ms: float | None = None

    def _record_prof(key: str, dt: float) -> None:
        if profiler is not None:
            profiler.record(key, dt)

    if reencoded and merged_video and Path(merged_video).exists():
        global_map = _load_global_frame_mapping(mapping_path)
        total_expected = len(global_map)
        cap = cv2.VideoCapture(str(merged_video))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open merged video for decoding: {merged_video}")
        try:
            frame_idx = 0
            while True:
                if cancel_check and cancel_check():
                    logger.info("Frame processing cancelled at global frame %d.", frame_idx)
                    break
                if max_frames is not None and yielded_count >= max_frames:
                    break

                t_sel0 = time.perf_counter()
                rec = global_map.get(frame_idx)
                if rec is None:
                    rec = {
                        "global_frame_index": frame_idx,
                        "source_frame_index": frame_idx,
                        "source_video": str(merged_video),
                        "source_clip_index": 1,
                        "global_pts_ms": 0.0,
                        "global_playback_timestamp": "00:00:00.000",
                        "telemetry_missing_from_mapping": True,
                    }
                pts_ms = float(rec.get("global_pts_ms", 0.0))
                if max_pts_ms is not None and yielded_count > 0 and pts_ms > max_pts_ms:
                    _record_prof("frame_selection_s", time.perf_counter() - t_sel0)
                    break
                selected, next_target_pts_ms = _should_select_frame(
                    frame_idx,
                    pts_ms,
                    sampling_mode,
                    interval,
                    target_sampling_fps,
                    next_target_pts_ms,
                    adaptive_controller,
                )
                _record_prof("frame_selection_s", time.perf_counter() - t_sel0)

                if not selected:
                    t_dec0 = time.perf_counter()
                    ok = cap.grab()
                    _record_prof("video_decoding_s", time.perf_counter() - t_dec0)
                    if not ok:
                        break
                    frame_idx += 1
                    continue

                t_dec0 = time.perf_counter()
                ok, frame = cap.read()
                _record_prof("video_decoding_s", time.perf_counter() - t_dec0)
                if not ok or frame is None:
                    break

                orig_h, orig_w = frame.shape[:2]
                scale_x = 1.0
                scale_y = 1.0
                out_frame = frame
                if target_width and orig_w > target_width:
                    new_h = max(1, int(round(orig_h * (target_width / orig_w))))
                    out_frame = cv2.resize(frame, (target_width, new_h), interpolation=cv2.INTER_AREA)
                    scale_x = orig_w / out_frame.shape[1]
                    scale_y = orig_h / out_frame.shape[0]
                yield DecodedFrame(
                    global_frame_index=frame_idx,
                    source_frame_index=int(rec.get("source_frame_index", frame_idx)),
                    source_video=str(rec.get("source_video", merged_video)),
                    source_clip_index=int(rec.get("source_clip_index", 1)),
                    global_pts_ms=pts_ms,
                    global_playback_timestamp=str(rec.get("global_playback_timestamp", "00:00:00.000")),
                    image_bgr=out_frame,
                    original_width=orig_w,
                    original_height=orig_h,
                    scale_x=scale_x,
                    scale_y=scale_y,
                    telemetry=rec,
                    original_bgr=frame,
                )
                yielded_count += 1
                if progress_callback and total_expected > 0:
                    progress_callback(frame_idx + 1, total_expected)
                frame_idx += 1
        finally:
            cap.release()
        return

    # Decode directly from chronological source clips to avoid re-encoding artifacts
    clip_map = _load_frame_mapping_index(mapping_path)
    clip_offsets = merge_report.get("clip_offsets") or []
    total_expected = sum(int(c.get("frame_count") or 0) for c in clip_offsets)
    global_counter = 0

    for clip in clip_offsets:
        v_path = str(Path(clip["video_path"]).resolve())
        clip_idx = int(clip["clip_index"])
        start_global = int(clip.get("start_frame_index", global_counter))
        clip_fps = parse_fps_string(clip.get("r_frame_rate")) or 30.0
        clip_start_ms = float(clip.get("start_offset_ms", 0.0))
        missing_mapping_warned = False

        cap = cv2.VideoCapture(v_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open source video for decoding: {v_path}")
        try:
            src_idx = 0
            while True:
                if cancel_check and cancel_check():
                    logger.info("Frame processing cancelled at clip %d frame %d.", clip_idx, src_idx)
                    return
                if max_frames is not None and yielded_count >= max_frames:
                    return

                t_sel0 = time.perf_counter()
                rec = clip_map.get((v_path, src_idx))
                if rec is None:
                    if not missing_mapping_warned:
                        logger.warning(
                            "Frame (%s, %d) absent from frame_mapping.jsonl; using fallback timestamp.",
                            Path(v_path).name,
                            src_idx,
                        )
                        missing_mapping_warned = True
                    global_idx = start_global + src_idx
                    pts_ms = clip_start_ms + (src_idx * 1000.0 / clip_fps)
                    rec = {
                        "global_frame_index": global_idx,
                        "source_frame_index": src_idx,
                        "source_video": v_path,
                        "source_clip_index": clip_idx,
                        "global_pts_ms": round(pts_ms, 3),
                        "global_playback_timestamp": "00:00:00.000",
                        "telemetry_missing_from_mapping": True,
                    }
                else:
                    global_idx = int(rec.get("global_frame_index", start_global + src_idx))
                    pts_ms = float(
                        rec.get("global_pts_ms", clip_start_ms + (src_idx * 1000.0 / clip_fps))
                    )
                if max_pts_ms is not None and yielded_count > 0 and pts_ms > max_pts_ms:
                    _record_prof("frame_selection_s", time.perf_counter() - t_sel0)
                    return

                selected, next_target_pts_ms = _should_select_frame(
                    global_idx,
                    pts_ms,
                    sampling_mode,
                    interval,
                    target_sampling_fps,
                    next_target_pts_ms,
                    adaptive_controller,
                )
                _record_prof("frame_selection_s", time.perf_counter() - t_sel0)

                if not selected:
                    t_dec0 = time.perf_counter()
                    ok = cap.grab()
                    _record_prof("video_decoding_s", time.perf_counter() - t_dec0)
                    if not ok:
                        break
                    src_idx += 1
                    global_counter = max(global_counter, global_idx + 1)
                    continue

                t_dec0 = time.perf_counter()
                ok, frame = cap.read()
                _record_prof("video_decoding_s", time.perf_counter() - t_dec0)
                if not ok or frame is None:
                    break

                orig_h, orig_w = frame.shape[:2]
                scale_x = 1.0
                scale_y = 1.0
                out_frame = frame
                if target_width and orig_w > target_width:
                    new_h = max(1, int(round(orig_h * (target_width / orig_w))))
                    out_frame = cv2.resize(frame, (target_width, new_h), interpolation=cv2.INTER_AREA)
                    scale_x = orig_w / out_frame.shape[1]
                    scale_y = orig_h / out_frame.shape[0]
                yield DecodedFrame(
                    global_frame_index=global_idx,
                    source_frame_index=src_idx,
                    source_video=v_path,
                    source_clip_index=clip_idx,
                    global_pts_ms=pts_ms,
                    global_playback_timestamp=str(rec.get("global_playback_timestamp", "00:00:00.000")),
                    image_bgr=out_frame,
                    original_width=orig_w,
                    original_height=orig_h,
                    scale_x=scale_x,
                    scale_y=scale_y,
                    telemetry=rec,
                    original_bgr=frame,
                )
                yielded_count += 1
                if progress_callback and total_expected > 0:
                    progress_callback(global_idx + 1, total_expected)
                src_idx += 1
                global_counter = max(global_counter, global_idx + 1)
        finally:
            cap.release()


def load_frame_mapping_records(frame_mapping_path: str | Path) -> list[dict[str, Any]]:
    """Load ordered frame synchronization records from frame_mapping.jsonl."""
    path = Path(frame_mapping_path).resolve()
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                records.append(json.loads(text))
    records.sort(key=lambda r: int(r["global_frame_index"]))
    return records


def iter_selected_session_frames(
    session: dict,
    merge_report: dict,
    frame_mapping_path: str | Path,
    target_global_indices: list[int] | set[int],
    resize_width: int | None = None,
    cancel_check: Callable[[], bool] | None = None,
    profiler: Any | None = None,
) -> Iterator[DecodedFrame]:
    """
    Decode only a deterministic set of global_frame_index frames from a session,
    preserving exact source/global frame identity, presentation timestamps, and telemetry.
    """
    targets = set(int(i) for i in target_global_indices)
    if not targets:
        return

    target_width = resize_width if resize_width is not None else settings.inference_resize_width
    mapping_path = Path(frame_mapping_path).resolve()
    reencoded = bool(merge_report.get("reencoded"))
    merged_video = merge_report.get("merged_video_path")

    def _record_prof(key: str, dt: float) -> None:
        if profiler is not None:
            profiler.record(key, dt)

    if reencoded and merged_video and Path(merged_video).exists():
        global_map = _load_global_frame_mapping(mapping_path)
        max_target = max(targets)
        cap = cv2.VideoCapture(str(merged_video))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open merged video for recovery decoding: {merged_video}")
        try:
            frame_idx = 0
            while frame_idx <= max_target:
                if cancel_check and cancel_check():
                    return
                if frame_idx not in targets:
                    t_dec0 = time.perf_counter()
                    ok = cap.grab()
                    _record_prof("video_decoding_s", time.perf_counter() - t_dec0)
                    if not ok:
                        break
                    frame_idx += 1
                    continue

                t_dec0 = time.perf_counter()
                ok, frame = cap.read()
                _record_prof("video_decoding_s", time.perf_counter() - t_dec0)
                if not ok or frame is None:
                    break
                rec = global_map.get(
                    frame_idx,
                    {
                        "global_frame_index": frame_idx,
                        "source_frame_index": frame_idx,
                        "source_video": str(merged_video),
                        "source_clip_index": 1,
                        "global_pts_ms": 0.0,
                        "global_playback_timestamp": "00:00:00.000",
                        "telemetry_missing_from_mapping": True,
                    },
                )
                orig_h, orig_w = frame.shape[:2]
                scale_x = 1.0
                scale_y = 1.0
                out_frame = frame
                if target_width and orig_w > target_width:
                    new_h = max(1, int(round(orig_h * (target_width / orig_w))))
                    out_frame = cv2.resize(frame, (target_width, new_h), interpolation=cv2.INTER_AREA)
                    scale_x = orig_w / out_frame.shape[1]
                    scale_y = orig_h / out_frame.shape[0]
                yield DecodedFrame(
                    global_frame_index=frame_idx,
                    source_frame_index=int(rec.get("source_frame_index", frame_idx)),
                    source_video=str(rec.get("source_video", merged_video)),
                    source_clip_index=int(rec.get("source_clip_index", 1)),
                    global_pts_ms=float(rec.get("global_pts_ms", 0.0)),
                    global_playback_timestamp=str(rec.get("global_playback_timestamp", "00:00:00.000")),
                    image_bgr=out_frame,
                    original_width=orig_w,
                    original_height=orig_h,
                    scale_x=scale_x,
                    scale_y=scale_y,
                    telemetry=rec,
                    original_bgr=frame,
                )
                frame_idx += 1
        finally:
            cap.release()
        return

    global_map = _load_global_frame_mapping(mapping_path)
    targets_by_clip: dict[tuple[str, int], dict[int, dict]] = {}
    for gidx in sorted(targets):
        rec = global_map.get(gidx)
        if rec is None:
            continue
        v_key = str(Path(rec["source_video"]).resolve())
        c_idx = int(rec.get("source_clip_index", 1))
        src_idx = int(rec["source_frame_index"])
        targets_by_clip.setdefault((v_key, c_idx), {})[src_idx] = rec

    clip_offsets = merge_report.get("clip_offsets") or []
    for clip in clip_offsets:
        v_path = str(Path(clip["video_path"]).resolve())
        clip_idx = int(clip["clip_index"])
        clip_targets = targets_by_clip.get((v_path, clip_idx))
        if not clip_targets:
            continue

        max_src_idx = max(clip_targets.keys())
        cap = cv2.VideoCapture(v_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open source video for recovery decoding: {v_path}")
        try:
            src_idx = 0
            while src_idx <= max_src_idx:
                if cancel_check and cancel_check():
                    return
                rec = clip_targets.get(src_idx)
                if rec is None:
                    t_dec0 = time.perf_counter()
                    ok = cap.grab()
                    _record_prof("video_decoding_s", time.perf_counter() - t_dec0)
                    if not ok:
                        break
                    src_idx += 1
                    continue

                t_dec0 = time.perf_counter()
                ok, frame = cap.read()
                _record_prof("video_decoding_s", time.perf_counter() - t_dec0)
                if not ok or frame is None:
                    break

                orig_h, orig_w = frame.shape[:2]
                scale_x = 1.0
                scale_y = 1.0
                out_frame = frame
                if target_width and orig_w > target_width:
                    new_h = max(1, int(round(orig_h * (target_width / orig_w))))
                    out_frame = cv2.resize(frame, (target_width, new_h), interpolation=cv2.INTER_AREA)
                    scale_x = orig_w / out_frame.shape[1]
                    scale_y = orig_h / out_frame.shape[0]
                yield DecodedFrame(
                    global_frame_index=int(rec["global_frame_index"]),
                    source_frame_index=src_idx,
                    source_video=v_path,
                    source_clip_index=clip_idx,
                    global_pts_ms=float(rec.get("global_pts_ms", 0.0)),
                    global_playback_timestamp=str(rec.get("global_playback_timestamp", "00:00:00.000")),
                    image_bgr=out_frame,
                    original_width=orig_w,
                    original_height=orig_h,
                    scale_x=scale_x,
                    scale_y=scale_y,
                    telemetry=rec,
                    original_bgr=frame,
                )
                src_idx += 1
        finally:
            cap.release()
