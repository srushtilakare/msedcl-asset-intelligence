"""Progressive H.264 annotated inference video generator, segmenter, and reconstructor."""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.core.config import settings
from backend.app.engines.video.metadata import VideoMetadata, extract_video_metadata

logger = logging.getLogger(__name__)


CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "11kv_pole": (245, 158, 11),   # Amber/blue-ish in BGR -> wait: BGR (11, 158, 245) = orange/amber
    "33kv_pole": (68, 68, 239),    # Red
    "dtc": (217, 70, 239),         # Magenta/Purple
    "lt_pole": (129, 185, 16),     # Emerald
    "electrical_pole": (94, 197, 34),  # Green
}


def resolve_output_dimensions(
    orig_w: int,
    orig_h: int,
    resolution_preset: str = "720p",
) -> tuple[int, int]:
    """Resolve even (width, height) dimensions for H.264 yuv420p output."""
    preset = (resolution_preset or "720p").strip().lower()
    if preset == "1080p":
        max_w, max_h = 1920, 1080
    elif preset == "source":
        max_w, max_h = orig_w, orig_h
    else:
        max_w, max_h = 1280, 720

    scale = min(1.0, max_w / float(max(1, orig_w)), max_h / float(max(1, orig_h)))
    w = max(2, int(round(orig_w * scale)))
    h = max(2, int(round(orig_h * scale)))
    # H.264 yuv420p requires even width and height
    if w % 2 != 0:
        w = max(2, w - 1)
    if h % 2 != 0:
        h = max(2, h - 1)
    return w, h


def resolve_playback_timing(
    sampling_mode: str,
    target_sampling_fps: float | None,
    sample_interval: int,
    source_fps: float,
    timing_mode: str = "source_duration",
    accelerated_fps: float = 10.0,
) -> dict[str, Any]:
    """Compute encoder FPS and per-frame repeat count preserving source timing or accelerated playback."""
    src_fps = max(1.0, float(source_fps or 30.0))
    if sampling_mode == "all_frames":
        eff_sampling_fps = src_fps
    elif sampling_mode in {"fixed_fps", "adaptive_fps"} and target_sampling_fps and target_sampling_fps > 0:
        eff_sampling_fps = float(target_sampling_fps)
    else:
        eff_sampling_fps = src_fps / float(max(1, sample_interval or 1))

    if (timing_mode or "source_duration").lower() == "accelerated":
        enc_fps = max(2.0, min(30.0, float(accelerated_fps or 10.0)))
        repeat = 1
        preserves_duration = False
    else:
        # Ensure encoder FPS >= 2.0 for reliable browser MP4 seeking while preserving exact duration
        repeat = max(1, int(math.ceil(2.0 / max(0.1, eff_sampling_fps))))
        enc_fps = round(eff_sampling_fps * repeat, 4)
        preserves_duration = True

    return {
        "effective_sampling_fps": round(eff_sampling_fps, 4),
        "encoder_fps": enc_fps,
        "frame_repeat": repeat,
        "preserves_source_duration": preserves_duration,
        "timing_mode": "source_duration" if preserves_duration else "accelerated",
    }


def render_annotated_frame(
    frame_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    out_w: int,
    out_h: int,
    global_frame_index: int,
    source_frame_index: int,
    source_clip_index: int,
    playback_timestamp: str,
    pts_ms: float,
    model_label: str = "RT-DETR-X",
    sampling_label: str = "SAMPLED INFERENCE",
    is_interpolated_overlay: bool = False,
    track_to_asset: dict[int, dict[str, Any]] | None = None,
    active_tracks_count: int | None = None,
) -> np.ndarray:
    """Render bounding boxes, confidence, track/asset IDs, and HUD onto an isolated resized frame copy."""
    orig_h, orig_w = frame_bgr.shape[:2]
    if orig_w == out_w and orig_h == out_h:
        canvas = frame_bgr.copy()
    else:
        interp = cv2.INTER_AREA if (out_w < orig_w or out_h < orig_h) else cv2.INTER_LINEAR
        canvas = cv2.resize(frame_bgr, (out_w, out_h), interpolation=interp)

    sx = out_w / float(max(1, orig_w))
    sy = out_h / float(max(1, orig_h))

    # Top & bottom translucent HUD bars
    hud_h = max(28, int(round(out_h * 0.045)))
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (out_w, hud_h), (15, 23, 42), -1)
    cv2.rectangle(overlay, (0, out_h - hud_h), (out_w, out_h), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, canvas)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.42, min(0.65, out_w / 1920.0 * 0.75))
    thickness = 1 if out_w < 1000 else 2

    mode_text = (
        f"TRACKED OVERLAY (INTERPOLATED) | {sampling_label}"
        if is_interpolated_overlay
        else f"SAMPLED INFERENCE (MODEL OUTPUT) | {sampling_label}"
    )
    mode_color = (56, 189, 248) if is_interpolated_overlay else (74, 222, 128)
    cv2.putText(canvas, mode_text, (10, int(hud_h * 0.68)), font, font_scale, mode_color, thickness, cv2.LINE_AA)

    model_txt = f"{model_label}"
    (mw, _), _ = cv2.getTextSize(model_txt, font, font_scale, thickness)
    cv2.putText(
        canvas,
        model_txt,
        (max(10, out_w - mw - 12), int(hud_h * 0.68)),
        font,
        font_scale,
        (226, 232, 240),
        thickness,
        cv2.LINE_AA,
    )

    bottom_left = (
        f"Time: {playback_timestamp} ({pts_ms:.0f}ms) | "
        f"Global #{global_frame_index} | Clip {source_clip_index} #{source_frame_index}"
    )
    cv2.putText(
        canvas,
        bottom_left,
        (10, out_h - int(hud_h * 0.3)),
        font,
        font_scale,
        (248, 250, 252),
        thickness,
        cv2.LINE_AA,
    )

    tr_txt = f" | Tracks: {active_tracks_count}" if active_tracks_count is not None else ""
    bottom_right = f"Detections: {len(detections)}{tr_txt}"
    (rw, _), _ = cv2.getTextSize(bottom_right, font, font_scale, thickness)
    cv2.putText(
        canvas,
        bottom_right,
        (max(10, out_w - rw - 12), out_h - int(hud_h * 0.3)),
        font,
        font_scale,
        (248, 250, 252),
        thickness,
        cv2.LINE_AA,
    )

    # Draw bounding boxes and labels
    for det in detections:
        bbox = det.get("bounding_box") or []
        if len(bbox) != 4:
            continue
        x1 = max(0, min(out_w - 2, int(round(float(bbox[0]) * sx))))
        y1 = max(0, min(out_h - 2, int(round(float(bbox[1]) * sy))))
        x2 = max(x1 + 1, min(out_w - 1, int(round(float(bbox[2]) * sx))))
        y2 = max(y1 + 1, min(out_h - 1, int(round(float(bbox[3]) * sy))))

        tid = det.get("track_id")
        asset_info = (track_to_asset or {}).get(int(tid)) if tid is not None else None
        asset_code = det.get("asset_id") or (asset_info.get("asset_code") if asset_info else None)
        pred_cls = det.get("predicted_class") or (asset_info.get("predicted_class") if asset_info else None)
        pole_mat = det.get("pole_material") or (asset_info.get("pole_material") if asset_info else None)
        conf = float(det.get("detection_confidence") or 0.0)
        det_cls = str(det.get("detected_class") or "pole")

        color = CLASS_COLORS_BGR.get(str(pred_cls or det_cls), (34, 197, 94))
        box_thick = 2 if out_w <= 1280 else 3
        if is_interpolated_overlay:
            # Dashed/lighter look for interpolated boxes via thinner outline
            box_thick = 1
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, box_thick)

        parts: list[str] = []
        if asset_code:
            parts.append(str(asset_code))
        if tid is not None:
            parts.append(f"T{tid}")
        if pred_cls:
            parts.append(str(pred_cls).upper())
        else:
            parts.append(det_cls)
        if pole_mat:
            parts.append(str(pole_mat).upper())
        parts.append(f"{conf:.2f}")
        label = " | ".join(parts)

        lbl_scale = max(0.38, font_scale * 0.9)
        (tw, th), baseline = cv2.getTextSize(label, font, lbl_scale, 1)
        ty = max(hud_h + th + 8, y1 - 4)
        bg_y1 = max(0, ty - th - 6)
        bg_y2 = min(out_h - hud_h, ty + baseline + 2)
        bg_x2 = min(out_w, x1 + tw + 10)
        cv2.rectangle(canvas, (x1, bg_y1), (bg_x2, bg_y2), (15, 23, 42), -1)
        cv2.rectangle(canvas, (x1, bg_y1), (bg_x2, bg_y2), color, 1)
        cv2.putText(canvas, label, (x1 + 5, bg_y2 - 4), font, lbl_scale, (255, 255, 255), 1, cv2.LINE_AA)

    return canvas


def validate_mp4_with_ffprobe(
    video_path: Path,
    ffprobe_path: str | None = None,
) -> tuple[bool, VideoMetadata | None, str | None]:
    """Verify MP4 file integrity, H.264 codec, and non-zero duration/frame count via FFprobe."""
    if not video_path.is_file() or video_path.stat().st_size <= 0:
        return False, None, "Output MP4 file missing or empty."
    try:
        meta = extract_video_metadata(video_path, ffprobe_path=ffprobe_path)
    except Exception as exc:
        return False, None, f"FFprobe validation failed: {exc}"

    if not meta.codec_name or "264" not in meta.codec_name.lower():
        return False, meta, f"Unexpected codec '{meta.codec_name}' (expected h264)."
    if (meta.duration_seconds or 0.0) <= 0.0:
        return False, meta, "Video duration is <= 0."
    if (meta.frame_count or 0) <= 0:
        return False, meta, "Video frame_count is <= 0."
    return True, meta, None


def _concat_mp4_segments_lossless(
    segment_paths: list[Path],
    output_path: Path,
    ffmpeg_path: str | None = None,
) -> Path:
    """Losslessly concatenate finalized H.264 segments with +faststart for browser seeking."""
    if not segment_paths:
        raise RuntimeError("No finalized video segments available to concatenate.")

    ffmpeg_bin = ffmpeg_path or settings.ffmpeg_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_suffix(".tmp.mp4")
    list_file = output_path.parent / f".{output_path.stem}_concat_list.txt"

    lines = []
    for sp in segment_paths:
        posix_p = sp.resolve().as_posix().replace("'", "'\\''")
        lines.append(f"file '{posix_p}'")
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(tmp_out),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not tmp_out.is_file() or tmp_out.stat().st_size == 0:
            raise RuntimeError(
                f"FFmpeg segment concatenation failed: {proc.stderr.strip()[:400]}"
            )
        ok, _meta, err = validate_mp4_with_ffprobe(tmp_out)
        if not ok:
            raise RuntimeError(f"Concatenated MP4 failed FFprobe validation: {err}")
        for attempt in range(4):
            try:
                os.replace(tmp_out, output_path)
                break
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.25 * (attempt + 1))
        return output_path
    finally:
        if list_file.exists():
            try:
                list_file.unlink()
            except OSError:
                pass
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass


class ProgressiveAnnotatedVideoWriter:
    """
    Bounded-memory progressive H.264 video writer that finalizes playable MP4 segments
    during detection and atomically builds the complete annotated_inference.mp4 immediately
    after detection_and_tracking completes.
    """

    def __init__(
        self,
        survey_run_id: str,
        segments_dir: Path,
        output_path: Path,
        out_w: int,
        out_h: int,
        encoder_fps: float,
        frame_repeat: int = 1,
        effective_sampling_fps: float = 2.0,
        preserves_source_duration: bool = True,
        sampling_mode: str = "fixed_fps",
        sampling_label: str = "2.0 FPS",
        model_label: str = "RT-DETR-X",
        resolution_preset: str = "720p",
        segment_size_frames: int = 20,
        ffmpeg_path: str | None = None,
        ffprobe_path: str | None = None,
    ) -> None:
        self.survey_run_id = survey_run_id
        self.segments_dir = Path(segments_dir)
        self.output_path = Path(output_path)
        self.partial_path = self.segments_dir / "partial_annotated_inference.mp4"
        self.manifest_path = self.segments_dir / "segments_manifest.json"
        self.meta_path = self.output_path.parent / "annotated_inference_meta.json"

        self.out_w = int(out_w)
        self.out_h = int(out_h)
        self.encoder_fps = max(1.0, float(encoder_fps))
        self.frame_repeat = max(1, int(frame_repeat))
        self.effective_sampling_fps = float(effective_sampling_fps)
        self.preserves_source_duration = bool(preserves_source_duration)
        self.sampling_mode = sampling_mode
        self.sampling_label = sampling_label
        self.model_label = model_label
        self.resolution_preset = resolution_preset
        self.segment_size_frames = max(5, int(segment_size_frames))
        self.ffmpeg_bin = ffmpeg_path or settings.ffmpeg_path
        self.ffprobe_bin = ffprobe_path or settings.ffprobe_path

        self.segments_dir.mkdir(parents=True, exist_ok=True)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._current_tmp_path: Path | None = None
        self._current_seg_path: Path | None = None
        self._current_seg_index: int = 0
        self._current_seg_frames: int = 0
        self._current_start_frame: int | None = None
        self._current_end_frame: int | None = None
        self._current_start_ts: str | None = None
        self._current_end_ts: str | None = None

        self.finalized_segments: list[dict[str, Any]] = []
        self.total_frames_written: int = 0
        self.total_encoding_seconds: float = 0.0
        self.status: str = "recording"
        self.error_message: str | None = None

        self._write_manifest()

    def _start_segment(self) -> None:
        self._current_seg_index += 1
        seg_name = f"segment_{self._current_seg_index:04d}.mp4"
        self._current_seg_path = self.segments_dir / seg_name
        self._current_tmp_path = self.segments_dir / f".{seg_name}.tmp.mp4"
        self._current_seg_frames = 0
        self._current_start_frame = None
        self._current_end_frame = None
        self._current_start_ts = None
        self._current_end_ts = None

        gop = max(1, min(10, int(round(self.encoder_fps))))
        cmd = [
            self.ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{self.out_w}x{self.out_h}",
            "-r",
            f"{self.encoder_fps:.4f}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-g",
            str(gop),
            "-threads",
            "2",
            "-video_track_timescale",
            "90000",
            "-movflags",
            "+faststart",
            str(self._current_tmp_path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write_frame(
        self,
        frame_bgr: np.ndarray,
        detections: list[dict[str, Any]],
        global_frame_index: int,
        source_frame_index: int,
        source_clip_index: int,
        playback_timestamp: str,
        pts_ms: float,
        active_tracks_count: int | None = None,
        is_interpolated_overlay: bool = False,
        track_to_asset: dict[int, dict[str, Any]] | None = None,
    ) -> None:
        """Render and write a single annotated frame into the active progressive MP4 segment."""
        t0 = time.perf_counter()
        annotated = render_annotated_frame(
            frame_bgr=frame_bgr,
            detections=detections,
            out_w=self.out_w,
            out_h=self.out_h,
            global_frame_index=global_frame_index,
            source_frame_index=source_frame_index,
            source_clip_index=source_clip_index,
            playback_timestamp=playback_timestamp,
            pts_ms=pts_ms,
            model_label=self.model_label,
            sampling_label=self.sampling_label,
            is_interpolated_overlay=is_interpolated_overlay,
            track_to_asset=track_to_asset,
            active_tracks_count=active_tracks_count,
        )
        raw_bytes = np.ascontiguousarray(annotated, dtype=np.uint8).tobytes()

        with self._lock:
            if self._proc is None:
                self._start_segment()

            if self._current_start_frame is None:
                self._current_start_frame = global_frame_index
                self._current_start_ts = playback_timestamp
            self._current_end_frame = global_frame_index
            self._current_end_ts = playback_timestamp

            assert self._proc is not None and self._proc.stdin is not None
            try:
                for _ in range(self.frame_repeat):
                    self._proc.stdin.write(raw_bytes)
                self._proc.stdin.flush()
            except BrokenPipeError as exc:
                err_txt = ""
                if self._proc.stderr:
                    err_txt = self._proc.stderr.read().decode("utf-8", errors="replace")[:300]
                self.error_message = f"FFmpeg stdin pipe broken: {err_txt or exc}"
                self._cleanup_current_tmp()
                raise RuntimeError(self.error_message) from exc

            self._current_seg_frames += 1
            self.total_frames_written += 1

            should_flush = self._current_seg_frames >= self.segment_size_frames

        if should_flush:
            self.flush_segment()

        self.total_encoding_seconds += time.perf_counter() - t0

    def _cleanup_current_tmp(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.kill()
                proc.wait(timeout=3)
            except Exception:
                pass
        if self._current_tmp_path and self._current_tmp_path.exists():
            try:
                self._current_tmp_path.unlink()
            except OSError:
                pass
        self._current_tmp_path = None
        self._current_seg_path = None
        self._current_seg_frames = 0

    def flush_segment(self) -> dict[str, Any] | None:
        """Close the active FFmpeg segment process, validate the MP4 segment, and publish it."""
        with self._lock:
            proc = self._proc
            tmp_path = self._current_tmp_path
            seg_path = self._current_seg_path
            seg_idx = self._current_seg_index
            seg_frames = self._current_seg_frames
            start_f = self._current_start_frame
            end_f = self._current_end_frame
            start_ts = self._current_start_ts
            end_ts = self._current_end_ts

            self._proc = None
            self._current_tmp_path = None
            self._current_seg_path = None
            self._current_seg_frames = 0

        if proc is None or tmp_path is None or seg_path is None:
            return None

        if seg_frames <= 0:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            return None

        stderr_txt = ""
        try:
            if proc.stdin:
                proc.stdin.close()
            rc = proc.wait(timeout=30)
            if proc.stderr:
                stderr_txt = proc.stderr.read().decode("utf-8", errors="replace").strip()
        except Exception as exc:
            self.error_message = f"Failed waiting for FFmpeg segment close: {exc}"
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise RuntimeError(self.error_message) from exc

        if rc != 0 or not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            self.error_message = f"Segment {seg_idx} encoding failed (rc={rc}): {stderr_txt[:300]}"
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise RuntimeError(self.error_message)

        ok, meta, err = validate_mp4_with_ffprobe(tmp_path, ffprobe_path=self.ffprobe_bin)
        if not ok:
            self.error_message = f"Segment {seg_idx} failed FFprobe validation: {err}"
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(self.error_message)

        os.replace(tmp_path, seg_path)
        seg_info = {
            "segment_index": seg_idx,
            "filename": seg_path.name,
            "file_path": str(seg_path),
            "sampled_frames": seg_frames,
            "encoded_frames": meta.frame_count if meta else seg_frames * self.frame_repeat,
            "duration_seconds": round(float(meta.duration_seconds or 0.0), 3) if meta else 0.0,
            "size_bytes": seg_path.stat().st_size,
            "start_frame": start_f,
            "end_frame": end_f,
            "start_timestamp": start_ts,
            "end_timestamp": end_ts,
            "status": "finalized",
        }
        self.finalized_segments.append(seg_info)
        self._write_manifest()
        return seg_info

    def build_partial_video(self) -> Path | None:
        """Build or refresh partial_annotated_inference.mp4 from all finalized segments via lossless copy."""
        seg_paths = [
            Path(s["file_path"])
            for s in self.finalized_segments
            if Path(s["file_path"]).is_file()
        ]
        if not seg_paths:
            return None
        _concat_mp4_segments_lossless(seg_paths, self.partial_path, ffmpeg_path=self.ffmpeg_bin)
        return self.partial_path

    def cancel_and_preserve(self) -> dict[str, Any]:
        """Safely flush any already-piped frames and preserve all finalized segments on cancellation."""
        try:
            self.flush_segment()
        except Exception as exc:
            logger.warning("Cleanup of active segment on cancel: %s", exc)
            self._cleanup_current_tmp()

        self.status = "partial_cancelled" if self.finalized_segments else "cancelled"
        partial_file = None
        if self.finalized_segments:
            try:
                partial_file = self.build_partial_video()
            except Exception as exc:
                logger.warning("Could not assemble partial video on cancel: %s", exc)
        self._write_manifest()
        return {
            "status": self.status,
            "finalized_segments_count": len(self.finalized_segments),
            "partial_video_path": str(partial_file) if partial_file else None,
            "sampled_frames_written": self.total_frames_written,
        }

    def finalize(self) -> dict[str, Any]:
        """Flush final segment, concatenate losslessly into annotated_inference.mp4, and FFprobe-verify."""
        t0 = time.perf_counter()
        self.flush_segment()

        seg_paths = [
            Path(s["file_path"])
            for s in self.finalized_segments
            if Path(s["file_path"]).is_file()
        ]
        if not seg_paths:
            self.status = "failed"
            self.error_message = "No annotated video segments were finalized."
            self._write_manifest()
            raise RuntimeError(self.error_message)

        _concat_mp4_segments_lossless(seg_paths, self.output_path, ffmpeg_path=self.ffmpeg_bin)
        ok, meta, err = validate_mp4_with_ffprobe(self.output_path, ffprobe_path=self.ffprobe_bin)
        if not ok or meta is None:
            self.status = "failed"
            self.error_message = f"Final annotated video invalid: {err}"
            self.output_path.unlink(missing_ok=True)
            self._write_manifest()
            raise RuntimeError(self.error_message)

        self.total_encoding_seconds += time.perf_counter() - t0
        self.status = "completed"
        metadata = {
            "survey_run_id": self.survey_run_id,
            "status": "completed",
            "file_path": str(self.output_path),
            "file_size_bytes": self.output_path.stat().st_size,
            "duration_seconds": round(float(meta.duration_seconds or 0.0), 3),
            "encoded_frame_count": int(meta.frame_count or 0),
            "sampled_frame_count": self.total_frames_written,
            "codec_name": meta.codec_name,
            "pixel_format": meta.pixel_format,
            "resolution": f"{meta.width}x{meta.height}",
            "resolution_preset": self.resolution_preset,
            "output_mode": "sampled_inference",
            "sampling_mode": self.sampling_mode,
            "sampling_label": self.sampling_label,
            "effective_sampling_fps": self.effective_sampling_fps,
            "encoder_fps": self.encoder_fps,
            "preserves_source_duration": self.preserves_source_duration,
            "model_label": self.model_label,
            "segments_count": len(self.finalized_segments),
            "encoding_overhead_seconds": round(self.total_encoding_seconds, 4),
            "note": "Contains only actual model-processed sampled frames; unsampled frames were not inferred.",
        }
        self.meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        self._write_manifest()
        return metadata

    def _write_manifest(self) -> None:
        payload = {
            "survey_run_id": self.survey_run_id,
            "status": self.status,
            "output_mode": "sampled_inference",
            "sampling_mode": self.sampling_mode,
            "sampling_label": self.sampling_label,
            "effective_sampling_fps": self.effective_sampling_fps,
            "encoder_fps": self.encoder_fps,
            "preserves_source_duration": self.preserves_source_duration,
            "resolution": f"{self.out_w}x{self.out_h}",
            "resolution_preset": self.resolution_preset,
            "model_label": self.model_label,
            "total_frames_written": self.total_frames_written,
            "finalized_segments_count": len(self.finalized_segments),
            "total_duration_seconds": round(
                sum(float(s.get("duration_seconds") or 0.0) for s in self.finalized_segments), 3
            ),
            "partial_video_available": self.partial_path.is_file() and self.partial_path.stat().st_size > 0,
            "final_video_available": self.output_path.is_file() and self.output_path.stat().st_size > 0,
            "error_message": self.error_message,
            "segments": self.finalized_segments,
        }
        tmp_manifest = self.manifest_path.with_suffix(".json.tmp")
        tmp_manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_manifest, self.manifest_path)


def inspect_survey_reconstruction_readiness(
    survey_run_id: str,
    processed_root: Path | None = None,
    outputs_root: Path | None = None,
) -> dict[str, Any]:
    """
    Inspect whether an existing survey has sufficient persisted detections, timestamps,
    and source/merged frames to reconstruct annotated_inference.mp4 without rerunning detection.
    """
    proc_dir = (processed_root or settings.processed_data_dir) / survey_run_id
    out_dir = (outputs_root or settings.output_dir) / survey_run_id
    det_dir = proc_dir / "detections"
    sessions_dir = proc_dir / "sessions"
    sm_path = proc_dir / "manifests" / "session_manifest.json"
    rep_path = out_dir / "processing_report.json"

    det_files = sorted(det_dir.glob("*_detections.jsonl")) if det_dir.is_dir() else []
    sampled_files = sorted(det_dir.glob("*_sampled_frames.jsonl")) if det_dir.is_dir() else []
    ev_dirs = sorted(det_dir.glob("*_evidence")) if det_dir.is_dir() else []
    ev_count = sum(len(list(d.glob("*.jpg"))) for d in ev_dirs if d.is_dir())

    if not det_files:
        return {
            "can_reconstruct": False,
            "mode": "unavailable",
            "reason": "No persisted detection JSONL records found for this survey run.",
            "detections_count": 0,
            "evidence_frames_count": ev_count,
        }

    det_count = 0
    for df in det_files:
        with df.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    det_count += 1

    # Check if merged video or source clips + frame_mapping exist
    has_video_sources = False
    missing_sources: list[str] = []
    if sm_path.is_file():
        sm = json.loads(sm_path.read_text(encoding="utf-8"))
        for sess in sm.get("sessions") or []:
            sid = sess["session_id"]
            merged = sessions_dir / sid / "video" / "merged_video.mp4"
            fmap = sessions_dir / sid / "synchronization" / "frame_mapping.jsonl"
            if merged.is_file():
                has_video_sources = True
            elif fmap.is_file():
                clips = sess.get("clips") or []
                if clips and all(Path(c["video_path"]).is_file() for c in clips):
                    has_video_sources = True
                else:
                    missing_sources.append(sid)
            else:
                missing_sources.append(sid)

    if has_video_sources and not missing_sources:
        return {
            "can_reconstruct": True,
            "mode": "full_sampled_reconstruction",
            "reason": (
                "Full sampled-frame reconstruction available from persisted detections, "
                "frame synchronization mapping, and video frames without repeating inference."
            ),
            "detections_count": det_count,
            "has_sampled_manifest": bool(sampled_files),
            "has_processing_report": rep_path.is_file(),
            "evidence_frames_count": ev_count,
        }

    return {
        "can_reconstruct": False,
        "mode": "insufficient_frames",
        "reason": (
            f"Retained evidence is incomplete: original/merged video frames unavailable for session(s) {missing_sources}; "
            f"only {ev_count} detection-positive evidence frame JPEGs exist (non-detection sampled frames were not retained)."
        ),
        "detections_count": det_count,
        "evidence_frames_count": ev_count,
    }


def _estimate_sampled_fps_from_timestamps(
    timestamps_ms: list[float],
    sessions_count: int = 1,
) -> float | None:
    """Estimate actual sampling rate (FPS) from chronologically ordered sampled timestamps."""
    if len(timestamps_ms) < 2:
        return None
    # Sum positive forward deltas within continuous streams; treat negative/large gaps as session splits
    positive_deltas: list[float] = []
    for i in range(1, len(timestamps_ms)):
        dt = float(timestamps_ms[i]) - float(timestamps_ms[i - 1])
        if 0.0 < dt <= 60_000.0:
            positive_deltas.append(dt)
    if not positive_deltas:
        return None
    total_span_s = sum(positive_deltas) / 1000.0
    if total_span_s <= 0.1:
        return None
    return round(len(positive_deltas) / total_span_s, 4)


def reconstruct_annotated_video_from_artifacts(
    survey_run_id: str,
    track_to_asset: dict[int, dict[str, Any]] | None = None,
    resolution_preset: str = "720p",
    timing_mode: str = "source_duration",
    processed_root: Path | None = None,
    outputs_root: Path | None = None,
    sample_interval_fallback: int = 1,
    segment_size_frames: int | None = None,
    sampling_mode: str | None = None,
    target_sampling_fps: float | None = None,
    sample_interval: int | None = None,
) -> dict[str, Any]:
    """
    Reconstruct annotated_inference.mp4 from existing persisted detections, tracks,
    frame_mapping, and source/merged video without repeating model inference.
    """
    readiness = inspect_survey_reconstruction_readiness(
        survey_run_id, processed_root=processed_root, outputs_root=outputs_root
    )
    if not readiness.get("can_reconstruct"):
        raise RuntimeError(readiness.get("reason") or "Insufficient artifacts to reconstruct video.")

    proc_dir = (processed_root or settings.processed_data_dir) / survey_run_id
    out_dir = (outputs_root or settings.output_dir) / survey_run_id
    det_dir = proc_dir / "detections"
    sessions_dir = proc_dir / "sessions"
    sm = json.loads((proc_dir / "manifests" / "session_manifest.json").read_text(encoding="utf-8"))

    rep_data: dict[str, Any] = {}
    rep_path = out_dir / "processing_report.json"
    if rep_path.is_file():
        rep_data = json.loads(rep_path.read_text(encoding="utf-8"))

    eff_cfg = rep_data.get("effective_config") or {}
    eff_sample_interval = int(
        sample_interval
        if sample_interval is not None
        else (rep_data.get("sample_interval") or eff_cfg.get("sample_interval") or sample_interval_fallback or 1)
    )
    eff_sampling_mode = str(sampling_mode or eff_cfg.get("sampling_mode") or "legacy_interval")
    eff_target_fps = (
        target_sampling_fps
        if target_sampling_fps is not None
        else eff_cfg.get("target_sampling_fps")
    )
    imgsz = eff_cfg.get("detection_image_size") or 1280

    # Determine output dims from first session clip
    first_sess = (sm.get("sessions") or [{}])[0]
    first_clip = (first_sess.get("clips") or [{}])[0]
    res_str = str(first_clip.get("resolution") or "1920x1080")
    try:
        orig_w, orig_h = [int(x) for x in res_str.lower().split("x", 1)]
    except Exception:
        orig_w, orig_h = 1920, 1080

    from backend.app.engines.video.frame_processor import (
        compute_sampled_indices_from_timestamps,
        resolve_session_source_fps,
    )

    # Collect per-session detection records, frame mappings, and sampled indices up front
    # so actual sampled timestamp spacing can verify/repair playback speed before encoding.
    session_plans: list[dict[str, Any]] = []
    all_sampled_timestamps_ms: list[float] = []
    for sess in sm.get("sessions") or []:
        sid = sess["session_id"]
        det_file = det_dir / f"{sid}_detections.jsonl"
        dets_by_frame: dict[int, list[dict[str, Any]]] = {}
        if det_file.is_file():
            with det_file.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        rec = json.loads(line)
                        fi = int(rec["frame_index"])
                        dets_by_frame.setdefault(fi, []).append(rec)

        fmap_path = sessions_dir / sid / "synchronization" / "frame_mapping.jsonl"
        fmap_records = [
            json.loads(line)
            for line in fmap_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        fmap_by_idx = {int(r["global_frame_index"]): r for r in fmap_records}

        sampled_file = det_dir / f"{sid}_sampled_frames.jsonl"
        if sampled_file.is_file():
            sampled_entries = [
                json.loads(line)
                for line in sampled_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            sampled_indices = [int(e["global_frame_index"]) for e in sampled_entries]
            for e in sampled_entries:
                ts_val = e.get("timestamp_ms")
                if ts_val is None:
                    frec = fmap_by_idx.get(int(e["global_frame_index"]))
                    ts_val = frec.get("global_pts_ms") if frec else None
                if ts_val is not None:
                    all_sampled_timestamps_ms.append(float(ts_val))
        else:
            sampled_set_init = set(
                compute_sampled_indices_from_timestamps(
                    fmap_records,
                    target_sampling_fps=float(eff_target_fps) if eff_target_fps is not None else None,
                    sampling_mode=eff_sampling_mode,
                    sample_interval=eff_sample_interval,
                )
            )
            sampled_set_init.update(dets_by_frame.keys())
            sampled_indices = sorted(sampled_set_init)
            for gi in sampled_indices:
                frec = fmap_by_idx.get(gi)
                if frec and frec.get("global_pts_ms") is not None:
                    all_sampled_timestamps_ms.append(float(frec["global_pts_ms"]))

        session_plans.append(
            {
                "sess": sess,
                "sid": sid,
                "dets_by_frame": dets_by_frame,
                "fmap_records": fmap_records,
                "fmap_by_idx": fmap_by_idx,
                "sampled_set": set(sampled_indices),
            }
        )

    source_fps = resolve_session_source_fps(first_sess)
    timing = resolve_playback_timing(
        sampling_mode=eff_sampling_mode,
        target_sampling_fps=float(eff_target_fps) if eff_target_fps is not None else None,
        sample_interval=eff_sample_interval,
        source_fps=source_fps,
        timing_mode=timing_mode,
    )

    measured_fps = _estimate_sampled_fps_from_timestamps(
        all_sampled_timestamps_ms, sessions_count=max(1, len(session_plans))
    )
    resolved_sampling_label = (
        f"{eff_target_fps} FPS" if eff_target_fps else (f"1/{eff_sample_interval} frames")
    )
    if (
        (timing_mode or "source_duration").lower() != "accelerated"
        and measured_fps is not None
        and measured_fps > 0.05
    ):
        cfg_fps = float(timing["effective_sampling_fps"] or 0.0)
        # Detect missing/stale metadata fallback (e.g. legacy_interval 1/1 @ 59.94 FPS when actually sampled at 2 FPS)
        # or adaptive/recovery frame additions where constant target FPS would skew real-time duration.
        ratio_off = abs(cfg_fps - measured_fps) / max(0.05, measured_fps)
        if ratio_off > 0.20:
            timing = resolve_playback_timing(
                sampling_mode="fixed_fps",
                target_sampling_fps=measured_fps,
                sample_interval=eff_sample_interval,
                source_fps=source_fps,
                timing_mode=timing_mode,
            )
            eff_sampling_mode = eff_sampling_mode if eff_target_fps else "measured_timestamp_fps"
            resolved_sampling_label = f"{measured_fps:.2f} FPS (timestamp-matched)"

    out_w, out_h = resolve_output_dimensions(orig_w, orig_h, resolution_preset)

    seg_dir = proc_dir / "annotated_segments"
    if seg_dir.is_dir():
        for old_seg in seg_dir.glob("segment_*.mp4"):
            try:
                old_seg.unlink()
            except OSError:
                pass
        old_partial = seg_dir / "partial_annotated_inference.mp4"
        if old_partial.exists():
            try:
                old_partial.unlink()
            except OSError:
                pass

    seg_frames = int(
        segment_size_frames
        if segment_size_frames is not None
        else (eff_cfg.get("annotated_video_segment_frames") or 20)
    )
    writer = ProgressiveAnnotatedVideoWriter(
        survey_run_id=survey_run_id,
        segments_dir=seg_dir,
        output_path=out_dir / "annotated_inference.mp4",
        out_w=out_w,
        out_h=out_h,
        encoder_fps=timing["encoder_fps"],
        frame_repeat=timing["frame_repeat"],
        effective_sampling_fps=timing["effective_sampling_fps"],
        preserves_source_duration=timing["preserves_source_duration"],
        sampling_mode=eff_sampling_mode,
        sampling_label=resolved_sampling_label,
        model_label=f"RT-DETR-X (@ {imgsz}px, Reconstructed)",
        resolution_preset=resolution_preset,
        segment_size_frames=seg_frames,
    )

    for plan in session_plans:
        sess = plan["sess"]
        sid = plan["sid"]
        dets_by_frame = plan["dets_by_frame"]
        fmap_records = plan["fmap_records"]
        fmap_by_idx = plan["fmap_by_idx"]
        sampled_set = plan["sampled_set"]

        def _seek_and_read(cap_obj: cv2.VideoCapture, cur_pos: int, target_pos: int) -> tuple[np.ndarray | None, int]:
            if target_pos > cur_pos + 15:
                cap_obj.set(cv2.CAP_PROP_POS_FRAMES, float(target_pos))
                cur_pos = target_pos
            while cur_pos < target_pos:
                if not cap_obj.grab():
                    return None, cur_pos
                cur_pos += 1
            ok_read, frm = cap_obj.read()
            if not ok_read or frm is None:
                return None, cur_pos
            return frm, target_pos + 1

        ev_dir = det_dir / f"{sid}_evidence"
        merged_mp4 = sessions_dir / sid / "video" / "merged_video.mp4"

        def _try_load_evidence(g_idx: int) -> np.ndarray | None:
            ev_p = ev_dir / f"frame_{g_idx:07d}.jpg"
            if ev_p.is_file():
                img = cv2.imread(str(ev_p))
                if img is not None and img.size > 0:
                    return img
            return None

        if merged_mp4.is_file():
            cap: cv2.VideoCapture | None = None
            try:
                cur_idx = 0
                for g_idx in sorted(sampled_set):
                    frec = fmap_by_idx.get(g_idx, {})
                    frame = _try_load_evidence(g_idx)
                    if frame is None:
                        if cap is None:
                            cap = cv2.VideoCapture(str(merged_mp4))
                        frame, cur_idx = _seek_and_read(cap, cur_idx, g_idx)
                        if frame is None:
                            break
                    writer.write_frame(
                        frame_bgr=frame,
                        detections=dets_by_frame.get(g_idx, []),
                        global_frame_index=g_idx,
                        source_frame_index=int(frec.get("source_frame_index", g_idx)),
                        source_clip_index=int(frec.get("source_clip_index", 1)),
                        playback_timestamp=str(frec.get("global_playback_timestamp", "00:00:00.000")),
                        pts_ms=float(frec.get("global_pts_ms", 0.0)),
                        track_to_asset=track_to_asset,
                    )
            finally:
                if cap is not None:
                    cap.release()
        else:
            # Read chronologically from evidence frames or source clips
            by_clip: dict[str, list[dict]] = {}
            for r in fmap_records:
                if int(r["global_frame_index"]) in sampled_set:
                    by_clip.setdefault(str(Path(r["source_video"]).resolve()), []).append(r)
            for clip in sess.get("clips") or []:
                vp = str(Path(clip["video_path"]).resolve())
                clip_targets = {int(r["source_frame_index"]): r for r in by_clip.get(vp, [])}
                if not clip_targets:
                    continue
                cap = None
                try:
                    cur_sf = 0
                    for sf in sorted(clip_targets.keys()):
                        frec = clip_targets[sf]
                        g_idx = int(frec["global_frame_index"])
                        frame = _try_load_evidence(g_idx)
                        if frame is None:
                            if cap is None:
                                cap = cv2.VideoCapture(vp)
                            frame, cur_sf = _seek_and_read(cap, cur_sf, sf)
                            if frame is None:
                                break
                        writer.write_frame(
                            frame_bgr=frame,
                            detections=dets_by_frame.get(g_idx, []),
                            global_frame_index=g_idx,
                            source_frame_index=sf,
                            source_clip_index=int(frec.get("source_clip_index", 1)),
                            playback_timestamp=str(frec.get("global_playback_timestamp", "00:00:00.000")),
                            pts_ms=float(frec.get("global_pts_ms", 0.0)),
                            track_to_asset=track_to_asset,
                        )
                finally:
                    if cap is not None:
                        cap.release()

    return writer.finalize()
