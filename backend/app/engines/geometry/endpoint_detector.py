"""Automatic pole shaft endpoint detection module (Priority 02 Phase 3.2).

Uses RT-DETR bounding boxes strictly as search regions (never assuming raw box
top/bottom edges equal exact pole top or ground-contact base) and provides three
reproducible local CPU methods for benchmarking:

1. `hough_v1`: Initial Phase 2 Canny + near-vertical Hough + gradient percentile baseline.
2. `contour_v2`: Opposite-polarity paired-edge + shaft LAB color coherence + cluster
   axis extraction (avoids multi-pole H-frame midpoint traps & foliage margin stretching).
3. `mask_v3`: Seeded GrabCut ROI pole-shaft segmentation mask + horizontal cross-arm
   trimming + TLS axis fit + camera-plumb geometry-aware plausibility & occlusion checks.

Local audit confirmed no SAM model weights or authorized SAM service exist in this
environment; zero external API calls or model downloads are performed.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class AutoEndpointResult:
    """Detected top and base pole shaft endpoints with structural and occlusion diagnostics."""

    success: bool
    top_pixel: tuple[float, float] | None
    base_pixel: tuple[float, float] | None
    shaft_angle_deg: float | None
    line_segments_count: int
    shaft_continuity_ratio: float
    confidence: float
    method: str
    failure_reason: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    estimated_shaft_width_px: float | None = None
    tilt_from_plumb_deg: float | None = None
    occlusion_flags: list[str] = field(default_factory=list)
    processing_time_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_occlusion_flags(
    image_bgr: np.ndarray,
    top_px: tuple[float, float],
    base_px: tuple[float, float],
    *,
    border_px: float = 5.0,
) -> list[str]:
    """Check image-border clipping and green foliage occlusion around endpoints."""
    flags: list[str] = []
    h, w = image_bgr.shape[:2]
    tu, tv = top_px
    bu, bv = base_px
    if tv <= border_px:
        flags.append("top_clipped_at_image_border")
    if bv >= h - 1.0 - border_px:
        flags.append("base_clipped_at_image_border")
    if tu <= border_px or tu >= w - 1.0 - border_px or bu <= border_px or bu >= w - 1.0 - border_px:
        flags.append("endpoint_near_side_border")

    def _patch_green_excess(u: float, v: float, dy_offset: int) -> float:
        cx = int(round(u))
        cy = int(round(v + dy_offset))
        x1, x2 = max(0, cx - 10), min(w, cx + 11)
        y1, y2 = max(0, cy - 6), min(h, cy + 7)
        if x2 <= x1 or y2 <= y1:
            return 0.0
        patch = image_bgr[y1:y2, x1:x2].astype(np.float32)
        b, g, r = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
        exg = 2.0 * g - r - b
        return float(np.mean(exg > 24.0))

    if _patch_green_excess(bu, bv, 8) > 0.45:
        flags.append("base_possibly_occluded_by_vegetation")
    if _patch_green_excess(tu, tv, -6) > 0.55:
        flags.append("top_near_dense_vegetation")
    return flags


def _compute_tilt_from_plumb(
    top_px: tuple[float, float],
    base_px: tuple[float, float],
    plumb_direction_xy: tuple[float, float] | None,
) -> float | None:
    if plumb_direction_xy is None:
        return None
    dx = base_px[0] - top_px[0]
    dy = base_px[1] - top_px[1]
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return None
    ux, uy = dx / norm, dy / norm
    dot = max(-1.0, min(1.0, ux * plumb_direction_xy[0] + uy * plumb_direction_xy[1]))
    return round(math.degrees(math.acos(dot)), 2)


def _detect_hough_v1(
    image_bgr: np.ndarray,
    bbox_xyxy: Sequence[float],
    *,
    max_tilt_from_vertical_deg: float = 22.0,
    context_pad_x_ratio: float = 0.08,
    context_pad_y_ratio: float = 0.05,
    plumb_direction_xy: tuple[float, float] | None = None,
) -> tuple[AutoEndpointResult, np.ndarray | None, tuple[int, int, int, int] | None]:
    """Original Phase 2 baseline detector preserved for Phase 3 ablation comparison."""
    t0 = time.perf_counter()
    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    if bh < 24.0 or bw < 4.0:
        return (
            AutoEndpointResult(
                success=False, top_pixel=None, base_pixel=None, shaft_angle_deg=None,
                line_segments_count=0, shaft_continuity_ratio=0.0, confidence=0.0,
                method="hough_shaft_width_profile", failure_reason="bbox_too_small_for_shaft_extraction",
                processing_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            ),
            None,
            None,
        )

    rx1 = max(0, int(math.floor(x1 - bw * context_pad_x_ratio)))
    ry1 = max(0, int(math.floor(y1 - bh * context_pad_y_ratio)))
    rx2 = min(img_w, int(math.ceil(x2 + bw * context_pad_x_ratio)))
    ry2 = min(img_h, int(math.ceil(y2 + bh * context_pad_y_ratio)))
    roi = image_bgr[ry1:ry2, rx1:rx2]
    rh, rw = roi.shape[:2]
    if rh < 20 or rw < 6:
        return (
            AutoEndpointResult(
                success=False, top_pixel=None, base_pixel=None, shaft_angle_deg=None,
                line_segments_count=0, shaft_continuity_ratio=0.0, confidence=0.0,
                method="hough_shaft_width_profile", failure_reason="degenerate_roi",
                processing_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            ),
            None,
            None,
        )

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    blur = cv2.GaussianBlur(gray, (3, 3), 0.8)
    med = float(np.median(blur))
    edges = cv2.Canny(blur, int(max(20.0, 0.55 * med)), int(min(240.0, max(60.0, 1.45 * med))))

    min_line_len = max(16, int(round(0.14 * rh)))
    lines = cv2.HoughLinesP(
        edges, rho=1.0, theta=np.pi / 180.0,
        threshold=max(18, int(round(0.09 * rh))),
        minLineLength=min_line_len,
        maxLineGap=max(10, int(round(0.08 * rh))),
    )
    vertical_segments: list[tuple[float, float, float, float, float, float]] = []
    if lines is not None:
        for seg in lines.reshape(-1, 4):
            sx1, sy1, sx2, sy2 = (float(v) for v in seg)
            dx, dy = sx2 - sx1, sy2 - sy1
            length = math.hypot(dx, dy)
            if length < min_line_len:
                continue
            ang = math.degrees(math.atan2(abs(dx), max(abs(dy), 1e-6)))
            if ang <= max_tilt_from_vertical_deg:
                if sy1 > sy2:
                    sx1, sy1, sx2, sy2 = sx2, sy2, sx1, sy1
                vertical_segments.append((sx1, sy1, sx2, sy2, length, (sx2 - sx1) / max(sy2 - sy1, 1e-6)))

    if not vertical_segments:
        return (
            AutoEndpointResult(
                success=False, top_pixel=None, base_pixel=None, shaft_angle_deg=None,
                line_segments_count=0, shaft_continuity_ratio=0.0, confidence=0.0,
                method="hough_shaft_width_profile", failure_reason="no_near_vertical_shaft_lines_detected",
                processing_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            ),
            None,
            (rx1, ry1, rx2, ry2),
        )

    bbox_cx_roi = 0.5 * (x1 + x2) - rx1
    slopes = np.array([s[5] for s in vertical_segments], dtype=np.float64)
    lengths = np.array([s[4] for s in vertical_segments], dtype=np.float64)
    center_x_mids = np.array([0.5 * (s[0] + s[2]) for s in vertical_segments], dtype=np.float64)
    weights = lengths * np.exp(-((center_x_mids - bbox_cx_roi) / max(0.35 * rw, 8.0)) ** 2)
    order_s = np.argsort(slopes)
    cum_w = np.cumsum(weights[order_s])
    dominant_slope = float(slopes[order_s][np.searchsorted(cum_w, 0.5 * cum_w[-1])])

    slope_tol = math.tan(math.radians(6.0))
    consistent = [
        (seg, w) for seg, w in zip(vertical_segments, weights) if abs(seg[5] - dominant_slope) <= slope_tol
    ] or list(zip(vertical_segments, weights))

    y_mid_roi = 0.5 * rh
    x_mids_proj = np.array(
        [0.5 * (s[0] + s[2]) + dominant_slope * (y_mid_roi - 0.5 * (s[1] + s[3])) for s, _ in consistent],
        dtype=np.float64,
    )
    w_cons = np.array([w for _, w in consistent], dtype=np.float64)
    order_x = np.argsort(x_mids_proj)
    cum_wx = np.cumsum(w_cons[order_x])
    shaft_x_mid = float(x_mids_proj[order_x][np.searchsorted(cum_wx, 0.5 * cum_wx[-1])])

    def axis_x(y_val: float) -> float:
        return shaft_x_mid + dominant_slope * (y_val - y_mid_roi)

    gx = np.abs(cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3))
    core_half_w = max(4, int(round(min(0.16 * rw, 22.0))))
    row_support = np.zeros(rh, dtype=bool)
    row_core_energy = np.zeros(rh, dtype=np.float64)
    for row_y in range(rh):
        cx = axis_x(float(row_y))
        c1, c2 = max(0, int(round(cx - core_half_w))), min(rw, int(round(cx + core_half_w + 1)))
        if c2 <= c1:
            continue
        row_core_energy[row_y] = float(np.max(gx[row_y, c1:c2]))
        row_support[row_y] = any(
            (s[1] - 3.0) <= row_y <= (s[3] + 3.0)
            and abs((0.5 * (s[0] + s[2]) + s[5] * (row_y - 0.5 * (s[1] + s[3]))) - cx) <= max(core_half_w * 1.3, 12.0)
            for s, _ in consistent
        )

    energy_thresh = max(18.0, float(np.percentile(row_core_energy, 35)))
    bridged = (row_support | (row_core_energy >= energy_thresh)).copy()
    max_gap = max(6, int(round(0.05 * rh)))
    i = 0
    while i < rh:
        if not bridged[i]:
            j = i
            while j < rh and not bridged[j]:
                j += 1
            if i > 0 and j < rh and (j - i) <= max_gap:
                bridged[i:j] = True
            i = j
        else:
            i += 1

    best_start, best_end, best_len, cur_start = 0, -1, 0, None
    for idx_y in range(rh):
        if bridged[idx_y]:
            if cur_start is None:
                cur_start = idx_y
        elif cur_start is not None:
            if (idx_y - cur_start) > best_len:
                best_start, best_end, best_len = cur_start, idx_y - 1, idx_y - cur_start
            cur_start = None
    if cur_start is not None and (rh - cur_start) > best_len:
        best_start, best_end, best_len = cur_start, rh - 1, rh - cur_start

    continuity = best_len / max(float(bh), 1.0)
    if best_len < max(16, int(round(0.25 * bh))):
        return (
            AutoEndpointResult(
                success=False, top_pixel=None, base_pixel=None,
                shaft_angle_deg=round(math.degrees(math.atan(dominant_slope)), 2),
                line_segments_count=len(consistent), shaft_continuity_ratio=round(continuity, 3),
                confidence=0.0, method="hough_shaft_width_profile",
                failure_reason="insufficient_continuous_shaft_support",
                processing_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            ),
            None,
            (rx1, ry1, rx2, ry2),
        )

    top_y_roi = float(max(best_start, int(round((y1 - ry1) - 0.03 * bh))))
    base_y_roi = float(min(best_end, int(round((y2 - ry1) + 0.03 * bh))))
    if base_y_roi <= top_y_roi + 10.0:
        top_y_roi, base_y_roi = float(best_start), float(best_end)

    top_px = (round(float(max(0.0, min(img_w - 1.0, rx1 + axis_x(top_y_roi)))), 2), round(float(max(0.0, min(img_h - 1.0, ry1 + top_y_roi))), 2))
    base_px = (round(float(max(0.0, min(img_w - 1.0, rx1 + axis_x(base_y_roi)))), 2), round(float(max(0.0, min(img_h - 1.0, ry1 + base_y_roi))), 2))
    shaft_angle = math.degrees(math.atan(dominant_slope))
    conf = max(0.0, min(1.0, 0.55 * min(1.0, continuity) + 0.45 * min(1.0, len(consistent) / 4.0)))
    return (
        AutoEndpointResult(
            success=True, top_pixel=top_px, base_pixel=base_px,
            shaft_angle_deg=round(shaft_angle, 2), line_segments_count=len(consistent),
            shaft_continuity_ratio=round(continuity, 3), confidence=round(conf, 3),
            method="hough_shaft_width_profile",
            tilt_from_plumb_deg=_compute_tilt_from_plumb(top_px, base_px, plumb_direction_xy),
            occlusion_flags=_compute_occlusion_flags(image_bgr, top_px, base_px),
            processing_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        ),
        None,
        (rx1, ry1, rx2, ry2),
    )


def _extract_shaft_contour_model(
    roi_bgr: np.ndarray,
    box_in_roi: tuple[float, float, float, float],
    *,
    max_tilt_deg: float = 28.0,
    plumb_direction_xy: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """
    Internal engine for `contour_v2`:
    1. Finds dominant coherent pole leg cluster (avoids dual-pole H-frame midpoint traps).
    2. Scores each row along the fitted oblique axis using BOTH opposite-polarity paired
       horizontal gradients AND LAB interior appearance similarity vs surrounding flanks.
    3. Terminates accurately at sky/foliage/ground contact rather than padded ROI borders.
    """
    rh, rw = roi_bgr.shape[:2]
    bx1, by1, bx2, by2 = box_in_roi
    bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY) if roi_bgr.ndim == 3 else roi_bgr
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32) if roi_bgr.ndim == 3 else None
    blur = cv2.GaussianBlur(gray, (3, 3), 0.8)

    gx_signed = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
    gy_abs = np.abs(cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3))

    plumb_slope = 0.0
    if plumb_direction_xy is not None and abs(plumb_direction_xy[1]) > 1e-4:
        plumb_slope = plumb_direction_xy[0] / plumb_direction_xy[1]
    plumb_ang_deg = math.degrees(math.atan(plumb_slope))

    # Multi-threshold Canny for thin & distant shafts as well as bold poles
    med = float(np.median(blur))
    edges_tight = cv2.Canny(blur, int(max(20.0, 0.55 * med)), int(min(230.0, max(65.0, 1.45 * med))))
    edges_soft = cv2.Canny(blur, int(max(12.0, 0.35 * med)), int(min(180.0, max(45.0, 1.05 * med))))
    edges = cv2.bitwise_or(edges_tight, edges_soft)

    min_len = max(14, int(round(0.11 * rh)))
    lines = cv2.HoughLinesP(
        edges,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=max(14, int(round(0.07 * rh))),
        minLineLength=min_len,
        maxLineGap=max(8, int(round(0.07 * rh))),
    )

    candidates: list[tuple[float, float, float, float, float, float]] = []
    if lines is not None:
        for seg in lines.reshape(-1, 4):
            sx1, sy1, sx2, sy2 = (float(v) for v in seg)
            if sy1 > sy2:
                sx1, sy1, sx2, sy2 = sx2, sy2, sx1, sy1
            dx, dy = sx2 - sx1, sy2 - sy1
            length = math.hypot(dx, dy)
            if length < min_len or dy < 4.0:
                continue
            slope = dx / dy
            ang_deg = math.degrees(math.atan(slope))
            if abs(ang_deg - plumb_ang_deg) <= max_tilt_deg:
                candidates.append((sx1, sy1, sx2, sy2, length, slope))

    y_mid_roi = 0.5 * (by1 + by2)
    bbox_cx = 0.5 * (bx1 + bx2)

    if not candidates:
        return {"success": False, "failure_reason": "no_coherent_shaft_segments"}

    # Cluster segments into distinct vertical pole shafts by projected x at y_mid and slope
    # Crucial for DTC H-frame structures: pick ONE clean pole leg cluster instead of averaging two legs!
    cluster_tol_x = max(10.0, min(22.0, 0.14 * bw))
    slope_tol = math.tan(math.radians(6.5))

    # Build weighted peak clusters of projected x_mid
    segs_info = []
    for sx1, sy1, sx2, sy2, length, slope in candidates:
        seg_yc = 0.5 * (sy1 + sy2)
        seg_xc = 0.5 * (sx1 + sx2)
        x_proj = seg_xc + slope * (y_mid_roi - seg_yc)
        # Prefer segments near plumb direction and spanning inner vertical body (0.15..0.85)
        plumb_w = math.exp(-((math.degrees(math.atan(slope)) - plumb_ang_deg) / 14.0) ** 2)
        interior_w = 1.0 if (by1 - 0.05 * bh) <= seg_yc <= (by2 + 0.05 * bh) else 0.35
        w = length * plumb_w * interior_w
        segs_info.append((x_proj, slope, w, (sx1, sy1, sx2, sy2, length, slope)))

    segs_info.sort(key=lambda t: t[0])
    clusters: list[list[tuple[float, float, float, tuple[float, float, float, float, float, float]]]] = []
    for item in segs_info:
        best_c = None
        best_score = -1.0
        for cl in clusters:
            mean_x = sum(c[0] * c[2] for c in cl) / max(1e-6, sum(c[2] for c in cl))
            mean_s = sum(c[1] * c[2] for c in cl) / max(1e-6, sum(c[2] for c in cl))
            if abs(item[0] - mean_x) <= cluster_tol_x and abs(item[1] - mean_s) <= slope_tol:
                if best_c is None or abs(item[0] - mean_x) < best_score:
                    best_c = cl
                    best_score = abs(item[0] - mean_x)
        if best_c is not None:
            best_c.append(item)
        else:
            clusters.append([item])

    # Fast vectorized oriented strip & paired-edge sweep around Hough + plumb candidates
    max_half_w_scan = max(4, min(18, int(round(0.20 * bw))))
    best_line: tuple[float, float, float, int] | None = None
    gx_f32 = gx_signed.astype(np.float32)

    hyp_slopes: list[float] = []
    hyp_xs: list[float] = []
    for cl in clusters[:4]:
        tot_cw_cl = sum(c[2] for c in cl)
        hyp_slopes.append(sum(c[1] * c[2] for c in cl) / max(1e-6, tot_cw_cl))
        hyp_xs.append(sum(c[0] * c[2] for c in cl) / max(1e-6, tot_cw_cl))

    n_angles = 15
    angle_grid = np.linspace(plumb_ang_deg - min(22.0, max_tilt_deg), plumb_ang_deg + min(22.0, max_tilt_deg), n_angles)
    shift_step = max(4.0, min(10.0, 0.08 * bw))
    x_shifts = np.arange(bx1 + 0.14 * bw, bx2 - 0.14 * bw + 0.1, shift_step)
    if x_shifts.size == 0:
        x_shifts = np.array([bbox_cx])
    for ang_d in angle_grid:
        slp = math.tan(math.radians(float(ang_d)))
        for xc in x_shifts:
            hyp_slopes.append(slp)
            hyp_xs.append(float(xc))

    y_core_1 = max(2, int(round(by1 + 0.08 * bh)))
    y_core_2 = min(rh - 2, int(round(by2 - 0.08 * bh)))
    ys_samp = np.linspace(y_core_1, max(y_core_1 + 1, y_core_2), 28).astype(np.int32)
    if ys_samp.size >= 8 and hyp_slopes:
        S_arr = np.array(hyp_slopes, dtype=np.float32)[:, None]
        X_arr = np.array(hyp_xs, dtype=np.float32)[:, None]
        dy_arr = (ys_samp.astype(np.float32) - float(y_mid_roi))[None, :]
        XS = np.round(X_arr + S_arr * dy_arr).astype(np.int32)  # (H_hyp, N_pts)
        valid_m = (XS >= max_half_w_scan) & (XS < rw - max_half_w_scan)
        XS_c = np.clip(XS, max_half_w_scan, rw - 1 - max_half_w_scan)
        YS_c = np.broadcast_to(ys_samp[None, :], XS_c.shape)

        # Matched symmetric opposite-sign edges at equal distance (hw) on left and right of axis
        # Prevents textured foliage/clutter from pairing unrelated edges at asymmetric distances
        offs = np.arange(2, max_half_w_scan + 1, dtype=np.int32)[None, None, :]
        gl_vals = gx_f32[YS_c[:, :, None], XS_c[:, :, None] - offs]  # (H, P, W)
        gr_vals = gx_f32[YS_c[:, :, None], XS_c[:, :, None] + offs]

        ang_diffs = np.abs(np.degrees(np.arctan(S_arr[:, 0])) - plumb_ang_deg)
        priors = np.exp(-((ang_diffs / 32.0) ** 2))

        for pol in (1.0, -1.0):
            sym_pair = np.minimum(np.maximum(0.0, gl_vals * pol), np.maximum(0.0, -gr_vals * pol))
            best_sym_per_row = np.max(np.minimum(sym_pair, 85.0), axis=2) * valid_m  # (H, P)
            cov_frac = np.mean((best_sym_per_row > 12.0), axis=1)
            scores = (np.sum(best_sym_per_row, axis=1) / float(ys_samp.size)) * priors * (cov_frac >= 0.50)
            idx_best = int(np.argmax(scores))
            sc_best = float(scores[idx_best])
            if best_line is None or sc_best > best_line[0]:
                best_line = (sc_best, float(hyp_slopes[idx_best]), float(hyp_xs[idx_best]), int(pol))

    # Compare cluster estimate with oriented sweep; keep oriented sweep when paired score clearly dominates
    best_cluster = None
    best_cluster_score = -1.0
    for cl in clusters:
        tot_w = sum(c[2] for c in cl)
        y_lo = min(c[3][1] for c in cl)
        y_hi = max(c[3][3] for c in cl)
        span_cov = max(0.0, min(1.1, (y_hi - y_lo) / max(bh, 1.0)))
        mean_x = sum(c[0] * c[2] for c in cl) / max(1e-6, tot_w)
        center_bonus = math.exp(-((mean_x - bbox_cx) / max(0.65 * bw, 16.0)) ** 2)
        c_score = (0.45 * span_cov + 0.55 * math.tanh(tot_w / max(bh * 1.4, 60.0))) * (0.75 + 0.25 * center_bonus)
        if c_score > best_cluster_score:
            best_cluster_score = c_score
            best_cluster = cl

    assert best_cluster is not None
    cl_segs = [c[3] for c in best_cluster]
    tot_cw = sum(c[2] for c in best_cluster)
    est_slope = sum(c[1] * c[2] for c in best_cluster) / max(1e-6, tot_cw)
    est_x_mid = sum(c[0] * c[2] for c in best_cluster) / max(1e-6, tot_cw)

    # Refine line (x = slope * (y - y_mid_roi) + x_mid) via weighted Huber fit to cluster endpoints
    pts_x, pts_y, pts_w = [], [], []
    for sx1, sy1, sx2, sy2, length, _ in cl_segs:
        pts_x.extend([sx1, sx2])
        pts_y.extend([sy1, sy2])
        pts_w.extend([length, length])
    if len(pts_y) >= 4:
        py = np.array(pts_y, dtype=np.float64) - y_mid_roi
        px = np.array(pts_x, dtype=np.float64)
        pw = np.array(pts_w, dtype=np.float64)
        res = np.abs(px - (est_x_mid + est_slope * py))
        keep = res <= max(12.0, min(24.0, 0.20 * bw))
        if np.sum(keep) >= 4:
            A = np.column_stack([py[keep], np.ones(np.sum(keep), dtype=np.float64)])
            W = pw[keep]
            sol, *_ = np.linalg.lstsq(A * W[:, None], px[keep] * W, rcond=None)
            if abs(math.degrees(math.atan(sol[0])) - plumb_ang_deg) <= max_tilt_deg + 3.0:
                est_slope, est_x_mid = float(sol[0]), float(sol[1])

    if best_line is not None and best_line[0] >= 12.0:
        # Score Hough cluster symmetrically on same metric and switch if oriented sweep wins clearly
        xs_cl = np.round(est_x_mid + est_slope * (ys_samp - y_mid_roi)).astype(np.int32)
        valid_cl = (xs_cl >= max_half_w_scan) & (xs_cl < rw - max_half_w_scan)
        cl_pair_sc = 0.0
        if np.sum(valid_cl) >= 8:
            ys_vc = ys_samp[valid_cl].astype(np.int32)
            xs_vc = xs_cl[valid_cl]
            offs = np.arange(2, max_half_w_scan + 1, dtype=np.int32)[None, :]
            gl_c = gx_f32[ys_vc[:, None], np.clip(xs_vc[:, None] - offs, 0, rw - 1)]
            gr_c = gx_f32[ys_vc[:, None], np.clip(xs_vc[:, None] + offs, 0, rw - 1)]
            for pol in (1.0, -1.0):
                sym_c = np.minimum(np.maximum(0.0, gl_c * pol), np.maximum(0.0, -gr_c * pol))
                cl_pair_sc = max(cl_pair_sc, float(np.sum(np.max(np.minimum(sym_c, 85.0), axis=1))) / float(ys_samp.size))
        if best_line[0] > cl_pair_sc * 1.22:
            est_slope, est_x_mid = float(best_line[1]), float(best_line[2])

    def axis_x(yv: float) -> float:
        return est_x_mid + est_slope * (yv - y_mid_roi)

    # Estimate pole shaft half-width and polarity using opposite-sign horizontal gradients in core rows
    y_search_1 = max(0, int(round(by1 + 0.12 * bh)))
    y_search_2 = min(rh, int(round(by2 - 0.12 * bh)))
    if y_search_2 <= y_search_1 + 10:
        y_search_1, y_search_2 = 0, rh

    max_half_w = max(5, min(22, int(round(0.24 * bw))))
    # Accumulate paired opposite-sign response across candidate half-widths h_w in [2..max_half_w]
    hw_scores_pos = np.zeros(max_half_w + 1, dtype=np.float64)  # bright shaft on dark bg (+gx left, -gx right)
    hw_scores_neg = np.zeros(max_half_w + 1, dtype=np.float64)  # dark shaft on bright bg (-gx left, +gx right)

    for yy in range(y_search_1, y_search_2):
        xc = int(round(axis_x(float(yy))))
        for hw in range(2, max_half_w + 1):
            xl, xr = xc - hw, xc + hw
            if xl < 1 or xr >= rw - 1:
                continue
            gl = float(gx_signed[yy, xl])
            gr = float(gx_signed[yy, xr])
            if gl > 8.0 and gr < -8.0:
                hw_scores_pos[hw] += min(gl, -gr)
            elif gl < -8.0 and gr > 8.0:
                hw_scores_neg[hw] += min(-gl, gr)

    best_hw_pos = int(np.argmax(hw_scores_pos))
    best_hw_neg = int(np.argmax(hw_scores_neg))
    if hw_scores_pos[best_hw_pos] >= hw_scores_neg[best_hw_neg]:
        polarity = 1.0  # gl > 0, gr < 0
        est_half_w = max(3, best_hw_pos)
    else:
        polarity = -1.0  # gl < 0, gr > 0
        est_half_w = max(3, best_hw_neg)

    # Row-wise paired-edge energy + horizontal wire penalty + LAB core vs flank similarity
    row_pair_score = np.zeros(rh, dtype=np.float64)
    row_core_lab = np.zeros((rh, 3), dtype=np.float32) if lab is not None else None
    row_flank_lab = np.zeros((rh, 3), dtype=np.float32) if lab is not None else None
    row_exg = np.zeros(rh, dtype=np.float32)

    SearchR = max(3, int(round(0.45 * est_half_w + 2)))
    for yy in range(rh):
        xc = axis_x(float(yy))
        c_lo = max(1, int(round(xc - est_half_w - SearchR)))
        c_mid = max(1, min(rw - 1, int(round(xc))))
        c_hi = min(rw - 1, int(round(xc + est_half_w + SearchR + 1)))
        if c_mid <= c_lo or c_hi <= c_mid:
            continue

        # Left edge & right edge: require TRUE opposite-sign pair (do NOT let single texture edge dominate!)
        left_slice = gx_signed[yy, c_lo:c_mid] * polarity
        right_slice = -gx_signed[yy, c_mid:c_hi] * polarity
        l_peak = float(np.max(left_slice)) if left_slice.size else 0.0
        r_peak = float(np.max(right_slice)) if right_slice.size else 0.0
        pair_val = min(max(0.0, l_peak), max(0.0, r_peak))
        # Penalize wide horizontal edge interference (crossarms/wires/background roofs)
        gy_core = float(np.mean(gy_abs[yy, max(0, c_mid - est_half_w):min(rw, c_mid + est_half_w + 1)]))
        row_pair_score[yy] = pair_val / (1.0 + max(0.0, gy_core - 30.0) / 70.0)

        if lab is not None:
            core_a = max(0, int(round(xc - max(2, est_half_w - 1))))
            core_b = min(rw, int(round(xc + max(2, est_half_w - 1) + 1)))
            if core_b > core_a:
                row_core_lab[yy] = np.mean(lab[yy, core_a:core_b], axis=0)
            fl1_a, fl1_b = max(0, int(round(xc - 3.2 * est_half_w))), max(0, int(round(xc - 1.6 * est_half_w)))
            fl2_a, fl2_b = min(rw, int(round(xc + 1.6 * est_half_w))), min(rw, int(round(xc + 3.2 * est_half_w)))
            fl_pts = []
            if fl1_b > fl1_a:
                fl_pts.append(lab[yy, fl1_a:fl1_b])
            if fl2_b > fl2_a:
                fl_pts.append(lab[yy, fl2_a:fl2_b])
            if fl_pts:
                row_flank_lab[yy] = np.mean(np.concatenate(fl_pts, axis=0), axis=0)

        px_slice = roi_bgr[yy, max(0, int(round(xc - est_half_w))):min(rw, int(round(xc + est_half_w + 1)))].astype(np.float32)
        if px_slice.size:
            b_, g_, r_ = px_slice[:, 0], px_slice[:, 1], px_slice[:, 2]
            row_exg[yy] = float(np.mean(2.0 * g_ - r_ - b_))

    # Build reference shaft color from middle rows (25%..75% inside bbox) with strong paired-edge score
    core_mask_rows = (np.arange(rh) >= int(by1 + 0.25 * bh)) & (np.arange(rh) <= int(by2 - 0.25 * bh))
    strong_thresh = max(14.0, float(np.percentile(row_pair_score[core_mask_rows], 50)) if np.any(core_mask_rows) else 16.0)

    hough_cov = np.zeros(rh, dtype=bool)
    for sx1, sy1, sx2, sy2, _, _ in cl_segs:
        y_a = max(0, int(math.floor(sy1)))
        y_b = min(rh - 1, int(math.ceil(sy2)))
        hough_cov[y_a:y_b + 1] = True

    if lab is not None and np.any(core_mask_rows & (row_pair_score >= strong_thresh)):
        ref_rows = core_mask_rows & (row_pair_score >= strong_thresh)
        pole_lab_ref = np.median(row_core_lab[ref_rows], axis=0)
        # Chroma distance (a, b) is shadow-invariant; allow moderate luminance changes across sun/shade
        chroma_dist = np.linalg.norm(row_core_lab[:, 1:] - pole_lab_ref[None, 1:], axis=1)
        flank_contrast = np.linalg.norm(row_core_lab - row_flank_lab, axis=1)
        color_ok = (chroma_dist <= 28.0) | ((flank_contrast >= 10.0) & (chroma_dist <= 38.0))
    else:
        color_ok = np.ones(rh, dtype=bool)

    pair_cutoff = max(10.0, 0.20 * float(np.percentile(row_pair_score[core_mask_rows], 75)) if np.any(core_mask_rows) else 12.0)
    raw_support = ((row_pair_score >= pair_cutoff) & color_ok) | (hough_cov & color_ok & (row_exg < 22.0))
    # Suppress rows clearly dominated by green canopy over core unless sharp paired edges prove unoccluded shaft
    raw_support &= ~((row_exg > 22.0) & (row_pair_score < max(30.0, 1.5 * pair_cutoff)) & (~hough_cov))

    # Constrain endpoint extension beyond bbox unless high-confidence symmetric shaft support continues outside
    outside_box = (np.arange(rh) < int(math.floor(by1))) | (np.arange(rh) > int(math.ceil(by2)))
    raw_support &= (~outside_box) | (row_pair_score >= max(24.0, 1.5 * pair_cutoff))
    # Never expand into padded margin purely via bridging
    bridged = raw_support.copy()
    max_gap = max(5, int(round(0.045 * bh)))
    i = 0
    while i < rh:
        if not bridged[i]:
            j = i
            while j < rh and not bridged[j]:
                j += 1
            if i > 0 and j < rh and (j - i) <= max_gap and not outside_box[i]:
                bridged[i:j] = True
            i = j
        else:
            i += 1

    runs: list[tuple[int, int, int]] = []
    cur = None
    for yy in range(rh):
        if bridged[yy]:
            if cur is None:
                cur = yy
        elif cur is not None:
            runs.append((cur, yy - 1, yy - cur))
            cur = None
    if cur is not None:
        runs.append((cur, rh - 1, rh - cur))

    if not runs:
        return {"success": False, "failure_reason": "empty_contour_support"}

    def _run_score(r: tuple[int, int, int]) -> float:
        ov = max(0.0, min(r[1], by2) - max(r[0], by1))
        return ov + 0.25 * r[2]

    best_s, best_e, best_len = max(runs, key=_run_score)
    if best_len < max(16, int(round(0.20 * bh))):
        return {"success": False, "failure_reason": "insufficient_contour_shaft_run"}

    return {
        "success": True,
        "slope": est_slope,
        "x_mid": est_x_mid,
        "y_mid_roi": y_mid_roi,
        "est_half_w": est_half_w,
        "top_y_roi": float(best_s),
        "base_y_roi": float(best_e),
        "axis_x": axis_x,
        "line_segments_count": len(cl_segs),
        "bridged_support": bridged,
        "raw_support": raw_support,
        "row_pair_score": row_pair_score,
        "row_exg": row_exg,
    }


def _detect_contour_v2(
    image_bgr: np.ndarray,
    bbox_xyxy: Sequence[float],
    *,
    max_tilt_from_vertical_deg: float = 28.0,
    context_pad_x_ratio: float = 0.08,
    context_pad_y_ratio: float = 0.05,
    plumb_direction_xy: tuple[float, float] | None = None,
) -> tuple[AutoEndpointResult, np.ndarray | None, tuple[int, int, int, int] | None]:
    t0 = time.perf_counter()
    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    if bh < 24.0 or bw < 4.0:
        return (
            AutoEndpointResult(
                success=False, top_pixel=None, base_pixel=None, shaft_angle_deg=None,
                line_segments_count=0, shaft_continuity_ratio=0.0, confidence=0.0,
                method="contour_centerline_v2", failure_reason="bbox_too_small_for_shaft_extraction",
                processing_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            ),
            None,
            None,
        )

    rx1 = max(0, int(math.floor(x1 - bw * context_pad_x_ratio)))
    ry1 = max(0, int(math.floor(y1 - bh * context_pad_y_ratio)))
    rx2 = min(img_w, int(math.ceil(x2 + bw * context_pad_x_ratio)))
    ry2 = min(img_h, int(math.ceil(y2 + bh * context_pad_y_ratio)))
    roi = image_bgr[ry1:ry2, rx1:rx2]
    if roi.shape[0] < 20 or roi.shape[1] < 6:
        return (
            AutoEndpointResult(
                success=False, top_pixel=None, base_pixel=None, shaft_angle_deg=None,
                line_segments_count=0, shaft_continuity_ratio=0.0, confidence=0.0,
                method="contour_centerline_v2", failure_reason="degenerate_roi",
                processing_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            ),
            None,
            None,
        )

    model = _extract_shaft_contour_model(
        roi,
        (x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1),
        max_tilt_deg=max_tilt_from_vertical_deg,
        plumb_direction_xy=plumb_direction_xy,
    )
    if not model["success"]:
        return (
            AutoEndpointResult(
                success=False, top_pixel=None, base_pixel=None, shaft_angle_deg=None,
                line_segments_count=0, shaft_continuity_ratio=0.0, confidence=0.0,
                method="contour_centerline_v2", failure_reason=model.get("failure_reason"),
                processing_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            ),
            None,
            (rx1, ry1, rx2, ry2),
        )

    axis_x = model["axis_x"]
    top_y, base_y = model["top_y_roi"], model["base_y_roi"]
    top_px = (round(float(max(0.0, min(img_w - 1.0, rx1 + axis_x(top_y)))), 2), round(float(max(0.0, min(img_h - 1.0, ry1 + top_y))), 2))
    base_px = (round(float(max(0.0, min(img_w - 1.0, rx1 + axis_x(base_y)))), 2), round(float(max(0.0, min(img_h - 1.0, ry1 + base_y))), 2))

    continuity = (base_y - top_y) / max(bh, 1.0)
    shaft_ang = math.degrees(math.atan(model["slope"]))
    conf = max(0.0, min(1.0, 0.55 * min(1.0, continuity) + 0.45 * min(1.0, model["line_segments_count"] / 4.0)))

    # Build clean corridor mask for optional overlay rendering
    mask_u8 = np.zeros((roi.shape[0], roi.shape[1]), dtype=np.uint8)
    hw_i = int(round(model["est_half_w"]))
    for yy in range(int(round(top_y)), int(round(base_y)) + 1):
        cx = axis_x(float(yy))
        c1, c2 = max(0, int(round(cx - hw_i))), min(roi.shape[1], int(round(cx + hw_i + 1)))
        if c2 > c1:
            mask_u8[yy, c1:c2] = 255

    return (
        AutoEndpointResult(
            success=True,
            top_pixel=top_px,
            base_pixel=base_px,
            shaft_angle_deg=round(shaft_ang, 2),
            line_segments_count=int(model["line_segments_count"]),
            shaft_continuity_ratio=round(continuity, 3),
            confidence=round(conf, 3),
            method="contour_centerline_v2",
            estimated_shaft_width_px=float(2 * model["est_half_w"]),
            tilt_from_plumb_deg=_compute_tilt_from_plumb(top_px, base_px, plumb_direction_xy),
            occlusion_flags=_compute_occlusion_flags(image_bgr, top_px, base_px),
            processing_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        ),
        mask_u8,
        (rx1, ry1, rx2, ry2),
    )


def _detect_mask_grabcut_v3(
    image_bgr: np.ndarray,
    bbox_xyxy: Sequence[float],
    *,
    max_tilt_from_vertical_deg: float = 28.0,
    context_pad_x_ratio: float = 0.08,
    context_pad_y_ratio: float = 0.05,
    plumb_direction_xy: tuple[float, float] | None = None,
) -> tuple[AutoEndpointResult, np.ndarray | None, tuple[int, int, int, int] | None]:
    """
    Seeded OpenCV GrabCut ROI segmentation + cross-arm filtering + TLS axis endpoint extraction.
    Reuses `_extract_shaft_contour_model` for coherent foreground seeding and falls back cleanly
    to refined contour endpoints if GrabCut mask collapses on low-contrast synthetic/tiny inputs.
    """
    t0 = time.perf_counter()
    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    if bh < 24.0 or bw < 4.0:
        return (
            AutoEndpointResult(
                success=False, top_pixel=None, base_pixel=None, shaft_angle_deg=None,
                line_segments_count=0, shaft_continuity_ratio=0.0, confidence=0.0,
                method="mask_grabcut_v3", failure_reason="bbox_too_small_for_shaft_extraction",
                processing_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            ),
            None,
            None,
        )

    rx1 = max(0, int(math.floor(x1 - bw * context_pad_x_ratio)))
    ry1 = max(0, int(math.floor(y1 - bh * context_pad_y_ratio)))
    rx2 = min(img_w, int(math.ceil(x2 + bw * context_pad_x_ratio)))
    ry2 = min(img_h, int(math.ceil(y2 + bh * context_pad_y_ratio)))
    roi = image_bgr[ry1:ry2, rx1:rx2]
    rh, rw = roi.shape[:2]
    if rh < 20 or rw < 6:
        return (
            AutoEndpointResult(
                success=False, top_pixel=None, base_pixel=None, shaft_angle_deg=None,
                line_segments_count=0, shaft_continuity_ratio=0.0, confidence=0.0,
                method="mask_grabcut_v3", failure_reason="degenerate_roi",
                processing_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            ),
            None,
            None,
        )

    model = _extract_shaft_contour_model(
        roi,
        (x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1),
        max_tilt_deg=max_tilt_from_vertical_deg,
        plumb_direction_xy=plumb_direction_xy,
    )
    if not model["success"]:
        return (
            AutoEndpointResult(
                success=False, top_pixel=None, base_pixel=None, shaft_angle_deg=None,
                line_segments_count=0, shaft_continuity_ratio=0.0, confidence=0.0,
                method="mask_grabcut_v3", failure_reason=model.get("failure_reason"),
                processing_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            ),
            None,
            (rx1, ry1, rx2, ry2),
        )

    axis_x = model["axis_x"]
    est_hw = float(model["est_half_w"])
    top_c2, base_c2 = model["top_y_roi"], model["base_y_roi"]
    raw_sup = model["raw_support"]

    # Downscale ROI if large so GrabCut stays < 45 ms on CPU, preserving exact coordinate scale
    max_side = max(rh, rw)
    scale = 180.0 / float(max_side) if max_side > 180 else 1.0
    sw = max(12, int(round(rw * scale)))
    sh = max(20, int(round(rh * scale)))
    s_roi = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else roi

    gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    # Mark definite background outside padded shaft zone laterally & top/bot extremes
    bg_lat = max(6.0, max(3.2 * est_hw * scale, 0.28 * sw))
    top_s = top_c2 * scale
    bot_s = base_c2 * scale
    top_pad_bg = max(0, int(math.floor(top_s - max(6.0, 0.12 * bh * scale))))
    bot_pad_bg = min(sh, int(math.ceil(bot_s + max(6.0, 0.12 * bh * scale))))
    if top_pad_bg > 0:
        gc_mask[:top_pad_bg, :] = cv2.GC_BGD
    if bot_pad_bg < sh:
        gc_mask[bot_pad_bg:, :] = cv2.GC_BGD

    fg_core_hw = max(1.0, 0.55 * est_hw * scale)
    fg_prob_hw = max(fg_core_hw + 1.5, 1.35 * est_hw * scale)

    for sy in range(sh):
        oy = min(rh - 1, max(0, int(round(sy / scale))))
        sx_c = axis_x(oy) * scale
        b_l = max(0, int(math.floor(sx_c - bg_lat)))
        b_r = min(sw, int(math.ceil(sx_c + bg_lat + 1)))
        if b_l > 0:
            gc_mask[sy, :b_l] = cv2.GC_BGD
        if b_r < sw:
            gc_mask[sy, b_r:] = cv2.GC_BGD

        if (top_s - 0.04 * sh) <= sy <= (bot_s + 0.04 * sh):
            p1 = max(0, int(math.floor(sx_c - fg_prob_hw)))
            p2 = min(sw, int(math.ceil(sx_c + fg_prob_hw + 1)))
            if p2 > p1:
                gc_mask[sy, p1:p2] = cv2.GC_PR_FGD

        if (top_s + 0.06 * (bot_s - top_s)) <= sy <= (bot_s - 0.06 * (bot_s - top_s)) and raw_sup[oy]:
            f1 = max(0, int(math.floor(sx_c - fg_core_hw)))
            f2 = min(sw, int(math.ceil(sx_c + fg_core_hw + 1)))
            if f2 > f1:
                gc_mask[sy, f1:f2] = cv2.GC_FGD

    has_fg = np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD))
    has_bg = np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD))

    final_roi_mask: np.ndarray | None = None
    top_y_final, base_y_final = top_c2, base_c2
    slope_final, x_mid_final, y_mid_final = model["slope"], model["x_mid"], model["y_mid_roi"]
    source_used = "mask_grabcut_v3"

    if has_fg and has_bg and int(np.sum(gc_mask == cv2.GC_BGD)) >= 8 and int(np.sum(gc_mask == cv2.GC_FGD)) >= 6:
        try:
            bgd_model = np.zeros((1, 65), dtype=np.float64)
            fgd_model = np.zeros((1, 65), dtype=np.float64)
            cv2.grabCut(s_roi, gc_mask, None, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_MASK)
            bin_s = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

            # Prune wide horizontal crossarms / foliage protrusions beyond 1.45 * est_hw
            corridor_hw_s = max(2, int(round(max(3.5, 1.45 * est_hw) * scale)))
            for sy in range(sh):
                sx_c = axis_x(min(rh - 1, max(0, int(round(sy / scale))))) * scale
                k1 = max(0, int(round(sx_c - corridor_hw_s)))
                k2 = min(sw, int(round(sx_c + corridor_hw_s + 1)))
                if k1 > 0:
                    bin_s[sy, :k1] = 0
                if k2 < sw:
                    bin_s[sy, k2:] = 0

            # Keep largest connected component
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_s, connectivity=8)
            if num_labels > 1:
                areas = stats[1:, cv2.CC_STAT_AREA]
                best_lbl = 1 + int(np.argmax(areas))
                comp = (labels == best_lbl)
                y_idxs, x_idxs = np.where(comp)
                if y_idxs.size >= 12:
                    y_span_s = float(np.max(y_idxs) - np.min(y_idxs))
                    # Verify mask didn't collapse to less than 50% of contour run unless contour spanned edge clutter
                    if y_span_s >= max(10.0, 0.55 * (bot_s - top_s)):
                        # Weighted blend of GrabCut top/base rows with contour_v2 row endpoints
                        gc_top_oy = float(np.percentile(y_idxs, 0.5)) / scale
                        gc_bot_oy = float(np.percentile(y_idxs, 99.5)) / scale
                        # Constrain GrabCut from expanding wildly beyond contour run where paired edges died
                        max_ext = max(4.0, 0.04 * bh)
                        top_y_final = max(0.0, max(top_c2 - max_ext, gc_top_oy) if abs(gc_top_oy - top_c2) > max_ext else 0.5 * (gc_top_oy + top_c2))
                        base_y_final = min(float(rh - 1), min(base_c2 + max_ext, gc_bot_oy) if abs(gc_bot_oy - base_c2) > max_ext else 0.5 * (gc_bot_oy + base_c2))
                        if base_y_final > top_y_final + 10.0:
                            # Refit centerline to clean mask component pixels (preserves tilted poles accurately!)
                            pts = np.column_stack([x_idxs.astype(np.float32) / scale, y_idxs.astype(np.float32) / scale])
                            if len(pts) >= 20:
                                line = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).reshape(-1)
                                vx, vy, x0, y0 = (float(v) for v in line)
                                if abs(vy) > 0.35:
                                    cand_slope = vx / vy
                                    cand_ang = math.degrees(math.atan(cand_slope))
                                    plumb_ang = math.degrees(math.atan(plumb_direction_xy[0] / plumb_direction_xy[1])) if (plumb_direction_xy and abs(plumb_direction_xy[1]) > 1e-4) else 0.0
                                    if abs(cand_ang - plumb_ang) <= max_tilt_from_vertical_deg:
                                        slope_final = cand_slope
                                        x_mid_final = x0
                                        y_mid_final = y0
                            final_roi_mask = cv2.resize((comp.astype(np.uint8) * 255), (rw, rh), interpolation=cv2.INTER_NEAREST)
                        else:
                            top_y_final, base_y_final = top_c2, base_c2
        except cv2.error:
            pass

    if final_roi_mask is None:
        source_used = "mask_grabcut_v3_contour_fallback"
        final_roi_mask = np.zeros((rh, rw), dtype=np.uint8)
        hw_i = int(round(est_hw))
        for yy in range(int(round(top_y_final)), int(round(base_y_final)) + 1):
            cx = axis_x(float(yy))
            c1, c2 = max(0, int(round(cx - hw_i))), min(rw, int(round(cx + hw_i + 1)))
            if c2 > c1:
                final_roi_mask[yy, c1:c2] = 255

    def final_axis_x(yv: float) -> float:
        return x_mid_final + slope_final * (yv - y_mid_final)

    top_u = float(max(0.0, min(img_w - 1.0, rx1 + final_axis_x(top_y_final))))
    top_v = float(max(0.0, min(img_h - 1.0, ry1 + top_y_final)))
    base_u = float(max(0.0, min(img_w - 1.0, rx1 + final_axis_x(base_y_final))))
    base_v = float(max(0.0, min(img_h - 1.0, ry1 + base_y_final)))

    top_px = (round(top_u, 2), round(top_v, 2))
    base_px = (round(base_u, 2), round(base_v, 2))
    continuity = (base_y_final - top_y_final) / max(bh, 1.0)
    shaft_ang = math.degrees(math.atan(slope_final))
    conf = max(0.0, min(1.0, 0.55 * min(1.0, continuity) + 0.45 * min(1.0, model["line_segments_count"] / 4.0)))
    occ_flags = _compute_occlusion_flags(image_bgr, top_px, base_px)
    tilt_deg = _compute_tilt_from_plumb(top_px, base_px, plumb_direction_xy)

    return (
        AutoEndpointResult(
            success=True,
            top_pixel=top_px,
            base_pixel=base_px,
            shaft_angle_deg=round(shaft_ang, 2),
            line_segments_count=int(model["line_segments_count"]),
            shaft_continuity_ratio=round(continuity, 3),
            confidence=round(conf, 3),
            method=source_used,
            diagnostics={
                "top_offset_from_bbox_y1_px": round(top_v - y1, 2),
                "base_offset_from_bbox_y2_px": round(base_v - y2, 2),
                "mask_foreground_px": int(np.sum(final_roi_mask > 0)),
            },
            estimated_shaft_width_px=float(2.0 * est_hw),
            tilt_from_plumb_deg=tilt_deg,
            occlusion_flags=occ_flags,
            processing_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        ),
        final_roi_mask,
        (rx1, ry1, rx2, ry2),
    )


def extract_pole_endpoints_with_mask(
    image_bgr: np.ndarray,
    bbox_xyxy: Sequence[float],
    *,
    method: str = "mask_v3",
    max_tilt_from_vertical_deg: float = 28.0,
    context_pad_x_ratio: float = 0.08,
    context_pad_y_ratio: float = 0.05,
    plumb_direction_xy: tuple[float, float] | None = None,
) -> tuple[AutoEndpointResult, np.ndarray | None, tuple[int, int, int, int] | None]:
    """
    Dispatch pole shaft endpoint extraction and return `(AutoEndpointResult, mask_roi_u8, roi_xyxy)`.
    Supported `method` values: `"hough_v1"`, `"contour_v2"`, `"mask_v3"` (default).
    """
    if image_bgr is None or image_bgr.size == 0 or len(bbox_xyxy) != 4:
        return (
            AutoEndpointResult(
                success=False, top_pixel=None, base_pixel=None, shaft_angle_deg=None,
                line_segments_count=0, shaft_continuity_ratio=0.0, confidence=0.0,
                method=method, failure_reason="invalid_image_or_bbox",
            ),
            None,
            None,
        )

    if method == "hough_v1":
        return _detect_hough_v1(
            image_bgr, bbox_xyxy,
            max_tilt_from_vertical_deg=min(max_tilt_from_vertical_deg, 22.0),
            context_pad_x_ratio=context_pad_x_ratio,
            context_pad_y_ratio=context_pad_y_ratio,
            plumb_direction_xy=plumb_direction_xy,
        )
    if method == "contour_v2":
        return _detect_contour_v2(
            image_bgr, bbox_xyxy,
            max_tilt_from_vertical_deg=max_tilt_from_vertical_deg,
            context_pad_x_ratio=context_pad_x_ratio,
            context_pad_y_ratio=context_pad_y_ratio,
            plumb_direction_xy=plumb_direction_xy,
        )
    return _detect_mask_grabcut_v3(
        image_bgr, bbox_xyxy,
        max_tilt_from_vertical_deg=max_tilt_from_vertical_deg,
        context_pad_x_ratio=context_pad_x_ratio,
        context_pad_y_ratio=context_pad_y_ratio,
        plumb_direction_xy=plumb_direction_xy,
    )


def detect_pole_endpoints_in_bbox(
    image_bgr: np.ndarray,
    bbox_xyxy: Sequence[float],
    *,
    method: str = "mask_v3",
    max_tilt_from_vertical_deg: float = 28.0,
    context_pad_x_ratio: float = 0.08,
    context_pad_y_ratio: float = 0.05,
    plumb_direction_xy: tuple[float, float] | None = None,
) -> AutoEndpointResult:
    """Backwards-compatible entry point returning `AutoEndpointResult` in original frame coordinates."""
    res, _, _ = extract_pole_endpoints_with_mask(
        image_bgr,
        bbox_xyxy,
        method=method,
        max_tilt_from_vertical_deg=max_tilt_from_vertical_deg,
        context_pad_x_ratio=context_pad_x_ratio,
        context_pad_y_ratio=context_pad_y_ratio,
        plumb_direction_xy=plumb_direction_xy,
    )
    return res
