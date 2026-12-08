"""Phase 4E/6: Explainable physical pole candidate verification & false-positive suspicion scoring.

Distinguishes heuristic geometric/temporal/appearance cues from trained semantic verification
and separates automatic suspicion from manual human rejection. Never deletes detections or
fabricates non-pole classifier probabilities.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.core.config import settings
from backend.app.engines.detection.pole_detector import PoleDetectionRecord, compute_iou
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.tracker import TrackObservation
from backend.app.engines.tracking.visual_similarity import compute_crop_pair_similarity


VERIFICATION_STATUSES = {
    "supported_pole_candidate",
    "requires_pole_verification",
    "suspected_false_positive",
    "insufficient_observation_evidence",
    "manually_confirmed_pole",
    "manually_rejected_non_pole",
}

VERIFICATION_STATUS_LABELS = {
    "supported_pole_candidate": "Supported pole candidate",
    "suspected_false_positive": "Suspicious non-pole candidate",
    "insufficient_observation_evidence": "Requires pole verification",
    "requires_pole_verification": "Requires pole verification",
    "manually_confirmed_pole": "Manually confirmed pole",
    "manually_rejected_non_pole": "Manually rejected non-pole",
}


def resolve_candidate_verification_config(
    config: dict[str, Any] | None = None,
    *,
    enabled: bool | None = None,
    min_det_confidence: float | None = None,
    strong_det_confidence: float | None = None,
    low_conf_threshold: float | None = None,
    wide_horizontal_aspect_threshold: float | None = None,
    suspicion_score_threshold: float | None = None,
) -> dict[str, Any]:
    cfg = dict(config or {})
    eff_enabled = bool(
        enabled
        if enabled is not None
        else cfg.get("candidate_verification_enabled", getattr(settings, "candidate_verification_enabled", True))
    )
    eff_min_det = float(
        min_det_confidence
        if min_det_confidence is not None
        else cfg.get(
            "verification_min_det_confidence",
            cfg.get("detection_confidence_threshold", getattr(settings, "verification_min_det_confidence", 0.50)),
        )
    )
    eff_strong_det = float(
        strong_det_confidence
        if strong_det_confidence is not None
        else cfg.get(
            "verification_strong_det_confidence",
            cfg.get("detection_strong_confidence_threshold", getattr(settings, "detection_strong_confidence_threshold", 0.70)),
        )
    )
    eff_low_det = float(
        low_conf_threshold
        if low_conf_threshold is not None
        else cfg.get("verification_low_conf_threshold", getattr(settings, "verification_low_conf_threshold", 0.35))
    )
    eff_wide_wh = float(
        wide_horizontal_aspect_threshold
        if wide_horizontal_aspect_threshold is not None
        else cfg.get("verification_wide_horizontal_aspect", 1.30)
    )
    eff_susp_thresh = float(
        suspicion_score_threshold
        if suspicion_score_threshold is not None
        else cfg.get("verification_suspicion_score_threshold", 0.55)
    )
    return {
        "enabled": eff_enabled,
        "min_det_confidence": round(eff_min_det, 4),
        "strong_det_confidence": round(eff_strong_det, 4),
        "low_conf_threshold": round(eff_low_det, 4),
        "wide_horizontal_aspect_threshold": round(eff_wide_wh, 4),
        "suspicion_score_threshold": round(eff_susp_thresh, 4),
        "semantic_model_available": False,
        "calibration_note": (
            "Heuristic evidence weights are diagnostic signals without a trained binary pole/non-pole model; "
            "automatic suspicion flags candidates for review rather than silently deleting them."
        ),
    }


@dataclass
class CandidateVerificationResult:
    asset_id: str
    verification_status: str
    suspicion_score: float
    support_score: float
    suspected_category_hint: str | None
    heuristic_flags: list[str] = field(default_factory=list)
    temporal_evidence: dict[str, Any] = field(default_factory=dict)
    geometry_evidence: dict[str, Any] = field(default_factory=dict)
    classification_uncertainty: dict[str, Any] = field(default_factory=dict)
    review_required: bool = False
    review_reasons: list[str] = field(default_factory=list)
    manual_override: bool = False
    verification_label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def suppress_same_frame_duplicate_detections(
    detections: list[PoleDetectionRecord],
    *,
    iou_threshold: float = 0.50,
    containment_threshold: float = 0.72,
    min_containment_iou: float = 0.20,
    check_class_compatibility: bool = True,
    visual_similarity_threshold: float = 0.72,
) -> tuple[list[PoleDetectionRecord], list[dict[str, Any]]]:
    """
    Remove same-frame duplicate or nested detector boxes emitted by RT-DETR without anchor NMS.

    A lower-confidence detection `B` is suppressed as a same-frame duplicate of higher-confidence `A`
    on the same clip/frame when class labels are compatible AND EITHER:
    - `IoU(A, B) >= iou_threshold`, OR
    - `intersection(A, B) / min(area(A), area(B)) >= containment_threshold`,
      `IoU(A, B) >= min_containment_iou` (prevents suppressing distinct small poles near huge gantry boxes),
      and horizontal centers align within `0.45 * max(width(A), width(B))`, OR
    - `IoU(A, B) >= 0.30`, horizontal centers align within `0.50 * max(width(A), width(B))`,
      and available crop visual similarity >= `visual_similarity_threshold`.
    """
    if len(detections) <= 1:
        return list(detections), []

    ordered = sorted(detections, key=lambda d: float(d.detection_confidence), reverse=True)
    kept: list[PoleDetectionRecord] = []
    suppressed_events: list[dict[str, Any]] = []

    for cand in ordered:
        ax1, ay1, ax2, ay2 = (float(v) for v in cand.bounding_box)
        area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
        acx = 0.5 * (ax1 + ax2)
        wa = max(1.0, ax2 - ax1)

        dup_of: PoleDetectionRecord | None = None
        dup_reason: str | None = None
        dup_iou = 0.0
        dup_contain = 0.0
        dup_visual_sim: float | None = None

        for k in kept:
            if int(cand.source_clip_index) != int(k.source_clip_index) or int(cand.frame_index) != int(k.frame_index):
                continue
            if check_class_compatibility and str(getattr(cand, "detected_class", "electrical_pole")) != str(getattr(k, "detected_class", "electrical_pole")):
                continue
            bx1, by1, bx2, by2 = (float(v) for v in k.bounding_box)
            area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
            bcx = 0.5 * (bx1 + bx2)
            wb = max(1.0, bx2 - bx1)

            iou = compute_iou(cand.bounding_box, k.bounding_box)
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            contain = inter / min(area_a, area_b)
            horiz_ok = abs(acx - bcx) <= 0.45 * max(wa, wb)

            vis_sim: float | None = None
            if (iou >= 0.28 or contain >= 0.60) and cand.crop_path and k.crop_path:
                sim_res = compute_crop_pair_similarity(cand.crop_path, k.crop_path)
                if sim_res.get("available"):
                    vis_sim = float(sim_res["combined_visual_similarity"])

            if iou >= iou_threshold:
                dup_of = k
                dup_reason = "same_frame_high_iou_duplicate"
                dup_iou, dup_contain, dup_visual_sim = iou, contain, vis_sim
                break
            if contain >= containment_threshold and iou >= min_containment_iou and horiz_ok:
                dup_of = k
                dup_reason = "same_frame_nested_box_duplicate"
                dup_iou, dup_contain, dup_visual_sim = iou, contain, vis_sim
                break
            if (
                vis_sim is not None
                and vis_sim >= visual_similarity_threshold
                and (iou >= 0.30 or (contain >= 0.65 and abs(acx - bcx) <= 0.50 * max(wa, wb)))
            ):
                dup_of = k
                dup_reason = "same_frame_visual_overlap_duplicate"
                dup_iou, dup_contain, dup_visual_sim = iou, contain, vis_sim
                break

        if dup_of is not None:
            event: dict[str, Any] = {
                "frame_index": int(cand.frame_index),
                "source_clip_index": int(cand.source_clip_index),
                "suppressed_detection_id": cand.detection_id,
                "suppressed_conf": round(float(cand.detection_confidence), 4),
                "kept_detection_id": dup_of.detection_id,
                "kept_conf": round(float(dup_of.detection_confidence), 4),
                "iou": round(float(dup_iou), 4),
                "containment": round(float(dup_contain), 4),
                "reason": dup_reason,
            }
            if dup_visual_sim is not None:
                event["visual_similarity"] = round(float(dup_visual_sim), 4)
            suppressed_events.append(event)
        else:
            kept.append(cand)

    return kept, suppressed_events


def _inspect_crop_visual_cues(crop_path: str | None) -> dict[str, Any]:
    """Compute lightweight non-semantic pixel heuristics on an existing crop."""
    if not crop_path:
        return {"crop_available": False}
    p = Path(crop_path)
    if not p.is_file():
        return {"crop_available": False}
    bgr = cv2.imread(str(p))
    if bgr is None or bgr.size == 0:
        return {"crop_available": False}

    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Green vegetation dominance (H in [30..90] on 0..179 OpenCV scale with moderate saturation)
    green_mask = (hue >= 28) & (hue <= 92) & (sat >= 40) & (val >= 25)
    green_ratio = float(np.mean(green_mask))

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag_x = float(np.mean(np.abs(gx)))
    mag_y = float(np.mean(np.abs(gy)))
    # Vertical structures (pole shafts) yield strong horizontal gradient (|gx| > |gy|)
    vertical_edge_ratio = mag_x / max(1e-3, mag_x + mag_y)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Circular contour cue (e.g. tank lids / round drums / manhole covers)
    max_circularity = 0.0
    if min(h, w) >= 24:
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.0), 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        crop_area = float(max(1, h * w))
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 0.08 * crop_area:
                continue
            perim = float(cv2.arcLength(cnt, True))
            if perim > 12.0:
                circ = min(1.0, (4.0 * math.pi * area) / (perim * perim))
                if circ > max_circularity:
                    max_circularity = circ

    return {
        "crop_available": True,
        "width_px": int(w),
        "height_px": int(h),
        "green_vegetation_ratio": round(green_ratio, 4),
        "vertical_edge_ratio": round(vertical_edge_ratio, 4),
        "laplacian_variance": round(lap_var, 2),
        "max_contour_circularity": round(max_circularity, 4),
    }


def _normalized_entropy(probs: dict[str, float]) -> float | None:
    if not probs:
        return None
    k = max(2, len(probs))
    ent = 0.0
    for p in probs.values():
        fp = float(p)
        if fp > 1e-12:
            ent -= fp * math.log(fp)
    return round(min(1.0, max(0.0, ent / math.log(k))), 4)


def verify_physical_pole_candidate(
    asset: PhysicalPoleAsset,
    *,
    crop_image_path: str | None = None,
    classification_info: dict[str, Any] | None = None,
    manual_review_decision: str | None = None,
    config: dict[str, Any] | None = None,
) -> CandidateVerificationResult:
    """
    Assess temporal, geometric, visual-heuristic, and classification-uncertainty evidence
    to assign an explicit candidate verification status without fabricating semantic certainty.
    """
    cfg = resolve_candidate_verification_config(config)
    low_dec = str(manual_review_decision or "").strip().lower()

    # Strictly filter to actual detector observations (exclude synthetic interpolated boxes)
    # and deduplicate same-frame observations so same-frame overlaps never inflate temporal support.
    real_obs: list[TrackObservation] = [
        o for o in asset.observations
        if not bool((o.telemetry or {}).get("interpolated_box", False))
        and float(o.detection_confidence) > 0.0
    ]
    obs_for_stats = real_obs or list(asset.observations)
    by_frame: dict[tuple[int, int], TrackObservation] = {}
    for o in obs_for_stats:
        fkey = (int(getattr(o, "source_clip_index", 1)), int(o.frame_index))
        prev_o = by_frame.get(fkey)
        if prev_o is None or float(o.detection_confidence) > float(prev_o.detection_confidence):
            by_frame[fkey] = o
    indep_obs = sorted(by_frame.values(), key=lambda o: (o.frame_index, o.timestamp_ms))
    indep_confs = sorted(float(o.detection_confidence) for o in indep_obs)

    confs = sorted(float(o.detection_confidence) for o in obs_for_stats)
    obs_count = len(indep_obs) if real_obs else 0
    raw_obs_count = len(real_obs)
    max_conf = max(indep_confs) if indep_confs else 0.0
    median_conf = float(np.median(indep_confs)) if indep_confs else 0.0
    mean_conf = (sum(indep_confs) / len(indep_confs)) if indep_confs else 0.0
    min_conf = min(indep_confs) if indep_confs else 0.0
    eff_accept_c = float(cfg["min_det_confidence"])
    eff_strong_c = float(cfg.get("strong_det_confidence", 0.70))
    obs_ge_0_50 = sum(1 for c in indep_confs if c >= 0.50)
    obs_ge_0_70 = sum(1 for c in indep_confs if c >= 0.70)
    obs_ge_accept = sum(1 for c in indep_confs if c >= eff_accept_c)

    ts_list = [float(o.timestamp_ms) for o in indep_obs]
    dur_ms = (max(ts_list) - min(ts_list)) if len(ts_list) >= 2 else 0.0

    # Nearby consecutive support across distinct frames
    gaps_ms = [
        max(0.0, indep_obs[i + 1].timestamp_ms - indep_obs[i].timestamp_ms)
        for i in range(len(indep_obs) - 1)
    ]
    max_gap_ms = max(gaps_ms, default=0.0)
    median_gap_ms = float(np.median(gaps_ms)) if gaps_ms else 0.0

    assoc_scores = [float(o.association_score) for o in indep_obs if getattr(o, "association_score", None) is not None]
    mean_assoc_score = round(sum(assoc_scores) / len(assoc_scores), 4) if assoc_scores else None

    best_obs = max(indep_obs, key=lambda o: float(o.detection_confidence)) if indep_obs else None
    rep_path = crop_image_path or (best_obs.crop_path if best_obs else None)

    # Multi-frame appearance consistency (never cross-frame if crops are absent)
    app_sims: list[float] = []
    if rep_path and Path(rep_path).is_file() and len(indep_obs) >= 2:
        partner_paths = [
            o.crop_path
            for o in indep_obs
            if o is not best_obs and o.crop_path and Path(o.crop_path).is_file()
        ]
        if partner_paths:
            sample_partners = [partner_paths[0]] + ([partner_paths[-1]] if len(partner_paths) > 1 else [])
            for pp in sample_partners:
                sim_r = compute_crop_pair_similarity(rep_path, pp)
                if sim_r.get("available"):
                    app_sims.append(float(sim_r["combined_visual_similarity"]))
    mean_app_sim = round(sum(app_sims) / len(app_sims), 4) if app_sims else None
    min_app_sim = round(min(app_sims), 4) if app_sims else None

    wh_ratios: list[float] = []
    min_area = float("inf")
    max_area = 0.0
    for o in obs_for_stats:
        bw = max(1.0, float(o.bounding_box[2]) - float(o.bounding_box[0]))
        bh = max(1.0, float(o.bounding_box[3]) - float(o.bounding_box[1]))
        wh_ratios.append(bw / bh)
        area = bw * bh
        min_area = min(min_area, area)
        max_area = max(max_area, area)
    median_wh = float(np.median(wh_ratios)) if wh_ratios else 1.0
    best_bw = (
        max(1.0, float(best_obs.bounding_box[2]) - float(best_obs.bounding_box[0]))
        if best_obs is not None
        else 0.0
    )
    best_bh = (
        max(1.0, float(best_obs.bounding_box[3]) - float(best_obs.bounding_box[1]))
        if best_obs is not None
        else 0.0
    )
    best_wh = best_bw / max(1.0, best_bh)

    visual_cues = _inspect_crop_visual_cues(rep_path)

    # Classification uncertainty supporting signals (high cls conf NEVER proves pole!)
    cls_info = dict(classification_info or {})
    probs = cls_info.get("probabilities") or {}
    cls_conf = cls_info.get("classification_confidence")
    entropy = cls_info.get("entropy") if cls_info.get("entropy") is not None else _normalized_entropy(probs)
    top2_margin = cls_info.get("top2_margin")
    if top2_margin is None and isinstance(probs, dict) and len(probs) >= 2:
        sorted_p = sorted((float(v) for v in probs.values()), reverse=True)
        top2_margin = round(sorted_p[0] - sorted_p[1], 4)
    obs_agreement = cls_info.get("observation_agreement")

    flags: list[str] = []
    reasons: list[str] = []
    suspicion = 0.0
    hint: str | None = None

    # Weak detector & temporal support cues
    if obs_count <= 1:
        flags.append("single_detector_observation")
        suspicion += 0.14
    elif obs_count <= 2 and dur_ms < 800.0:
        flags.append("short_duration_track")
        suspicion += 0.08

    if max_conf < float(cfg["low_conf_threshold"]):
        flags.append("all_observations_low_det_confidence")
        suspicion += 0.34
        reasons.append(f"All detector observations below {cfg['low_conf_threshold']:.2f} (max={max_conf:.3f}).")
    elif max_conf < float(cfg["min_det_confidence"]):
        flags.append("weak_peak_det_confidence")
        suspicion += 0.22
        reasons.append(f"Peak detector confidence is weak ({max_conf:.3f} < {cfg['min_det_confidence']:.2f}).")
    elif max_conf < eff_strong_c:
        flags.append("moderate_confidence_candidate_band")
        # Never penalize heavily or auto-reject solely because confidence < 0.70
        suspicion += 0.04
        if mean_app_sim is not None and mean_app_sim < 0.50:
            flags.append("low_temporal_appearance_consistency")
            suspicion += 0.16
            reasons.append(
                f"Moderate detector confidence ({max_conf:.3f} in [{eff_accept_c:.2f}, {eff_strong_c:.2f})) "
                f"with weak cross-frame crop appearance consistency ({mean_app_sim:.2f})."
            )

    # Wide horizontal non-pole geometry cue (e.g. trucks / roadside vehicles / roofs; NOT semantic proof)
    wide_thresh = float(cfg["wide_horizontal_aspect_threshold"])
    wide_has_weak_pole_cues = (
        max_conf < 0.45
        or (cls_conf is not None and float(cls_conf) < 0.65)
        or (entropy is not None and float(entropy) >= 0.65)
        or float(visual_cues.get("vertical_edge_ratio") or 0.5) < 0.45
    )
    if (median_wh >= wide_thresh or best_wh >= wide_thresh) and max_conf < 0.65 and wide_has_weak_pole_cues:
        flags.append("wide_horizontal_non_pole_geometry")
        suspicion += 0.42
        hint = "possible_vehicle_or_horizontal_structure_heuristic"
        reasons.append(
            f"Wide horizontal bounding box (w/h={best_wh:.2f}) with low/moderate detector confidence ({max_conf:.3f}); "
            "requires review for possible non-pole vehicle/structure."
        )

    # Vegetation / canopy / circular / pipe clutter heuristic cues (NOT semantic proof!)
    green_r = float(visual_cues.get("green_vegetation_ratio") or 0.0)
    vert_r = float(visual_cues.get("vertical_edge_ratio") or 0.5)
    circ_r = float(visual_cues.get("max_contour_circularity") or 0.0)
    if visual_cues.get("crop_available"):
        if green_r >= 0.38 and max_conf < 0.50 and vert_r < 0.53:
            flags.append("heuristic_vegetation_or_clutter_cue")
            suspicion += 0.32
            if hint is None:
                hint = "possible_vegetation_or_foliage_heuristic"
            reasons.append(
                f"Elevated vegetation color dominance ({green_r:.2f}), weak vertical shaft edges ({vert_r:.2f}), "
                f"and low detector confidence ({max_conf:.3f}); requires review for possible tree/foliage false positive."
            )
        if circ_r >= 0.62 and 0.65 <= best_wh <= 1.55 and max_conf < 0.72 and vert_r < 0.58:
            flags.append("circular_non_pole_structure_cue")
            suspicion += 0.30
            if hint is None:
                hint = "possible_circular_non_pole_object"
            reasons.append(
                f"High circularity ({circ_r:.2f}) in near-square box (w/h={best_wh:.2f}) with weak vertical shaft edges; "
                "requires review for possible non-pole circular object."
            )
        if best_wh >= 0.78 and vert_r < 0.44 and max_conf < 0.65:
            flags.append("horizontal_cable_or_pipe_clutter_cue")
            suspicion += 0.25
            if hint is None:
                hint = "possible_rooftop_pipe_or_cable_heuristic"
            reasons.append(
                f"Dominant horizontal/cluttered edges (vertical_ratio={vert_r:.2f}, w/h={best_wh:.2f}) with moderate/low "
                f"detector confidence ({max_conf:.3f}); requires review for possible rooftop pipes or cables."
            )
        if best_bw < 24.0 or best_bh < 32.0:
            flags.append("very_small_crop_resolution")
            suspicion += 0.12

    # Classification uncertainty supporting cues (never proof alone)
    if cls_conf is not None and float(cls_conf) < 0.55:
        flags.append("low_classification_confidence")
        suspicion += 0.18
        reasons.append(f"Low electrical classification confidence ({float(cls_conf):.3f}) on closed-set 4-class head.")
    if top2_margin is not None and float(top2_margin) < 0.15:
        flags.append("low_top2_probability_margin")
        suspicion += 0.10
    if entropy is not None and float(entropy) >= 0.72:
        flags.append("high_classification_entropy")
        suspicion += 0.12
    if obs_agreement is not None and float(obs_agreement) < 0.65:
        flags.append("multi_observation_class_disagreement")
        suspicion += 0.12

    suspicion = round(min(1.0, suspicion), 4)
    support_score = round(
        max(
            0.0,
            min(
                1.0,
                0.45 * min(1.0, max_conf / 0.85)
                + 0.25 * min(1.0, obs_count / 4.0)
                + 0.15 * min(1.0, dur_ms / 2000.0)
                + 0.15 * (1.0 - suspicion),
            ),
        ),
        4,
    )

    temporal_ev = {
        "actual_detector_observations": raw_obs_count,
        "independent_temporal_observations": obs_count,
        "track_duration_ms": round(dur_ms, 1),
        "max_det_confidence": round(max_conf, 4),
        "median_det_confidence": round(median_conf, 4),
        "mean_det_confidence": round(mean_conf, 4),
        "min_det_confidence": round(min_conf, 4),
        "observations_ge_0_50": obs_ge_0_50,
        "observations_ge_0_70": obs_ge_0_70,
        "observations_ge_acceptance": obs_ge_accept,
        "max_inter_observation_gap_ms": round(max_gap_ms, 1),
        "median_inter_observation_gap_ms": round(median_gap_ms, 1),
        "mean_association_score": mean_assoc_score,
        "appearance_consistency": {
            "available": bool(app_sims),
            "pairs_checked": len(app_sims),
            "mean_combined_similarity": mean_app_sim,
            "min_combined_similarity": min_app_sim,
        },
        "confidence_tier": (
            "strong_candidate"
            if max_conf >= eff_strong_c
            else ("moderate_candidate" if max_conf >= eff_accept_c else "weak_candidate")
        ),
    }
    geom_ev = {
        "best_bbox_width_px": round(best_bw, 1),
        "best_bbox_height_px": round(best_bh, 1),
        "best_width_height_ratio": round(best_wh, 3),
        "median_width_height_ratio": round(median_wh, 3),
        **visual_cues,
    }
    cls_unc = {
        "predicted_class": cls_info.get("predicted_class"),
        "classification_confidence": round(float(cls_conf), 4) if cls_conf is not None else None,
        "top2_margin": round(float(top2_margin), 4) if top2_margin is not None else None,
        "entropy": entropy,
        "observation_agreement": obs_agreement,
        "closed_set_note": "4-class electrical classifier lacks trained background/non_pole class",
    }

    # Manual review status precedence (always preserved!)
    if low_dec in {"rejected", "reject_non_pole"}:
        return CandidateVerificationResult(
            asset_id=asset.asset_id,
            verification_status="manually_rejected_non_pole",
            suspicion_score=suspicion,
            support_score=support_score,
            suspected_category_hint=hint or "manual_non_pole_rejection",
            heuristic_flags=flags,
            temporal_evidence=temporal_ev,
            geometry_evidence=geom_ev,
            classification_uncertainty=cls_unc,
            review_required=True,
            review_reasons=reasons or ["Explicitly rejected as non-pole during human review."],
            manual_override=True,
            verification_label=VERIFICATION_STATUS_LABELS["manually_rejected_non_pole"],
        )
    if low_dec == "confirm_pole":
        return CandidateVerificationResult(
            asset_id=asset.asset_id,
            verification_status="manually_confirmed_pole",
            suspicion_score=suspicion,
            support_score=support_score,
            suspected_category_hint=None,
            heuristic_flags=flags,
            temporal_evidence=temporal_ev,
            geometry_evidence=geom_ev,
            classification_uncertainty=cls_unc,
            review_required=False,
            review_reasons=[],
            manual_override=True,
            verification_label=VERIFICATION_STATUS_LABELS["manually_confirmed_pole"],
        )

    # Automatic classification of candidate verification status (NEVER deletes records)
    susp_thresh = float(cfg["suspicion_score_threshold"])
    if suspicion >= susp_thresh or (
        "wide_horizontal_non_pole_geometry" in flags
    ) or (
        "heuristic_vegetation_or_clutter_cue" in flags and suspicion >= 0.45
    ) or (
        "circular_non_pole_structure_cue" in flags and suspicion >= 0.44
    ) or (
        max_conf < float(cfg["low_conf_threshold"]) and obs_count <= 2 and (cls_conf is None or float(cls_conf) < 0.70)
    ):
        status = "suspected_false_positive"
        review_req = True
    elif obs_count <= 1 and max_conf < float(cfg["min_det_confidence"]):
        status = "insufficient_observation_evidence"
        review_req = True
        if not reasons:
            reasons.append(f"Single observation below acceptance threshold (conf={max_conf:.3f}); requires human confirmation.")
    elif obs_count <= 1:
        status = "requires_pole_verification"
        review_req = True
        if not reasons:
            reasons.append("Single-observation candidate preserved for review without auto-rejection.")
    elif [f for f in flags if f != "moderate_confidence_candidate_band"]:
        status = "requires_pole_verification"
        review_req = True
        if not reasons:
            reasons.append("Multi-observation candidate has heuristic cues requiring human verification.")
    else:
        status = "supported_pole_candidate"
        review_req = False

    return CandidateVerificationResult(
        asset_id=asset.asset_id,
        verification_status=status,
        suspicion_score=suspicion,
        support_score=support_score,
        suspected_category_hint=hint,
        heuristic_flags=flags,
        temporal_evidence=temporal_ev,
        geometry_evidence=geom_ev,
        classification_uncertainty=cls_unc,
        review_required=review_req,
        review_reasons=list(dict.fromkeys(reasons)),
        manual_override=False,
        verification_label=VERIFICATION_STATUS_LABELS.get(status, status),
    )
