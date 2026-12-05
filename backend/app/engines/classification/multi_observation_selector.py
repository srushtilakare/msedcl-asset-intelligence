"""Phase 7: Diverse, bounded multi-observation full-pole candidate selection for classification."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from backend.app.engines.enhancement.enhancement_validator import process_asset_image_enhancement
from backend.app.engines.enhancement.image_quality import assess_image_degradation
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.full_view_selector import (
    BoundedFrameCache,
    load_unannotated_observation_crop,
)
from backend.app.engines.tracking.tracker import TrackObservation
from backend.app.engines.tracking.view_selector import SelectedView


def _normalized_crop_correlation(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Fast 32x32 zero-mean normalized correlation in [-1, 1] to avoid near-duplicate frames."""
    ga = cv2.resize(
        cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY) if img_a.ndim == 3 else img_a,
        (32, 32),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)
    gb = cv2.resize(
        cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY) if img_b.ndim == 3 else img_b,
        (32, 32),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)
    da = ga - float(np.mean(ga))
    db = gb - float(np.mean(gb))
    denom = float(np.sqrt(np.sum(da * da) * np.sum(db * db)))
    if denom < 1e-6:
        return 1.0
    return float(np.sum(da * db) / denom)


def _bbox_iou(b1: list[float], b2: list[float]) -> float:
    x1 = max(float(b1[0]), float(b2[0]))
    y1 = max(float(b1[1]), float(b2[1]))
    x2 = min(float(b1[2]), float(b2[2]))
    y2 = min(float(b1[3]), float(b2[3]))
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    a1 = max(1e-6, (float(b1[2]) - float(b1[0])) * (float(b1[3]) - float(b1[1])))
    a2 = max(1e-6, (float(b2[2]) - float(b2[0])) * (float(b2[3]) - float(b2[1])))
    return inter / max(1e-6, a1 + a2 - inter)


def _is_diverse_against_selected(
    cand_obs: TrackObservation,
    cand_img: np.ndarray,
    selected_entries: list[dict[str, Any]],
    *,
    min_frame_sep: int,
    min_temp_sep_ms: float,
    max_corr: float,
) -> tuple[bool, float, str | None]:
    """Check frame/timestamp/clip/geometry & visual diversity relative to chosen observations."""
    best_diversity = 1.0
    for sel in selected_entries:
        s_obs: TrackObservation = sel["observation"]
        s_img: np.ndarray = sel["original_bgr"]

        same_clip = int(cand_obs.source_clip_index) == int(s_obs.source_clip_index)
        frame_gap = abs(int(cand_obs.frame_index) - int(s_obs.frame_index))
        time_gap = abs(float(cand_obs.timestamp_ms) - float(s_obs.timestamp_ms))
        iou = _bbox_iou(cand_obs.bounding_box, s_obs.bounding_box)

        corr = _normalized_crop_correlation(cand_img, s_img)
        if same_clip and frame_gap < min_frame_sep and time_gap < min_temp_sep_ms and corr > max_corr:
            return False, 0.0, "near_duplicate_temporal_and_visual_frame"
        if corr > 0.985 and iou > 0.85 and same_clip:
            return False, 0.0, "near_identical_appearance_and_geometry"

        # Diversity bonus rewards cross-clip views, viewpoint aspect/geometry changes, and lower visual correlation
        clip_bonus = 0.25 if not same_clip else 0.0
        corr_div = max(0.0, min(1.0, 1.0 - max(0.0, corr)))
        geom_div = max(0.0, 1.0 - iou)
        pair_div = min(1.0, 0.45 * corr_div + 0.35 * geom_div + clip_bonus + (0.15 if time_gap >= min_temp_sep_ms else 0.0))
        best_diversity = min(best_diversity, pair_div)

    return True, round(best_diversity, 4), None


def select_diverse_classification_observations(
    *,
    asset: PhysicalPoleAsset,
    classification_view: SelectedView,
    cls_cfg: dict[str, Any],
    enh_cfg: dict[str, Any] | None = None,
    frame_cache: BoundedFrameCache | None = None,
) -> dict[str, Any]:
    """
    Collect bounded diverse eligible full-pole observations strictly belonging to `asset`.

    Never loads top-view-only observations as full-pole classification inputs when tall
    observations exist, never duplicates original + enhanced variants of the same observation
    as independent votes, and never alters canonical `full_view.jpg`.
    """
    cache = frame_cache if frame_cache is not None else BoundedFrameCache(max_entries=16)
    max_obs = int(cls_cfg["max_observations"])
    min_quality = float(cls_cfg["min_observation_quality"])

    selected: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    # 1. Anchor primary selected full-pole observation cleanly
    primary_path = classification_view.image_path
    primary_bgr = None
    if primary_path:
        import os

        if os.path.isfile(primary_path):
            primary_bgr = cv2.imread(primary_path)

    primary_obs = next(
        (
            o
            for o in asset.observations
            if o.frame_index == classification_view.frame_index
            and str(o.source_video) == str(classification_view.source_video)
        ),
        None,
    )
    if primary_obs is None and asset.observations:
        primary_obs = asset.observations[0]

    if primary_bgr is not None and primary_bgr.size > 0 and primary_obs is not None:
        q_assess = assess_image_degradation(primary_bgr)
        # Prefer quality score from Phase 6 / Phase 5A metrics cleanly
        q_score = float(q_assess.get("overall_quality_score") or classification_view.suitability_score or 0.5)
        cls_ev = classification_view.evidence if isinstance(classification_view.evidence, dict) else {}
        is_fallback = bool(cls_ev.get("is_fallback", False))
        weight = max(0.05, q_score * (0.45 if is_fallback else 1.0))

        selected.append(
            {
                "role": "primary",
                "observation": primary_obs,
                "frame_index": classification_view.frame_index,
                "source_frame_index": classification_view.source_frame_index,
                "source_video": classification_view.source_video,
                "source_clip_index": primary_obs.source_clip_index,
                "playback_timestamp": classification_view.playback_timestamp,
                "original_recording_timestamp": (
                    primary_obs.telemetry.get("original_recording_timestamp")
                    if isinstance(primary_obs.telemetry, dict)
                    else None
                ),
                "image_path": primary_path,
                "original_bgr": primary_bgr,
                "classifier_input_bgr": primary_bgr,
                "image_variant": (
                    "enhanced"
                    if (enh_cfg and enh_cfg.get("classification_input_policy") == "enhanced_if_accepted" and "enhanced_view.jpg" in str(primary_path or ""))
                    else "original"
                ),
                "quality_score": round(q_score, 4),
                "diversity_score": 1.0,
                "is_fallback": is_fallback,
                "degradation_categories": q_assess.get("categories") or [],
                "raw_weight": weight,
                "selection_reason": "primary_full_view_selection",
            }
        )
    else:
        rejected.append(
            {
                "frame_index": classification_view.frame_index,
                "source_video": classification_view.source_video,
                "reason": "primary_classification_image_unavailable",
            }
        )

    if max_obs <= 1 or not cls_cfg["multi_observation_enabled"] or not selected:
        return {
            "selected": selected,
            "rejected": rejected,
            "total_candidates_checked": len(selected) + len(rejected),
        }

    # 2. Rank candidate observations within THIS physical asset cleanly
    seen_keys = {(str(s["source_video"]), int(s["frame_index"])) for s in selected}
    candidates_sorted = sorted(
        asset.observations,
        key=lambda o: (
            round((float(o.bounding_box[3]) - float(o.bounding_box[1])) / max(1.0, float(o.bounding_box[2]) - float(o.bounding_box[0])), 2),
            float(o.sharpness_score or 0.0),
            float(o.detection_confidence),
        ),
        reverse=True,
    )

    for obs in candidates_sorted:
        if len(selected) >= max_obs:
            break
        k = (str(obs.source_video), int(obs.frame_index))
        if k in seen_keys:
            continue
        seen_keys.add(k)

        # Reject unrelated asset ownership if recorded
        obs_tel = obs.telemetry if isinstance(obs.telemetry, dict) else {}
        if asset.session_id and obs.session_id and str(obs.session_id) != str(asset.session_id):
            rejected.append({"frame_index": obs.frame_index, "source_video": obs.source_video, "reason": "unrelated_session_rejected"})
            continue

        x1, y1, x2, y2 = [float(v) for v in obs.bounding_box]
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        aspect = (bh / bw) if bw > 1e-6 else 0.0
        if aspect < 1.15 and bh < max(1.0, float(obs.image_height)) * 0.32:
            rejected.append({"frame_index": obs.frame_index, "source_video": obs.source_video, "reason": "top_view_only_excluded"})
            continue
        if bool(obs_tel.get("truncated_at_tile_edge", False)):
            rejected.append({"frame_index": obs.frame_index, "source_video": obs.source_video, "reason": "tile_edge_fragment_rejected"})
            continue

        crop_bgr, src_kind = load_unannotated_observation_crop(obs, frame_cache=cache)
        if crop_bgr is None or crop_bgr.size == 0:
            rejected.append({"frame_index": obs.frame_index, "source_video": obs.source_video, "reason": f"missing_or_invalid_crop:{src_kind}"})
            continue

        q_assess = assess_image_degradation(crop_bgr, enh_cfg)
        q_score = float(q_assess.get("overall_quality_score") or 0.0)
        q_cats = set(q_assess.get("categories") or [])
        if (not q_assess.get("is_valid")) or q_score < min_quality or "severe_blur" in q_cats:
            rejected.append(
                {
                    "frame_index": obs.frame_index,
                    "source_video": obs.source_video,
                    "quality_score": q_score,
                    "reason": "below_min_quality_or_severe_blur",
                }
            )
            continue

        is_div, div_score, rej_reason = _is_diverse_against_selected(
            obs,
            crop_bgr,
            selected,
            min_frame_sep=int(cls_cfg["min_frame_separation"]),
            min_temp_sep_ms=float(cls_cfg["min_temporal_separation_ms"]),
            max_corr=float(cls_cfg["similarity_max_corr"]),
        )
        if not is_div:
            rejected.append(
                {
                    "frame_index": obs.frame_index,
                    "source_video": obs.source_video,
                    "quality_score": q_score,
                    "reason": rej_reason,
                }
            )
            continue

        # Optional per-observation enhancement ONLY if Phase 6 policy is enhanced_if_accepted
        cls_input_bgr = crop_bgr
        img_variant = "original"
        if (
            enh_cfg
            and enh_cfg.get("enabled")
            and enh_cfg.get("classification_input_policy") == "enhanced_if_accepted"
            and "good_quality" not in q_cats
        ):
            from backend.app.engines.enhancement.adaptive_enhancer import (
                apply_enhancement_sequence,
                plan_enhancement_operations,
            )
            from backend.app.engines.enhancement.enhancement_validator import validate_enhanced_candidate

            plan = plan_enhancement_operations(q_assess, enh_cfg)
            if plan.get("operations"):
                cand_enh, ops = apply_enhancement_sequence(crop_bgr, plan["operations"])
                val = validate_enhanced_candidate(crop_bgr, cand_enh, q_assess, ops, enh_cfg)
                if val.get("accepted"):
                    cls_input_bgr = cand_enh
                    img_variant = "enhanced"
                    q_score = float((val.get("enhanced_assessment") or {}).get("overall_quality_score") or q_score)

        weight = max(0.05, q_score * (0.70 + 0.30 * div_score))
        selected.append(
            {
                "role": "alternative",
                "observation": obs,
                "frame_index": obs.frame_index,
                "source_frame_index": obs.source_frame_index,
                "source_video": obs.source_video,
                "source_clip_index": obs.source_clip_index,
                "playback_timestamp": obs.playback_timestamp,
                "original_recording_timestamp": obs_tel.get("original_recording_timestamp"),
                "image_path": obs.crop_path,
                "original_bgr": crop_bgr,
                "classifier_input_bgr": cls_input_bgr,
                "image_variant": img_variant,
                "quality_score": round(q_score, 4),
                "diversity_score": div_score,
                "is_fallback": False,
                "degradation_categories": sorted(q_cats),
                "raw_weight": weight,
                "selection_reason": "diverse_eligible_full_pole_observation",
            }
        )

    return {
        "selected": selected,
        "rejected": rejected,
        "total_candidates_checked": len(selected) + len(rejected),
    }
