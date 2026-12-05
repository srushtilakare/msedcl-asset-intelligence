"""Independent top-view (geolocation) and classification-view observation selectors."""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2

from backend.app.core.config import settings
from backend.app.engines.detection.pole_detector import compute_laplacian_sharpness, crop_pole_region
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.full_view_selector import (
    BoundedFrameCache,
    load_unannotated_observation_crop,
    load_unannotated_source_frame,
    select_best_full_pole_observation,
)
from backend.app.engines.tracking.top_view_selector import select_best_top_view_observation
from backend.app.engines.tracking.tracker import TrackObservation


@dataclass
class SelectedView:
    """Selected observation and scoring evidence for top-view or classification-view."""

    view_type: str  # top_view | classification_view
    frame_index: int
    source_frame_index: int
    timestamp_ms: float
    playback_timestamp: str
    source_video: str
    bounding_box: list[float]
    detection_confidence: float
    suitability_score: float
    selection_method: str
    image_path: str | None
    evidence: dict = field(default_factory=dict)
    requires_review: bool = False
    review_reason: str | None = None
    is_valid_top_view: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def _border_clearance_score(obs: TrackObservation) -> float:
    x1, y1, x2, y2 = obs.bounding_box
    w = max(1.0, float(obs.image_width))
    h = max(1.0, float(obs.image_height))
    margins = [x1 / w, y1 / h, (w - x2) / w, (h - y2) / h]
    min_margin = min(margins)
    if min_margin <= 0.005:
        return 0.25  # Likely edge-clipped/partially out of frame
    return min(1.0, 0.5 + min_margin * 5.0)


def _center_proximity_score(obs: TrackObservation) -> float:
    x1, y1, x2, y2 = obs.bounding_box
    cx = 0.5 * (x1 + x2) / max(1.0, float(obs.image_width))
    cy = 0.5 * (y1 + y2) / max(1.0, float(obs.image_height))
    dist = math.hypot(cx - 0.5, cy - 0.5)  # max ~0.707
    return max(0.0, 1.0 - (dist / 0.7071))


def _gimbal_nadir_score(obs: TrackObservation) -> tuple[float | None, str]:
    orient = obs.telemetry.get("camera_orientation")
    if isinstance(orient, dict):
        pitch = orient.get("gimbal_pitch")
        if pitch is not None:
            # DJI nadir gimbal pitch is typically -90 deg
            diff = abs(abs(float(pitch)) - 90.0)
            score = max(0.0, 1.0 - diff / 90.0)
            return score, "gimbal_metadata_guided"
    return None, "visual_geometry_heuristic"


def select_best_top_view_with_report(
    asset: PhysicalPoleAsset,
    *,
    config: dict | None = None,
    min_suitability_score: float | None = None,
    center_weight: float | None = None,
    frame_cache: BoundedFrameCache | None = None,
    require_synchronized_telemetry: bool = False,
    require_source_image: bool = False,
) -> tuple[SelectedView, TrackObservation, dict]:
    """
    Identify the best top-view observation using Phase 5B multi-factor viewpoint,
    original-frame alignment, telemetry reliability, and image quality assessment.
    """
    outcome = select_best_top_view_observation(
        asset,
        config=config,
        min_suitability_score=min_suitability_score,
        center_weight=center_weight,
        frame_cache=frame_cache,
        require_synchronized_telemetry=require_synchronized_telemetry,
        require_source_image=require_source_image,
    )
    best_obs = outcome["selected_observation"]
    assessment = outcome["selected_assessment"]
    is_valid_top = bool(outcome["is_valid_top_view"])
    align = assessment.alignment_assessment
    geom = assessment.viewpoint_geometry
    orient = assessment.orientation_assessment
    tel = assessment.telemetry_reliability

    evidence = {
        "center_proximity": align.get("alignment_score"),
        "compactness_heuristic": geom.get("bbox_compactness_heuristic"),
        "aspect_ratio_hw": geom.get("aspect_ratio_hw"),
        "frame_area_ratio": geom.get("frame_area_ratio"),
        "border_clearance": align.get("border_clearance_score"),
        "sharpness_norm": assessment.factor_scores.get("sharpness"),
        "detection_confidence": round(float(best_obs.detection_confidence), 4),
        "gimbal_nadir_score": orient.get("gimbal_nadir_score"),
        "is_heuristic_only": not bool(orient.get("camera_orientation_available")),
        "valid_top_view": is_valid_top,
        # Phase 5B structured evidence fields
        "viewpoint_evidence_level": outcome["viewpoint_evidence_level"],
        "selection_status": outcome["selection_status"],
        "selection_reason": outcome["selection_reason"],
        "is_fallback": outcome["is_fallback"],
        "requires_top_view_review": outcome["requires_top_view_review"],
        "quality_score": outcome["quality_score"],
        "factor_scores": {k: round(float(v), 4) for k, v in assessment.factor_scores.items()},
        "orientation_assessment": dict(orient),
        "alignment_assessment": dict(align),
        "viewpoint_geometry": dict(geom),
        "image_quality_metrics": dict(assessment.image_quality_metrics),
        "telemetry_reliability": dict(tel),
        "available_evidence": list(assessment.available_evidence),
        "missing_evidence": list(assessment.missing_evidence),
        "hard_rejection_reasons": list(assessment.hard_rejection_reasons),
        "soft_warning_reasons": list(assessment.soft_warning_reasons),
        "total_candidates_evaluated": outcome["total_candidates_evaluated"],
        "eligible_candidates_count": outcome["eligible_candidates_count"],
        "rejection_reason_counts": dict(outcome["rejection_reason_counts"]),
        "alternative_candidates": list(outcome["alternative_candidates"]),
        "selected_provenance": dict(assessment.provenance),
        "config_used": dict(outcome["config_used"]),
    }

    view = SelectedView(
        view_type="top_view",
        frame_index=best_obs.frame_index,
        source_frame_index=best_obs.source_frame_index,
        timestamp_ms=best_obs.timestamp_ms,
        playback_timestamp=best_obs.playback_timestamp,
        source_video=best_obs.source_video,
        bounding_box=list(best_obs.bounding_box),
        detection_confidence=best_obs.detection_confidence,
        suitability_score=outcome["quality_score"],
        selection_method=outcome["selection_method"],
        image_path=best_obs.crop_path if is_valid_top else None,
        evidence=evidence,
        requires_review=bool(outcome["requires_top_view_review"]),
        review_reason=outcome["review_reason"],
        is_valid_top_view=is_valid_top,
    )
    return view, best_obs, outcome


def select_best_top_view(
    asset: PhysicalPoleAsset,
    min_suitability_score: float | None = None,
    center_weight: float | None = None,
    *,
    config: dict | None = None,
    frame_cache: BoundedFrameCache | None = None,
    require_synchronized_telemetry: bool = False,
    require_source_image: bool = False,
) -> tuple[SelectedView, TrackObservation]:
    """
    Select the best observation for pole-specific geographic coordinate estimation.

    Delegates to Phase 5B top-view selection and preserves backward-compatible
    `(SelectedView, TrackObservation)` return contract.
    """
    view, best_obs, _ = select_best_top_view_with_report(
        asset,
        config=config,
        min_suitability_score=min_suitability_score,
        center_weight=center_weight,
        frame_cache=frame_cache,
        require_synchronized_telemetry=require_synchronized_telemetry,
        require_source_image=require_source_image,
    )
    return view, best_obs


def select_best_classification_view_with_report(
    asset: PhysicalPoleAsset,
    *,
    config: dict | None = None,
    frame_cache: BoundedFrameCache | None = None,
) -> tuple[SelectedView, TrackObservation, dict]:
    """
    Select the best full-pole observation crop for classification and return
    (SelectedView, TrackObservation, full_view_selection_outcome).
    """
    outcome = select_best_full_pole_observation(
        asset,
        config=config,
        frame_cache=frame_cache,
    )
    best_obs = outcome["selected_observation"]
    assessment = outcome["selected_assessment"]

    evidence = {
        "quality_score": outcome["quality_score"],
        "selection_status": outcome["selection_status"],
        "is_fallback": outcome["is_fallback"],
        "requires_full_view_review": outcome["requires_full_view_review"],
        "measurement_mode": assessment.measurement_mode,
        "image_source_kind": assessment.image_source_kind,
        "factor_scores": {k: round(float(v), 4) for k, v in assessment.factor_scores.items()},
        "measured_metrics": dict(assessment.measured_metrics),
        "heuristics": dict(assessment.heuristics),
        "hard_rejection_reasons": list(assessment.hard_rejection_reasons),
        "soft_warning_reasons": list(assessment.soft_warning_reasons),
        "total_candidates_evaluated": outcome["total_candidates_evaluated"],
        "eligible_candidates_count": outcome["eligible_candidates_count"],
        "rejection_reason_counts": dict(outcome["rejection_reason_counts"]),
        "alternative_candidates": list(outcome["alternative_candidates"]),
        "selected_provenance": dict(assessment.provenance),
        "config_used": dict(outcome["config_used"]),
    }

    view = SelectedView(
        view_type="classification_view",
        frame_index=best_obs.frame_index,
        source_frame_index=best_obs.source_frame_index,
        timestamp_ms=best_obs.timestamp_ms,
        playback_timestamp=best_obs.playback_timestamp,
        source_video=best_obs.source_video,
        bounding_box=list(best_obs.bounding_box),
        detection_confidence=best_obs.detection_confidence,
        suitability_score=outcome["quality_score"],
        selection_method="full_pole_quality_assessment",
        image_path=best_obs.crop_path,
        evidence=evidence,
        requires_review=bool(outcome["requires_full_view_review"]),
        review_reason=outcome["review_reason"],
    )
    return view, best_obs, outcome


def select_best_classification_view(
    asset: PhysicalPoleAsset,
    *,
    config: dict | None = None,
    frame_cache: BoundedFrameCache | None = None,
) -> tuple[SelectedView, TrackObservation]:
    """
    Select the best observation crop for electrical pole classification.

    Delegates to Phase 5A multi-factor full-pole quality assessment and preserves
    the `(SelectedView, TrackObservation)` return contract.
    """
    view, best_obs, _ = select_best_classification_view_with_report(
        asset,
        config=config,
        frame_cache=frame_cache,
    )
    return view, best_obs


def select_best_material_view(
    asset: PhysicalPoleAsset,
) -> tuple[SelectedView, TrackObservation]:
    """Select an unoccluded, high-resolution observation exposing the pole body for material inspection."""
    sharpness_vals = [o.sharpness_score or 0.0 for o in asset.observations]
    max_sharp = max(max(sharpness_vals) if sharpness_vals else 1.0, 1.0)
    areas = [
        max(1.0, (o.bounding_box[2] - o.bounding_box[0]) * (o.bounding_box[3] - o.bounding_box[1]))
        for o in asset.observations
    ]
    max_area = max(areas) if areas else 1.0

    best_obs = asset.observations[0]
    best_score = -1.0
    best_evidence: dict = {}

    for obs, area in zip(asset.observations, areas):
        x1, y1, x2, y2 = obs.bounding_box
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        aspect = bh / bw
        body_visibility = min(1.0, aspect / 1.8) if aspect >= 0.8 else 0.5 * aspect
        clearance = _border_clearance_score(obs)
        res_score = min(1.0, area / max_area)
        sharp_norm = min(1.0, (obs.sharpness_score or 0.0) / max_sharp)
        conf = obs.detection_confidence

        total = (
            0.30 * sharp_norm
            + 0.25 * res_score
            + 0.20 * clearance
            + 0.15 * body_visibility
            + 0.10 * conf
        )
        if total > best_score:
            best_score = total
            best_obs = obs
            best_evidence = {
                "sharpness_norm": round(sharp_norm, 4),
                "resolution_norm": round(res_score, 4),
                "border_clearance": round(clearance, 4),
                "body_visibility_aspect": round(body_visibility, 4),
                "detection_confidence": round(conf, 4),
                "crop_area_px": round(area, 1),
            }

    requires_review = best_score < 0.35
    review_reason = (
        f"Material-view body clarity score {best_score:.3f} is low."
        if requires_review
        else None
    )
    view = SelectedView(
        view_type="material_view",
        frame_index=best_obs.frame_index,
        source_frame_index=best_obs.source_frame_index,
        timestamp_ms=best_obs.timestamp_ms,
        playback_timestamp=best_obs.playback_timestamp,
        source_video=best_obs.source_video,
        bounding_box=list(best_obs.bounding_box),
        detection_confidence=best_obs.detection_confidence,
        suitability_score=round(best_score, 4),
        selection_method="pole_body_clarity_scorer",
        image_path=best_obs.crop_path,
        evidence=best_evidence,
        requires_review=requires_review,
        review_reason=review_reason,
    )
    return view, best_obs


def _load_source_frame(obs: TrackObservation, frame_cache: BoundedFrameCache | None = None):
    frame, _ = load_unannotated_source_frame(obs, frame_cache=frame_cache)
    return frame


def _materialize_crop(
    obs: TrackObservation,
    dest_path: Path,
    pad_ratio: float = 0.05,
    frame_cache: BoundedFrameCache | None = None,
) -> str | None:
    """Save or regenerate a validated, unannotated original-resolution crop to dest_path."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    crop, _ = load_unannotated_observation_crop(
        obs,
        crop_padding=pad_ratio,
        frame_cache=frame_cache,
    )
    if crop is not None and crop.size > 0 and crop.shape[0] >= 2 and crop.shape[1] >= 2:
        if obs.sharpness_score is None:
            obs.sharpness_score = compute_laplacian_sharpness(crop)
        if cv2.imwrite(str(dest_path), crop) and dest_path.stat().st_size > 0:
            return str(dest_path)
    return None


def _materialize_annotated_frame(
    asset: PhysicalPoleAsset,
    obs: TrackObservation,
    dest_path: Path,
) -> str | None:
    """Save an annotated full-resolution evidence frame for visual audit (never fed to classifiers)."""
    frame = _load_source_frame(obs)
    if frame is None:
        return None
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    annotated = frame.copy()
    x1, y1, x2, y2 = [int(round(v)) for v in obs.bounding_box]
    h, w = annotated.shape[:2]
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(x1 + 1, min(w, x2))
    y2 = max(y1 + 1, min(h, y2))
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (34, 197, 94), 3)
    label = f"{asset.asset_id} conf={obs.detection_confidence:.2f}"
    text_y = max(28, y1 - 10)
    cv2.rectangle(annotated, (x1, text_y - 24), (min(w, x1 + 320), text_y + 6), (15, 23, 42), -1)
    cv2.putText(annotated, label, (x1 + 6, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if cv2.imwrite(str(dest_path), annotated) and dest_path.stat().st_size > 0:
        return str(dest_path)
    return None


def materialize_asset_views(
    asset: PhysicalPoleAsset,
    top_view: SelectedView,
    top_obs: TrackObservation,
    cls_view: SelectedView,
    cls_obs: TrackObservation,
    assets_root: Path,
    material_view: SelectedView | None = None,
    material_obs: TrackObservation | None = None,
    crop_padding: float = 0.05,
    frame_cache: BoundedFrameCache | None = None,
) -> dict:
    """Save canonical full_view.jpg, synced classification_view.jpg, top_view.jpg, material_view.jpg, annotated_frame.jpg, and evidence.json."""
    asset_dir = assets_root / asset.asset_id
    asset_dir.mkdir(parents=True, exist_ok=True)
    cache = frame_cache if frame_cache is not None else BoundedFrameCache(max_entries=8)

    top_path = (
        _materialize_crop(top_obs, asset_dir / "top_view.jpg", pad_ratio=crop_padding, frame_cache=cache)
        if getattr(top_view, "is_valid_top_view", True)
        else None
    )

    # Materialize one canonical unannotated full-pole crop without duplicate video decode/re-encode
    full_dest = asset_dir / "full_view.jpg"
    cls_dest = asset_dir / "classification_view.jpg"
    full_path = _materialize_crop(cls_obs, full_dest, pad_ratio=crop_padding, frame_cache=cache)
    if full_path is not None:
        shutil.copyfile(full_path, cls_dest)
        cls_path = str(cls_dest)
    else:
        cls_path = None

    mat_obs = material_obs or cls_obs
    if mat_obs is cls_obs and full_path is not None:
        mat_dest = asset_dir / "material_view.jpg"
        shutil.copyfile(full_path, mat_dest)
        mat_path = str(mat_dest)
    else:
        mat_path = _materialize_crop(mat_obs, asset_dir / "material_view.jpg", pad_ratio=crop_padding, frame_cache=cache)

    ann_path = _materialize_annotated_frame(asset, cls_obs, asset_dir / "annotated_frame.jpg")

    top_view.image_path = top_path
    cls_view.image_path = cls_path
    if material_view is not None:
        material_view.image_path = mat_path

    cls_ev = cls_view.evidence if isinstance(cls_view.evidence, dict) else {}
    top_ev = top_view.evidence if isinstance(top_view.evidence, dict) else {}
    evidence_payload = {
        "asset": asset.to_dict(),
        "top_view": top_view.to_dict(),
        "classification_view": cls_view.to_dict(),
        "material_view": material_view.to_dict() if material_view is not None else None,
        "full_view_selection": {
            "quality_score": cls_view.suitability_score,
            "selection_status": cls_ev.get("selection_status"),
            "is_fallback": cls_ev.get("is_fallback", False),
            "requires_full_view_review": cls_ev.get("requires_full_view_review", cls_view.requires_review),
            "review_reason": cls_view.review_reason,
            "crop_padding": crop_padding,
            "alternative_candidates": cls_ev.get("alternative_candidates", []),
            "provenance": cls_ev.get("selected_provenance"),
        },
        "top_view_selection": {
            "quality_score": top_view.suitability_score,
            "selection_status": top_ev.get("selection_status"),
            "selection_method": top_view.selection_method,
            "viewpoint_evidence_level": top_ev.get("viewpoint_evidence_level"),
            "is_valid_top_view": getattr(top_view, "is_valid_top_view", True),
            "is_fallback": top_ev.get("is_fallback", False),
            "requires_top_view_review": top_ev.get("requires_top_view_review", top_view.requires_review),
            "selection_reason": top_ev.get("selection_reason"),
            "review_reason": top_view.review_reason,
            "available_evidence": top_ev.get("available_evidence", []),
            "missing_evidence": top_ev.get("missing_evidence", []),
            "alternative_candidates": top_ev.get("alternative_candidates", []),
            "provenance": top_ev.get("selected_provenance"),
        },
        "artifact_paths": {
            "full_view": full_path,
            "top_view": top_path,
            "classification_view": cls_path,
            "material_view": mat_path,
            "annotated_frame": ann_path,
        },
    }
    evidence_file = asset_dir / "evidence.json"
    evidence_file.write_text(json.dumps(evidence_payload, indent=2), encoding="utf-8")
    return evidence_payload
