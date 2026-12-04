"""Independent top-view (geolocation) and classification-view observation selectors."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2

from backend.app.core.config import settings
from backend.app.engines.detection.pole_detector import compute_laplacian_sharpness, crop_pole_region
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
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


def select_best_top_view(
    asset: PhysicalPoleAsset,
    min_suitability_score: float | None = None,
    center_weight: float | None = None,
) -> tuple[SelectedView, TrackObservation]:
    """
    Select the best observation for pole-specific geographic coordinate estimation.

    Uses gimbal orientation metadata if genuinely present; otherwise applies explicit
    visual heuristics (overhead compactness, frame-center alignment, sharpness,
    border clearance, detection confidence) without claiming exact nadir proof.
    """
    min_score = (
        min_suitability_score
        if min_suitability_score is not None
        else settings.top_view_min_suitability_score
    )
    c_weight = (
        center_weight if center_weight is not None else settings.top_view_center_weight
    )

    sharpness_vals = [o.sharpness_score or 0.0 for o in asset.observations]
    max_sharp = max(sharpness_vals) if sharpness_vals else 1.0
    max_sharp = max(max_sharp, 1.0)

    best_obs = asset.observations[0]
    best_score = -1.0
    best_method = "visual_geometry_heuristic"
    best_evidence: dict = {}
    best_is_valid_top = False

    for obs in asset.observations:
        x1, y1, x2, y2 = obs.bounding_box
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        aspect = bh / bw
        frame_area = max(1.0, float(obs.image_width) * float(obs.image_height))
        area_ratio = (bw * bh) / frame_area
        # Overhead top views tend to be compact rather than tall oblique front views or huge multi-structure boxes
        compactness = 1.0 / (1.0 + max(0.0, aspect - 1.5) * 0.35)
        center_score = _center_proximity_score(obs)
        clearance = _border_clearance_score(obs)
        sharp_norm = min(1.0, (obs.sharpness_score or 0.0) / max_sharp)
        conf = obs.detection_confidence

        gimbal_score, method = _gimbal_nadir_score(obs)
        if gimbal_score is not None:
            total = (
                0.35 * gimbal_score
                + c_weight * center_score
                + 0.15 * conf
                + 0.10 * clearance
                + 0.05 * sharp_norm
            )
            obs_valid_top = (
                gimbal_score >= 0.65 and clearance >= 0.40 and area_ratio <= 0.45 and total >= min_score
            )
        else:
            # Explicit visual heuristic (never claimed as exact nadir proof)
            total = (
                c_weight * center_score
                + 0.25 * compactness
                + 0.20 * conf
                + 0.10 * clearance
                + 0.10 * sharp_norm
            )
            obs_valid_top = (
                aspect <= 1.65
                and center_score >= 0.45
                and clearance >= 0.40
                and area_ratio <= 0.35
                and total >= min_score
            )

        if not obs_valid_top:
            # Penalize non-overhead/oblique/edge-clipped candidates so they cannot
            # outrank valid top views or report high top-view suitability.
            penalty_scale = min(0.45, max(0.05, min_score * 0.95))
            total = total * penalty_scale

        if (obs_valid_top, total) > (best_is_valid_top, best_score):
            best_score = total
            best_obs = obs
            best_method = method
            best_is_valid_top = obs_valid_top
            best_evidence = {
                "center_proximity": round(center_score, 4),
                "compactness_heuristic": round(compactness, 4),
                "aspect_ratio_hw": round(aspect, 3),
                "frame_area_ratio": round(area_ratio, 4),
                "border_clearance": round(clearance, 4),
                "sharpness_norm": round(sharp_norm, 4),
                "detection_confidence": round(conf, 4),
                "gimbal_nadir_score": round(gimbal_score, 4) if gimbal_score is not None else None,
                "is_heuristic_only": gimbal_score is None,
                "valid_top_view": obs_valid_top,
            }

    requires_review = (best_score < min_score) or (not best_is_valid_top)
    if best_score < min_score:
        review_reason = (
            f"Top-view suitability score {best_score:.3f} below threshold {min_score:.3f}; "
            "no valid top-view observation available."
        )
    elif not best_is_valid_top:
        review_reason = (
            "No valid overhead top-view observation identified "
            f"(aspect={best_evidence.get('aspect_ratio_hw')}, area_ratio={best_evidence.get('frame_area_ratio')}); "
            "front/oblique view preserved only for context."
        )
    else:
        review_reason = None

    view = SelectedView(
        view_type="top_view",
        frame_index=best_obs.frame_index,
        source_frame_index=best_obs.source_frame_index,
        timestamp_ms=best_obs.timestamp_ms,
        playback_timestamp=best_obs.playback_timestamp,
        source_video=best_obs.source_video,
        bounding_box=list(best_obs.bounding_box),
        detection_confidence=best_obs.detection_confidence,
        suitability_score=round(best_score, 4),
        selection_method=best_method,
        image_path=best_obs.crop_path if best_is_valid_top else None,
        evidence=best_evidence,
        requires_review=requires_review,
        review_reason=review_reason,
        is_valid_top_view=best_is_valid_top,
    )
    return view, best_obs


def select_best_classification_view(
    asset: PhysicalPoleAsset,
) -> tuple[SelectedView, TrackObservation]:
    """
    Select the best observation crop for electrical pole classification.

    Prioritizes full pole visibility (including crossarms/insulators), crop
    resolution, sharpness, non-occlusion (border clearance), and detection confidence.
    """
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
        # Complete pole + crossarm view typically has vertical structure (aspect >= 1.2)
        structure_score = min(1.0, aspect / 2.0) if aspect >= 1.0 else 0.5 * aspect
        clearance = _border_clearance_score(obs)
        res_score = min(1.0, area / max_area)
        sharp_norm = min(1.0, (obs.sharpness_score or 0.0) / max_sharp)
        conf = obs.detection_confidence

        total = (
            0.30 * conf
            + 0.25 * clearance
            + 0.20 * sharp_norm
            + 0.15 * res_score
            + 0.10 * structure_score
        )
        if total > best_score:
            best_score = total
            best_obs = obs
            best_evidence = {
                "detection_confidence": round(conf, 4),
                "border_clearance": round(clearance, 4),
                "sharpness_norm": round(sharp_norm, 4),
                "resolution_norm": round(res_score, 4),
                "structure_aspect_score": round(structure_score, 4),
                "crop_area_px": round(area, 1),
            }

    requires_review = best_score < 0.40
    review_reason = (
        f"Classification-view quality score {best_score:.3f} is low."
        if requires_review
        else None
    )

    view = SelectedView(
        view_type="classification_view",
        frame_index=best_obs.frame_index,
        source_frame_index=best_obs.source_frame_index,
        timestamp_ms=best_obs.timestamp_ms,
        playback_timestamp=best_obs.playback_timestamp,
        source_video=best_obs.source_video,
        bounding_box=list(best_obs.bounding_box),
        detection_confidence=best_obs.detection_confidence,
        suitability_score=round(best_score, 4),
        selection_method="full_structure_quality_scorer",
        image_path=best_obs.crop_path,
        evidence=best_evidence,
        requires_review=requires_review,
        review_reason=review_reason,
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


def _load_source_frame(obs: TrackObservation):
    if obs.evidence_frame_path and Path(obs.evidence_frame_path).exists():
        frame = cv2.imread(obs.evidence_frame_path)
        if frame is not None and frame.size > 0:
            return frame
    if Path(obs.source_video).exists():
        cap = cv2.VideoCapture(obs.source_video)
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, obs.source_frame_index)
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                return frame
        finally:
            cap.release()
    return None


def _materialize_crop(obs: TrackObservation, dest_path: Path, pad_ratio: float = 0.05) -> str | None:
    """Save or regenerate a validated, unannotated original-resolution crop to dest_path."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if obs.crop_path and Path(obs.crop_path).exists():
        img = cv2.imread(obs.crop_path)
        if img is not None and img.size > 0 and img.shape[0] >= 2 and img.shape[1] >= 2:
            if cv2.imwrite(str(dest_path), img) and dest_path.stat().st_size > 0:
                return str(dest_path)

    frame = _load_source_frame(obs)
    if frame is not None:
        crop = crop_pole_region(frame, obs.bounding_box, pad_ratio=pad_ratio)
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
) -> dict:
    """Save full_view.jpg, top_view.jpg, classification_view.jpg, material_view.jpg, annotated_frame.jpg, and evidence.json."""
    asset_dir = assets_root / asset.asset_id
    asset_dir.mkdir(parents=True, exist_ok=True)

    top_path = (
        _materialize_crop(top_obs, asset_dir / "top_view.jpg", pad_ratio=crop_padding)
        if getattr(top_view, "is_valid_top_view", True)
        else None
    )
    cls_path = _materialize_crop(cls_obs, asset_dir / "classification_view.jpg", pad_ratio=crop_padding)
    full_path = _materialize_crop(cls_obs, asset_dir / "full_view.jpg", pad_ratio=crop_padding)
    mat_obs = material_obs or cls_obs
    mat_path = _materialize_crop(mat_obs, asset_dir / "material_view.jpg", pad_ratio=crop_padding)
    ann_path = _materialize_annotated_frame(asset, cls_obs, asset_dir / "annotated_frame.jpg")

    top_view.image_path = top_path
    cls_view.image_path = cls_path
    if material_view is not None:
        material_view.image_path = mat_path

    evidence_payload = {
        "asset": asset.to_dict(),
        "top_view": top_view.to_dict(),
        "classification_view": cls_view.to_dict(),
        "material_view": material_view.to_dict() if material_view is not None else None,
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
