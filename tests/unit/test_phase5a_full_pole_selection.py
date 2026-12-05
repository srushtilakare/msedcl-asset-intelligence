"""Phase 5A tests: full-pole observation selection, quality scoring, crop materialization, and reporting."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from backend.app.engines.classification.pole_classifier import (
    ClassificationPrediction,
    classify_physical_pole,
)
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.full_view_selector import (
    BoundedFrameCache,
    assess_crop_image_metrics,
    build_full_view_selection_report,
    resolve_full_view_selection_config,
    save_full_view_selection_artifacts,
    select_best_full_pole_observation,
)
from backend.app.engines.tracking.tracker import TrackObservation
from backend.app.engines.tracking.view_selector import (
    materialize_asset_views,
    select_best_classification_view,
    select_best_classification_view_with_report,
    select_best_top_view,
)


def _draw_synthetic_pole_patch(
    width: int = 160,
    height: int = 400,
    *,
    blur_ksize: int = 0,
    mean_shift: float = 0.0,
    salt_pepper_noise: bool = False,
) -> np.ndarray:
    """Create a realistic synthetic tall electrical pole BGR crop with crossarms & insulators."""
    img = np.full((height, width, 3), 135, dtype=np.uint8)
    # Sky / ground gradient for realistic contrast without clipping
    for y in range(height):
        val = int(165 - 55 * (y / max(1, height - 1)))
        img[y, :, :] = (val, val - 5, val - 10)

    # Vertical pole column
    cx = width // 2
    pole_hw = max(4, width // 14)
    cv2.rectangle(img, (cx - pole_hw, int(height * 0.08)), (cx + pole_hw, int(height * 0.94)), (70, 75, 80), -1)

    # Crossarms + insulator bells in upper 35%
    arm_y1 = int(height * 0.18)
    arm_y2 = int(height * 0.27)
    cv2.rectangle(img, (int(width * 0.15), arm_y1), (int(width * 0.85), arm_y1 + 8), (45, 45, 50), -1)
    cv2.rectangle(img, (int(width * 0.20), arm_y2), (int(width * 0.80), arm_y2 + 7), (45, 45, 50), -1)
    for ix in [int(width * 0.22), cx, int(width * 0.78)]:
        cv2.circle(img, (ix, arm_y1 - 4), max(3, width // 24), (210, 215, 220), -1)
        cv2.circle(img, (ix, arm_y1 - 4), max(3, width // 24), (40, 40, 45), 1)

    # Pole serial band / subtle concrete ribs
    for ry in range(int(height * 0.35), int(height * 0.85), max(12, height // 15)):
        cv2.line(img, (cx - pole_hw, ry), (cx + pole_hw, ry), (95, 100, 105), 1)

    if mean_shift != 0.0:
        shifted = np.clip(img.astype(np.float32) + mean_shift, 0, 255).astype(np.uint8)
        img = shifted

    if blur_ksize and blur_ksize >= 3:
        k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
        img = cv2.GaussianBlur(img, (k, k), sigmaX=k / 2.2)

    if salt_pepper_noise:
        rng = np.random.default_rng(42)
        mask = rng.random((height, width))
        img[mask < 0.06] = 0
        img[mask > 0.94] = 255

    return img


def _make_obs(
    frame_idx: int,
    bbox: list[float],
    *,
    conf: float = 0.92,
    crop_path: str | None = None,
    evidence_frame_path: str | None = None,
    source_video: str = "clip1.mp4",
    source_clip_index: int = 1,
    image_width: int = 1920,
    image_height: int = 1080,
    sharpness_score: float | None = None,
    telemetry: dict | None = None,
) -> TrackObservation:
    return TrackObservation(
        frame_index=frame_idx,
        source_frame_index=frame_idx,
        timestamp_ms=frame_idx * 100.0,
        playback_timestamp=f"00:00:{frame_idx * 0.1:06.3f}",
        bounding_box=bbox,
        detection_confidence=conf,
        detected_class="electrical_pole",
        source_video=source_video,
        source_clip_index=source_clip_index,
        image_width=image_width,
        image_height=image_height,
        sharpness_score=sharpness_score,
        crop_path=crop_path,
        evidence_frame_path=evidence_frame_path,
        telemetry=dict(telemetry or {"latitude": 19.83, "longitude": 75.86, "original_recording_timestamp": f"2026-01-01T10:00:{frame_idx:02d}"}),
    )


def _make_asset(asset_id: str, observations: list[TrackObservation], *, review_required: bool = False) -> PhysicalPoleAsset:
    return PhysicalPoleAsset(
        internal_asset_id=f"int_{asset_id}",
        asset_id=asset_id,
        supporting_track_ids=[1],
        observations=observations,
        association_status="ambiguous_requires_review" if review_required else "confident",
        session_id="sess_1",
        source_clip_indices=sorted({o.source_clip_index for o in observations}),
        review_required=review_required,
        review_reasons=["ambiguous_grouping"] if review_required else [],
    )


def test_config_weight_normalization_and_validation():
    cfg = resolve_full_view_selection_config(
        {
            "full_view_weight_sharpness": 2.0,
            "full_view_weight_resolution": 2.0,
            "full_view_weight_completeness": 2.0,
            "full_view_weight_exposure": 1.0,
            "full_view_weight_structure": 1.5,
            "full_view_weight_confidence": 1.5,
            "full_view_max_alternatives": 2,
        }
    )
    assert abs(sum(cfg["weights"].values()) - 1.0) < 1e-5
    assert cfg["max_alternatives"] == 2
    assert cfg["calibration_status"] == "experimental_initial_defaults"

    # Zero weights cleanly fall back to defaults
    cfg_zero = resolve_full_view_selection_config(
        {
            "full_view_weight_sharpness": 0.0,
            "full_view_weight_resolution": 0.0,
            "full_view_weight_completeness": 0.0,
            "full_view_weight_exposure": 0.0,
            "full_view_weight_structure": 0.0,
            "full_view_weight_confidence": 0.0,
        }
    )
    assert abs(sum(cfg_zero["weights"].values()) - 1.0) < 1e-5


def test_sharp_complete_crop_beats_blurry_tiny_dark_clipped_and_top_view(tmp_path: Path):
    sharp_crop = _draw_synthetic_pole_patch(160, 420)
    blur_crop = _draw_synthetic_pole_patch(160, 420, blur_ksize=23)
    tiny_crop = _draw_synthetic_pole_patch(18, 28)
    dark_crop = _draw_synthetic_pole_patch(150, 400, mean_shift=-118.0)
    tile_frag_crop = _draw_synthetic_pole_patch(150, 380)
    top_crop = _draw_synthetic_pole_patch(80, 80)

    paths = {}
    for name, img in [
        ("sharp", sharp_crop),
        ("blur", blur_crop),
        ("tiny", tiny_crop),
        ("dark", dark_crop),
        ("tile", tile_frag_crop),
        ("top", top_crop),
    ]:
        p = tmp_path / f"{name}.jpg"
        cv2.imwrite(str(p), img)
        paths[name] = str(p)

    obs_blur = _make_obs(1, [500, 100, 660, 520], conf=0.95, crop_path=paths["blur"])
    obs_tiny = _make_obs(2, [500, 100, 518, 128], conf=0.96, crop_path=paths["tiny"])
    obs_dark = _make_obs(3, [500, 100, 650, 500], conf=0.93, crop_path=paths["dark"])
    obs_clipped = _make_obs(4, [500, 0, 650, 420], conf=0.95, crop_path=paths["sharp"])  # top clipped y1=0
    obs_tile = _make_obs(
        5,
        [500, 100, 650, 480],
        conf=0.95,
        crop_path=paths["tile"],
        telemetry={"truncated_at_tile_edge": True, "detection_method": "rtdetr_tiled"},
    )
    obs_top = _make_obs(6, [920, 500, 1000, 580], conf=0.98, crop_path=paths["top"])
    obs_best = _make_obs(
        7,
        [500, 120, 660, 540],
        conf=0.91,
        crop_path=paths["sharp"],
        telemetry={
            "detection_method": "rtdetr_full",
            "inference_pass": "primary",
            "original_recording_timestamp": "2026-01-01T10:00:07",
        },
    )

    asset = _make_asset("POLE-0001", [obs_blur, obs_tiny, obs_dark, obs_clipped, obs_tile, obs_top, obs_best])
    outcome = select_best_full_pole_observation(asset)

    assert outcome["selected_observation"].frame_index == 7
    assert outcome["selection_status"] == "selected_eligible"
    assert outcome["requires_full_view_review"] is False
    assert outcome["is_fallback"] is False
    assert outcome["rejection_reason_counts"]["below_min_resolution"] >= 1
    assert outcome["rejection_reason_counts"]["internal_tile_edge_fragment"] >= 1
    assert outcome["rejection_reason_counts"]["likely_top_view_only"] >= 1
    assert len(outcome["alternative_candidates"]) == 3  # default max_alternatives


def test_noise_spike_guard_prevents_noisy_flat_crop_winning(tmp_path: Path):
    flat_noisy = np.full((320, 120, 3), 120, dtype=np.uint8)
    rng = np.random.default_rng(7)
    noise = rng.random((320, 120))
    flat_noisy[noise < 0.03] = 0
    flat_noisy[noise > 0.97] = 255

    metrics_noisy = assess_crop_image_metrics(flat_noisy)
    assert metrics_noisy["noise_spike_suspected"] is True
    assert metrics_noisy["effective_laplacian_variance"] < metrics_noisy["raw_laplacian_variance"]


def test_fallback_when_all_candidates_unsuitable_triggers_review(tmp_path: Path):
    # Only top-view compact crop and blurred crop exist
    blur_p = tmp_path / "blur.jpg"
    top_p = tmp_path / "top.jpg"
    cv2.imwrite(str(blur_p), _draw_synthetic_pole_patch(140, 360, blur_ksize=27))
    cv2.imwrite(str(top_p), _draw_synthetic_pole_patch(70, 70, blur_ksize=19))

    obs_blur = _make_obs(1, [400, 120, 540, 480], conf=0.80, crop_path=str(blur_p))
    obs_top = _make_obs(2, [900, 500, 970, 570], conf=0.88, crop_path=str(top_p))
    asset = _make_asset("POLE-0002", [obs_blur, obs_top])

    view, chosen, outcome = select_best_classification_view_with_report(asset)
    assert outcome["is_fallback"] is True
    assert outcome["selection_status"] == "fallback_selected_needs_review"
    assert outcome["requires_full_view_review"] is True
    assert view.requires_review is True
    assert view.review_reason is not None
    assert chosen.frame_index in {1, 2}


def test_source_video_extraction_preserves_aspect_ratio_and_ignores_annotated(tmp_path: Path):
    # Create synthetic tall video frame cleanly on disk
    vid_path = tmp_path / "survey_clip.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480))
    frame0 = np.full((480, 640, 3), 140, dtype=np.uint8)
    pole_patch = _draw_synthetic_pole_patch(120, 340)
    frame0[60:400, 260:380] = pole_patch
    writer.write(frame0)
    writer.release()

    # Fake annotated image that must NEVER be loaded even if set as crop_path
    ann_path = tmp_path / "annotated_frame.jpg"
    bad_ann = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.imwrite(str(ann_path), bad_ann)

    obs = _make_obs(
        0,
        [260, 60, 380, 400],
        conf=0.94,
        crop_path=str(ann_path),  # Guarded against!
        source_video=str(vid_path),
        image_width=640,
        image_height=480,
    )
    asset = _make_asset("POLE-0003", [obs])
    cache = BoundedFrameCache(max_entries=4)

    top_v, top_o = select_best_top_view(asset)
    cls_v, cls_o = select_best_classification_view(asset, frame_cache=cache)

    assert cls_v.evidence["image_source_kind"] == "source_video_frame"
    assert cls_v.evidence["measurement_mode"] == "image_and_metadata"

    assets_root = tmp_path / "assets"
    ev = materialize_asset_views(
        asset,
        top_v,
        top_o,
        cls_v,
        cls_o,
        assets_root,
        crop_padding=0.05,
        frame_cache=cache,
    )
    full_img = cv2.imread(ev["artifact_paths"]["full_view"])
    cls_img = cv2.imread(ev["artifact_paths"]["classification_view"])
    assert full_img is not None and cls_img is not None
    # Aspect ratio preserved (tall vertical pole, never squashed square)
    assert full_img.shape[0] > full_img.shape[1] * 2.0
    assert full_img.shape == cls_img.shape

    ev_json = json.loads((assets_root / "POLE-0003" / "evidence.json").read_text(encoding="utf-8"))
    assert ev_json["full_view_selection"]["selection_status"] == cls_v.evidence["selection_status"]


def test_missing_images_metadata_only_honest_flagging_and_downstream_classifier(tmp_path: Path):
    obs_missing = _make_obs(12, [200, 60, 340, 420], conf=0.92, crop_path=None, source_video="nonexistent.mp4", sharpness_score=90.0)
    asset = _make_asset("POLE-0004", [obs_missing])

    view, _, outcome = select_best_classification_view_with_report(asset)
    assert outcome["selected_assessment"].image_available is False
    assert outcome["selected_assessment"].measurement_mode == "metadata_only_no_image"
    assert outcome["selected_assessment"].factor_scores["exposure"] == 0.0
    assert outcome["requires_full_view_review"] is True
    assert view.requires_review is True

    # Downstream classifier respects image_path & preserves requires_review
    class _DummyClassifier:
        class spec:
            name = "dummy_cls"
            model_version = "0.1"

        def classify(self, crop_bgr, top_bgr=None):
            # Verify aspect ratio wasn't stretched before classification adapter call
            assert crop_bgr.shape[0] > crop_bgr.shape[1]
            return ClassificationPrediction(
                predicted_class="11kv_pole",
                confidence=0.91,
                probabilities={"11kv_pole": 0.91, "lt_pole": 0.09},
                model_name="dummy_cls",
                model_version="0.1",
                used_top_region=top_bgr is not None,
            )

    real_crop_p = tmp_path / "pole_ok.jpg"
    cv2.imwrite(str(real_crop_p), _draw_synthetic_pole_patch(140, 380))
    view.image_path = str(real_crop_p)
    cls_res = classify_physical_pole(
        asset=asset,
        classification_view=view,
        classifier_adapter=_DummyClassifier(),
        min_confidence=0.60,
    )
    assert cls_res.predicted_class == "11kv_pole"
    assert cls_res.review_required is True  # Propagated from classification_view.requires_review


def test_report_and_jsonl_artifacts_persistence(tmp_path: Path):
    good_p = tmp_path / "good.jpg"
    cv2.imwrite(str(good_p), _draw_synthetic_pole_patch(150, 400))
    obs1 = _make_obs(1, [400, 100, 550, 500], crop_path=str(good_p), conf=0.94)
    obs2 = _make_obs(2, [405, 110, 555, 510], crop_path=str(good_p), conf=0.89)
    asset = _make_asset("POLE-0010", [obs1, obs2])

    _, _, outcome = select_best_classification_view_with_report(asset)
    report = build_full_view_selection_report([outcome], processing_duration_s=0.05)
    artifacts = save_full_view_selection_artifacts([outcome], report, tmp_path / "out")

    rep_json = json.loads(Path(artifacts["full_view_selection_report_json"]).read_text(encoding="utf-8"))
    assert rep_json["summary"]["total_assets"] == 1
    assert rep_json["summary"]["selected_eligible_count"] == 1
    assert "does not measure" in rep_json["metrics_scope_note"].lower() or "do not measure" in rep_json["metrics_scope_note"].lower()

    lines = Path(artifacts["full_view_candidates_jsonl"]).read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["provenance"]["original_recording_timestamp"] is not None
