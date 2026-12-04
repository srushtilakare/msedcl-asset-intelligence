"""Unit tests for detection validation, ByteTrack tracking, asset association, view selection, and geolocation."""

from __future__ import annotations

import numpy as np

from backend.app.engines.detection.pole_detector import (
    PoleDetectionRecord,
    PoleDetectorEngine,
    apply_nms,
    validate_and_clip_bbox,
)
from backend.app.engines.geolocation.pole_geolocation import estimate_pole_geolocation
from backend.app.engines.models.base import BaseDetectorAdapter, RawDetection
from backend.app.engines.models.config_loader import ModelSpec
from backend.app.engines.tracking.asset_associator import associate_physical_assets
from backend.app.engines.tracking.tracker import ByteTrackStyleTracker, PoleTrack, TrackObservation
from backend.app.engines.tracking.view_selector import (
    select_best_classification_view,
    select_best_top_view,
)


class _DummyDetector(BaseDetectorAdapter):
    def __init__(self, spec: ModelSpec, boxes_per_call: list[list[RawDetection]]):
        super().__init__(spec, "cpu")
        self._loaded = True
        self._boxes = boxes_per_call
        self._idx = 0

    def load(self) -> None:
        self._loaded = True

    def detect(self, image_bgr: np.ndarray, conf_threshold=None, iou_threshold=None):
        res = self._boxes[min(self._idx, len(self._boxes) - 1)]
        self._idx += 1
        return res


def test_bbox_validation_clipping_and_nms():
    assert validate_and_clip_bbox([-10, -5, 100, 200], 640, 480) == [0.0, 0.0, 100.0, 200.0]
    assert validate_and_clip_bbox([700, 10, 720, 50], 640, 480) is None
    assert validate_and_clip_bbox([50, 50, 40, 100], 640, 480) is None

    d1 = RawDetection([100, 100, 150, 300], 0.9, 0, "electrical_pole")
    d2 = RawDetection([102, 102, 152, 302], 0.7, 0, "electrical_pole")
    d3 = RawDetection([400, 100, 450, 300], 0.8, 0, "electrical_pole")
    kept = apply_nms([d1, d2, d3], iou_threshold=0.45)
    assert len(kept) == 2
    assert kept[0].confidence == 0.9 and kept[1].confidence == 0.8


def test_detector_engine_multiple_detections_and_crops(tmp_path):
    spec = ModelSpec(
        name="pole_detector",
        task="detection",
        architecture="yolo",
        format="pt",
        weights_path="models/detection/pole_detector.pt",
        input_width=640,
        input_height=640,
        class_mapping={0: "electrical_pole"},
    )
    adapter = _DummyDetector(
        spec,
        [
            [
                RawDetection([50, 40, 120, 220], 0.88, 0, "electrical_pole"),
                RawDetection([200, 50, 260, 230], 0.76, 0, "electrical_pole"),
            ]
        ],
    )
    engine = PoleDetectorEngine(adapter)
    frame = np.full((240, 320, 3), 120, dtype=np.uint8)
    recs = engine.detect_frame(
        frame,
        global_frame_index=0,
        source_frame_index=0,
        timestamp_ms=0.0,
        playback_timestamp="00:00:00.000",
        source_video="clip1.mp4",
        crops_dir=tmp_path / "crops",
        evidence_dir=tmp_path / "ev",
    )
    assert len(recs) == 2
    assert recs[0].crop_path is not None
    assert recs[0].evidence_frame_path is not None


def test_tracking_missed_frame_and_cooccurrence_physical_isolation():
    tracker = ByteTrackStyleTracker(max_age_frames=5, min_hits=2)

    def make_det(frame_i, x1, y1, x2, y2, conf=0.85):
        return PoleDetectionRecord(
            detection_id=f"d_{frame_i}_{x1}",
            frame_index=frame_i,
            source_frame_index=frame_i,
            timestamp_ms=frame_i * 33.3,
            playback_timestamp="00:00:00.000",
            bounding_box=[x1, y1, x2, y2],
            detection_confidence=conf,
            detected_class="electrical_pole",
            source_video="clip1.mp4",
            source_clip_index=1,
            image_width=640,
            image_height=480,
            sharpness_score=50.0,
        )

    # Frame 0: two poles in same frame
    a0 = tracker.update(0, [make_det(0, 100, 100, 150, 300), make_det(0, 400, 100, 450, 300)], {"latitude": 19.8, "longitude": 75.8})
    # Frame 1: pole 1 missed temporarily, pole 2 present
    a1 = tracker.update(1, [make_det(1, 402, 100, 452, 300)], {"latitude": 19.8, "longitude": 75.8})
    # Frame 2: both poles present (pole 1 recovered with lower conf via ByteTrack stage 2)
    a2 = tracker.update(2, [make_det(2, 104, 100, 154, 300, conf=0.30), make_det(2, 404, 100, 454, 300)], {"latitude": 19.8, "longitude": 75.8})

    tracks = tracker.finalize_all()
    assert len(tracks) == 2
    assert tracks[0].hit_count == 2
    assert tracks[1].hit_count == 3

    # Co-occurring poles sharing identical GPS MUST NOT be merged
    assets = associate_physical_assets(tracks)
    assert len(assets) == 2


def test_ambiguous_cross_clip_association_flagged_for_review():
    obs1 = TrackObservation(0, 0, 0.0, "00:00:00.000", [300, 100, 350, 300], 0.9, "electrical_pole", "c1.mp4", 1, 640, 480, 40.0, telemetry={"latitude": 19.8, "longitude": 75.8})
    obs2 = TrackObservation(1, 1, 33.3, "00:00:00.033", [305, 102, 355, 302], 0.9, "electrical_pole", "c1.mp4", 1, 640, 480, 42.0, telemetry={"latitude": 19.8, "longitude": 75.8})
    obs3 = TrackObservation(10, 0, 333.0, "00:00:00.333", [310, 105, 360, 305], 0.88, "electrical_pole", "c2.mp4", 2, 640, 480, 45.0, telemetry={"latitude": 19.80001, "longitude": 75.80001})
    obs4 = TrackObservation(11, 1, 366.3, "00:00:00.366", [312, 106, 362, 306], 0.87, "electrical_pole", "c2.mp4", 2, 640, 480, 44.0, telemetry={"latitude": 19.80001, "longitude": 75.80001})

    t1 = PoleTrack(1, 0, 1, 0.0, 33.3, [1], [obs1, obs2], 0.9, 0.9, 2, True)
    t2 = PoleTrack(2, 10, 11, 333.0, 366.3, [2], [obs3, obs4], 0.875, 0.88, 2, True)

    assets = associate_physical_assets([t1, t2])
    assert len(assets) == 1
    assert assets[0].association_status == "ambiguous_requires_review"
    assert assets[0].review_required is True


def test_independent_top_view_and_classification_view_selection():
    # Obs 1: centered compact overhead crop (good for top-view)
    obs_top = TrackObservation(10, 10, 333.0, "00:00:00.333", [290, 210, 350, 270], 0.85, "electrical_pole", "c1.mp4", 1, 640, 480, 60.0)
    # Obs 2: off-center large sharp full-pole side crop (good for classification)
    obs_cls = TrackObservation(20, 20, 666.0, "00:00:00.666", [80, 40, 220, 420], 0.95, "electrical_pole", "c1.mp4", 1, 640, 480, 120.0)

    t = PoleTrack(1, 10, 20, 333.0, 666.0, [1], [obs_top, obs_cls], 0.9, 0.95, 2, True)
    asset = associate_physical_assets([t])[0]

    top_v, _ = select_best_top_view(asset)
    cls_v, _ = select_best_classification_view(asset)
    assert top_v.frame_index == 10
    assert cls_v.frame_index == 20
    assert top_v.selection_method == "visual_geometry_heuristic"


def test_geolocation_neighbourhood_clustering_dispersion_and_multi_pole():
    telemetry = []
    for i in range(40):
        lat = 19.837214 if i < 35 else 19.838000
        lon = 75.869283 if i < 35 else 75.870000
        telemetry.append(
            {
                "global_subtitle_index": i + 1,
                "global_start_ms": i * 33.3,
                "global_end_ms": (i + 1) * 33.3,
                "source_srt": "clip1.SRT",
                "latitude": lat,
                "longitude": lon,
            }
        )

    obs = TrackObservation(10, 10, 340.0, "00:00:00.340", [280, 200, 360, 280], 0.9, "electrical_pole", "clip1.mp4", 1, 640, 480, 80.0)
    t = PoleTrack(1, 10, 10, 340.0, 340.0, [1], [obs], 0.9, 0.9, 1, True)
    asset = associate_physical_assets([t], include_unconfirmed=True)[0]
    top_v, _ = select_best_top_view(asset)

    # Single pole in frame -> estimated
    geo_ok = estimate_pole_geolocation(asset, top_v, telemetry, frame_pole_counts={10: 1})
    assert geo_ok.coordinate_status == "estimated"
    assert geo_ok.latitude == 19.837214
    assert geo_ok.gps_neighbourhood_size == 6
    assert geo_ok.gps_repeat_count == 13
    assert "window_15" in geo_ok.diagnostic_windows
    assert "window_30" in geo_ok.diagnostic_windows
    assert "window_60" in geo_ok.diagnostic_windows

    # Multiple poles sharing frame -> requires_review
    geo_multi = estimate_pole_geolocation(asset, top_v, telemetry, frame_pole_counts={10: 2})
    assert geo_multi.coordinate_status == "requires_review"
    assert geo_multi.review_required is True

    # Missing telemetry -> unavailable
    geo_unavail = estimate_pole_geolocation(asset, top_v, [], frame_pole_counts={10: 1})
    assert geo_unavail.coordinate_status == "unavailable"
    assert geo_unavail.latitude is None and geo_unavail.longitude is None


def test_sample_interval_aware_tracking_and_oblique_top_view_rejection():
    tracker = ByteTrackStyleTracker(iou_threshold=0.2, max_age_frames=3, sample_interval=180)

    def make_det(g_idx: int, x1: float, y1: float, x2: float, y2: float) -> PoleDetectionRecord:
        return PoleDetectionRecord(
            detection_id=f"d-{g_idx}",
            frame_index=g_idx,
            source_frame_index=g_idx,
            timestamp_ms=g_idx * 33.3,
            playback_timestamp="00:00:00.000",
            bounding_box=[x1, y1, x2, y2],
            detection_confidence=0.88,
            detected_class="pole",
            source_video="clip1.mp4",
            source_clip_index=1,
            image_width=1920,
            image_height=1080,
            sharpness_score=90.0,
        )

    # Sparsely sampled frames (0 -> 180 -> 360) must NOT prematurely expire active tracks
    tracker.update(0, [make_det(0, 800, 100, 960, 750)], {"latitude": 19.83, "longitude": 75.86})
    tracker.update(180, [make_det(180, 815, 110, 975, 760)], {"latitude": 19.83, "longitude": 75.86})
    tracker.update(360, [make_det(360, 830, 115, 990, 765)], {"latitude": 19.83, "longitude": 75.86})
    tracks = tracker.finalize_all()
    assert len(tracks) == 1
    assert tracks[0].hit_count == 3

    # Tall oblique pole crop must NOT qualify as valid overhead top-view
    asset = associate_physical_assets(tracks)[0]
    top_v, _ = select_best_top_view(asset)
    assert top_v.is_valid_top_view is False
    assert top_v.requires_review is True
    assert top_v.suitability_score <= 0.45

    telemetry = [
        {
            "global_subtitle_index": i + 1,
            "global_start_ms": i * 33.3,
            "global_end_ms": (i + 1) * 33.3,
            "source_srt": "clip1.SRT",
            "latitude": 19.837214,
            "longitude": 75.869283,
        }
        for i in range(400)
    ]
    geo = estimate_pole_geolocation(asset, top_v, telemetry, frame_pole_counts={top_v.frame_index: 1})
    # Invalid top view heavily penalizes coordinate quality score
    assert geo.coordinate_quality_score < 0.50
    assert geo.review_required is True
    assert geo.supporting_evidence["valid_top_view"] is False
