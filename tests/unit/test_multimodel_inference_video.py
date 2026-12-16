"""Targeted tests for unified multi-model live & final annotated inference video."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import settings
from backend.app.database.session import Base, get_db
from backend.app.engines.classification.track_cache import TrackPredictionCache
from backend.app.engines.models.base import (
    AttributePredictionResult,
    BaseAttributeAdapter,
    BaseClassifierAdapter,
    ClassificationPrediction,
)
from backend.app.engines.models.config_loader import ModelSpec
from backend.app.engines.models.convnextv2_material import ConvNeXtV2Large
from backend.app.engines.models.registry import ModelRegistry
from backend.app.engines.video.annotated_video import (
    CLASS_COLORS_BGR,
    PENDING_COLOR_BGR,
    build_pole_annotation_lines,
    reconstruct_annotated_video_from_artifacts,
    render_annotated_frame,
    resolve_category_color_bgr,
    resolve_pole_annotation_fields,
    validate_mp4_with_ffprobe,
)
from backend.app.main import app
from backend.app.workers.live_preview import _encode_annotated_preview, live_inference_store


class _FakeClassifierAdapter(BaseClassifierAdapter):
    def __init__(self, *, fail: bool = False) -> None:
        spec = ModelSpec(
            name="pole_classifier",
            task="classification",
            architecture="hierarchical_convnext",
            format="pt",
            weights_path="models/classification/pole_type/best.pt",
            model_version="convnext_tiny_test",
            input_width=224,
            input_height=224,
            class_mapping={0: "11kv_pole", 1: "33kv_pole", 2: "dtc", 3: "lt_pole"},
        )
        super().__init__(spec, "cpu")
        self._loaded = True
        self.calls = 0
        self.fail = fail

    def load(self) -> None:
        self._loaded = True

    def classify(self, crop_bgr: np.ndarray, top_crop_bgr: np.ndarray | None = None) -> ClassificationPrediction:
        return self.classify_batch([crop_bgr])[0]

    def classify_batch(
        self,
        crops_bgr: list[np.ndarray],
        top_crops_bgr: list[np.ndarray | None] | None = None,
    ) -> list[ClassificationPrediction]:
        self.calls += len(crops_bgr)
        if self.fail:
            raise RuntimeError("Simulated classifier OOM")
        out: list[ClassificationPrediction] = []
        for idx, _ in enumerate(crops_bgr):
            mean_b = float(np.mean(crops_bgr[idx][:, :, 0])) if crops_bgr[idx].size else 100.0
            cls_name = "33kv_pole" if mean_b > 150 else "11kv_pole"
            conf = 0.94 if mean_b > 150 else 0.91
            out.append(
                ClassificationPrediction(
                    predicted_class=cls_name,
                    confidence=conf,
                    probabilities={cls_name: conf, "lt_pole": 1.0 - conf},
                    model_name="pole_classifier",
                    model_version="convnext_tiny_test",
                    used_top_region=False,
                )
            )
        return out


class _FakeMaterialAdapter(BaseAttributeAdapter):
    def __init__(self, *, mapping_verified: bool = False, fail: bool = False) -> None:
        spec = ModelSpec(
            name="pole_material",
            task="attribute",
            architecture="convnextv2_large",
            format="pth",
            weights_path="models/attributes/pole_material/best.pth",
            model_version="convnextv2_test",
            input_width=224,
            input_height=224,
            class_mapping={0: "rsj", 1: "psc"},
            class_mapping_verified=mapping_verified,
        )
        super().__init__(spec, "cpu")
        self._loaded = True
        self.mapping_verified = mapping_verified
        self.calls = 0
        self.fail = fail

    def load(self) -> None:
        self._loaded = True

    def predict_attribute(self, crop_bgr: np.ndarray) -> AttributePredictionResult:
        return self.predict_attribute_batch([crop_bgr])[0]

    def predict_attribute_batch(self, crops_bgr: list[np.ndarray]) -> list[AttributePredictionResult]:
        self.calls += len(crops_bgr)
        if self.fail:
            raise RuntimeError("Simulated material failure")
        out: list[AttributePredictionResult] = []
        for crop in crops_bgr:
            mean_r = float(np.mean(crop[:, :, 2])) if crop.size else 80.0
            mat = "psc" if mean_r >= 100 else "rsj"
            conf = 0.96 if mat == "psc" else 0.89
            out.append(
                AttributePredictionResult(
                    attribute_name="pole_material",
                    predicted_value=mat,
                    confidence=conf,
                    model_name="pole_material",
                    model_version="convnextv2_test",
                    availability_status="available",
                    details="test prediction",
                    mapping_verified=self.mapping_verified,
                )
            )
        return out


def _make_rich_frame(width: int = 1280, height: int = 720, boxes: list[tuple[int, int, int, int, int]] | None = None) -> np.ndarray:
    rng = np.random.default_rng(42)
    frame = rng.integers(30, 140, size=(height, width, 3), dtype=np.uint8)
    for idx, (x1, y1, x2, y2, shade) in enumerate(boxes or []):
        roi = frame[y1:y2, x1:x2]
        if roi.size > 0:
            # High-contrast vertical pole texture so crop quality gating accepts it reliably
            for col in range(0, max(1, roi.shape[1]), 6):
                val = 220 if (col // 6) % 2 == 0 else shade
                roi[:, col : col + 3, :] = (val, (val + idx * 35) % 255, (shade + 70) % 255)
    return frame


def test_category_colors_and_unified_label_formatting():
    assert resolve_category_color_bgr("11kv_pole") == (34, 197, 94)    # Green
    assert resolve_category_color_bgr("33kv_pole") == (8, 205, 245)    # Yellow
    assert resolve_category_color_bgr("lt_pole") == (246, 130, 59)     # Blue
    assert resolve_category_color_bgr("dtc") == (247, 85, 168)         # Purple
    assert resolve_category_color_bgr(None) == PENDING_COLOR_BGR       # Grey
    assert resolve_category_color_bgr("unclassified") == CLASS_COLORS_BGR["pending"]

    # Detection confidence (0.964) must remain strictly separated from electrical (0.982) & material (0.971)
    det = {
        "track_id": 1,
        "bounding_box": [100, 100, 220, 480],
        "detection_confidence": 0.964,
        "predicted_class": "11kv_pole",
        "classification_confidence": 0.982,
        "classification_status": "live_cached",
        "pole_material": "psc",
        "material_confidence": 0.971,
        "material_status": "finalized",
        "material_mapping_verified": True,
    }
    fields = resolve_pole_annotation_fields(det, is_finalized=False)
    lines = build_pole_annotation_lines(fields)
    assert lines == [
        "Pole #001 | Det: 96.4%",
        "Category: 11kV | 98.2%",
        "Material: PSC | 97.1%",
    ]

    # RSJ unverified formatting & all 4 categories + needs review
    rsj_info = resolve_pole_annotation_fields(
        {
            "track_id": 12,
            "detection_confidence": 0.885,
            "predicted_class": "dtc",
            "classification_confidence": 0.612,
            "classification_status": "needs_review",
            "pole_material": "rsj",
            "material_confidence": 0.793,
            "material_status": "unverified",
            "material_mapping_verified": False,
            "review_required": True,
        },
        is_finalized=False,
    )
    rsj_lines = build_pole_annotation_lines(rsj_info)
    assert rsj_lines[0] == "Pole #012 | Det: 88.5%"
    assert "Category: DTC | 61.2% (Needs Review)" == rsj_lines[1]
    assert "Material: RSJ | 79.3% (Unverified)" == rsj_lines[2]


def test_single_multiple_poles_boundary_clamping_and_overlap_avoidance():
    frame = _make_rich_frame(
        1280,
        720,
        boxes=[
            (2, 5, 60, 220, 40),       # top-left edge pole (boundary clamp)
            (400, 150, 480, 560, 80),  # overlapping/nearby pole 1
            (420, 160, 500, 570, 90),  # overlapping/nearby pole 2
            (1210, 490, 1278, 715, 70), # bottom-right edge pole (boundary clamp)
        ],
    )
    dets = [
        {"track_id": 1, "bounding_box": [2, 5, 60, 220], "detection_confidence": 0.91, "predicted_class": "11kv_pole", "classification_confidence": 0.95},
        {"track_id": 2, "bounding_box": [400, 150, 480, 560], "detection_confidence": 0.93, "predicted_class": "33kv_pole", "classification_confidence": 0.89},
        {"track_id": 3, "bounding_box": [420, 160, 500, 570], "detection_confidence": 0.87, "predicted_class": "lt_pole", "classification_confidence": 0.84},
        {"track_id": 4, "bounding_box": [1210, 490, 1278, 715], "detection_confidence": 0.90, "predicted_class": "dtc", "classification_confidence": 0.86},
    ]
    resolved: list[dict] = []
    out = render_annotated_frame(
        frame_bgr=frame,
        detections=dets,
        out_w=960,
        out_h=540,
        global_frame_index=10,
        source_frame_index=10,
        source_clip_index=1,
        playback_timestamp="00:00:05.000",
        pts_ms=5000.0,
        resolved_out=resolved,
    )
    assert out.shape == (540, 960, 3)
    assert len(resolved) == 4
    # Frame buffer dimensions match strictly & preview encoder works cleanly
    jpeg = _encode_annotated_preview(frame, dets, frame_index=10, playback_timestamp="00:00:05.000")
    assert jpeg is not None and len(jpeg) > 500


def test_missing_material_model_and_unverified_mapping_never_fabricate():
    det_no_mat = {
        "track_id": 5,
        "bounding_box": [200, 100, 300, 500],
        "detection_confidence": 0.92,
        "predicted_class": "lt_pole",
        "classification_confidence": 0.88,
        "classification_status": "finalized",
        "pole_material": None,
        "material_confidence": None,
        "material_status": "unavailable",
    }
    fields = resolve_pole_annotation_fields(det_no_mat, is_finalized=True)
    assert fields["predicted_class"] == "lt_pole"
    assert fields["pole_material"] is None
    assert fields["material_confidence"] is None
    lines = build_pole_annotation_lines(fields)
    assert lines[2] == "Material: Unavailable"

    # Also test real registry inspection on pole_material (must NOT mark unverified checkpoint as verified)
    reg = ModelRegistry(device="cpu")
    avail = reg.check_availability()
    mat_avail = avail["models"]["pole_material"]
    if mat_avail["weights_exists"]:
        assert mat_avail["mapping_verified"] is False
        assert mat_avail["readiness_state"] == "Ready (Unverified Mapping)"


def test_track_cache_pending_reuse_reclassify_budget_and_failure_isolation():
    frame_low = _make_rich_frame(1280, 720, boxes=[(100, 100, 120, 150, 80)])
    frame_hi = _make_rich_frame(1280, 720, boxes=[(300, 60, 520, 660, 180)])
    frame_better = _make_rich_frame(1280, 720, boxes=[(300, 40, 560, 680, 210)])

    cls_adp = _FakeClassifierAdapter()
    mat_adp = _FakeMaterialAdapter(mapping_verified=False)

    cache = TrackPredictionCache(
        survey_run_id="srv-A",
        job_id="job-1",
        max_entries=10,
        max_classifications_per_frame=2,
        max_classifications_per_track=2,
        reclassify_quality_delta=0.10,
        reclassify_min_frame_gap=2,
        min_live_quality=0.20,
        acceptance_threshold=0.50,
        strong_threshold=0.70,
    )

    # 1. Pending live classification: unconfirmed low-support single hit < strong_threshold stays Pending
    out0 = cache.process_frame_tracks(
        session_id="S1",
        frame_bgr=frame_low,
        global_frame_index=0,
        source_frame_index=0,
        frame_detections=[{"track_id": 1, "bounding_box": [100, 100, 120, 150], "detection_confidence": 0.55}],
        track_states={1: {"hits": 1, "is_confirmed": False}},
        classifier_adapter=cls_adp,
        material_adapter=mat_adp,
    )
    assert out0[0]["predicted_class"] is None
    assert out0[0]["classification_status"] == "pending"
    assert out0[0]["material_status"] == "pending"
    assert cls_adp.calls == 0 and mat_adp.calls == 0

    # 2. Strong reliable track triggers both classifiers once (crop from unannotated frame_hi)
    out1 = cache.process_frame_tracks(
        session_id="S1",
        frame_bgr=frame_hi,
        global_frame_index=1,
        source_frame_index=1,
        frame_detections=[{"track_id": 1, "bounding_box": [300, 60, 520, 660], "detection_confidence": 0.91}],
        track_states={1: {"hits": 2, "is_confirmed": True}},
        classifier_adapter=cls_adp,
        material_adapter=mat_adp,
    )
    assert out1[0]["predicted_class"] in {"11kv_pole", "33kv_pole"}
    assert out1[0]["pole_material"] in {"rsj", "psc"}
    assert out1[0]["material_mapping_verified"] is False
    assert out1[0]["material_status"] == "unverified"
    assert cls_adp.calls == 1 and mat_adp.calls == 1

    # 3. Subsequent frame reuses cache cleanly without re-running models
    out2 = cache.process_frame_tracks(
        session_id="S1",
        frame_bgr=frame_hi,
        global_frame_index=2,
        source_frame_index=2,
        frame_detections=[{"track_id": 1, "bounding_box": [300, 60, 520, 660], "detection_confidence": 0.89}],
        track_states={1: {"hits": 3, "is_confirmed": True}},
        classifier_adapter=cls_adp,
        material_adapter=mat_adp,
    )
    assert cls_adp.calls == 1 and mat_adp.calls == 1
    assert out2[0]["predicted_class"] == out1[0]["predicted_class"]
    assert cache.get_stats()["cache_hits"] >= 1

    # 4. Better quality observation (higher sharpness / scale + sufficient frame gap) upgrades prediction
    # Force lower stored quality to test upgrade trigger deterministically
    entry = cache.get("S1", 1)
    assert entry is not None
    entry.best_quality_score = 0.30
    out5 = cache.process_frame_tracks(
        session_id="S1",
        frame_bgr=frame_better,
        global_frame_index=5,
        source_frame_index=5,
        frame_detections=[{"track_id": 1, "bounding_box": [300, 40, 560, 680], "detection_confidence": 0.96}],
        track_states={1: {"hits": 5, "is_confirmed": True}},
        classifier_adapter=cls_adp,
        material_adapter=mat_adp,
    )
    assert cls_adp.calls == 2
    assert cache.get_stats()["reclassifications"] == 1
    assert out5[0]["predicted_class"] is not None

    # 5. Cross-session isolation prevents stale prediction reuse for unrelated session S2 track_id=1
    out_other_sess = cache.process_frame_tracks(
        session_id="S2",
        frame_bgr=frame_low,
        global_frame_index=0,
        source_frame_index=0,
        frame_detections=[{"track_id": 1, "bounding_box": [100, 100, 120, 150], "detection_confidence": 0.55}],
        track_states={1: {"hits": 1, "is_confirmed": False}},
        classifier_adapter=cls_adp,
        material_adapter=mat_adp,
    )
    assert out_other_sess[0]["predicted_class"] is None
    assert out_other_sess[0]["classification_status"] == "pending"

    # 6. Classification failures isolate cleanly without crashing pipeline; missing material shows Unavailable
    broken_cls = _FakeClassifierAdapter(fail=True)
    out_err = cache.process_frame_tracks(
        session_id="S3",
        frame_bgr=frame_hi,
        global_frame_index=1,
        source_frame_index=1,
        frame_detections=[{"track_id": 9, "bounding_box": [300, 60, 520, 660], "detection_confidence": 0.95}],
        track_states={9: {"hits": 2, "is_confirmed": True}},
        classifier_adapter=broken_cls,
        material_adapter=None,
    )
    assert out_err[0]["classification_status"] == "failed"
    assert out_err[0]["material_status"] == "unavailable"


def test_track_fragmentation_asset_merge_and_finalized_consistency():
    track_to_asset = {
        2: {
            "asset_code": "P004",
            "predicted_class": "33kv_pole",
            "classification_confidence": 0.935,
            "classification_status": "finalized",
            "pole_material": "rsj",
            "material_confidence": 0.912,
            "material_status": "unverified",
            "material_mapping_verified": False,
            "review_required": False,
        },
        7: {
            "asset_code": "P004",
            "predicted_class": "33kv_pole",
            "classification_confidence": 0.935,
            "classification_status": "finalized",
            "pole_material": "rsj",
            "material_confidence": 0.912,
            "material_status": "unverified",
            "material_mapping_verified": False,
            "review_required": False,
        },
    }
    # Fragmented tracks 2 and 7 with stale preliminary live class 11kv_pole must both render authoritative P004 33kV in finalized output
    for tid in (2, 7):
        resolved = resolve_pole_annotation_fields(
            {
                "track_id": tid,
                "bounding_box": [100, 80, 220, 480],
                "detection_confidence": 0.88,
                "predicted_class": "11kv_pole",
                "classification_confidence": 0.65,
            },
            track_to_asset=track_to_asset,
            is_finalized=True,
        )
        assert resolved["asset_id"] == "P004"
        assert resolved["predicted_class"] == "33kv_pole"
        assert resolved["classification_confidence"] == pytest.approx(0.935)
        assert resolved["pole_material"] == "rsj"
        assert resolved["material_confidence"] == pytest.approx(0.912)
        lines = build_pole_annotation_lines(resolved)
        assert lines[0] == f"P004 (T{tid:03d}) | Det: 88.0%"
        assert lines[1] == "Category: 33kV | 93.5%"
        assert lines[2] == "Material: RSJ | 91.2% (Unverified)"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg required for MP4 reconstruction test")
def test_final_video_from_cached_results_timestamp_overlays_and_safe_failure(tmp_path):
    survey_id = "srv_mm_final_test"
    proc_root = tmp_path / "processed"
    out_root = tmp_path / "outputs"
    proc_dir = proc_root / survey_id
    out_dir = out_root / survey_id
    det_dir = proc_dir / "detections"
    ev_dir = det_dir / "S1_evidence"
    sess_dir = proc_dir / "sessions" / "S1" / "synchronization"
    vid_dir = proc_dir / "sessions" / "S1" / "video"
    man_dir = proc_dir / "manifests"
    for d in (ev_dir, sess_dir, vid_dir, man_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)
    # Minimal placeholder merged_video.mp4 so readiness recognizes S1 has video source alongside original evidence JPEGs
    (vid_dir / "merged_video.mp4").write_bytes(b"ftypmp42")

    # Write minimal session_manifest, frame_mapping, detections, and original evidence frames
    (man_dir / "session_manifest.json").write_text(
        json.dumps({
            "sessions": [{
                "session_id": "S1",
                "clips": [{"filename": "clip1.mp4", "video_path": str(tmp_path / "clip1.mp4"), "resolution": "640x360", "r_frame_rate": "30/1"}],
            }]
        }),
        encoding="utf-8",
    )
    fmap_records = []
    det_lines = []
    for idx in range(4):
        pts_ms = idx * 500.0
        img = _make_rich_frame(640, 360, boxes=[(120 + idx * 10, 40, 210 + idx * 10, 310, 120)])
        cv2.imwrite(str(ev_dir / f"frame_{idx:07d}.jpg"), img)
        fmap_records.append({
            "global_frame_index": idx,
            "source_frame_index": idx * 15,
            "source_clip_index": 1,
            "source_video": str(tmp_path / "clip1.mp4"),
            "global_pts_ms": pts_ms,
            "global_playback_timestamp": f"00:00:0{idx // 2}.{(idx % 2) * 500:03d}",
        })
        det_lines.append(json.dumps({
            "frame_index": idx,
            "track_id": 3,
            "bounding_box": [120 + idx * 10, 40, 210 + idx * 10, 310],
            "detection_confidence": 0.94,
            "detected_class": "electrical_pole",
        }))
    fmap_path = sess_dir / "frame_mapping.jsonl"
    fmap_path.write_text("\n".join(json.dumps(r) for r in fmap_records) + "\n", encoding="utf-8")
    (proc_dir / "sessions" / "S1" / "synchronization" / "sync_report.json").write_text(
        json.dumps({"frame_mapping_path": str(fmap_path)}), encoding="utf-8"
    )
    (det_dir / "S1_detections.jsonl").write_text("\n".join(det_lines) + "\n", encoding="utf-8")
    (out_dir / "processing_report.json").write_text(
        json.dumps({"effective_config": {"sampling_mode": "fixed_fps", "target_sampling_fps": 2.0, "detection_image_size": 1280}}),
        encoding="utf-8",
    )

    track_to_asset = {
        3: {
            "asset_code": "P009",
            "predicted_class": "11kv_pole",
            "classification_confidence": 0.962,
            "classification_status": "finalized",
            "pole_material": "psc",
            "material_confidence": 0.941,
            "material_status": "unverified",
            "material_mapping_verified": False,
            "review_required": False,
        }
    }
    meta = reconstruct_annotated_video_from_artifacts(
        survey_run_id=survey_id,
        track_to_asset=track_to_asset,
        resolution_preset="720p",
        timing_mode="source_duration",
        processed_root=proc_root,
        outputs_root=out_root,
        segment_size_frames=5,
        is_finalized=True,
    )
    mp4_path = Path(meta["file_path"])
    assert mp4_path.is_file()
    ok, vmeta, err = validate_mp4_with_ffprobe(mp4_path)
    assert ok and vmeta is not None, err
    assert meta["is_finalized"] is True

    overlays_path = out_dir / "annotated_inference_overlays.json"
    assert overlays_path.is_file()
    ov_data = json.loads(overlays_path.read_text(encoding="utf-8"))
    assert ov_data["is_finalized"] is True
    assert len(ov_data["frames"]) == 4
    assert ov_data["frames"][0]["video_start_seconds"] == 0.0
    assert ov_data["frames"][0]["video_end_seconds"] > 0.0
    first_det = ov_data["frames"][0]["detections"][0]
    assert first_det["asset_id"] == "P009"
    assert first_det["predicted_class"] == "11kv_pole"
    assert first_det["pole_material"] == "psc"

    # Cancellation during re-render must preserve prior valid annotated_inference.mp4 untouched!
    original_bytes = mp4_path.read_bytes()
    with pytest.raises(InterruptedError):
        reconstruct_annotated_video_from_artifacts(
            survey_run_id=survey_id,
            track_to_asset=track_to_asset,
            processed_root=proc_root,
            outputs_root=out_root,
            is_finalized=True,
            cancel_check=lambda: True,
        )
    assert mp4_path.read_bytes() == original_bytes


def test_convnextv2_material_cpu_forward():
    model = ConvNeXtV2Large(num_classes=2, depths=(1, 1, 1, 1), dims=(16, 32, 64, 128)).to("cpu").eval()
    x = torch.randn(1, 3, 64, 64, device="cpu")
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (1, 2)
    assert torch.isfinite(logits).all()


def test_api_overlays_and_raw_live_preview_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "processed_data_dir", tmp_path / "processed")
    monkeypatch.setattr(settings, "output_dir", tmp_path / "outputs")

    db_path = tmp_path / "test_mm.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    event.listen(engine, "connect", lambda conn, _: conn.execute("PRAGMA foreign_keys=ON"))
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    prev_override = app.dependency_overrides.get(get_db)
    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app) as client:
            sub = client.post("/api/v1/substations", json={"name": "MM Sub", "code": "MM1"}).json()
            fdr = client.post(f"/api/v1/substations/{sub['id']}/feeders", json={"name": "MM Fdr", "code": "MF1"}).json()
            ws_id = next(w["id"] for w in fdr["workspaces"] if w["network_type"] == "HT")
            srv = client.post(f"/api/v1/workspaces/{ws_id}/surveys", json={"name": "MM Survey"}).json()
            sid = srv["id"]

            out_dir = settings.output_dir / sid
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "annotated_inference.mp4").write_bytes(b"ftypmp42" + b"\x00" * 64)
            (out_dir / "annotated_inference_meta.json").write_text(
                json.dumps({"survey_run_id": sid, "is_finalized": True, "file_size_bytes": 72}),
                encoding="utf-8",
            )
            (out_dir / "annotated_inference_overlays.json").write_text(
                json.dumps({"survey_run_id": sid, "is_finalized": True, "width": 640, "height": 360, "frames": []}),
                encoding="utf-8",
            )

            st = client.get(f"/api/v1/surveys/{sid}/annotated-video/status")
            assert st.status_code == 200
            st_json = st.json()
            assert st_json["is_finalized"] is True
            assert st_json["overlays_available"] is True
            assert len(st_json["category_color_legend"]) == 5

            ov = client.get(f"/api/v1/surveys/{sid}/annotated-video/overlays")
            assert ov.status_code == 200
            assert ov.json()["is_finalized"] is True

            live_inference_store.start_session(sid, "job-mm", device="cpu")
            frame = _make_rich_frame(640, 360, boxes=[(100, 50, 200, 300, 120)])
            live_inference_store.publish_frame(
                survey_run_id=sid,
                job_id="job-mm",
                frame_bgr_orig=frame,
                source_video="clip.mp4",
                frame_index=1,
                playback_timestamp="00:00:01.000",
                frames_processed=1,
                processing_fps=2.0,
                total_detections=1,
                active_tracks=1,
                estimated_assets=1,
                selected_crops=1,
                progress_percent=50.0,
                detections=[{"track_id": 1, "bounding_box": [100, 50, 200, 300], "detection_confidence": 0.9}],
                force_encode=True,
                non_blocking=False,
            )
            r_burned = client.get(f"/api/v1/surveys/{sid}/live-inference/frame")
            r_raw = client.get(f"/api/v1/surveys/{sid}/live-inference/frame?raw=true")
            assert r_burned.status_code == 200 and r_raw.status_code == 200
            assert r_burned.content != r_raw.content
    finally:
        if prev_override is not None:
            app.dependency_overrides[get_db] = prev_override
        else:
            app.dependency_overrides.pop(get_db, None)
        engine.dispose()
