"""Comprehensive tests for DJI Multi-View Image Processing and Automatic Pole Association."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import openpyxl
from fastapi.testclient import TestClient
from PIL import Image, TiffImagePlugin
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import settings
from backend.app.database.session import Base, get_db
from backend.app.engines.input.dji_multi_view import (
    associate_multi_view_dji_poles,
    sort_and_partition_capture_sessions,
)
from backend.app.engines.input.image_metadata import extract_image_metadata, parse_dji_filename_info
from backend.app.engines.input.image_scanner import scan_image_folder
from backend.app.engines.models.base import (
    BaseClassifierAdapter,
    BaseDetectorAdapter,
    ClassificationPrediction,
    RawDetection,
)
from backend.app.engines.models.config_loader import ModelSpec
from backend.app.engines.models.registry import ModelRegistry
from backend.app.main import app
from backend.app.repositories import pipeline_repository as repo
from backend.app.services.image_pipeline_orchestrator import ImagePipelineOrchestrator


def _build_dji_jpeg(
    path: Path,
    *,
    lat: float | None,
    lon: float | None,
    pitch_deg: float | None,
    yaw_deg: float | None = 75.0,
    rel_alt: float = 24.5,
    dt_iso: str = "2026:10:15 12:27:02",
    camera_model: str = "L3D-100c",
    orientation: int = 1,
    pattern_seed: int = 1,
    width: int = 320,
    height: int = 240,
) -> Path:
    """Create a real JPEG containing EXIF + DJI XMP metadata and recognizable pole stripes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(pattern_seed)
    arr = rng.integers(55, 110, size=(height, width, 3), dtype=np.uint8)
    # Draw distinct pole/crossarm pixels so sharpness/visual cues vary by pattern_seed
    cx = int(width * (0.45 + (pattern_seed % 3) * 0.05))
    cv2.rectangle(arr, (cx - 10, int(height * 0.12)), (cx + 10, int(height * 0.90)), (230, 230, 220), -1)
    cv2.line(arr, (cx - 35, int(height * 0.25)), (cx + 35, int(height * 0.25)), (240, 220, 180), 4)
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    exif = pil_img.getexif()
    exif[271] = "DJI"
    exif[272] = camera_model
    exif[274] = orientation
    exif[306] = dt_iso
    exif[36867] = dt_iso
    if lat is not None and lon is not None:
        lat_abs = abs(lat)
        lon_abs = abs(lon)
        ld, lm = int(lat_abs), int((lat_abs - int(lat_abs)) * 60)
        ls = round(((lat_abs - ld) * 60 - lm) * 60, 4)
        od, om = int(lon_abs), int((lon_abs - int(lon_abs)) * 60)
        os_ = round(((lon_abs - od) * 60 - om) * 60, 4)
        exif[0x8825] = {
            1: "N" if lat >= 0 else "S",
            2: (TiffImagePlugin.IFDRational(ld, 1), TiffImagePlugin.IFDRational(lm, 1), TiffImagePlugin.IFDRational(int(ls * 10000), 10000)),
            3: "E" if lon >= 0 else "W",
            4: (TiffImagePlugin.IFDRational(od, 1), TiffImagePlugin.IFDRational(om, 1), TiffImagePlugin.IFDRational(int(os_ * 10000), 10000)),
        }
    pil_img.save(path, format="JPEG", exif=exif, quality=92)

    # Inject valid DJI XMP APP1 packet cleanly after SOI (0xFFD8) without modifying pixels
    pitch_attr = f' drone-dji:GimbalPitchDegree="{pitch_deg}"' if pitch_deg is not None else ""
    yaw_attr = f' drone-dji:GimbalYawDegree="{yaw_deg}"' if yaw_deg is not None else ""
    gps_attrs = ""
    if lat is not None and lon is not None:
        gps_attrs = f' drone-dji:GpsLatitude="{lat:.8f}" drone-dji:GpsLongtitude="{lon:.8f}"'
    xmp = (
        '<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/" '
        f'drone-dji:RelativeAltitude="{rel_alt}" drone-dji:AbsoluteAltitude="{rel_alt + 420.0}" '
        f'drone-dji:GimbalRollDegree="0.0" drone-dji:FlightYawDegree="{yaw_deg or 75.0}"'
        f'{pitch_attr}{yaw_attr}{gps_attrs}/>'
        "</rdf:RDF></x:xmpmeta><?xpacket end=\"w\"?>"
    ).encode("utf-8")
    payload = b"http://ns.adobe.com/xap/1.0/\x00" + xmp
    app1 = b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload
    raw = path.read_bytes()
    assert raw[:2] == b"\xff\xd8"
    path.write_bytes(raw[:2] + app1 + raw[2:])
    return path


class _MockMultiPoleDetector(BaseDetectorAdapter):
    """Deterministic mock detector controlled by filename markers for testing."""

    def __init__(self, spec: ModelSpec, multi_pole_filenames: set[str] | None = None, no_pole_filenames: set[str] | None = None) -> None:
        super().__init__(spec, "cpu")
        self._loaded = True
        self.calls: dict[str, int] = {}
        self.multi_pole_filenames = multi_pole_filenames or set()
        self.no_pole_filenames = no_pole_filenames or set()

    def load(self) -> None:
        self._loaded = True

    def detect(self, image_bgr: np.ndarray, conf_threshold=None, iou_threshold=None, imgsz=None):
        h, w = image_bgr.shape[:2]
        # Track by image shape / mock call signature
        tag = getattr(self, "_current_hint", f"{w}x{h}_{int(image_bgr[10, 10, 0])}")
        self.calls[tag] = self.calls.get(tag, 0) + 1
        if getattr(self, "_next_no_pole", False):
            return []
        dets = [
            RawDetection(
                bounding_box=[w * 0.40, h * 0.14, w * 0.60, h * 0.88],
                confidence=0.91,
                class_id=0,
                class_name="electrical_pole",
            )
        ]
        if getattr(self, "_next_multi_pole", False):
            dets.append(
                RawDetection(
                    bounding_box=[w * 0.08, h * 0.25, w * 0.16, h * 0.72],
                    confidence=0.72,
                    class_id=0,
                    class_name="electrical_pole",
                )
            )
        return dets


class _SceneNameMockDetector(BaseDetectorAdapter):
    """Mock detector keyed on pixel-encoded seed or simple multi-pole test behavior."""

    def __init__(self, spec: ModelSpec, *, multi_pole_paths: set[str] | None = None, zero_pole_paths: set[str] | None = None) -> None:
        super().__init__(spec, "cpu")
        self._loaded = True
        self.call_count = 0

    def load(self) -> None:
        self._loaded = True

    def detect(self, image_bgr: np.ndarray, conf_threshold=None, iou_threshold=None, imgsz=None):
        self.call_count += 1
        h, w = image_bgr.shape[:2]
        return [
            RawDetection(
                bounding_box=[w * 0.40, h * 0.14, w * 0.60, h * 0.88],
                confidence=0.92,
                class_id=0,
                class_name="electrical_pole",
            )
        ]


class _MockClassifier(BaseClassifierAdapter):
    def __init__(self, spec: ModelSpec, cls_name: str = "11kv_pole") -> None:
        super().__init__(spec, "cpu")
        self._loaded = True
        self.cls_name = cls_name

    def load(self) -> None:
        self._loaded = True

    def classify(self, full_image_bgr: np.ndarray, top_region_bgr=None) -> ClassificationPrediction:
        return ClassificationPrediction(
            predicted_class=self.cls_name,
            confidence=0.93,
            probabilities={"11kv_pole": 0.93, "33kv_pole": 0.04, "lt_pole": 0.02, "dtc": 0.01},
            model_name=self.spec.name,
            model_version="mock-v1",
            used_top_region=False,
        )


def test_dji_metadata_extraction_and_chronological_session_sorting(tmp_path: Path) -> None:
    """Verify DJI filename parsing, EXIF/XMP telemetry, same-second tie break, and session partitioning."""
    fn_parsed = parse_dji_filename_info("DJI_20261015122702_0351_D.JPG")
    assert fn_parsed["dji_sequence_number"] == 351
    assert fn_parsed["filename_timestamp"] == "2026-10-15T12:27:02"

    f1 = _build_dji_jpeg(tmp_path / "DJI_20261015120000_0102_D.JPG", lat=19.8400, lon=75.8760, pitch_deg=-52.0, dt_iso="2026:10:15 12:00:00", pattern_seed=1)
    f2 = _build_dji_jpeg(tmp_path / "DJI_20261015120000_0101_D.JPG", lat=19.8400, lon=75.8760, pitch_deg=-55.0, dt_iso="2026:10:15 12:00:00", pattern_seed=2)
    f3 = _build_dji_jpeg(tmp_path / "DJI_20261015122000_0001_D.JPG", lat=19.8420, lon=75.8780, pitch_deg=-90.0, dt_iso="2026:10:15 12:20:00", pattern_seed=3)

    m2 = extract_image_metadata(f2, use_exiftool=False)
    assert m2["dji_sequence_number"] == 101
    assert m2["telemetry"]["gimbal_pitch_degree"] == -55.0
    assert m2["telemetry"]["gimbal_yaw_degree"] == 75.0
    assert m2["telemetry"]["relative_altitude"] == 24.5
    assert abs(m2["latitude"] - 19.84) < 1e-4

    scan = scan_image_folder(tmp_path, image_processing_mode="multi_view_dji_images")
    sort_res = sort_and_partition_capture_sessions(scan["images"], session_gap_seconds=300.0)
    names = [r["filename"] for r in sort_res["ordered_images"]]
    # Same-second tie (12:00:00) broken cleanly by DJI sequence 0101 -> 0102
    assert names[0].endswith("_0101_D.JPG")
    assert names[1].endswith("_0102_D.JPG")
    # 20-minute gap & sequence reset puts f3 in SESSION 2
    assert sort_res["stats"]["sessions_detected"] == 2
    assert sort_res["ordered_images"][2]["session_id"] == "DJI-SESS-002"


def test_flexible_capture_orders_missing_views_and_transitive_conflict_prevention(tmp_path: Path) -> None:
    """
    Verify:
    - Order A: Front -> Full -> Top
    - Order B: Top -> Front -> Full
    - Order C: Full + Top (missing front view) continues safely
    - Order D: Oblique cluster missing top view stays incomplete with BLANK coordinates
    - Separate nearby poles stay distinct
    """
    # Group 1 (Front -> Full -> Top) around 12:00:00
    _build_dji_jpeg(tmp_path / "DJI_20261015120000_0201_D.JPG", lat=19.84000, lon=75.87600, pitch_deg=-52.0, yaw_deg=75.0, camera_model="FC9284", dt_iso="2026:10:15 12:00:00", pattern_seed=11)
    _build_dji_jpeg(tmp_path / "DJI_20261015120012_0202_D.JPG", lat=19.84000, lon=75.87600, pitch_deg=-55.0, yaw_deg=76.0, camera_model="L3D-100c", dt_iso="2026:10:15 12:00:12", pattern_seed=12)
    _build_dji_jpeg(tmp_path / "DJI_20261015120026_0203_D.JPG", lat=19.84002, lon=75.87613, pitch_deg=-90.0, yaw_deg=75.0, camera_model="L3D-100c", dt_iso="2026:10:15 12:00:26", pattern_seed=13)

    # Group 2 (Top -> Full -> Front) around 12:01:30 at next pole (~45m away)
    _build_dji_jpeg(tmp_path / "DJI_20261015120130_0210_D.JPG", lat=19.84005, lon=75.87660, pitch_deg=-88.5, yaw_deg=80.0, camera_model="L3D-100c", dt_iso="2026:10:15 12:01:30", pattern_seed=21)
    _build_dji_jpeg(tmp_path / "DJI_20261015120142_0211_D.JPG", lat=19.84004, lon=75.87648, pitch_deg=-54.0, yaw_deg=80.0, camera_model="L3D-100c", dt_iso="2026:10:15 12:01:42", pattern_seed=22)
    _build_dji_jpeg(tmp_path / "DJI_20261015120154_0212_D.JPG", lat=19.84004, lon=75.87648, pitch_deg=-51.0, yaw_deg=81.0, camera_model="FC9284", dt_iso="2026:10:15 12:01:54", pattern_seed=23)

    # Group 3 (Missing Front View: only Full + Top) around 12:03:00
    _build_dji_jpeg(tmp_path / "DJI_20261015120300_0220_D.JPG", lat=19.84008, lon=75.87710, pitch_deg=-53.0, yaw_deg=82.0, camera_model="L3D-100c", dt_iso="2026:10:15 12:03:00", pattern_seed=31)
    _build_dji_jpeg(tmp_path / "DJI_20261015120315_0221_D.JPG", lat=19.84009, lon=75.87723, pitch_deg=-90.0, yaw_deg=82.0, camera_model="L3D-100c", dt_iso="2026:10:15 12:03:15", pattern_seed=32)

    # Group 4 (Missing Top View: two oblique shots only) around 12:05:10 (~70m away)
    _build_dji_jpeg(tmp_path / "DJI_20261015120510_0230_D.JPG", lat=19.84050, lon=75.87790, pitch_deg=-55.0, yaw_deg=90.0, camera_model="L3D-100c", dt_iso="2026:10:15 12:05:10", pattern_seed=41)
    _build_dji_jpeg(tmp_path / "DJI_20261015120520_0231_D.JPG", lat=19.84050, lon=75.87791, pitch_deg=-53.0, yaw_deg=90.0, camera_model="FC9284", dt_iso="2026:10:15 12:05:20", pattern_seed=42)

    scan = scan_image_folder(tmp_path, image_processing_mode="multi_view_dji_images")
    reg = ModelRegistry(device="cpu")
    det = _SceneNameMockDetector(reg.config.models["pole_detector"])
    mv = associate_multi_view_dji_poles(scan["images"], det_adapter=det)

    # Verify RT-DETR was called ONLY once per non-top image (7 non-top images, 3 top nadir images skipped!)
    assert det.call_count == 7
    assert mv["summary"]["proposed_pole_groups"] == 4
    assert mv["summary"]["complete_groups"] == 2

    grps = mv["groups"]
    # Group 1 top GPS matches 0203
    assert grps[0]["top_view"]["filename"].endswith("_0203_D.JPG")
    assert grps[0]["full_view"]["filename"].endswith("_0202_D.JPG")
    assert abs(grps[0]["latitude"] - 19.84002) < 1e-4

    # Group 2 top GPS matches 0210 even though order was Top -> Full -> Front
    assert grps[1]["top_view"]["filename"].endswith("_0210_D.JPG")
    assert grps[1]["full_view"]["filename"].endswith("_0211_D.JPG")
    assert abs(grps[1]["longitude"] - 75.87660) < 1e-4

    # Group 3 missing front view still resolved full + top
    assert grps[2]["top_view"]["filename"].endswith("_0221_D.JPG")
    assert grps[2]["full_view"]["filename"].endswith("_0220_D.JPG")
    assert grps[2]["front_view"] is None

    # Group 4 missing top view MUST keep latitude/longitude blank (never substitute oblique GPS!)
    assert grps[3]["top_view"] is None
    assert grps[3]["association_status"] == "incomplete_group"
    assert grps[3]["latitude"] is None and grps[3]["longitude"] is None


def test_multi_view_full_e2e_pipeline_excel_export_reports_and_manual_reassignment(tmp_path: Path, monkeypatch) -> None:
    """Verify full ImagePipelineOrchestrator multi-view run, all 12 reports, untouched original filename Excel export, and review override."""
    raw_dir = tmp_path / "Motibagh" / "Dukhi_Nagari" / "Itwara_MV"
    # Pole 1: Front + Full (original DJI filename must appear in HT workbook & images folder!) + Top
    _build_dji_jpeg(raw_dir / "DJI_20261015122702_0351_D.JPG", lat=19.83960, lon=75.87750, pitch_deg=-52.0, camera_model="FC9284", dt_iso="2026:10:15 12:27:02", pattern_seed=51)
    _build_dji_jpeg(raw_dir / "DJI_20261015122710_0352_D.JPG", lat=19.83960, lon=75.87750, pitch_deg=-55.0, camera_model="L3D-100c", dt_iso="2026:10:15 12:27:10", pattern_seed=52)
    _build_dji_jpeg(raw_dir / "DJI_20261015122723_0353_D.JPG", lat=19.839676, lon=75.877646, pitch_deg=-90.0, camera_model="L3D-100c", dt_iso="2026:10:15 12:27:23", pattern_seed=53)

    orig_full_bytes = (raw_dir / "DJI_20261015122710_0352_D.JPG").read_bytes()

    db_file = tmp_path / "mv_test.db"
    proc_root = tmp_path / "processed"
    out_root = tmp_path / "outputs"
    monkeypatch.setattr(settings, "processed_data_dir", proc_root)
    monkeypatch.setattr(settings, "output_dir", out_root)

    engine = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _fk(conn, _):
        conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(bind=engine)
    Sess = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    with Sess() as db:
        run = repo.ensure_cli_survey_run(
            db,
            substation_name="Motibagh",
            feeder_name="Dukhi Nagari",
            network_type="HT",
            survey_name="SurveyTitleMustNotBeLandmark",
            source_folder=str(raw_dir),
        )
        repo.register_source_folder(
            db,
            run.id,
            str(raw_dir),
            input_type="geotagged_images",
            image_processing_mode="multi_view_dji_images",
        )
        reg = ModelRegistry(device="cpu")
        reg.register_custom_adapter("pole_detector", _SceneNameMockDetector(reg.config.models["pole_detector"]))
        reg.register_custom_adapter("pole_classifier", _MockClassifier(reg.config.models["pole_classifier"], "11kv_pole"))

        res = ImagePipelineOrchestrator(
            db, model_registry=reg, processed_root=proc_root, outputs_root=out_root
        ).run(run.id, mode="full", device="cpu")
        assert res["status"] == "completed"
        assert res["image_processing_mode"] == "multi_view_dji_images"
        assert res["assets_created"] == 1

        # Verify original input file untouched byte-for-byte
        assert (raw_dir / "DJI_20261015122710_0352_D.JPG").read_bytes() == orig_full_bytes

        # Verify all 12 required diagnostic reports exist
        rep_dir = out_root / run.id / "reports"
        expected_12 = [
            "image_metadata.csv",
            "capture_sequence.csv",
            "top_view_candidates.csv",
            "full_view_candidates.csv",
            "image_association_candidates.jsonl",
            "proposed_pole_groups.csv",
            "image_grouping_report.json",
            "image_geolocation_report.json",
            "image_duplicate_report.json",
            "unmatched_images.csv",
            "image_processing_summary.json",
            "multi_view_contact_sheet.html",
        ]
        for fname in expected_12:
            assert (rep_dir / fname).is_file(), f"Missing multi-view report: {fname}"

        # Verify exported original full-view image & exact 115-column HT workbook reference
        fe_dir = out_root / run.id / "final_exports"
        exp_img = fe_dir / "images" / "11kv_pole" / "DJI_20261015122710_0352_D.JPG"
        assert exp_img.is_file()
        assert exp_img.read_bytes() == orig_full_bytes

        wb = openpyxl.load_workbook(fe_dir / "excel" / "HT_pole_import.xlsx", data_only=True)
        ws = wb.active
        hdrs = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
        row1 = {hdrs[i]: ws.cell(row=2, column=i + 1).value for i in range(len(hdrs))}
        wb.close()
        assert len(hdrs) == 115
        assert row1["drone_image_reference"] == "DJI_20261015122710_0352_D.JPG"
        assert row1["landmark"] == "Itwara_MV"
        assert row1["address"] == "Itwara_MV"
        assert abs(float(row1["location_code_y"]) - 19.839676) < 1e-4
        assert abs(float(row1["location_code_x"]) - 75.877646) < 1e-4
        assert row1["pole_height"] == 11 and row1["clearance_from_ground"] == 11

        # Verify preview API + manual image reassignment + zero-inference export regeneration
        asset = db.query(repo.PhysicalAsset).filter(repo.PhysicalAsset.survey_run_id == run.id).first()
        assert asset is not None

        def _override_db():
            s = Sess()
            try:
                yield s
            finally:
                s.close()

        monkeypatch.setattr("backend.app.main.SessionLocal", Sess)
        monkeypatch.setattr("backend.app.main.initialize_database", lambda: None)
        app.dependency_overrides[get_db] = _override_db
        try:
            with TestClient(app) as client:
                pv = client.post(f"/api/v1/surveys/{run.id}/multi-view-preview")
                assert pv.status_code == 200
                assert pv.json()["mode"] == "grouping_preview_only"
                assert pv.json()["summary"]["proposed_pole_groups"] == 1

                # Reassign full view to 0351 and top/front views via review endpoint
                rv = client.post(
                    f"/api/v1/assets/{asset.id}/review",
                    json={
                        "reviewer": "engineer",
                        "decision": "corrected",
                        "reviewed_full_view_image_path": str(raw_dir / "DJI_20261015122702_0351_D.JPG"),
                    },
                )
                assert rv.status_code == 200
                rg = client.post(
                    f"/api/v1/surveys/{run.id}/exports/regenerate",
                    json={"export_policy": "draft_include_proposed"},
                )
                assert rg.status_code == 200
                assert (fe_dir / "images" / "11kv_pole" / "DJI_20261015122702_0351_D.JPG").is_file()
        finally:
            app.dependency_overrides.pop(get_db, None)

    engine.dispose()


def test_multi_pole_in_full_view_transitive_conflict_and_filename_collision(tmp_path: Path) -> None:
    """Verify transitive conflict guard, multi-pole intended selection, and collision-safe export naming."""
    from backend.app.engines.export.final_export_packager import generate_final_export_package
    from backend.app.engines.input.dji_multi_view import _check_pairwise_conflict, _select_intended_pole_bbox

    # 1. Transitive A vs C yaw-reversal + distance guard
    img_a = {"session_id": "S1", "_capture_epoch": 1000.0, "has_valid_gps": True, "latitude": 19.8400, "longitude": 75.8760, "telemetry": {"gimbal_yaw_degree": 10.0}}
    img_c = {"session_id": "S1", "_capture_epoch": 1020.0, "has_valid_gps": True, "latitude": 19.8402, "longitude": 75.8762, "telemetry": {"gimbal_yaw_degree": 175.0}}
    conflict = _check_pairwise_conflict(img_a, img_c, max_time_s=60.0, max_spatial_m=40.0)
    assert conflict is not None and "yaw_reversal" in conflict

    # 2. Multiple poles detected in one full view: select highest foreground completeness, not secondary background pole
    full_im = {
        "filename": "DJI_0999.JPG",
        "_inspection": {
            "width": 1000,
            "height": 800,
            "accepted_detections": [
                {"bounding_box": [440, 100, 560, 720], "confidence": 0.90, "completeness_score": 0.88, "center_offset_x": 0.0},
                {"bounding_box": [50, 220, 120, 600], "confidence": 0.78, "completeness_score": 0.45, "center_offset_x": 0.41},
            ],
        },
    }
    picked = _select_intended_pole_bbox(full_im, None)
    assert picked["multi_pole_count"] == 2
    assert picked["bbox"] == [440, 100, 560, 720]

    # 3. Original filename collision disambiguation without silent overwrite
    p_a = _build_dji_jpeg(tmp_path / "f1" / "DJI_COLLIDE.JPG", lat=19.84, lon=75.87, pitch_deg=-55.0, pattern_seed=1)
    p_b = _build_dji_jpeg(tmp_path / "f2" / "DJI_COLLIDE.JPG", lat=19.85, lon=75.88, pitch_deg=-55.0, pattern_seed=2)
    pkg = generate_final_export_package(
        survey_run_id="mvcollide",
        survey_name="Collision Test",
        out_dir=tmp_path / "out",
        asset_rows=[
            {
                "asset_id": "POLE-0001", "predicted_asset_class": "11kv_pole", "latitude": 19.84, "longitude": 75.87,
                "coordinate_status": "extracted_top_view_image_metadata", "source_folder": str(tmp_path),
                "source_image_filename": "DJI_COLLIDE.JPG", "original_full_view_export_path": str(p_a),
                "preserve_original_image_filename": True, "image_processing_mode": "multi_view_dji_images",
            },
            {
                "asset_id": "POLE-0002", "predicted_asset_class": "11kv_pole", "latitude": 19.85, "longitude": 75.88,
                "coordinate_status": "extracted_top_view_image_metadata", "source_folder": str(tmp_path),
                "source_image_filename": "DJI_COLLIDE.JPG", "original_full_view_export_path": str(p_b),
                "preserve_original_image_filename": True, "image_processing_mode": "multi_view_dji_images",
            },
        ],
        processing_summary={"survey_run_id": "mvcollide"},
        source_rows=[],
        quality_issues=[],
    )
    vr = json.loads((tmp_path / "out" / "final_exports" / "reports" / "export_validation_report.json").read_text(encoding="utf-8"))
    assert vr["filename_collisions_count"] == 1
    assert vr["missing_image_refs_count"] == 0
    assert (tmp_path / "out" / "final_exports" / "images" / "11kv_pole" / "DJI_COLLIDE.JPG").read_bytes() == p_a.read_bytes()
    assert (tmp_path / "out" / "final_exports" / "images" / "11kv_pole" / "DJI_COLLIDE_POLE-0002.JPG").read_bytes() == p_b.read_bytes()

