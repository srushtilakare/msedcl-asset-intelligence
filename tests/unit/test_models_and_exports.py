"""Unit tests for model registry validation, classification handling, Excel, and GIS exports."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import openpyxl
import pytest

from backend.app.engines.classification.attribute_inference import infer_optional_attributes
from backend.app.engines.classification.pole_classifier import classify_physical_pole
from backend.app.engines.export.excel_exporter import (
    export_excel_workbook,
    export_technical_excel_workbook,
)
from backend.app.engines.export.gis_exporter import export_csv, export_geojson, export_kml
from backend.app.engines.models.base import (
    AttributePredictionResult,
    BaseAttributeAdapter,
    BaseClassifierAdapter,
    ClassificationPrediction,
    ModelValidationError,
)
from backend.app.engines.models.config_loader import ModelConfigError, ModelSpec, load_models_config
from backend.app.engines.models.registry import ModelRegistry
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.tracker import TrackObservation
from backend.app.engines.tracking.view_selector import SelectedView


class _MockClassifier(BaseClassifierAdapter):
    def __init__(self, spec: ModelSpec, probs: dict[str, float]):
        super().__init__(spec, "cpu")
        self._loaded = True
        self._probs = probs

    def load(self) -> None:
        self._loaded = True

    def classify(self, full_image_bgr: np.ndarray, top_region_bgr=None) -> ClassificationPrediction:
        pred = max(self._probs, key=lambda k: self._probs[k])
        return ClassificationPrediction(
            predicted_class=pred,
            confidence=self._probs[pred],
            probabilities=self._probs,
            model_name=self.spec.name,
            model_version="mock-v1",
            used_top_region=top_region_bgr is not None,
        )


class _MockAttrAdapter(BaseAttributeAdapter):
    def __init__(self, spec: ModelSpec):
        super().__init__(spec, "cpu")
        self._loaded = True

    def load(self) -> None:
        self._loaded = True

    def predict_attribute(self, crop_bgr: np.ndarray) -> AttributePredictionResult:
        return AttributePredictionResult(
            attribute_name=self.spec.attribute_name or self.spec.name,
            predicted_value="psc",
            confidence=0.92,
            model_name=self.spec.name,
            model_version="attr-v1",
            availability_status="available",
        )


def test_models_config_validation_and_missing_weights(tmp_path):
    bad_cfg = tmp_path / "bad_models.yaml"
    bad_cfg.write_text(
        """
version: "1.0"
models:
  pole_classifier:
    name: "pole_classifier"
    task: "classification"
    architecture: "hierarchical_convnext_tiny"
    format: "pth"
    weights_path: "models/classification/pole_classifier.pth"
    input_width: 224
    input_height: 224
    class_mapping:
      0: "11kv_pole"
      1: "wrong_class"
""",
        encoding="utf-8",
    )
    with pytest.raises(ModelConfigError):
        load_models_config(bad_cfg)

    missing_cfg = tmp_path / "missing_models.yaml"
    missing_cfg.write_text(
        """
version: "1.0"
models:
  pole_detector:
    name: "pole_detector"
    task: "detection"
    architecture: "rtdetr"
    format: "pt"
    weights_path: "models/detection/nonexistent_detector.pt"
    input_width: 1280
    input_height: 1280
    class_mapping:
      0: "electrical_pole"
  pole_classifier:
    name: "pole_classifier"
    task: "classification"
    architecture: "hierarchical_convnext_tiny"
    format: "pth"
    weights_path: "models/classification/nonexistent_classifier.pth"
    input_width: 384
    input_height: 768
    class_mapping:
      0: "11kv_pole"
      1: "33kv_pole"
      2: "dtc"
      3: "lt_pole"
""",
        encoding="utf-8",
    )
    reg = ModelRegistry(config_path=missing_cfg)
    avail = reg.check_availability()
    assert avail["config_valid"] is True
    assert avail["inference_ready"] is False
    assert "pole_detector" in avail["required_missing"]
    assert "pole_classifier" in avail["required_missing"]
    assert avail["models"]["pole_detector"]["readiness_state"] == "Missing"
    assert avail["models"]["pole_classifier"]["readiness_state"] == "Missing"


def test_classification_confidence_context_mismatch_and_optional_attributes(tmp_path):
    crop_path = tmp_path / "cls.jpg"
    cv2.imwrite(str(crop_path), np.full((64, 64, 3), 180, dtype=np.uint8))

    spec = ModelSpec(
        name="pole_classifier",
        task="classification",
        architecture="hierarchical_convnext_tiny",
        format="pth",
        weights_path="models/classification/pole_classifier.pth",
        input_width=224,
        input_height=224,
        class_mapping={0: "11kv_pole", 1: "33kv_pole", 2: "dtc", 3: "lt_pole"},
    )
    obs = TrackObservation(0, 0, 0.0, "00:00:00.000", [10, 10, 50, 50], 0.9, "electrical_pole", "c.mp4", 1, 640, 480, 50.0, crop_path=str(crop_path))
    asset = PhysicalPoleAsset("POLE-0001", [1], [obs], "confident")
    view = SelectedView("classification_view", 0, 0, 0.0, "00:00:00.000", "c.mp4", [10, 10, 50, 50], 0.9, 0.8, "test", str(crop_path))

    # Prediction: lt_pole in HT workspace -> contextual mismatch flagged, prediction NOT overridden
    clf = _MockClassifier(spec, {"11kv_pole": 0.10, "33kv_pole": 0.05, "dtc": 0.05, "lt_pole": 0.80})
    res = classify_physical_pole(asset, view, clf, network_type="HT")
    assert res.predicted_class == "lt_pole"
    assert res.contextual_mismatch is True
    assert res.review_required is True

    # Low confidence -> review_required
    clf_low = _MockClassifier(spec, {"11kv_pole": 0.40, "33kv_pole": 0.35, "dtc": 0.15, "lt_pole": 0.10})
    res_low = classify_physical_pole(asset, view, clf_low, network_type="HT")
    assert res_low.review_required is True

    # Optional attribute models: one available, one unavailable
    mat_spec = ModelSpec(
        name="pole_material",
        task="attribute",
        attribute_name="pole_material",
        architecture="classifier",
        format="pth",
        weights_path="models/attributes/pole_material.pth",
        required=False,
        input_width=224,
        input_height=224,
        class_mapping={0: "rsj", 1: "psc"},
    )
    tx_spec = ModelSpec(
        name="transformer_attributes",
        task="attribute",
        attribute_name="transformer_mount_type",
        architecture="classifier",
        format="pth",
        weights_path="models/attributes/tx.pth",
        required=False,
        input_width=224,
        input_height=224,
        class_mapping={0: "single_pole_mounted"},
    )
    attrs = infer_optional_attributes(view, [_MockAttrAdapter(mat_spec)], [mat_spec, tx_spec])
    by_name = {a.attribute_name: a for a in attrs}
    assert by_name["pole_material"].predicted_value == "psc"
    assert by_name["pole_material"].availability_status == "available"
    assert by_name["transformer_mount_type"].predicted_value is None
    assert by_name["transformer_mount_type"].availability_status == "unavailable"


def test_excel_and_gis_exports(tmp_path):
    img_path = tmp_path / "thumb.jpg"
    cv2.imwrite(str(img_path), np.full((100, 100, 3), 90, dtype=np.uint8))

    rows = [
        {
            "asset_id": "POLE-0001",
            "substation_name": "Sub A",
            "substation_code": "S01",
            "feeder_name": "Fdr 1",
            "feeder_code": "F01",
            "network_type": "HT",
            "survey_run_id": "run-1",
            "predicted_asset_class": "11kv_pole",
            "detection_confidence": 0.91,
            "classification_confidence": 0.87,
            "latitude": 19.837214,
            "longitude": 75.869283,
            "coordinate_method": "neighbouring_gps_consistency",
            "coordinate_status": "estimated",
            "coordinate_quality_score": 0.85,
            "gps_dispersion_meters": 1.2,
            "pole_material": None,
            "material_confidence": None,
            "additional_attributes": None,
            "top_view_image": str(img_path),
            "classification_image": str(img_path),
            "is_valid_top_view": True,
            "source_video": "clip1.MP4",
            "source_srt": "clip1.SRT",
            "source_frame_index": 12,
            "global_frame_index": 12,
            "recording_timestamp": "2026-10-15T10:30:36",
            "review_required": False,
            "review_reason": None,
            "detection_model_version": "det-v1",
            "classification_model_version": "cls-v1",
        },
        {
            "asset_id": "POLE-0002",
            "substation_name": "Sub A",
            "substation_code": "S01",
            "feeder_name": "Fdr 1",
            "feeder_code": "F01",
            "network_type": "HT",
            "survey_run_id": "run-1",
            "predicted_asset_class": "33kv_pole",
            "detection_confidence": 0.72,
            "classification_confidence": 0.52,
            "latitude": None,
            "longitude": None,
            "coordinate_method": "neighbouring_gps_consistency",
            "coordinate_status": "unavailable",
            "coordinate_quality_score": 0.0,
            "gps_dispersion_meters": None,
            "pole_material": None,
            "additional_attributes": None,
            "top_view_image": None,
            "classification_image": None,
            "source_video": "clip1.MP4",
            "source_srt": None,
            "source_frame_index": 40,
            "global_frame_index": 40,
            "recording_timestamp": None,
            "review_required": True,
            "review_reason": "Telemetry unavailable",
            "detection_model_version": "det-v1",
            "classification_model_version": "cls-v1",
        },
    ]

    xlsx_out = export_excel_workbook(
        tmp_path / "asset_inventory.xlsx",
        asset_rows=rows,
        processing_summary={"survey_run_id": "run-1", "stages": [{"stage_name": "input_scan", "status": "completed"}]},
        source_files_rows=[{"session_id": "session_001", "pair_id": 1, "filename": "clip1", "status": "processed"}],
        quality_issues=[{"category": "sync", "severity": "warning", "source": "clip1", "message": "test", "details": {}}],
    )
    wb = openpyxl.load_workbook(xlsx_out)
    assert wb.sheetnames == ["Asset Inventory"]
    ws = wb["Asset Inventory"]
    assert ws.max_row == 3  # header + 2 assets
    assert ws.max_column == 22
    headers = [ws.cell(row=1, column=i).value for i in range(1, 23)]
    assert headers == [
        "Asset ID",
        "Substation Name",
        "Substation Code",
        "Feeder Name",
        "Feeder Code",
        "Predicted Class",
        "Detection Confidence",
        "Classification Confidence",
        "Pole Material",
        "Material Confidence",
        "Latitude",
        "Longitude",
        "Coordinate Quality Score",
        "Pole Image",
        "Top View Image",
        "Source Video",
        "Source SRT",
        "Source Frame Index",
        "Global Frame Index",
        "Recording Timestamp",
        "Review Required",
        "Review Reason",
    ]
    assert isinstance(ws["K2"].value, float) and abs(ws["K2"].value - 19.837214) < 1e-6
    assert ws["K3"].value is None  # Never substituted with 0!
    assert ws["U2"].value == "No"
    assert ws["U3"].value == "Yes"
    assert ws.auto_filter.ref == "A1:V3"
    assert len(ws._images) == 2

    # Invalid top view must NOT be embedded as Top View Image
    rows_invalid_top = [{**rows[0], "is_valid_top_view": False}]
    xlsx_no_top = export_excel_workbook(
        tmp_path / "asset_inventory_no_top.xlsx",
        asset_rows=rows_invalid_top,
        processing_summary={},
        source_files_rows=[],
        quality_issues=[],
    )
    wb_no_top = openpyxl.load_workbook(xlsx_no_top)
    assert len(wb_no_top["Asset Inventory"]._images) == 1  # only Pole Image

    tech_out = export_technical_excel_workbook(
        tmp_path / "technical_report.xlsx",
        asset_rows=rows,
        processing_summary={"survey_run_id": "run-1", "stages": [{"stage_name": "export_inventory", "status": "completed"}]},
        source_files_rows=[{"session_id": "session_001", "pair_id": 1, "filename": "clip1", "status": "processed"}],
        quality_issues=[{"category": "sync", "severity": "warning", "source": "clip1", "message": "test", "details": {}}],
    )
    wb_tech = openpyxl.load_workbook(tech_out)
    assert wb_tech.sheetnames == [
        "Review Required",
        "Processing Summary",
        "Source Files",
        "Quality Report",
    ]
    assert wb_tech["Review Required"].max_row == 2  # header + POLE-0002

    csv_out = export_csv(rows, tmp_path / "assets.csv")
    assert csv_out.is_file()

    geojson_out = export_geojson(rows, tmp_path / "assets.geojson")
    gj = json.loads(geojson_out.read_text(encoding="utf-8"))
    assert len(gj["features"]) == 1  # POLE-0002 excluded because coords unavailable
    assert gj["features"][0]["geometry"]["coordinates"] == [75.869283, 19.837214]

    kml_out = export_kml(rows, tmp_path / "assets.kml")
    root = ET.fromstring(kml_out.read_text(encoding="utf-8"))
    coords_text = root.find(".//{http://www.opengis.net/kml/2.2}coordinates").text
    assert coords_text.startswith("75.8692830,19.8372140,0")
