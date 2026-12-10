"""Regression tests for MSEDCL Unified 115-Column Excel Business Rule Update."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import openpyxl
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import settings
from backend.app.database.models import AttributePredictionRecord, PhysicalAsset
from backend.app.database.session import Base
from backend.app.engines.classification.attribute_inference import infer_optional_attributes
from backend.app.engines.export.final_export_packager import generate_final_export_package
from backend.app.engines.export.unified_schema import (
    EXPECTED_CATEGORY_COLUMN_COUNTS,
    VLM_OWNED_COLUMNS,
    compute_category_column_coverage_report,
    extract_input_folder_basename,
    get_category_columns,
    load_unified_excel_schema,
    map_asset_to_unified_row,
    map_asset_with_provenance,
)
from backend.app.engines.models.base import AttributePredictionResult, BaseAttributeAdapter
from backend.app.engines.models.config_loader import ModelSpec
from backend.app.engines.tracking.view_selector import SelectedView
from backend.app.repositories import pipeline_repository as repo


def _img(tmp_path: Path, name: str) -> Path:
    p = tmp_path / name
    cv2.imwrite(str(p), np.full((200, 90, 3), 140, dtype=np.uint8))
    return p


class _DummyMatAdapter(BaseAttributeAdapter):
    def __init__(self, pred_val: str, conf: float) -> None:
        spec = ModelSpec(
            name="pole_material",
            task="attribute",
            attribute_name="pole_material",
            architecture="classifier",
            format="pth",
            weights_path="models/attributes/pole_material/best.pth",
            input_width=224,
            input_height=224,
            confidence_threshold=0.50,
            model_version="test",
            class_mapping={0: "rsj", 1: "psc"},
        )
        super().__init__(spec, "cpu")
        self._loaded = True
        self._val = pred_val
        self._conf = conf

    def load(self) -> None:
        self._loaded = True

    def predict_attribute(self, crop_bgr: np.ndarray) -> AttributePredictionResult:
        return AttributePredictionResult(
            attribute_name="pole_material",
            predicted_value=self._val,
            confidence=self._conf,
            model_name="pole_material",
            model_version="test",
            availability_status="available",
        )


def test_input_folder_basename_extraction_windows_linux_and_missing() -> None:
    """Extract only the original folder basename across Windows/Linux paths cleanly."""
    assert extract_input_folder_basename(r"D:\MSEDCL\Motibagh\Dukhi_Nagari\Itwara") == ("Itwara", None)
    assert extract_input_folder_basename("D:\\MSEDCL\\Itwara\\") == ("Itwara", None)
    assert extract_input_folder_basename("/mnt/surveys/Motibagh/Chandan_Jira/") == ("Chandan_Jira", None)
    assert extract_input_folder_basename(None) == (None, "missing_original_input_folder")
    assert extract_input_folder_basename("  TBD  ") == (None, "missing_original_input_folder")
    assert extract_input_folder_basename("D:\\") == (None, "input_folder_has_no_basename")


def test_all_sheet1_rules_across_all_4_categories_and_preserved_logic(tmp_path: Path) -> None:
    """Verify Sheet1 category schemas (81/107), defaults, VLM blanks, and preserved logic via openpyxl."""
    schema = load_unified_excel_schema()
    ht_headers = [str(c["header"]) for c in get_category_columns(schema, "HT")]
    lt_headers = [str(c["header"]) for c in get_category_columns(schema, "LT")]
    dtc_headers = [str(c["header"]) for c in get_category_columns(schema, "DTC")]
    htlt_headers = [str(c["header"]) for c in get_category_columns(schema, "HTLT")]
    assert len(ht_headers) == 81
    assert len(dtc_headers) == 81
    assert len(htlt_headers) == 81
    assert len(lt_headers) == 107
    assert "line_master_numer_of_circuits" in lt_headers
    assert "dtc_master_code" not in ht_headers and "dtc_master_code" not in dtc_headers and "dtc_master_code" not in htlt_headers

    assert schema["global_defaults"]["scheme_name"] == "RDSS"
    assert schema["global_defaults"]["ownership"] == "MSEDCL"
    assert schema["global_defaults"]["insulator_condition"] == "OK"
    assert schema["global_defaults"]["jumper_condition"] == "Ok"
    assert schema["global_defaults"]["safety_compliance_status"] == "Ok"
    assert schema["category_defaults"]["HT"]["earth"] == "No"
    assert schema["category_defaults"]["LT"]["earth"] == "Yes"
    assert "pole_number_id" in schema["blank_locked_columns"]
    for removed_col in ("scheme_code", "stay_set_provided", "transformer_mounted", "dgps_coordinates", "adjacent_pole_id_prev", "id", "nin", "asset_id", "DTC Code"):
        assert removed_col not in lt_headers

    assets = [
        {
            "asset_id": "POLE-0001",
            "internal_asset_id": "i_11kv",
            "substation_code": "SUB01",
            "feeder_code": "FDR01",
            "source_folder": r"D:\MSEDCL\Motibagh\Dukhi_Nagari\Itwara",
            "predicted_asset_class": "11kv_pole",
            "latitude": 19.83967600,
            "longitude": 75.87764600,
            "coordinate_status": "estimated",
            "pole_material": "rsj",
            "material_status": "available",
            "material_confidence": 0.91,
            "classification_image": str(_img(tmp_path, "p11.jpg")),
            "review_required": False,
        },
        {
            "asset_id": "POLE-0002",
            "internal_asset_id": "i_33kv",
            "substation_code": "SUB01",
            "feeder_code": "FDR01",
            "source_folder": r"D:\MSEDCL\Motibagh\Dukhi_Nagari\Itwara",
            "predicted_asset_class": "33kv_pole",
            "latitude": 19.84010000,
            "longitude": 75.87820000,
            "coordinate_status": "estimated",
            "pole_material": "psc",
            "material_status": "available",
            "material_confidence": 0.88,
            "classification_image": str(_img(tmp_path, "p33.jpg")),
            "review_required": False,
        },
        {
            "asset_id": "POLE-0003",
            "internal_asset_id": "i_lt",
            "substation_code": "SUB02",
            "feeder_code": "FDR02",
            "source_folder": "/data/raw/Itwara_LT/",
            "predicted_asset_class": "lt_pole",
            "latitude": None,  # Missing GPS -> stays genuine None in LT + Location Code X/Y!
            "longitude": None,
            "coordinate_status": "unavailable",
            "pole_material": None,  # Missing material model -> Blank
            "material_status": "unavailable",
            "material_unavailable_reason": "Optional model weights missing",
            "classification_image": str(_img(tmp_path, "plt.jpg")),
            "source_type": "geotagged_images",
            "review_required": False,
        },
        {
            "asset_id": "POLE-0004",
            "internal_asset_id": "i_dtc",
            "substation_code": "SUB01",
            "feeder_code": "FDR01",
            "source_folder": None,  # Missing folder -> landmark & address genuine None
            "predicted_asset_class": "dtc",
            "latitude": 19.84120000,
            "longitude": 75.87930000,
            "coordinate_status": "estimated",
            "pole_material": "rsj",
            "material_status": "uncertain",  # Uncertain material prediction -> Blank!
            "material_confidence": 0.42,
            "classification_image": str(_img(tmp_path, "pdtc.jpg")),
            "review_required": False,
        },
        {
            "asset_id": "POLE-0005",
            "internal_asset_id": "i_htlt",
            "substation_code": "SUB01",
            "feeder_code": "FDR01",
            "source_folder": r"D:\MSEDCL\Motibagh\Dukhi_Nagari\Itwara",
            "predicted_asset_class": "ht_lt_composite",
            "latitude": 19.84250000,
            "longitude": 75.88050000,
            "coordinate_status": "verified",
            "pole_material": "psc",
            "material_manually_verified": True,
            "class_manually_verified": True,
            "review_decision": "corrected",
            "verification_by": "senior_eng",
            "verification_date": "2026-12-08 UTC",
            "classification_image": str(_img(tmp_path, "pcomp.jpg")),
            "review_required": False,
        },
    ]

    pkg = generate_final_export_package(
        survey_run_id="excel-rules-test",
        survey_name="ShouldNotBeUsedAsLandmark",
        out_dir=tmp_path / "exports",
        asset_rows=assets,
        processing_summary={"survey_run_id": "excel-rules-test"},
        source_rows=[],
        quality_issues=[],
        export_policy="approved_only",
    )
    vr = pkg["validation_report"]
    assert vr["validation_passed"] is True
    assert vr["schema_column_counts_by_category"] == EXPECTED_CATEGORY_COLUMN_COUNTS
    assert vr["excel_row_counts_by_category"] == {"HT": 2, "LT": 1, "DTC": 1, "HTLT": 1}
    assert vr["pole_type_unavailable_assets_count"] == 2  # LT missing weights + DTC uncertain
    assert vr["input_folder_metadata_missing_count"] == 1  # DTC missing source_folder

    def _read_rows(cat: str) -> list[dict[str, object]]:
        exp_hdrs = ht_headers if cat != "LT" else lt_headers
        wb = openpyxl.load_workbook(pkg["excel_paths"][cat], data_only=True)
        ws = wb.active
        hdrs = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
        assert hdrs == exp_hdrs
        out = []
        for r in range(2, ws.max_row + 1):
            out.append({hdrs[i]: ws.cell(row=r, column=i + 1).value for i in range(len(hdrs))})
        wb.close()
        return out

    ht_rows = _read_rows("HT")
    assert len(ht_rows) == 2
    for row in ht_rows:
        assert row["landmark"] == "Itwara"
        assert row["address"] == "Itwara"
        assert row["painted_pole_number"] == "Missing"
        assert row["shared_double_supply"] == "No"
        assert row["pole_height"] == 11 and isinstance(row["pole_height"], int)
        assert row["clearance_from_ground"] == 11 and isinstance(row["clearance_from_ground"], int)
        assert row["surveyor_remarks"] == "Good"
        assert row["guarding"] == "No"
        assert row["area_classification"] == "Urban"
        assert row["top_clamp_bracket"] == "Provided"
        assert row["pole_number_marking"] == "Missing"
        assert row["painting_condition"] == "Rusted"
        assert row["insulator_condition"] == "OK"
        assert row["jumper_condition"] == "Ok"
        assert row["safety_compliance_status"] == "Ok"
        assert row["jumper_type"] == "Aluminium"
        for vc in VLM_OWNED_COLUMNS:
            assert row[vc] is None
        assert row["scheme_name"] == "RDSS"
        assert row["earth"] == "No"
        assert row["drone_image_reference"].endswith(".jpg")
    assert ht_rows[0]["voltage_level"] == "11kv"
    assert ht_rows[0]["location_code_x"] == "19.83967600"
    assert ht_rows[0]["location_code_y"] == "75.87764600"
    assert ht_rows[0]["pole_type"] == "RSJ"
    assert ht_rows[1]["voltage_level"] == "33kv"
    assert ht_rows[1]["pole_type"] == "PSC"

    lt_rows = _read_rows("LT")
    assert len(lt_rows) == 1
    lt = lt_rows[0]
    assert lt["landmark"] == "Itwara_LT"
    assert lt["address"] == "Itwara_LT"
    assert lt["location_code_x"] is None
    assert lt["location_code_y"] is None
    assert lt["latitude"] is None and lt["longitude"] is None
    assert lt["painted_pole_number"] == "Missing"
    assert lt["shared_double_supply"] == "No"
    assert lt["pole_type"] is None
    assert lt["pole_height"] == 8 and isinstance(lt["pole_height"], int)
    assert lt["clearance_from_ground"] == 8 and isinstance(lt["clearance_from_ground"], int)
    assert lt["surveyor_remarks"] is None
    assert lt["guarding"] == "Yes"  # Preserved legacy LT rule
    assert lt["area_classification"] == "Urban"  # Preserved legacy rule
    assert lt["top_clamp_bracket"] == "Provided"
    assert lt["pole_number_marking"] == "Missing"
    assert lt["painting_condition"] == "Rusted"
    assert lt["insulator_condition"] == "OK"
    assert lt["jumper_type"] is None
    assert lt["crossing_details"] is None  # Removed Road default -> VLM owned
    assert lt["neutral_provided"] is None  # Removed default -> VLM owned
    assert lt["earth"] == "Yes"
    assert lt["dtc_master_code"] is None  # Never populate "ONLY FOR LT SHEET"

    dtc_rows = _read_rows("DTC")
    assert len(dtc_rows) == 1
    dtc = dtc_rows[0]
    assert dtc["landmark"] is None and dtc["address"] is None
    assert dtc["location_code_x"] == "19.84120000"
    assert dtc["location_code_y"] == "75.87930000"
    assert dtc["shared_double_supply"] is None  # Explicitly "Kept empty for now"
    assert dtc["pole_type"] is None  # 0.42 uncertain rejected cleanly
    assert dtc["pole_height"] == 11 and isinstance(dtc["pole_height"], int)  # Updated 15 -> 11
    assert dtc["clearance_from_ground"] == 11 and isinstance(dtc["clearance_from_ground"], int)
    assert dtc["voltage_level"] == 11 and isinstance(dtc["voltage_level"], int)
    assert dtc["surveyor_remarks"] is None
    assert dtc["guarding"] == "No"  # Preserved legacy DTC rule
    assert dtc["area_classification"] == "Urban"
    assert dtc["jumper_type"] == "Aluminium"
    assert dtc["junction_box_fuse_set"] is None  # Removed DTC Yes -> VLM owned
    assert dtc["crossing_details"] is None

    htlt_rows = _read_rows("HTLT")
    assert len(htlt_rows) == 1
    htlt = htlt_rows[0]
    assert htlt["landmark"] == "Itwara"
    assert htlt["address"] == "Itwara"
    assert htlt["location_code_x"] == "19.84250000"
    assert htlt["location_code_y"] == "75.88050000"
    assert htlt["painted_pole_number"] == "Missing"
    assert htlt["shared_double_supply"] == "Yes"
    assert htlt["pole_type"] == "PSC"
    assert htlt["pole_height"] == 11 and isinstance(htlt["pole_height"], int)
    assert htlt["clearance_from_ground"] == 11 and isinstance(htlt["clearance_from_ground"], int)
    assert htlt["surveyor_remarks"] is None
    assert htlt["guarding"] is None
    assert htlt["area_classification"] == "Urban"
    assert htlt["top_clamp_bracket"] == "Provided"
    assert htlt["pole_number_marking"] == "Missing"
    assert htlt["painting_condition"] == "Rusted"
    assert htlt["insulator_condition"] == "OK"
    assert htlt["jumper_type"] == "Aluminium"
    assert htlt["crossing_details"] is None
    assert htlt["pole_category"] == "HTLT"

    # Never populate placeholder strings in any empty cell across all 4 workbooks
    bad_placeholders = {"None", "none", "NULL", "null", "NaN", "nan", "N/A", "TBD", "Unknown", "VLM", "ONLY FOR LT SHEET", "Kept empty for now", ""}
    for cat in ("HT", "LT", "DTC", "HTLT"):
        for r in _read_rows(cat):
            for col_val in r.values():
                if isinstance(col_val, str):
                    assert col_val not in bad_placeholders


def test_uncertain_material_model_and_db_regeneration_with_category_change(tmp_path: Path) -> None:
    """Verify uncertain material confidence blanks pole_type and DB export regeneration preserves manual corrections."""
    crop = _img(tmp_path, "mat_crop.jpg")
    sv = SelectedView(
        view_type="classification_view",
        frame_index=1,
        source_frame_index=1,
        timestamp_ms=0.0,
        playback_timestamp="00:00:00.000",
        source_video="v.mp4",
        bounding_box=[0, 0, 50, 100],
        detection_confidence=0.9,
        suitability_score=1.0,
        selection_method="test",
        image_path=str(crop),
    )
    res_uncertain = infer_optional_attributes(sv, [_DummyMatAdapter("rsj", 0.38)])
    assert res_uncertain[0].availability_status == "uncertain"
    assert res_uncertain[0].predicted_value is None

    db_file = tmp_path / "excel_regen.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _fk_on(conn, _):
        cur = conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.close()

    Base.metadata.create_all(bind=engine)
    TestSess = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    try:
        with TestSess() as db:
            run = repo.ensure_cli_survey_run(
                db,
                substation_name="Motibagh",
                feeder_name="Dukhi Nagari",
                network_type="HT",
                survey_name="DifferentSurveyTitle",
                source_folder=r"D:\MSEDCL\Motibagh\Dukhi_Nagari\Itwara",
            )
            pa = PhysicalAsset(
                survey_run_id=run.id,
                asset_code="POLE-0001",
                predicted_class="11kv_pole",
                classification_confidence=0.91,
                detection_confidence=0.88,
                latitude=19.839676,
                longitude=75.877646,
                coordinate_status="estimated",
                classification_image_path=str(crop),
                review_required=True,
                association_status="confident",
            )
            db.add(pa)
            db.commit()
            db.refresh(pa)
            db.add(
                AttributePredictionRecord(
                    physical_asset_id=pa.id,
                    attribute_name="pole_material",
                    predicted_value="rsj",
                    confidence=0.40,  # Below 0.50 -> treated unavailable/uncertain at export!
                    model_name="pole_material",
                    model_version="test",
                    availability_status="uncertain",
                )
            )
            db.commit()

            # Authorize manual category change (11kv_pole -> lt_pole) + material (psc) + verified coordinates
            repo.record_manual_review(
                db,
                asset_id=pa.id,
                reviewer="senior_reviewer",
                decision="corrected",
                reviewed_class="lt_pole",
                reviewed_latitude=19.850000,
                reviewed_longitude=75.890000,
                reviewed_material="psc",
            )
            regen = repo.regenerate_exports_from_db(
                db,
                survey_run_id=run.id,
                outputs_root=tmp_path / "outputs",
                processed_root=tmp_path / "processed",
                export_policy="approved_only",
            )
            assert regen["validation_report"]["excel_row_counts_by_category"] == {"HT": 0, "LT": 1, "DTC": 0, "HTLT": 0}
            wb = openpyxl.load_workbook(regen["final_exports"]["excel_paths"]["LT"], data_only=True)
            ws = wb.active
            hdrs = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
            rd = {hdrs[i]: ws.cell(row=2, column=i + 1).value for i in range(len(hdrs))}
            wb.close()
            assert len(hdrs) == 107
            assert rd["landmark"] == "Itwara"
            assert rd["address"] == "Itwara"
            assert rd["pole_type"] == "PSC"
            assert rd["pole_height"] == 8 and rd["clearance_from_ground"] == 8
            assert rd["guarding"] == "Yes"
            assert rd["crossing_details"] is None
            assert rd["location_code_x"] == "19.85000000"
            assert rd["location_code_y"] == "75.89000000"
            assert rd["verification_by"] == "senior_reviewer"

            # Verify dry-run and apply CLI regeneration helper without rerunning inference
            from scripts.regenerate_excel_exports import run_regeneration

            dry = run_regeneration(
                survey_id=run.id,
                apply=False,
                outputs_root=tmp_path / "outputs",
                processed_root=tmp_path / "processed",
                db_session=db,
            )
            assert dry["mode"] == "dry_run"
            assert dry["target_column_counts_by_category"] == {"HT": 81, "LT": 107, "DTC": 81, "HTLT": 81}
            assert dry["estimated_rows_by_category"]["LT"] == 1
    finally:
        engine.dispose()


def test_column_coverage_report_matches_category_counts_without_double_counting() -> None:
    """Each category partitions its exact Sheet1 column count (81 or 107) cleanly without double counting."""
    cov = compute_category_column_coverage_report()
    assert cov["common_columns_count"] == 81
    assert cov["lt_only_columns_count"] == 26
    assert cov["total_unique_columns"] == 107
    assert cov["category_column_counts"] == {"HT": 81, "LT": 107, "DTC": 81, "HTLT": 81}
    for cat in ("HT", "LT", "DTC", "HTLT"):
        c_blk = cov["categories"][cat]
        exp = 107 if cat == "LT" else 81
        assert c_blk["total_columns"] == exp
        assert sum(c_blk["group_counts"].values()) == exp
        all_names = [n for grp in c_blk["group_columns"].values() for n in grp]
        assert len(all_names) == exp
        assert len(set(all_names)) == exp
        assert c_blk["vlm_owned_columns_count"] == 20


def test_manual_conflict_reporting_height_clearance_linkage_and_empty_headers(tmp_path: Path) -> None:
    """Manual overrides conflicting with mandated rules are preserved and reported; empty category sheets have exact headers."""
    schema = load_unified_excel_schema()
    dtc_row = {
        "asset_id": "POLE-DTC-1",
        "substation_code": "S01",
        "feeder_code": "F01",
        "predicted_asset_class": "dtc",
        "manual_field_overrides": {
            "shared_double_supply": "Yes",
            "pole_height": 12,
        },
        "validated_vlm_values": {
            "crossing_details": "Railway",
        },
        "verification_by": "eng_audit",
    }
    vals, prov, conflicts = map_asset_with_provenance(
        dtc_row,
        workbook_category="DTC",
        exported_image_filename="orig_dtc.jpg",
        schema=schema,
    )
    assert len(vals) == 81
    assert vals["shared_double_supply"] == "Yes"
    assert prov["shared_double_supply"] == "authorized_manual_correction"
    assert vals["pole_height"] == 12
    assert vals["clearance_from_ground"] == 12
    assert prov["clearance_from_ground"] == "derived_field"
    assert vals["crossing_details"] == "Railway"
    assert prov["crossing_details"] == "validated_vlm_result"
    assert any(c["field"] == "shared_double_supply" for c in conflicts)

    # Empty category exports must emit valid header-only sheets with exact category columns
    pkg = generate_final_export_package(
        survey_run_id="empty-cat-test",
        survey_name="EmptyCats",
        out_dir=tmp_path / "out_empty",
        asset_rows=[
            {
                "asset_id": "POLE-1",
                "substation_code": "S1",
                "feeder_code": "F1",
                "predicted_asset_class": "11kv_pole",
                "classification_image": str(_img(tmp_path, "ht_only.jpg")),
            }
        ],
        processing_summary={"survey_run_id": "empty-cat-test"},
        source_rows=[],
        quality_issues=[],
        export_policy="draft_include_proposed",
    )
    for cat, exp_c in (("HT", 81), ("LT", 107), ("DTC", 81), ("HTLT", 81)):
        wb = openpyxl.load_workbook(pkg["excel_paths"][cat], data_only=True)
        ws = wb.active
        assert ws.max_column == exp_c
        assert ws.max_row == (2 if cat == "HT" else 1)
        wb.close()
