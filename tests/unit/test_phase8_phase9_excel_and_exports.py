"""Phase 8 & 9 unit tests: unified 115-col Excel schema, category routing, image/ZIP packager, and reconciliation."""

from __future__ import annotations

import copy
import zipfile
from pathlib import Path

import cv2
import numpy as np
import openpyxl
import pytest

from backend.app.engines.export.final_export_packager import generate_final_export_package
from backend.app.engines.export.unified_schema import (
    EXPECTED_CATEGORY_COLUMN_COUNTS,
    export_unified_category_workbook,
    get_category_columns,
    load_unified_excel_schema,
    map_asset_to_unified_row,
)


def _img(tmp_path: Path, name: str, w: int = 120, h: int = 340) -> Path:
    p = tmp_path / name
    cv2.imwrite(str(p), np.full((h, w, 3), 120, dtype=np.uint8))
    return p


def test_unified_sheet1_category_schema_validation_and_mapping_rules(tmp_path: Path):
    schema = load_unified_excel_schema()
    ht_headers = [c["header"] for c in get_category_columns(schema, "HT")]
    lt_headers = [c["header"] for c in get_category_columns(schema, "LT")]
    dtc_headers = [c["header"] for c in get_category_columns(schema, "DTC")]
    htlt_headers = [c["header"] for c in get_category_columns(schema, "HTLT")]
    assert len(ht_headers) == len(set(ht_headers)) == 81
    assert len(dtc_headers) == len(set(dtc_headers)) == 81
    assert len(htlt_headers) == len(set(htlt_headers)) == 81
    assert len(lt_headers) == len(set(lt_headers)) == 107
    assert lt_headers[-1] == "line_master_feeder_info"
    assert "pole_number_id" in ht_headers

    # Duplicate header detection
    bad_schema = copy.deepcopy(schema)
    bad_schema["common_columns"].append({"header": "substation_code", "data_type": "text"})
    import yaml

    bad_p = tmp_path / "bad_schema.yaml"
    bad_p.write_text(yaml.safe_dump(bad_schema), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate column header"):
        load_unified_excel_schema(bad_p)

    # Map HT 33kV pole with formula-injection hazard text, PSC material, and drone-derived coordinates
    row_ht = {
        "asset_id": "POLE-0001",
        "internal_asset_id": "pole_int_abc",
        "substation_code": "=SUB01",
        "feeder_code": "FDR01",
        "predicted_asset_class": "33kv_pole",
        "latitude": 19.837214123,
        "longitude": 75.869283987,
        "coordinate_status": "estimated",
        "pole_material": "psc",
    }
    vals, prov = map_asset_to_unified_row(
        row_ht,
        workbook_category="HT",
        exported_image_filename="s1_POLE-0001_33kv_pole.jpg",
        schema=schema,
    )
    assert vals["pole_number_id"] is None
    assert "id" not in vals and "DTC Code" not in vals
    assert vals["location_code_x"] == "19.83721412"
    assert vals["location_code_y"] == "75.86928399"
    assert vals["altitude"] is None
    assert vals["pole_category"] == "HT"
    assert vals["voltage_level"] == "33kv"
    assert vals["pole_height"] == 11
    assert vals["clearance_from_ground"] == 11
    assert vals["pole_type"] == "PSC"
    assert prov["pole_number_id"] == "blank_locked"
    assert prov["scheme_name"] == "sheet1_business_default"
    assert prov["cross_arm_condition"] == "sheet1_business_default"
    assert prov["location_code_x"] == "geolocation"

    # Malformed "PSJ" must never leak into pole_type
    row_psj = {**row_ht, "pole_material": "PSJ"}
    vals_psj, _ = map_asset_to_unified_row(
        row_psj,
        workbook_category="HT",
        exported_image_filename="s1_POLE-0001_33kv_pole.jpg",
        schema=schema,
    )
    assert vals_psj["pole_type"] is None

    # Formula sanitization on Excel write + empty workbook validity
    wb_path = export_unified_category_workbook(
        tmp_path / "HT_test.xlsx",
        mapped_rows=[vals],
        sheet_name="HT_Pole_Import",
        workbook_category="HT",
        schema=schema,
    )
    wb = openpyxl.load_workbook(wb_path, data_only=True)
    ws = wb.active
    assert ws.max_row == 2
    assert ws.max_column == 81
    assert ws["A2"].value == "'=SUB01"  # Formula injection escaped
    assert not ws._images
    assert not list(ws.merged_cells.ranges)
    wb.close()


def test_phase9_category_exports_images_zips_and_reconciliation(tmp_path: Path):
    p_11 = _img(tmp_path, "full_11.jpg")
    p_33 = _img(tmp_path, "full_33.jpg")
    p_lt = _img(tmp_path, "full_lt.jpg")
    p_dtc = _img(tmp_path, "full_dtc.jpg")
    p_top = _img(tmp_path, "top_view.jpg", 90, 90)  # Must never be exported as pole image!
    p_comp = _img(tmp_path, "full_comp.jpg")

    assets = [
        {
            "asset_id": "POLE-0001",
            "internal_asset_id": "i1",
            "substation_code": "S01",
            "feeder_code": "F01",
            "predicted_asset_class": "11kv_pole",
            "latitude": 19.8371,
            "longitude": 75.8691,
            "coordinate_status": "estimated",
            "classification_image": str(p_11),
            "review_required": False,
        },
        {
            "asset_id": "POLE-0002",
            "internal_asset_id": "i2",
            "substation_code": "S01",
            "feeder_code": "F01",
            "predicted_asset_class": "33kv_pole",
            "latitude": 19.8372,
            "longitude": 75.8692,
            "coordinate_status": "estimated",
            "classification_image": str(p_33),
            "pole_material": "rsj",
            "review_required": False,
        },
        {
            "asset_id": "POLE-0003",
            "internal_asset_id": "i3",
            "substation_code": "S01",
            "feeder_code": "F01",
            "predicted_asset_class": "lt_pole",
            "latitude": None,
            "longitude": None,
            "coordinate_status": "unavailable",
            "classification_image": str(p_lt),
            "review_required": True,
            "review_reason": "No coords",
        },
        {
            "asset_id": "POLE-0004",
            "internal_asset_id": "i4",
            "substation_code": "S01",
            "feeder_code": "F01",
            "predicted_asset_class": "dtc",
            "latitude": 19.8374,
            "longitude": 75.8694,
            "coordinate_status": "estimated",
            "classification_image": str(p_dtc),
            "review_required": False,
        },
        {
            # Top-view filename must NEVER leak into exported image folders; unverified composite must be excluded!
            "asset_id": "POLE-0005",
            "internal_asset_id": "i5",
            "substation_code": "S01",
            "feeder_code": "F01",
            "predicted_asset_class": "ht_lt_composite",
            "classification_image": str(p_top),
            "review_required": True,
        },
        {
            # Manually verified HT-LT composite -> routes cleanly to HTLT workbook & ht_lt_composite folder!
            "asset_id": "POLE-0006",
            "internal_asset_id": "i6",
            "substation_code": "S01",
            "feeder_code": "F01",
            "predicted_asset_class": "ht_lt_composite",
            "classification_image": str(p_comp),
            "class_manually_verified": True,
            "review_decision": "corrected",
            "verification_by": "eng1",
            "verification_date": "2026-12-06 UTC",
            "review_required": False,
        },
    ]

    pkg = generate_final_export_package(
        survey_run_id="run12345-uuid",
        survey_name="TestSurvey",
        out_dir=tmp_path / "out",
        asset_rows=assets,
        processing_summary={"survey_run_id": "run12345-uuid"},
        source_rows=[],
        quality_issues=[],
        export_policy="draft_include_proposed",
    )
    vr = pkg["validation_report"]
    assert vr["validation_passed"] is True
    assert vr["schema_column_counts_by_category"] == EXPECTED_CATEGORY_COLUMN_COUNTS
    assert vr["excel_row_counts_by_category"] == {"HT": 2, "LT": 1, "DTC": 1, "HTLT": 1}
    assert vr["excluded_assets_count"] == 1  # POLE-0005 unverified composite excluded
    assert vr["image_counts_by_category"]["all_poles"] == 5
    assert vr["missing_image_refs_count"] == 0
    assert vr["duplicate_asset_references"] == 0

    # Verify category-specific column counts (HT/DTC/HTLT = 81; LT = 107) & zero embedded images
    for cat, xp in pkg["excel_paths"].items():
        wb = openpyxl.load_workbook(xp, data_only=True)
        ws = wb.active
        hdrs = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
        assert len(hdrs) == EXPECTED_CATEGORY_COLUMN_COUNTS[cat]
        assert len(set(hdrs)) == len(hdrs)
        assert not ws._images
        wb.close()

    # Check complete ZIP package excludes weights/db/videos and includes all deliverables
    comp_zip = Path(pkg["zip_paths"]["complete_survey_deliverables"])
    with zipfile.ZipFile(comp_zip) as zf:
        names = zf.namelist()
        assert "excel/HT_pole_import.xlsx" in names
        assert "excel/HT_LT_composite_pole_import.xlsx" in names
        assert "gis/assets.geojson" in names
        assert "reports/export_validation_report.json" in names
        assert not any(n.endswith((".pt", ".pth", ".db", ".mp4")) for n in names)

    ht_zip = Path(pkg["zip_paths"]["images_ht_combined"])
    with zipfile.ZipFile(ht_zip) as zf:
        assert len(zf.namelist()) == 2  # 11kV + 33kV

    # Approved-only policy excludes unreviewed LT asset cleanly
    pkg_app = generate_final_export_package(
        survey_run_id="run12345-uuid",
        survey_name="TestSurvey",
        out_dir=tmp_path / "out",
        asset_rows=assets,
        processing_summary={"survey_run_id": "run12345-uuid"},
        source_rows=[],
        quality_issues=[],
        export_policy="approved_only",
    )
    assert pkg_app["validation_report"]["excel_row_counts_by_category"] == {"HT": 2, "LT": 0, "DTC": 1, "HTLT": 1}
    assert pkg_app["validation_report"]["export_version"] == 2
