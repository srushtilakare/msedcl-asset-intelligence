# MSEDCL Asset Intelligence — Excel Schema Migration Report (v3.0 -> v4.0)

**Authoritative Source:** `Attribute Details.xlsx` (**Sheet1 ONLY** — Sheet2 excluded)  
**Target Exports:**
- `HT_pole_import.xlsx` (**81 columns** — Common Schema)
- `LT_pole_import.xlsx` (**107 columns** — 81 Common + 26 LT-Only Attributes)
- `DTC_import.xlsx` (**81 columns** — Common Schema)
- `HT_LT_composite_pole_import.xlsx` (**81 columns** — Common Schema)

---

## 1. Previous Schema Summary (v3.0)

Prior to this migration, [configs/unified_excel_schema.yaml](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/configs/unified_excel_schema.yaml) (`version: "3.0"`) enforced an **identical 115-column unified schema** (`substation_code` .. `DTC Code`) across all four category workbooks (`HT`, `LT`, `DTC`, `HTLT`), with `location_code_x = longitude`, `location_code_y = latitude`, `DTC` height = `15`, `HTLT` height = blank, and automatic defaults on fields now reassigned to downstream VLM (`crossing_details = "Road"` in LT, `neutral_provided = "No"/"Yes"` in HT/LT, `junction_box_fuse_set = "Yes"` in DTC).

---

## 2. New Sheet1 Schema Summary (v4.0)

- **Schema Architecture:** Single centralized YAML configuration ([configs/unified_excel_schema.yaml](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/configs/unified_excel_schema.yaml), `version: "4.0"`) separating `common_columns` (81 ordered headers) and `lt_only_columns` (26 ordered headers, appended only in `LT`), eliminating schema duplication.
- **Exact Spelling Preserved:** `line_master_numer_of_circuits` is preserved verbatim from Sheet1 without auto-correction.
- **Database Preservation:** No underlying SQLite database tables, video/image pipelines, ML model weights, confidence thresholds, or historical `data/outputs/*` deliverables were deleted or altered.

---

## 3. Attribute Diff Summary (115 v3.0 -> 107 Unique v4.0 Attributes)

- **Retained Verbatim (82 attributes):** 80 in `common_columns` (`substation_code` .. `safety_compliance_status` excluding `next_pole_id`) plus 2 in `lt_only_columns` (`dtc_master_name`, `dtc_master_display_name`).
- **Removed from Export (33 legacy attributes):** `scheme_code`, `stay_set_provided`, `transformer_mounted`, `conductor_type`, `no_of_insulators`, `dtc_id`, `pole_application`, `pole_class`, `foundation_type`, `base_condition`, `guy_stay_wire_condition`, `earthing_provided`, `earthing_resistance`, `line_angle`, `line_type`, `conductor_size`, `circuit_configuration`, `span_length`, `dgps_coordinates`, `adjacent_pole_id_prev`, `adjacent_pole_id_next`, `feeder_route_name`, `remarks_observation`, `division`, `sub_division`, `section`, `line_staff_name`, `id`, `nin`, `asset_id`, `feeder_id`, `site_id`, `DTC Code`.
- **Newly Added in Export (25 attributes):** `next_pole_id` (common #59) plus 24 new `lt_only_columns` (`dtc_master_code`, `dtc_master_capacity`, `dtc_master_number_of_lt_circuits`, `dtc_master_high_voltage_side_kv`, `dtc_master_low_voltage_side_volts_kv`, `line_master_code`, `line_master_name`, `line_master_display_name`, `line_master_conductor_type`, `line_master_conductor_material`, `line_master_conductor_size`, `line_master_number_of_conductors`, `line_master_phase`, `line_master_conductor_category`, `line_master_feeder_type`, `line_master_feeder_feeding_type`, `line_master_numer_of_circuits`, `line_master_flag`, `line_master_length_of_conductor`, `line_master_feeder_category`, `line_master_network_topology`, `line_master_electric_trace_weight`, `line_master_feeder_id_2`, `line_master_feeder_info`).

---

## 4. Old-to-New Field Mapping & Semantic Reconciliation

| Old Schema / Business Name | New Sheet1 Column | Category Applicability | Reconciliation Rule |
|---|---|---|---|
| `Painted Pole No` | `painted_pole_number` | HT, LT, DTC, HTLT | Common default `"Missing"` |
| `Location Code X` (`longitude` in v3.0) | `location_code_x` | HT, LT, DTC, HTLT | Updated to **Latitude** (8 decimals, no CRS conversion) |
| `Location Code Y` (`latitude` in v3.0) | `location_code_y` | HT, LT, DTC, HTLT | Updated to **Longitude** (8 decimals, no CRS conversion) |
| `adjacent_pole_id_prev` | `previous_pole_id` | HT, LT, DTC, HTLT | Removed `adjacent_pole_id_prev`; `previous_pole_id` stays empty |
| `adjacent_pole_id_next` | `next_pole_id` | HT, LT, DTC, HTLT | Replaced by `next_pole_id` (kept empty; never inferred) |
| `earthing_provided` | `earth` | HT, LT, DTC, HTLT | Removed `earthing_provided`; `earth` carries Sheet1 rule (`HT: No`, `LT: Yes`, others blank) |
| `Pole Type` / `pole_material` | `pole_type` | HT, LT, DTC, HTLT | Preserved ConvNeXt `RSJ` / `PSC` / manual override (blank if absent) |
| `Pole Height Updation` | `pole_height` | HT, LT, DTC, HTLT | `HT: 11`, `LT: 8`, `DTC: 11` (was 15), `HTLT: 11` (was blank) |
| `Clearance From Ground` | `clearance_from_ground` | HT, LT, DTC, HTLT | Derived directly from effective `pole_height` |
| `Surveyor Remarks` | `surveyor_remarks` | HT, LT, DTC, HTLT | `HT: "Good"`; `LT`/`DTC`/`HTLT`: blank |
| `Top Clamp Bracket` | `top_clamp_bracket` | HT, LT, DTC, HTLT | Common default `"Provided"` |
| `Pole Number Marking` | `pole_number_marking` | HT, LT, DTC, HTLT | Common default `"Missing"` |
| `Painting Condition` | `painting_condition` | HT, LT, DTC, HTLT | Common default `"Rusted"` |
| `Insulator Condition` | `insulator_condition` | HT, LT, DTC, HTLT | Common default `"OK"` (uppercase `OK`) |
| `Jumper Type` | `jumper_type` | HT, LT, DTC, HTLT | `HT: "Aluminium"`, `LT: blank`, `DTC: "Aluminium"`, `HTLT: "Aluminium"` |
| `Crossing Details` | `crossing_details` | HT, LT, DTC, HTLT | Reassigned to **VLM** (`LT` `"Road"` default removed -> blank) |
| `neutral_provided` (v3.0 `No`/`Yes`) | `neutral_provided` | HT, LT, DTC, HTLT | Reassigned to **VLM** (v3.0 defaults removed -> blank) |
| `junction_box_fuse_set` (v3.0 DTC `"Yes"`) | `junction_box_fuse_set` | HT, LT, DTC, HTLT | Reassigned to **VLM** (v3.0 DTC default removed -> blank) |
| `dgps_coordinates`, `DTC Code`, `id`, `nin`, `asset_id`, `feeder_id`, `site_id`, `pole_application`, `line_type`, `foundation_type`, `base_condition`, etc. | *(Removed)* | None | Excluded from all exported workbooks cleanly |

---

## 5. Category-Specific Schema Definitions

| Category | Workbook Filename | Worksheet Title | Total Columns | Schema Structure |
|---|---|---|---|---|
| **HT** (`11kv_pole`, `33kv_pole`) | `HT_pole_import.xlsx` | `HT_Pole_Import` | **81** | 81 ordered `common_columns` |
| **LT** (`lt_pole`) | `LT_pole_import.xlsx` | `LT_Pole_Import` | **107** | 81 ordered `common_columns` + 26 ordered `lt_only_columns` |
| **DTC** (`dtc`) | `DTC_import.xlsx` | `DTC_Import` | **81** | 81 ordered `common_columns` |
| **HT-LT Composite** (`ht_lt_composite`) | `HT_LT_composite_pole_import.xlsx` | `HT_LT_Composite_Import` | **81** | 81 ordered `common_columns` |

- Empty categories still generate valid header-only `.xlsx` workbooks with exact category columns (`81` or `107`), zero embedded images, and zero merged cells.
- `final_exports/` structure (`excel/`, `images/`, `review/`, `gis/`, `reports/`, `downloads/`) and all 9 ZIP packages remain unchanged.

---

## 6. Files Created and Modified

- [configs/unified_excel_schema.yaml](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/configs/unified_excel_schema.yaml) — v4.0 Sheet1 modular config (`common_columns`, `lt_only_columns`, `category_schemas`, `vlm_owned_columns`, `explicit_blank_rules`, `preserved_legacy_rules`, updated defaults).
- [backend/app/engines/export/unified_schema.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/export/unified_schema.py) — Category-aware validation, `get_category_columns()`, `map_asset_with_provenance()` (with manual conflict tracking & height-clearance derivation), `export_unified_category_workbook(..., workbook_category=...)`, and updated `compute_category_column_coverage_report()`.
- [backend/app/engines/export/final_export_packager.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/export/final_export_packager.py) — Per-category header reconciliation, VLM placeholder check, `reports/schema_mapping_provenance_report.json`, and `schema_column_counts_by_category` in `export_validation_report.json`.
- [scripts/regenerate_excel_exports.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/scripts/regenerate_excel_exports.py) — CLI export-only regeneration script (`--dry-run` and `--apply` with automatic backup of prior `final_exports`).
- [frontend/components/exports/ExportsAndExcelPanel.tsx](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/components/exports/ExportsAndExcelPanel.tsx), [frontend/types/index.ts](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/types/index.ts), [frontend/tests/frontend.test.mjs](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/frontend/tests/frontend.test.mjs) — Displays `HT/DTC/Composite: 81 cols` and `LT: 107 cols` instead of `115 columns`.
- Updated regression test suites: [test_excel_business_rules_update.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/tests/unit/test_excel_business_rules_update.py), [test_phase8_phase9_excel_and_exports.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/tests/unit/test_phase8_phase9_excel_and_exports.py), [test_final_e2e_smoke.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/tests/integration/test_final_e2e_smoke.py), [test_geotagged_images_e2e.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/tests/integration/test_geotagged_images_e2e.py), [test_runtime_detection_and_deduplication_e2e.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/tests/integration/test_runtime_detection_and_deduplication_e2e.py), [test_accuracy_improvement_regression.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/tests/unit/test_accuracy_improvement_regression.py), [test_detection_confidence_filtering.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/tests/unit/test_detection_confidence_filtering.py), [test_geolocation_regression_fix.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/tests/unit/test_geolocation_regression_fix.py), [test_dji_multi_view_images.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/tests/unit/test_dji_multi_view_images.py).

---

## 7. Existing Survey Export Regeneration Instructions

Regenerate exports from existing SQLite records **without rerunning AI inference**:

```powershell
# 1. Non-destructive inspection (--dry-run)
.venv\Scripts\python.exe scripts/regenerate_excel_exports.py --survey-id <SURVEY_ID> --dry-run

# 2. Apply regeneration (automatically backs up existing final_exports before overwriting)
.venv\Scripts\python.exe scripts/regenerate_excel_exports.py --survey-id <SURVEY_ID> --apply --export-policy draft_include_proposed
```

Or via FastAPI endpoint: `POST /api/v1/surveys/{survey_id}/exports/regenerate` (and UI **Regenerate Final Exports** button).

---

## 8. Remaining Ambiguities & Limitations

- Downstream VLM integration itself is out of scope; the 20 VLM-owned fields remain genuinely blank until populated via `validated_vlm_values` or authorized manual review.
- `location_code_x = Latitude` and `location_code_y = Longitude` intentionally follow Sheet1 rows 12–13 rather than GIS `(X=lon, Y=lat)` ordering; GIS exports (`assets.geojson`, `assets.kml`) remain unaffected in standard WGS84 `(lon, lat)` order.
- The 26 LT-only `dtc_master_*` and `line_master_*` fields lack upstream master-data integration in SQLite today and therefore export as genuine empty cells until master data or manual overrides are provided.
