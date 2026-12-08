# MSEDCL Asset Intelligence — Unified 115-Column Excel Business Rules Update

**Date:** 2026-12-08  
**Scope:** Incremental business-rule update to **17 columns** of the authoritative 115-column unified MSEDCL export schema ([configs/unified_excel_schema.yaml](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/configs/unified_excel_schema.yaml)), preserving all **98 remaining column mappings**, the exact 115-column order/headers, existing video+SRT & geotagged-image pipelines, detection/classification logic, checkpoints, and all previously completed survey exports in `data/msedcl.db` and `data/outputs/`.

---

## 1. Previously Configured Mappings (Baseline)

Two Excel configuration files exist in the repository:
1. [configs/excel_mapping.yaml](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/configs/excel_mapping.yaml) — Legacy 22-column internal summary workbook (`Asset Inventory`), left unchanged.
2. [configs/unified_excel_schema.yaml](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/configs/unified_excel_schema.yaml) — Authoritative **115-column** downstream MSEDCL import schema (`substation_code` .. `DTC Code`) used across the 4 category workbooks (`HT`, `LT`, `DTC`, `HTLT`).

Prior to this update, the 115-column mapping populated:
- **`global_defaults` (19 columns):** `scheme_name` (`"RDSS"`), `cross_arm_condition` (`"OK"`), `shared` (`"No"`), `pole_muffing` (`"No"`), `pole_condition` (`"Good"`), `guarding` (`"No"`), `ownership` (`"MSEDCL"`), `area_classification` (`"Urban"`), `foundation_type` (`"Concreting"`), `base_condition` (`"Good"`), `anti_climbing_device` (`"Provided"`), `jumper_condition` (`"OK"`), `jumper_type` (`"Aluminium"`), `qr_code_rfid_tag` (`"Not Provided"`), `pole_condition_photo` (`"Yes"`), `rust_corrosion_observed` (`"No"`), `damage_level` (`"None"`), `maintenance_required` (`"No"`), `safety_compliance_status` (`"Compliant"`).
- **`category_defaults`:**
  - `HT`: 7 columns (`pole_category: "HT"`, `pole_application: "Distribution"`, `line_type: "Overhead"`, `pole_height: "11m"`, `earth: "Yes"`, `earthing_provided: "Yes"`, `neutral_provided: "Yes"`).
  - `LT`: 7 columns (`pole_category: "LT"`, `pole_application: "Distribution"`, `line_type: "Overhead"`, `pole_height: "9m"`, `earth: "Yes"`, `earthing_provided: "Yes"`, `neutral_provided: "Yes"`).
  - `DTC`: 5 columns (`pole_category: "DTC"`, `pole_application: "Distribution Transformer Center"`, `pole_height: "14m"`, `transformer_mounted: "Yes"`, `junction_box_fuse_set: "Yes"`).
  - `HTLT`: 4 columns (`pole_category: "HTLT"`, `pole_application: "Combined HT/LT Distribution"`, `line_type: "Overhead"`, `pole_height: "15m"`).
- **Survey & GPS & Model & Review Metadata:** `substation_code`, `feeder_code`, `latitude`, `longitude`, `dgps_coordinates`, `voltage_level` (HT only: `"11kV"`/`"33kV"`), `pole_type`, `drone_image_reference`, `verification_by`, `verification_date`.
- **`blank_pending_columns` (14 columns, including `location_code_x` and `location_code_y`) + `blank_locked_columns` (8 ID/master keys).**

---

## 2. Updated Mappings Summary & Before-and-After Diff (17 Columns Updated, 98 Unchanged)

Only the **17 requested columns** were added or modified. All **98 remaining columns** retain their exact prior mapping rules, blank/locked protections, manual review override precedence, and formula-injection sanitization.

| # | Schema Key | Exact Header | Before Rule (HT / LT / DTC / HTLT) | Updated Rule (HT / LT / DTC / HTLT) | Cell Type / Notes |
|---|---|---|---|---|---|
| 1 | `landmark` | `landmark` | Blank | Input folder basename (from `source_folder`; Blank + warning if missing) across **all 4** | Text (`"Itwara"`) |
| 2 | `address` | `address` | Blank | Input folder basename across **all 4** | Text (`"Itwara"`) |
| 3 | `location_code_x` | `location_code_x` | Blank (`blank_pending_columns`) | Configured `longitude` formatted to **8 decimals** across **all 4** (Blank if no GPS) | Text (`"75.87764600"`); *unverified vs missing template* |
| 4 | `location_code_y` | `location_code_y` | Blank (`blank_pending_columns`) | Configured `latitude` formatted to **8 decimals** across **all 4** (Blank if no GPS) | Text (`"19.83967600"`); *unverified vs missing template* |
| 5 | `painted_pole_number` | `painted_pole_number` | Blank | `"Missing"` across **all 4** | Text |
| 6 | `shared_double_supply` | `shared_double_supply` | Blank | HT: `"No"`, LT: `"No"`, DTC: `"No"`, **HTLT: `"Yes"`** | Text |
| 7 | `pole_type` | `pole_type` | `RSJ` / `PSC` from attribute/review (`None` if missing) | Same `"RSJ"` / `"PSC"`, plus explicit `"uncertain"` (`< 0.50`) / `"unavailable"` rejection -> **Blank** with logged reason | Text (`PSJ` blocked; reviewable) |
| 8 | `pole_height` | `pole_height` | HT: `"11m"`, LT: `"9m"`, DTC: `"14m"`, HTLT: `"15m"` | **HT: `11`, LT: `8`, DTC: `15`, HTLT: Blank (`None`)** | Numeric **`int`** (`data_type: "int"`) |
| 9 | `surveyor_remarks` | `surveyor_remarks` | Blank | **HT: `"Good"`**, LT: Blank, DTC: Blank, HTLT: Blank | Text |
| 10 | `guarding` | `guarding` | `"No"` (`global_defaults` across all 4) | **HT: `"No"`, LT: `"Yes"`, DTC: `"No"`, HTLT: Blank** | Text (moved to `category_defaults`) |
| 11 | `top_clamp_bracket` | `top_clamp_bracket` | Blank | `"Provided"` across **all 4** | Text |
| 12 | `pole_number_marking` | `pole_number_marking` | Blank | `"Missing"` across **all 4** | Text |
| 13 | `painting_condition` | `painting_condition` | Blank | `"Rusted"` across **all 4** | Text (added to `safety_sensitive_default_columns`) |
| 14 | `insulator_condition` | `insulator_condition` | Blank | `"OK"` across **all 4** | Text (added to `safety_sensitive_default_columns`) |
| 15 | `jumper_type` | `jumper_type` | `"Aluminium"` (`global_defaults` across all 4) | **HT: `"Aluminium"`, LT: Blank, DTC: `"Aluminium"`, HTLT: Blank** | Text (moved to `category_defaults`) |
| 16 | `crossing_details` | `crossing_details` | Blank | HT: Blank, **LT: `"Road"`**, DTC: Blank, HTLT: Blank | Text |
| 17 | `clearance_from_ground` | `clearance_from_ground` | Blank | **HT: `11`, LT: `8`, DTC: `15`, HTLT: Blank (`None`)** | Numeric **`int`** (`data_type: "int"`; safety-reviewable) |

### Conflict Resolution & Preservation Verification
- `pole_height` old text defaults (`"11m"`, `"9m"`, `"14m"`, `"15m"`) are superseded by numeric integer defaults (`11`, `8`, `15`, `None`), and `clearance_from_ground` uses the same numeric integer rule without `"m"` units or placeholder text.
- `guarding` and `jumper_type` were removed from `global_defaults` and moved into `category_defaults` so HT/LT/DTC/HTLT overrides work without conflict.
- `location_code_x` and `location_code_y` were removed from `blank_pending_columns` (leaving 12 columns in `blank_pending_columns`).
- `painting_condition`, `insulator_condition`, and `clearance_from_ground` were added to `safety_sensitive_default_columns` so manual edits always take precedence over defaults.
- Placeholder strings (`"None"`, `"none"`, `"NULL"`, `"null"`, `"NaN"`, `"nan"`, `"N/A"`, `"N.A."`, `"TBD"`, `"Unknown"`, `""`) are normalized to `None` (true blank Excel cells) by `_clean_blank_string()`.
- All **98 other columns** (scheme/foundation/earth/neutral/transformer/junction box/review/GIS/ID-locked/VLM-reserved fields) remain untouched and regression-tested.

---

## 3. Files Modified & Created

1. [configs/unified_excel_schema.yaml](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/configs/unified_excel_schema.yaml) — Added `coordinate_mapping` config block, updated `blank_pending_columns`, `safety_sensitive_default_columns`, `global_defaults`, `category_defaults`, and changed `pole_height` & `clearance_from_ground` `data_type` to `"int"`.
2. [backend/app/engines/export/unified_schema.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/export/unified_schema.py) — Added `extract_input_folder_basename()`, enhanced `_clean_blank_string()`, updated `map_asset_to_unified_row()` for the 17 rules + uncertain/unavailable `pole_type` tracking + `manual_field_overrides`, wrote true Python `int` values in `export_unified_category_workbook()`, and added `compute_category_column_coverage_report()`.
3. [backend/app/engines/classification/attribute_inference.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/classification/attribute_inference.py) — Enforced `adapter.spec.confidence_threshold` (`0.50`): predictions below threshold are downgraded to `availability_status="uncertain"` and `predicted_value=None` instead of emitting unverified labels.
4. [backend/app/repositories/pipeline_repository.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/repositories/pipeline_repository.py) — Updated `build_asset_export_rows()` to attach `source_folder`, `input_folder_name`, `input_folder_error`, `material_status`, and `material_unavailable_reason` from `SurveyRun` and `AttributePredictionRecord`; updated `regenerate_exports_from_db()` to propagate folder metadata into `processing_summary`.
5. [backend/app/engines/export/final_export_packager.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/engines/export/final_export_packager.py) — Added `coordinate_mapping`, `column_coverage_summary`, `pole_type_unavailable_assets_count`, `pole_type_unavailable_reasons`, and `input_folder_metadata_missing_count` to `export_validation_report.json`.
6. [backend/app/services/pipeline_orchestrator.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/backend/app/services/pipeline_orchestrator.py) — Fixed availability check (`mat_info.get("status") == "available" or mat_info.get("available")`) when recording unavailable `pole_material` predictions.
7. [tests/unit/test_phase8_phase9_excel_and_exports.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/tests/unit/test_phase8_phase9_excel_and_exports.py) — Updated assertions for `location_code_x`, `location_code_y`, numeric `pole_height`, and `clearance_from_ground`.
8. [tests/integration/test_final_e2e_smoke.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/tests/integration/test_final_e2e_smoke.py) — Updated `HTLT` workbook assertions (`pole_height is None`, `clearance_from_ground is None`, `shared_double_supply == "Yes"`, `guarding is None`).
9. [tests/unit/test_excel_business_rules_update.py](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/tests/unit/test_excel_business_rules_update.py) — Added regression tests covering all 17 updated rules across HT (`11kV`/`33kV`), LT, DTC, HTLT, 98 unchanged columns, Windows/Linux/missing `source_folder` paths, numeric `int` Excel cells, missing/uncertain `pole_material`, manual category/attribute DB export regeneration, and exact 115-column partition coverage.

---

## 4. Category-Specific Behavior & Export Policy Integration

- **Category Routing:**
  - `11kv_pole` & `33kv_pole` -> `HT_Pole_Import` (`pole_category: "HT"`, `voltage_level: "11kV"` or `"33kV"`).
  - `lt_pole` -> `LT_Pole_Import` (`pole_category: "LT"`, `voltage_level: None`).
  - `dtc` -> `DTC_Import` (`pole_category: "DTC"`, `voltage_level: None`).
  - `ht_lt_composite` -> `HT_LT_Composite_Import` (`pole_category: "HTLT"`, `voltage_level: None`).
- **Existing Review & Policy Behavior Preserved:**
  - In `draft_include_proposed`, proposed HT/LT/DTC assets are exported, while unverified `ht_lt_composite` assets still require manual approval/correction before entering `HT_LT_Composite_Import` (`unverified_ht_lt_composite_requires_manual_approval`).
  - In `approved_only`, only manually approved/corrected poles are exported.
  - Authorized manual corrections (`decision in {"approved", "corrected", "confirm_pole"}`) update `predicted_class`, coordinates, and `pole_material` via `record_manual_review()`, and re-exporting automatically applies the new category's Excel rules (e.g., `11kv_pole` -> `lt_pole` shifts `pole_height` `11 -> 8`, `clearance_from_ground` `11 -> 8`, `guarding` `"No" -> "Yes"`, `surveyor_remarks` `"Good" -> None`, `jumper_type` `"Aluminium" -> None`, `crossing_details` `None -> "Road"`, `voltage_level` `"11kV" -> None`).

---

## 5. Coordinate Convention Verification Status (`Location Code X` / `Y`)

- **Configured Mapping:** `location_code_x = longitude`, `location_code_y = latitude`, formatted to 8 decimal places (e.g., `"75.87764600"`, `"19.83967600"`), with `crs_conversion_applied: false`.
- **Verification Status:** `unverified_against_missing_reference_templates_configurable`.
  - Directory search on the local workspace and user directories confirmed the external MSEDCL reference spreadsheets (`data info.xlsx`, `SalasaarDTC_info.xlsx`, `Bachat Bhawan_HT_pole_import.xlsx`, `Bachat Bhawan_LT_pole_import.xlsx`) are **not present on disk**.
  - Because template verification could not be inspected directly, the axis assignment (`location_code_x: "longitude"`, `location_code_y: "latitude"`, `decimal_places: 8`, `crs_conversion_applied: false`) is externalized in [configs/unified_excel_schema.yaml](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/configs/unified_excel_schema.yaml) under `coordinate_mapping` and recorded verbatim inside every `export_validation_report.json`.

---

## 6. Material Model (`pole_material`) Availability & Integration Status

- **Local Weight Status:** Verified `models/attributes/pole_material/` contains only `.gitkeep` (no `.pth` model weights file is installed on this machine).
- **Local Database Inspection (`data/msedcl.db`):** Read-only query across all 514 `attribute_predictions` rows for `pole_material` confirmed `predicted_value = NULL`, `availability_status = 'unavailable'` for all 514 records.
- **Export Behavior:**
  - When a `pole_material` model prediction is valid and meets threshold (`RSJ` or `PSC`), or is manually supplied during review, `pole_type` exports `"RSJ"` or `"PSC"`.
  - Malformed labels (e.g., `"PSJ"`) remain blocked.
  - When unavailable or below confidence threshold (`< 0.50`, marked `"uncertain"`), `pole_type` stays blank (`None`), and `export_validation_report.json` reports `pole_type_unavailable_assets_count` and `pole_type_unavailable_reasons`.

---

## 7. Before-and-After Column Coverage Comparison (Exact 115-Column Partition)

Each category partitions all **115 columns** into **8 non-overlapping groups** (exact sum = 115, zero double counting) via `compute_category_column_coverage_report()`.

### 7.1 Configured Coverage Summary (Before vs After)

| Category | Before Configured Populated | After Configured Populated | Net Delta | After Configured % (`pop/115`) | After Remaining Blank/VLM (`blank/115`) | Typical Runtime Populated Without `pole_material` Model & Unverified Review |
|---|---:|---:|---:|---:|---:|---|
| **HT** (`11kV`/`33kV`) | 36 / 115 (31.30%) | **48 / 115** | +12 | **41.74%** | 67 / 115 (58.26%) | **44 / 115 (38.26%)** (`pole_type`, `verification_by`, `verification_date`, and optional `pole_material` blank) |
| **LT** | 35 / 115 (30.43%) | **46 / 115** | +11 (+12 new, -1 `jumper_type`) | **40.00%** | 69 / 115 (60.00%) | **42 / 115 (36.52%)** |
| **DTC** | 33 / 115 (28.70%) | **44 / 115** | +11 | **38.26%** | 71 / 115 (61.74%) | **40 / 115 (34.78%)** (or 41/115 when `pole_type` supplied) |
| **HTLT** | 32 / 115 (27.83%) | **39 / 115** | +7 (+10 new, -3 `pole_height`/`guarding`/`jumper_type`) | **33.91%** | 76 / 115 (66.09%) | **32 / 115 (27.83%)** when GPS also unavailable + approved |

### 7.2 Exact Non-Overlapping Group Breakdown by Category

#### HT (48 Populated, 67 Blank/VLM = 115 Total)
- **`business_defaults` (34):** `painted_pole_number`, `scheme_name`, `shared_double_supply`, `pole_category`, `cross_arm_condition`, `top_clamp_bracket`, `insulator_condition`, `pole_height`, `shared`, `earth`, `pole_muffing`, `pole_condition`, `surveyor_remarks`, `guarding`, `pole_application`, `ownership`, `area_classification`, `foundation_type`, `base_condition`, `earthing_provided`, `pole_number_marking`, `painting_condition`, `anti_climbing_device`, `line_type`, `jumper_condition`, `jumper_type`, `neutral_provided`, `qr_code_rfid_tag`, `clearance_from_ground`, `pole_condition_photo`, `rust_corrosion_observed`, `damage_level`, `maintenance_required`, `safety_compliance_status`.
- **`survey_metadata` (2):** `substation_code`, `feeder_code`.
- **`input_folder_metadata` (2):** `landmark`, `address`.
- **`gps_coordinates` (5):** `latitude`, `longitude`, `location_code_x`, `location_code_y`, `dgps_coordinates`.
- **`ai_model_predictions` (2):** `pole_type`, `voltage_level`.
- **`other_existing_rules` (3):** `drone_image_reference`, `verification_by`, `verification_date`.
- **`intentionally_blank` (17):** `previous_pole_id`, `pole_number_id`, `previous_pole_number`, `installation_date`, `altitude`, `route_sequence_no`, `adjacent_pole_id_prev`, `adjacent_pole_id_next`, `crossing_details`, `id`, `nin`, `asset_id`, `feeder_id`, `site_id`, `dtc_master_name`, `dtc_master_display_name`, `DTC Code`.
- **`remaining_for_vlm_or_manual` (50):** `remarks`, `scheme_code`, `pole_number_id_is_manual`, `pole_number`, `cut_point`, `end_point`, `pole_structure`, `pole_support`, `type_of_light_fixture_street_light`, `stay_insulator`, `cross_arm_type`, `number_of_cross_arms`, `stay_set_provided`, `street_light_fixture`, `transformer_mounted`, `junction_box_fuse_set`, `conductor_type`, `no_of_circuits`, `no_of_insulators`, `insulator_type`, `tree_encroachment`, `no_of_circuits_initial`, `cable_line_placement`, `number_of_stays`, `number_of_stay_insulators`, `dtc_id`, `pole_class`, `guy_stay_wire_condition`, `earthing_resistance`, `line_angle`, `conductor_size`, `circuit_configuration`, `span_length`, `lt_tap_off`, `feeder_route_name`, `line_crossing_type`, `nearby_landmark`, `gis_feature_id`, `lean_tilt_observed`, `clearance_from_building_road`, `nearby_tree_height`, `thermography_reading`, `maintenance_date_last`, `remarks_observation`, `division`, `sub_division`, `section`, `line_staff_name`, `asset_health_index`, `inspection_frequency`.

#### LT (46 Populated, 69 Blank/VLM = 115 Total)
- **`business_defaults` (33):** Same as HT minus `surveyor_remarks` and `jumper_type`, plus `crossing_details`.
- **`survey_metadata` (2):** `substation_code`, `feeder_code`.
- **`input_folder_metadata` (2):** `landmark`, `address`.
- **`gps_coordinates` (5):** `latitude`, `longitude`, `location_code_x`, `location_code_y`, `dgps_coordinates`.
- **`ai_model_predictions` (1):** `pole_type`.
- **`other_existing_rules` (3):** `drone_image_reference`, `verification_by`, `verification_date`.
- **`intentionally_blank` (19):** HT intentionally blank (without `crossing_details`), plus `surveyor_remarks`, `voltage_level`, `jumper_type`.
- **`remaining_for_vlm_or_manual` (50):** Same 50 columns as HT.

#### DTC (44 Populated, 71 Blank/VLM = 115 Total)
- **`business_defaults` (31):** HT defaults minus `earth`, `earthing_provided`, `line_type`, `neutral_provided`, `surveyor_remarks`; plus `transformer_mounted`, `junction_box_fuse_set`.
- **`survey_metadata` (2):** `substation_code`, `feeder_code`.
- **`input_folder_metadata` (2):** `landmark`, `address`.
- **`gps_coordinates` (5):** `latitude`, `longitude`, `location_code_x`, `location_code_y`, `dgps_coordinates`.
- **`ai_model_predictions` (1):** `pole_type`.
- **`other_existing_rules` (3):** `drone_image_reference`, `verification_by`, `verification_date`.
- **`intentionally_blank` (19):** HT intentionally blank plus `surveyor_remarks`, `voltage_level`.
- **`remaining_for_vlm_or_manual` (52):** HT remaining 50 minus `transformer_mounted`, `junction_box_fuse_set`; plus `earth`, `earthing_provided`, `line_type`, `neutral_provided`.

#### HTLT (39 Populated, 76 Blank/VLM = 115 Total)
- **`business_defaults` (26):** HT defaults minus `pole_height`, `surveyor_remarks`, `guarding`, `earth`, `earthing_provided`, `jumper_type`, `neutral_provided`, `clearance_from_ground`.
- **`survey_metadata` (2):** `substation_code`, `feeder_code`.
- **`input_folder_metadata` (2):** `landmark`, `address`.
- **`gps_coordinates` (5):** `latitude`, `longitude`, `location_code_x`, `location_code_y`, `dgps_coordinates`.
- **`ai_model_predictions` (1):** `pole_type`.
- **`other_existing_rules` (3):** `drone_image_reference`, `verification_by`, `verification_date`.
- **`intentionally_blank` (23):** HT intentionally blank plus `pole_height`, `surveyor_remarks`, `guarding`, `voltage_level`, `jumper_type`, `clearance_from_ground`.
- **`remaining_for_vlm_or_manual` (53):** HT remaining 50 plus `earth`, `earthing_provided`, `neutral_provided`.

---

## 8. Sample Generated Workbook Verification (`openpyxl` Readback)

Verified on an isolated 5-asset generation via `generate_final_export_package(..., source_folder=r"D:\Drone\Motibagh\Dukhi_Nagari\Itwara")`:

| Sheet / Sample | `landmark` / `address` | `location_code_x` / `location_code_y` | `painted_pole_number` | `shared_double_supply` | `pole_type` | `pole_height` | `surveyor_remarks` | `guarding` | `top_clamp_bracket` / `pole_number_marking` / `painting_condition` / `insulator_condition` | `jumper_type` | `crossing_details` | `clearance_from_ground` | Runtime Populated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **HT** (`11kv_pole`, no material) | `"Itwara"` | `"75.87764600"` / `"19.83967600"` | `"Missing"` | `"No"` | `None` | `11` (`int`) | `"Good"` | `"No"` | `"Provided"` / `"Missing"` / `"Rusted"` / `"OK"` | `"Aluminium"` | `None` | `11` (`int`) | 44/115 (38.26%) |
| **HT** (`33kv_pole`, `rsj`) | `"Itwara"` | `"75.87812340"` / `"19.84012340"` | `"Missing"` | `"No"` | `"RSJ"` | `11` (`int`) | `"Good"` | `"No"` | `"Provided"` / `"Missing"` / `"Rusted"` / `"OK"` | `"Aluminium"` | `None` | `11` (`int`) | 45/115 (39.13%) |
| **LT** (`lt_pole`, no material) | `"Itwara"` | `"75.87900000"` / `"19.84100000"` | `"Missing"` | `"No"` | `None` | `8` (`int`) | `None` | `"Yes"` | `"Provided"` / `"Missing"` / `"Rusted"` / `"OK"` | `None` | `"Road"` | `8` (`int`) | 42/115 (36.52%) |
| **DTC** (`dtc`, `psc`) | `"Itwara"` | `"75.88000000"` / `"19.84200000"` | `"Missing"` | `"No"` | `"PSC"` | `15` (`int`) | `None` | `"No"` | `"Provided"` / `"Missing"` / `"Rusted"` / `"OK"` | `"Aluminium"` | `None` | `15` (`int`) | 41/115 (35.65%) |
| **HTLT** (`ht_lt_composite`, approved, no GPS/material) | `"Itwara"` | `None` / `None` | `"Missing"` | `"Yes"` | `None` | `None` | `None` | `None` | `"Provided"` / `"Missing"` / `"Rusted"` / `"OK"` | `None` | `None` | `None` | 32/115 (27.83%) |

---

## 9. Verified Test Results

- **Focused Excel & Packaging Suite:**  
  `.venv\Scripts\python.exe -m pytest tests\unit\test_excel_business_rules_update.py tests\unit\test_phase8_phase9_excel_and_exports.py tests\integration\test_final_e2e_smoke.py -q`  
  **Result:** `7 passed in 15.91s` (0 failed, 0 skipped).
- **Full Backend Regression Suite:**  
  `.venv\Scripts\python.exe -m pytest tests\unit tests\integration -q`  
  **Result:** `155 passed in 139.82s` (0 failed, 0 skipped).

---

## 10. Remaining Limitations

1. **External Template Verification:** `Location Code X = Longitude` / `Location Code Y = Latitude` remains unverified against external `.xlsx` reference templates because those files were absent on the local machine; if MSEDCL uses swapped X/Y order or projected UTM coordinates, update `coordinate_mapping` in [configs/unified_excel_schema.yaml](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/configs/unified_excel_schema.yaml).
2. **`pole_material` Model Weights:** `pole_type` populates automatically only when `models/attributes/pole_material/` weights are installed (confidence >= `0.50`) or entered via manual review.
3. **Downstream VLM Scope:** 50–53 engineering/asset-management columns remain intentionally blank for downstream VLM image inspection or field completion, and 17–23 columns remain blank by rule/category applicability.

---

## 11. Regenerating Exports Without Rerunning Inference

All completed surveys in [data/msedcl.db](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/data/msedcl.db) (including `Itwara`, `Itwara_retest(conf logic)` [`4b560ab0-1021-4b5a-b9d4-60ba6732e6dd`], `Itwara Images`, and `test_last06` [`9f1af9e3-7467-4412-a91e-d991f2ec2e1f`]) already store valid `source_folder` paths in `survey_runs` and can regenerate updated workbooks directly from SQLite without rerunning detection, tracking, geolocation, or classification:

- **API Endpoint:**  
  `POST /api/v1/surveys/{survey_id}/exports/regenerate?export_policy=draft_include_proposed` (or `export_policy=approved_only`)
- **Python CLI Snippet (example for `survey_id`):**
  ```powershell
  .venv\Scripts\python.exe -c "from backend.app.database.session import SessionLocal; from backend.app.repositories.pipeline_repository import regenerate_exports_from_db; db=SessionLocal(); print(regenerate_exports_from_db(db, '4b560ab0-1021-4b5a-b9d4-60ba6732e6dd')['final_exports']['excel_paths']); db.close()"
  ```
