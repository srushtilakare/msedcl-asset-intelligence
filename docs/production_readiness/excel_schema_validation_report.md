# MSEDCL Asset Intelligence — Excel Schema v4.0 Validation Report

**Date:** 2026-12-10  
**Schema Configuration:** [configs/unified_excel_schema.yaml](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/configs/unified_excel_schema.yaml) (`version: "4.0"`)

---

## 1. Category Column Partition Summary (`compute_category_column_coverage_report`)

Every column within each category's schema partitions into mutually exclusive coverage buckets summing cleanly to the category total (`HT=81`, `LT=107`, `DTC=81`, `HTLT=81`):

| Category | Total Cols | Sheet1 Defaults | Preserved Legacy | Survey Meta | GPS | AI Predictions | Derived / Existing | VLM Owned (Blank) | Explicit Blank / Pending | Unspecified Optional Empty | Configured Automation % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HT** | **81** | 25 | 1 | 3 | 4 | 3 | 5 | 20 | 7 | 13 | 50.62% (`41/81`) |
| **LT** | **107** | 22 | 2 | 3 | 4 | 2 | 5 | 20 | 9 | 40 | 35.51% (`38/107`) |
| **DTC** | **81** | 22 | 2 | 3 | 4 | 2 | 5 | 20 | 8 | 15 | 46.91% (`38/81`) |
| **HTLT** | **81** | 22 | 2 | 3 | 4 | 1 | 5 | 20 | 7 | 17 | 45.68% (`37/81`) |

---

## 2. Isolated Sample Workbook Generation & `openpyxl` Readback

Generated in isolated directory `data/sample_exports/sheet1_v4_validation/final_exports/` (real survey deliverables and SQLite DB untouched) using 5 synthetic assets (`11kv_pole` w/ `RSJ`, `33kv_pole` w/ `PSC`, `lt_pole`, `dtc`, manually verified `ht_lt_composite` w/ `PSC`), with `source_folder = D:\MSEDCL\Motibagh\Dukhi_Nagari\Itwara`:

| Workbook Path | Cols | Rows | Schema Match | Populated | Empty | VLM Empty | Key Verified Values |
|---|---:|---:|---|---:|---:|---:|---|
| [HT_pole_import.xlsx](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/data/sample_exports/sheet1_v4_validation/final_exports/excel/HT_pole_import.xlsx) | **81** | 2 | Exact (`substation_code` .. `safety_compliance_status`) | 39 | 42 | 20 | `voltage_level` = `"11kv"` / `"33kv"`, `pole_height` = `11`, `clearance_from_ground` = `11`, `location_code_x` = `"19.83967600"`, `location_code_y` = `"75.87764600"`, `pole_type` = `"RSJ"` / `"PSC"` |
| [LT_pole_import.xlsx](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/data/sample_exports/sheet1_v4_validation/final_exports/excel/LT_pole_import.xlsx) | **107** | 1 | Exact (`substation_code` .. `line_master_feeder_info`) | 35 | 72 | 20 | `pole_height` = `8`, `clearance_from_ground` = `8`, `guarding` = `"Yes"`, `earth` = `"Yes"`, `area_classification` = `"Urban"`, `crossing_details` = `None` (VLM), `line_master_numer_of_circuits` present |
| [DTC_import.xlsx](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/data/sample_exports/sheet1_v4_validation/final_exports/excel/DTC_import.xlsx) | **81** | 1 | Exact (`substation_code` .. `safety_compliance_status`) | 35 | 46 | 20 | `voltage_level` = `11` (`int`), `pole_height` = `11`, `clearance_from_ground` = `11`, `shared_double_supply` = `None`, `guarding` = `"No"`, `jumper_type` = `"Aluminium"`, `junction_box_fuse_set` = `None` (VLM) |
| [HT_LT_composite_pole_import.xlsx](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/data/sample_exports/sheet1_v4_validation/final_exports/excel/HT_LT_composite_pole_import.xlsx) | **81** | 1 | Exact (`substation_code` .. `safety_compliance_status`) | 37 | 44 | 20 | `pole_category` = `"HTLT"`, `pole_height` = `11`, `clearance_from_ground` = `11`, `shared_double_supply` = `"Yes"`, `jumper_type` = `"Aluminium"`, `guarding` = `None`, `pole_type` = `"PSC"` |

- `export_validation_report.json`: `validation_passed: true`, `missing_image_refs_count: 0`, `vlm_placeholder_violations: []`, `embedded_image_workbooks: []`, `merged_cell_workbooks: []`.

---

## 3. Automated Test Verification Results

| Check | Exact Command | Result |
|---|---|---|
| Full Backend Unit & Integration Suite | `.venv\Scripts\python.exe -m pytest tests\unit tests\integration -q` | **Passed:** `160 passed in 119.26s` (`0` failed, `0` skipped) |
| Frontend Tests, TypeScript & ESLint | `Set-Location frontend; node --test tests\frontend.test.mjs; node .\node_modules\typescript\bin\tsc --noEmit; node .\node_modules\eslint.js components\exports\ExportsAndExcelPanel.tsx types\index.ts` | **Passed:** `9 passed, 0 failed` (`frontend.test.mjs`); `0` TypeScript errors; `0` ESLint errors / `0` warnings |
| Export Regeneration CLI Check | `.venv\Scripts\python.exe scripts\regenerate_excel_exports.py --help` | **Passed:** Exit code `0`, `--survey-id`, `--dry-run`, `--apply`, `--export-policy`, `--no-backup` confirmed |
