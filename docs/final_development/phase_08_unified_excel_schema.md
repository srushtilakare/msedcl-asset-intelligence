# Phase 8 — Final Unified Excel Schema

> **Status:** Implemented and verified against `data info.xlsx` (115 columns) (`test_phase8_phase9_excel_and_exports.py`, `test_final_e2e_smoke.py`). Marked provisional only for two missing regional template files (`Bachat Bhawan_HT_pole_import.xlsx`, `Bachat Bhawan_LT_pole_import.xlsx`).

## 1. Inspected Reference Workbooks vs Missing Files
- **Inspected on local disk:**
  - `data info.xlsx` (`Sheet1`): Confirmed exact **115 ordered columns** (`1..107` core pole/import fields + `108..114` LT Excel additions `id`, `nin`, `asset_id`, `feeder_id`, `site_id`, `dtc_master_name`, `dtc_master_display_name` + `115` `DTC Code`).
  - `SalasaarDTC_info.xlsx`: Domain reference sample for DTC fields.
- **Not present on disk (provisional limitation):**
  - `Bachat Bhawan_HT_pole_import.xlsx`
  - `Bachat Bhawan_LT_pole_import.xlsx`

## 2. Authoritative Schema & Mapping Engine
- **`configs/unified_excel_schema.yaml`**: Centralizes the 115 ordered columns, field data types (`text` vs `float`), `number_format` (`@`, `0.00000000`), `blank_locked_columns`, `blank_pending_columns`, approved `global_defaults` (`RDSS`, `MSEDCL`, `Urban`, etc.), and `category_defaults` (`HT`, `LT`, `DTC`, `HTLT`).
- **`backend/app/engines/export/unified_schema.py`**:
  - `load_unified_excel_schema()`: Enforces unique column headers, validates locked blank keys, and blocks conflicting defaults.
  - `map_asset_to_unified_row()`: Applies exact precedence (blank locks -> pending blanks -> metadata -> manual verification -> model outputs -> category defaults -> global defaults), tracks field-level provenance (`survey_metadata`, `model_prediction`, `manual_verified`, `business_default`, `business_default_safety_reviewable`, `blank_locked`, `unavailable_pending_blank`), normalizes `pole_type` strictly to `PSC`/`RSJ` (blocking `PSJ`), formats `latitude`/`longitude`/`dgps_coordinates` to 8 decimals without claiming survey-grade DGPS, and sanitizes text against formula injection.
  - `export_unified_category_workbook()`: Writes single-header, image-free, merged-cell-free `.xlsx` workbooks with genuine empty cells (`None`) including valid header-only templates when a category has zero assets.
