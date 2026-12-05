# Phase 9 — Category-Wise Excel and Image Exports

> **Status:** Implemented and verified (`test_phase8_phase9_excel_and_exports.py`, `test_final_e2e_smoke.py`).

## 1. Survey Output Structure (`data/outputs/{survey_run_id}/final_exports/`)
- `excel/`: `HT_pole_import.xlsx`, `LT_pole_import.xlsx`, `DTC_import.xlsx`, `HT_LT_composite_pole_import.xlsx` (all sharing identical 115 columns).
- `images/`: `11kv_pole/`, `33kv_pole/`, `lt_pole/`, `dtc/`, `ht_lt_composite/`, `all_poles/` — exporting exactly one canonical unannotated Phase 5A full-pole image per asset (excluding top-view, annotated, material, or rejected crops) whose filename matches Excel `drone_image_reference`.
- `review/`: `review_required_assets.csv`, `unresolved_assets_summary.json`.
- `gis/`: `assets.geojson`, `assets.kml` (`longitude,latitude` order), `asset_inventory.csv`, `assets.json`.
- `reports/`: `processing_report.json`, `technical_report.xlsx`, `export_validation_report.json`, `mapping_provenance.jsonl`.
- `downloads/`: 9 ZIP archives (`images_11kv_pole.zip`, `images_33kv_pole.zip`, `images_ht_combined.zip`, `images_lt_pole.zip`, `images_dtc.zip`, `images_ht_lt_composite.zip`, `images_all_poles.zip`, `all_excel_files.zip`, `complete_survey_deliverables.zip` — strictly excluding weights, source code, DB files, and raw videos).

## 2. Routing, Policies & Reconciliation
- `11kv_pole` & `33kv_pole` -> `HT_pole_import.xlsx`; `lt_pole` -> `LT_pole_import.xlsx`; `dtc` -> `DTC_import.xlsx`; manually verified `ht_lt_composite` -> `HT_LT_composite_pole_import.xlsx`. Unverified composites and rejected/unclassified assets stay excluded cleanly in `review/` and `excluded_assets`.
- Supports `draft_include_proposed` (default, clearly stamped as draft if unreviewed assets remain) and `approved_only` policies.
- Reconciliation checks header parity, embedded images, merged cells, blank locks, duplicate IDs, and 1:1 image file existence, writing `export_validation_report.json` with an explicit note that structural deduplication does not imply zero physical detection errors without ground truth.
