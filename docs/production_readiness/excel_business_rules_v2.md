# MSEDCL Asset Intelligence — Excel Business Rules Reference (v4.0 / Sheet1)

**Authoritative Source:** `Attribute Details.xlsx` (**Sheet1 ONLY**)  
**Configuration File:** [configs/unified_excel_schema.yaml](file:///c:/Users/srush/OneDrive/Desktop/msedcl-asset-intelligence/configs/unified_excel_schema.yaml)

---

## 1. Priority & Governance Rules

1. Sheet1 schema overrides the retired 115-column schema (`v3.0`).
2. Explicit Sheet1 values (`"No"`, `11`, `"Kept empty for now"`, `"Latitude"`, etc.) override older defaults (`DTC.pole_height: 15 -> 11`, `location_code_x: longitude -> latitude`).
3. Explicit `"VLM"` instructions override prior automatic defaults (`LT.crossing_details = "Road"`, `HT/LT.neutral_provided`, `DTC.junction_box_fuse_set` removed -> genuinely empty).
4. Unspecified blank Sheet1 cells retain previously approved dynamic/legacy mappings (`pole_type`, `drone_image_reference`, `LT.guarding = "Yes"`, `DTC.guarding = "No"`, `area_classification = "Urban"`, `HTLT.pole_category = "HTLT"`, `gis_feature_id` when supplied); otherwise remain empty.
5. Authorized manual corrections (`manual_field_overrides` / review overrides) are preserved; conflicts against mandated Sheet1 rules are reported in `mapping_provenance.jsonl` and `export_validation_report.json` rather than silently overwriting the manual edit.

---

## 2. Dynamic & System-Generated Field Rules

- `substation_code`, `feeder_code`: Survey context codes from SQLite (`survey_metadata`). Never fabricated.
- `latitude`, `longitude`: Existing video/SRT top-view geolocation or DJI top-view image GPS metadata at 8-decimal precision (`geolocation` or `authorized_manual_correction`).
- `landmark`: Basename only of original `source_folder` (`extract_input_folder_basename`); never full path or survey name.
- `address`: Mirrors resolved `landmark` unless independently manually verified.
- `location_code_x`: Asset `latitude` formatted to 8 decimal places (blank if coordinates missing; no CRS conversion).
- `location_code_y`: Asset `longitude` formatted to 8 decimal places (blank if coordinates missing; no CRS conversion).
- `pole_type`: `RSJ` or `PSC` from material classification (`material_confidence >= 0.50`) or authorized manual review; malformed `"PSJ"` blocked; blank if model missing/uncertain.
- `pole_category`: `11kv_pole` / `33kv_pole -> HT`, `lt_pole -> LT`, `dtc -> DTC`, manually verified `ht_lt_composite -> HTLT`.
- `voltage_level`:
  - `HT`: `11kv_pole -> "11kv"`, `33kv_pole -> "33kv"` (exact lowercase `kv` per Sheet1).
  - `DTC`: numeric `11` (`int`).
  - `LT` & `HTLT`: blank (`None`).
- `drone_image_reference`: Exact exported filename (`POLE-...jpg` for video/single-image modes, or untouched original DJI full-view filename `DJI_...JPG` for `multi_view_dji_images`).

---

## 3. Common Business Defaults (Exact Capitalization Preserved)

Applied uniformly across **HT**, **LT**, **DTC**, and **HT-LT Composite** (`sheet1_business_default`):

| Attribute | Value | Attribute | Value |
|---|---|---|---|
| `painted_pole_number` | `Missing` | `painting_condition` | `Rusted` |
| `scheme_name` | `RDSS` | `anti_climbing_device` | `Not Provided` |
| `shared` | `No` | `insulator_condition` | `OK` |
| `pole_muffing` | `No` | `jumper_condition` | `Ok` |
| `pole_condition` | `Rusted` | `qr_code_rfid_tag` | `Not Attached` |
| `ownership` | `MSEDCL` | `pole_condition_photo` | `Captured` |
| `cross_arm_condition` | `Rusted` | `rust_corrosion_observed` | `Yes` |
| `top_clamp_bracket` | `Provided` | `damage_level` | `Minor` |
| `pole_number_marking` | `Missing` | `maintenance_required` | `No` |
| — | — | `safety_compliance_status` | `Ok` |

---

## 4. Category-Specific Matrix (Explicit Sheet1 Rules vs `PRESERVE`)

| Attribute | HT (81 cols) | LT (107 cols) | DTC (81 cols) | HT-LT Composite (81 cols) | Change vs v3.0 |
|---|---|---|---|---|---|
| `shared_double_supply` | `No` | `No` | *Empty* (`"Kept empty for now"`) | `Yes` | DTC changed `"No" -> Empty` |
| `pole_height` | `11` | `8` | `11` | `11` | DTC `15 -> 11`; Composite `Empty -> 11` |
| `clearance_from_ground` | `11` | `8` | `11` | `11` | Derived directly from effective `pole_height` |
| `pole_category` | `HT` | `LT` | `DTC` | `HTLT` (`PRESERVE`) | Composite routing preserved |
| `earth` | `No` | `Yes` | *Empty* (`PRESERVE`) | *Empty* (`PRESERVE`) | Unchanged |
| `surveyor_remarks` | `Good` | *Empty* | *Empty* | *Empty* | Unchanged |
| `guarding` | `No` | `Yes` (`PRESERVE`) | `No` (`PRESERVE`) | *Empty* (`PRESERVE`) | Preserved LT `"Yes"` & DTC `"No"` |
| `voltage_level` | `"11kv"` / `"33kv"` | *Empty* | `11` (`int`) | *Empty* | HT casing `"11kV" -> "11kv"`; DTC `Empty -> 11` |
| `area_classification` | `Urban` | `Urban` (`PRESERVE`) | `Urban` (`PRESERVE`) | `Urban` (`PRESERVE`) | HT explicit; others preserved from v3.0 global |
| `jumper_type` | `Aluminium` | *Empty* (`PRESERVE`) | `Aluminium` | `Aluminium` | Composite changed `Empty -> "Aluminium"` |

---

## 5. VLM-Dependent Columns (20 Columns Kept Empty on Automatic Export)

Owned downstream by the company VLM (`vlm_owned_blank` unless populated via `validated_vlm_values` or `manual_field_overrides`):

`cut_point`, `end_point`, `cable_line_placement`, `pole_structure`, `pole_support`, `stay_insulator`, `number_of_stays`, `number_of_stay_insulators`, `cross_arm_type`, `number_of_cross_arms`, `street_light_fixture`, `junction_box_fuse_set`, `no_of_circuits`, `insulator_type`, `lt_tap_off`, `neutral_provided`, `line_crossing_type`, `crossing_details`, `lean_tilt_observed`, `tree_encroachment`.

---

## 6. Unspecified Blank Sheet1 Fields Breakdown

- **Preserved via Existing Approved Logic:** `pole_type`, `drone_image_reference`, `verification_by`, `verification_date`, `gis_feature_id` (if supplied), `LT.guarding` (`"Yes"`), `DTC.guarding` (`"No"`), `LT/DTC/HTLT.area_classification` (`"Urban"`), `HTLT.pole_category` (`"HTLT"`).
- **Explicitly Kept Empty (`None`):** `pole_number_id` (locked), `previous_pole_id`, `previous_pole_number`, `next_pole_id`, `installation_date`, `altitude` (drone altitude never substituted), `route_sequence_no`, `remarks`, `pole_number_id_is_manual`, `pole_number`, `no_of_circuits_initial`, `type_of_light_fixture_street_light`, `nearby_landmark`, `clearance_from_building_road`, `nearby_tree_height`, `thermography_reading`, `maintenance_date_last`, `asset_health_index`, `inspection_frequency`, plus all 26 `lt_only_columns` (including `dtc_master_code` — `"ONLY FOR LT SHEET"` text never written into data rows).

---

## 7. Internal Mapping Provenance Values

Recorded inside `final_exports/reports/mapping_provenance.jsonl` and `final_exports/reports/schema_mapping_provenance_report.json` (never added to `.xlsx` sheets):

`survey_metadata`, `geolocation`, `electrical_classification`, `material_classification`, `sheet1_business_default`, `preserved_legacy_mapping`, `authorized_manual_correction`, `validated_vlm_result`, `derived_field`, `explicit_blank_rule`, `vlm_owned_blank`, `missing_information`, `blank_locked`.
