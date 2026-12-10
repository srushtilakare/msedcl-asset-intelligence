"""Centralized Category-Specific MSEDCL Business Excel Schema & Field Mapping Engine (v4.0).

Authoritative source: `Attribute Details.xlsx` (Sheet1 ONLY).
- HT, DTC, HT-LT Composite: 81 ordered common attributes
- LT: 81 ordered common attributes + 26 LT-only attributes = 107 total columns
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import openpyxl
import yaml
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from backend.app.core.config import PROJECT_ROOT
from backend.app.engines.classification.attribute_inference import normalize_pole_material_value
from backend.app.engines.export.excel_exporter import sanitize_spreadsheet_text
from backend.app.engines.geolocation.geo_utils import is_valid_coordinate


DEFAULT_UNIFIED_SCHEMA_PATH = PROJECT_ROOT / "configs" / "unified_excel_schema.yaml"
VALID_WORKBOOK_CATEGORIES = ("HT", "LT", "DTC", "HTLT")
EXPECTED_CATEGORY_COLUMN_COUNTS = {
    "HT": 81,
    "LT": 107,
    "DTC": 81,
    "HTLT": 81,
}

VLM_OWNED_COLUMNS: tuple[str, ...] = (
    "cut_point",
    "end_point",
    "cable_line_placement",
    "pole_structure",
    "pole_support",
    "stay_insulator",
    "number_of_stays",
    "number_of_stay_insulators",
    "cross_arm_type",
    "number_of_cross_arms",
    "street_light_fixture",
    "junction_box_fuse_set",
    "no_of_circuits",
    "insulator_type",
    "lt_tap_off",
    "neutral_provided",
    "line_crossing_type",
    "crossing_details",
    "lean_tilt_observed",
    "tree_encroachment",
)

_PLACEHOLDER_STRINGS = {
    "none",
    "null",
    "nan",
    "na",
    "n/a",
    "n.a.",
    "tbd",
    "unknown",
    "pending",
    "vlm",
    "only for lt sheet",
    "kept empty for now",
}


def load_unified_excel_schema(schema_path: str | Path | None = None) -> dict[str, Any]:
    """
    Load and validate the central v4 Sheet1 business Excel schema configuration.

    Resolves category-specific column lists without duplicating common attributes:
    - HT / DTC / HTLT: 81 common columns
    - LT: 81 common columns + 26 LT-only columns = 107 columns
    Raises ValueError on duplicate headers, category count mismatches, or VLM/blank-lock conflicts.
    """
    path = Path(schema_path) if schema_path else DEFAULT_UNIFIED_SCHEMA_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Unified Excel schema configuration not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    common_cols = raw.get("common_columns")
    lt_only_cols = raw.get("lt_only_columns") or []
    cat_schemas = raw.get("category_schemas") or {}

    if isinstance(common_cols, list) and common_cols:
        group_map = {
            "common_columns": list(common_cols),
            "lt_only_columns": list(lt_only_cols),
        }
        all_columns = list(common_cols) + list(lt_only_cols)
        columns_by_category: dict[str, list[dict[str, Any]]] = {}
        for cat_key in VALID_WORKBOOK_CATEGORIES:
            cat_cfg = cat_schemas.get(cat_key) or {}
            groups = cat_cfg.get("column_groups") or (
                ["common_columns", "lt_only_columns"] if cat_key == "LT" else ["common_columns"]
            )
            cat_cols: list[dict[str, Any]] = []
            for grp_name in groups:
                if grp_name not in group_map:
                    raise ValueError(f"Unknown column group '{grp_name}' referenced by category '{cat_key}'.")
                cat_cols.extend(group_map[grp_name])
            seen_cat: set[str] = set()
            for idx, col in enumerate(cat_cols, start=1):
                if not isinstance(col, dict) or not col.get("header"):
                    raise ValueError(f"Column #{idx} in category '{cat_key}' is missing 'header'.")
                hdr = str(col["header"])
                if hdr in seen_cat:
                    raise ValueError(f"Duplicate column header in unified Excel schema ({cat_key}): {hdr!r}")
                seen_cat.add(hdr)
            exp_cnt = int(cat_cfg.get("expected_column_count") or EXPECTED_CATEGORY_COLUMN_COUNTS[cat_key])
            if len(cat_cols) != exp_cnt:
                raise ValueError(
                    f"Category '{cat_key}' expected {exp_cnt} columns but resolved {len(cat_cols)}."
                )
            columns_by_category[cat_key] = cat_cols
        raw["columns_by_category"] = columns_by_category
        raw["all_unique_columns"] = all_columns
        raw["columns"] = list(common_cols)
    else:
        flat_cols = raw.get("columns") or []
        if not isinstance(flat_cols, list) or not flat_cols:
            raise ValueError("Unified Excel schema must define 'common_columns' or a non-empty 'columns' list.")
        all_columns = list(flat_cols)
        raw["columns_by_category"] = {c: list(flat_cols) for c in VALID_WORKBOOK_CATEGORIES}
        raw["all_unique_columns"] = list(flat_cols)

    seen_headers: set[str] = set()
    for idx, col in enumerate(all_columns, start=1):
        if not isinstance(col, dict) or not col.get("header"):
            raise ValueError(f"Column #{idx} in unified schema is missing 'header'.")
        hdr = str(col["header"])
        if hdr in seen_headers:
            raise ValueError(f"Duplicate column header in unified Excel schema: {hdr!r}")
        seen_headers.add(hdr)

    blank_locked = set(raw.get("blank_locked_columns") or [])
    if "pole_number_id" not in blank_locked:
        raise ValueError(
            f"Unified schema must lock required blank field 'pole_number_id'; got {sorted(blank_locked)}"
        )
    for req_lock in blank_locked:
        if req_lock not in seen_headers:
            raise ValueError(f"Blank-locked column '{req_lock}' missing from schema headers.")

    vlm_owned = set(raw.get("vlm_owned_columns") or VLM_OWNED_COLUMNS)
    global_defaults = raw.get("global_defaults") or {}
    cat_defaults = raw.get("category_defaults") or {}
    for col in blank_locked:
        if col in global_defaults:
            raise ValueError(f"Conflicting default for blank-locked column '{col}' in global_defaults.")
    for col in vlm_owned:
        if col in global_defaults and _clean_blank_string(global_defaults[col]) is not None:
            raise ValueError(f"VLM-owned column '{col}' must not have a global default.")

    for cat_key, cat_map in cat_defaults.items():
        if cat_key not in VALID_WORKBOOK_CATEGORIES:
            raise ValueError(f"Unsupported category in category_defaults: {cat_key!r}")
        if not isinstance(cat_map, dict):
            raise ValueError(f"category_defaults['{cat_key}'] must be a mapping.")
        for col in blank_locked:
            if col in cat_map:
                raise ValueError(f"Conflicting default for blank-locked column '{col}' in category '{cat_key}'.")
        for col in vlm_owned:
            if col in cat_map and _clean_blank_string(cat_map[col]) is not None:
                raise ValueError(
                    f"VLM-owned column '{col}' must not have an automatic category default in '{cat_key}'."
                )

    return raw


def get_category_columns(schema: dict[str, Any], workbook_category: str) -> list[dict[str, Any]]:
    """Return ordered schema column descriptors specific to `workbook_category`."""
    if workbook_category not in VALID_WORKBOOK_CATEGORIES:
        raise ValueError(f"Invalid workbook category: {workbook_category}")
    by_cat = schema.get("columns_by_category") or {}
    if workbook_category in by_cat:
        return list(by_cat[workbook_category])
    return list(schema.get("columns") or [])


def route_class_to_workbook_category(effective_class: str | None) -> str | None:
    """Route normalized asset class cleanly to its target business Excel workbook category."""
    if not effective_class:
        return None
    cls = str(effective_class).strip().lower()
    if cls in {"11kv_pole", "33kv_pole"}:
        return "HT"
    if cls == "lt_pole":
        return "LT"
    if cls == "dtc":
        return "DTC"
    if cls == "ht_lt_composite":
        return "HTLT"
    return None


def extract_input_folder_basename(source_folder: str | None) -> tuple[str | None, str | None]:
    """
    Extract the original selected input folder's basename across Windows and Linux paths.

    Never uses full path, survey name, or generated processed/outputs folder names.
    Returns `(basename_or_None, error_reason_or_None)`.
    """
    if source_folder is None:
        return None, "missing_original_input_folder"
    raw = str(source_folder).strip()
    if not raw or raw.lower() in _PLACEHOLDER_STRINGS:
        return None, "missing_original_input_folder"
    trimmed = raw.rstrip("\\/")
    if not trimmed or (len(trimmed) == 2 and trimmed[1] == ":"):
        return None, "input_folder_has_no_basename"
    parts = [p for p in re.split(r"[\\/]+", trimmed) if p]
    if not parts:
        return None, "input_folder_has_no_basename"
    base = parts[-1].strip()
    if not base or (len(base) == 2 and base[1] == ":"):
        return None, "input_folder_has_no_basename"
    cleaned = _clean_blank_string(base)
    if cleaned is None:
        return None, "input_folder_has_no_basename"
    return str(cleaned), None


def _clean_blank_string(val: Any) -> Any:
    """Normalize empty/placeholder strings (`None`, `null`, `NaN`, `N/A`, `VLM`, etc.) to `None`."""
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        if isinstance(val, float) and (not math.isfinite(val)):
            return None
        return val
    if isinstance(val, str):
        s = val.strip()
        if not s or s.lower() in _PLACEHOLDER_STRINGS:
            return None
        return sanitize_spreadsheet_text(s)
    return val


def map_asset_with_provenance(
    asset_row: dict[str, Any],
    *,
    workbook_category: str,
    exported_image_filename: str | None,
    schema: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str], list[dict[str, Any]]]:
    """
    Map one physical asset into exact category-specific Sheet1 ordered values,
    per-field provenance, and any manual-rule conflicts.
    """
    if workbook_category not in VALID_WORKBOOK_CATEGORIES:
        raise ValueError(f"Invalid workbook category: {workbook_category}")

    columns = get_category_columns(schema, workbook_category)
    blank_locked = set(schema.get("blank_locked_columns") or [])
    blank_pending = set(schema.get("blank_pending_columns") or [])
    vlm_owned = set(schema.get("vlm_owned_columns") or VLM_OWNED_COLUMNS)
    explicit_blank_for_cat: dict[str, str] = dict(
        (schema.get("explicit_blank_rules") or {}).get(workbook_category) or {}
    )
    preserved_for_cat = set((schema.get("preserved_legacy_rules") or {}).get(workbook_category) or [])
    global_defaults: dict[str, Any] = dict(schema.get("global_defaults") or {})
    cat_defaults: dict[str, Any] = dict((schema.get("category_defaults") or {}).get(workbook_category) or {})

    eff_class = str(asset_row.get("predicted_asset_class") or asset_row.get("predicted_class") or "").strip().lower()
    lat = asset_row.get("latitude")
    lon = asset_row.get("longitude")
    has_coords = is_valid_coordinate(lat, lon)
    coord_status = str(asset_row.get("coordinate_status") or "unavailable").strip().lower()

    # Normalized material strictly to PSC/RSJ when valid & accepted (never PSJ; blank when absent/uncertain)
    mat_verified = bool(asset_row.get("material_manually_verified"))
    mat_status = str(asset_row.get("material_status") or "").strip().lower()
    mat_conf = asset_row.get("material_confidence")
    raw_mat = asset_row.get("pole_material")
    if mat_verified:
        _, display_mat = normalize_pole_material_value(str(raw_mat) if raw_mat is not None else None)
    elif mat_status in {"unavailable", "failed", "uncertain"} or (
        mat_conf is not None and float(mat_conf) < 0.50
    ):
        display_mat = None
    else:
        _, display_mat = normalize_pole_material_value(str(raw_mat) if raw_mat is not None else None)

    coord_map = dict(schema.get("coordinate_mapping") or {})
    x_source = str(coord_map.get("location_code_x") or "latitude").strip().lower()
    y_source = str(coord_map.get("location_code_y") or "longitude").strip().lower()
    coord_decimals = int(coord_map.get("decimal_places") or 8)

    folder_base = _clean_blank_string(asset_row.get("input_folder_name"))
    if folder_base is None and asset_row.get("source_folder") is not None:
        folder_base, _ = extract_input_folder_basename(asset_row.get("source_folder"))

    manual_overrides = dict(asset_row.get("manual_field_overrides") or {})
    validated_vlm = dict(asset_row.get("validated_vlm_values") or {})
    extra_attrs = dict(asset_row.get("additional_attributes") or {})

    # Pre-resolve landmark so address consistently equals landmark unless explicitly overridden
    if "landmark" in manual_overrides and _clean_blank_string(manual_overrides["landmark"]) is not None:
        resolved_landmark = str(_clean_blank_string(manual_overrides["landmark"]))
        resolved_landmark_prov = "authorized_manual_correction"
    else:
        man_lm = _clean_blank_string(asset_row.get("landmark"))
        if man_lm is not None and asset_row.get("landmark_manually_verified"):
            resolved_landmark = str(man_lm)
            resolved_landmark_prov = "authorized_manual_correction"
        else:
            resolved_landmark = str(folder_base) if folder_base is not None else None
            resolved_landmark_prov = "survey_metadata" if folder_base is not None else "missing_information"

    # Pre-resolve pole_height & clearance_from_ground together cleanly (no duplicate constants)
    default_cat_height = cat_defaults.get("pole_height")
    if "pole_height" in manual_overrides and _clean_blank_string(manual_overrides["pole_height"]) is not None:
        raw_h = _clean_blank_string(manual_overrides["pole_height"])
        effective_pole_height = int(round(float(raw_h))) if isinstance(raw_h, (int, float)) or str(raw_h).isdigit() else raw_h
        effective_height_prov = "authorized_manual_correction"
    elif default_cat_height is not None:
        effective_pole_height = int(round(float(default_cat_height)))
        effective_height_prov = "sheet1_business_default"
    else:
        effective_pole_height = None
        effective_height_prov = "missing_information"

    # Voltage level per Sheet1: HT -> "11kv"/"33kv"; DTC -> int 11; LT/HTLT -> empty
    voltage_level: str | int | None = None
    if workbook_category == "HT":
        if eff_class == "11kv_pole":
            voltage_level = "11kv"
        elif eff_class == "33kv_pole":
            voltage_level = "33kv"
    elif workbook_category == "DTC" and cat_defaults.get("voltage_level") is not None:
        voltage_level = int(cat_defaults["voltage_level"])

    lat_val = round(float(lat), coord_decimals) if has_coords else None
    lon_val = round(float(lon), coord_decimals) if has_coords else None
    axis_lookup = {"latitude": lat_val, "longitude": lon_val}
    loc_x_raw = axis_lookup.get(x_source)
    loc_y_raw = axis_lookup.get(y_source)
    loc_x_str = f"{loc_x_raw:.{coord_decimals}f}" if loc_x_raw is not None else None
    loc_y_str = f"{loc_y_raw:.{coord_decimals}f}" if loc_y_raw is not None else None

    manual_reviewer = _clean_blank_string(asset_row.get("verification_by") or asset_row.get("reviewed_by"))
    manual_date = _clean_blank_string(asset_row.get("verification_date") or asset_row.get("reviewed_at"))

    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    conflicts: list[dict[str, Any]] = []

    for col in columns:
        hdr = str(col["header"])

        # 1. Authorized manual corrections always preserved; flag conflicts with mandated rules instead of silent overwrite
        if hdr in manual_overrides:
            ov = _clean_blank_string(manual_overrides[hdr])
            values[hdr] = ov
            provenance[hdr] = "authorized_manual_correction" if ov is not None else "missing_information"
            if ov is not None:
                if hdr in blank_locked:
                    conflicts.append(
                        {
                            "field": hdr,
                            "manual_value": ov,
                            "mandated_rule": "blank_locked",
                            "resolution": "preserved_manual_correction_conflict_reported",
                        }
                    )
                elif hdr in explicit_blank_for_cat:
                    conflicts.append(
                        {
                            "field": hdr,
                            "manual_value": ov,
                            "mandated_rule": f"explicit_blank ({explicit_blank_for_cat[hdr]})",
                            "resolution": "preserved_manual_correction_conflict_reported",
                        }
                    )
                elif hdr in cat_defaults and _clean_blank_string(cat_defaults[hdr]) is not None and str(ov) != str(cat_defaults[hdr]):
                    conflicts.append(
                        {
                            "field": hdr,
                            "manual_value": ov,
                            "mandated_rule": f"sheet1_category_default ({cat_defaults[hdr]})",
                            "resolution": "preserved_manual_correction_conflict_reported",
                        }
                    )
                elif hdr in global_defaults and str(ov) != str(global_defaults[hdr]):
                    conflicts.append(
                        {
                            "field": hdr,
                            "manual_value": ov,
                            "mandated_rule": f"sheet1_common_default ({global_defaults[hdr]})",
                            "resolution": "preserved_manual_correction_conflict_reported",
                        }
                    )
            continue

        # 2. Explicit locked or per-category explicit blank instructions (e.g., DTC shared_double_supply)
        if hdr in blank_locked:
            values[hdr] = None
            provenance[hdr] = "blank_locked"
            continue

        if hdr in explicit_blank_for_cat:
            values[hdr] = None
            provenance[hdr] = "explicit_blank_rule"
            continue

        # 3. VLM-owned fields: leave empty unless a validated VLM result is supplied
        if hdr in vlm_owned:
            vlm_cand = _clean_blank_string(validated_vlm.get(hdr))
            if vlm_cand is None and hdr in extra_attrs and isinstance(extra_attrs[hdr], dict):
                e_blk = extra_attrs[hdr]
                if str(e_blk.get("status") or "").lower() == "validated_vlm_result":
                    vlm_cand = _clean_blank_string(e_blk.get("value"))
            if vlm_cand is not None:
                values[hdr] = vlm_cand
                provenance[hdr] = "validated_vlm_result"
            else:
                values[hdr] = None
                provenance[hdr] = "vlm_owned_blank"
            continue

        # 4. System-generated & dynamic fields
        if hdr == "substation_code":
            v = _clean_blank_string(asset_row.get("substation_code"))
            values[hdr] = str(v) if v is not None else None
            provenance[hdr] = "survey_metadata" if v is not None else "missing_information"
            continue

        if hdr == "feeder_code":
            v = _clean_blank_string(asset_row.get("feeder_code"))
            values[hdr] = str(v) if v is not None else None
            provenance[hdr] = "survey_metadata" if v is not None else "missing_information"
            continue

        if hdr == "landmark":
            values[hdr] = resolved_landmark
            provenance[hdr] = resolved_landmark_prov
            continue

        if hdr == "address":
            man_addr = _clean_blank_string(asset_row.get("address"))
            if man_addr is not None and asset_row.get("address_manually_verified"):
                values[hdr] = str(man_addr)
                provenance[hdr] = "authorized_manual_correction"
            else:
                values[hdr] = resolved_landmark
                provenance[hdr] = "derived_field" if resolved_landmark is not None else "missing_information"
            continue

        coord_prov = (
            "authorized_manual_correction"
            if coord_status == "verified"
            else "geolocation"
        )

        if hdr == "latitude":
            values[hdr] = lat_val
            provenance[hdr] = coord_prov if lat_val is not None else "missing_information"
            continue

        if hdr == "longitude":
            values[hdr] = lon_val
            provenance[hdr] = coord_prov if lon_val is not None else "missing_information"
            continue

        if hdr == "location_code_x":
            values[hdr] = loc_x_str
            provenance[hdr] = coord_prov if loc_x_str is not None else "missing_information"
            continue

        if hdr == "location_code_y":
            values[hdr] = loc_y_str
            provenance[hdr] = coord_prov if loc_y_str is not None else "missing_information"
            continue

        if hdr == "drone_image_reference":
            img_name = _clean_blank_string(exported_image_filename)
            values[hdr] = Path(str(img_name)).name if img_name is not None else None
            provenance[hdr] = "derived_field" if values[hdr] is not None else "missing_information"
            continue

        if hdr == "pole_type":
            values[hdr] = display_mat
            if display_mat is not None:
                provenance[hdr] = (
                    "authorized_manual_correction" if mat_verified else "material_classification"
                )
            else:
                provenance[hdr] = "missing_information"
            continue

        if hdr == "pole_height":
            values[hdr] = effective_pole_height
            provenance[hdr] = effective_height_prov
            continue

        if hdr == "clearance_from_ground":
            values[hdr] = effective_pole_height
            provenance[hdr] = "derived_field" if effective_pole_height is not None else "missing_information"
            continue

        if hdr == "voltage_level":
            values[hdr] = voltage_level
            if voltage_level is not None:
                if workbook_category == "DTC":
                    provenance[hdr] = "sheet1_business_default"
                else:
                    provenance[hdr] = (
                        "authorized_manual_correction"
                        if asset_row.get("class_manually_verified")
                        else "electrical_classification"
                    )
            else:
                provenance[hdr] = "missing_information"
            continue

        if hdr == "pole_category":
            raw_pc = _clean_blank_string(cat_defaults.get("pole_category"))
            values[hdr] = raw_pc
            if raw_pc is not None:
                if hdr in preserved_for_cat:
                    provenance[hdr] = (
                        "authorized_manual_correction"
                        if asset_row.get("class_manually_verified")
                        else "preserved_legacy_mapping"
                    )
                else:
                    provenance[hdr] = (
                        "authorized_manual_correction"
                        if asset_row.get("class_manually_verified")
                        else "electrical_classification"
                    )
            else:
                provenance[hdr] = "missing_information"
            continue

        if hdr == "verification_by":
            values[hdr] = manual_reviewer
            provenance[hdr] = "authorized_manual_correction" if manual_reviewer is not None else "missing_information"
            continue

        if hdr == "verification_date":
            values[hdr] = manual_date
            provenance[hdr] = "authorized_manual_correction" if manual_date is not None else "missing_information"
            continue

        # 5. Category defaults & Preserved legacy rules before pending-blank fallback
        if hdr in cat_defaults:
            raw_cat_val = _clean_blank_string(cat_defaults[hdr])
            values[hdr] = raw_cat_val
            if raw_cat_val is None:
                provenance[hdr] = "explicit_blank_rule"
            elif hdr in preserved_for_cat:
                provenance[hdr] = "preserved_legacy_mapping"
            else:
                provenance[hdr] = "sheet1_business_default"
            continue

        if hdr in global_defaults:
            raw_glob_val = _clean_blank_string(global_defaults[hdr])
            values[hdr] = raw_glob_val
            provenance[hdr] = "sheet1_business_default" if raw_glob_val is not None else "explicit_blank_rule"
            continue

        # 6. Pending / optional fields (e.g., gis_feature_id if supplied, else genuine empty cell)
        if hdr in blank_pending:
            values[hdr] = None
            provenance[hdr] = "explicit_blank_rule"
            continue

        if hdr == "gis_feature_id":
            gis_id = _clean_blank_string(asset_row.get("gis_feature_id"))
            if gis_id is not None:
                values[hdr] = gis_id
                provenance[hdr] = "preserved_legacy_mapping"
                continue

        values[hdr] = None
        provenance[hdr] = "missing_information"

    return values, provenance, conflicts


def map_asset_to_unified_row(
    asset_row: dict[str, Any],
    *,
    workbook_category: str,
    exported_image_filename: str | None,
    schema: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Backward-compatible wrapper returning `(column_values, provenance_by_column)`."""
    vals, prov, _ = map_asset_with_provenance(
        asset_row,
        workbook_category=workbook_category,
        exported_image_filename=exported_image_filename,
        schema=schema,
    )
    return vals, prov


def compute_category_column_coverage_report(
    schema: dict[str, Any] | None = None,
    *,
    sample_mapped_rows_by_category: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """
    Partition each category's exact Sheet1 schema columns (HT=81, LT=107, DTC=81, HTLT=81)
    into mutually exclusive configuration coverage buckets without double counting.
    """
    sch = schema or load_unified_excel_schema()
    blank_locked = set(sch.get("blank_locked_columns") or [])
    blank_pending = set(sch.get("blank_pending_columns") or [])
    vlm_owned = set(sch.get("vlm_owned_columns") or VLM_OWNED_COLUMNS)
    explicit_blanks = sch.get("explicit_blank_rules") or {}
    preserved_rules = sch.get("preserved_legacy_rules") or {}
    global_defaults = sch.get("global_defaults") or {}
    cat_defaults_all = sch.get("category_defaults") or {}

    per_category: dict[str, Any] = {}
    for cat in VALID_WORKBOOK_CATEGORIES:
        columns = get_category_columns(sch, cat)
        total_cols = len(columns)
        cat_defaults = cat_defaults_all.get(cat) or {}
        cat_preserved = set(preserved_rules.get(cat) or [])
        cat_explicit_blank = set((explicit_blanks.get(cat) or {}).keys())

        groups: dict[str, list[str]] = {
            "sheet1_business_defaults": [],
            "preserved_legacy_mappings": [],
            "survey_metadata": [],
            "gps_coordinates": [],
            "ai_model_predictions": [],
            "derived_and_existing_rules": [],
            "vlm_owned": [],
            "explicit_blank_or_pending": [],
            "unspecified_empty_optional": [],
        }

        for col in columns:
            hdr = str(col["header"])
            if hdr in blank_locked or hdr in blank_pending or hdr in cat_explicit_blank:
                groups["explicit_blank_or_pending"].append(hdr)
            elif hdr in vlm_owned:
                groups["vlm_owned"].append(hdr)
            elif hdr in {"substation_code", "feeder_code", "landmark"}:
                groups["survey_metadata"].append(hdr)
            elif hdr in {"latitude", "longitude", "location_code_x", "location_code_y"}:
                groups["gps_coordinates"].append(hdr)
            elif hdr == "pole_type":
                groups["ai_model_predictions"].append(hdr)
            elif hdr == "pole_category":
                if hdr in cat_preserved:
                    groups["preserved_legacy_mappings"].append(hdr)
                else:
                    groups["ai_model_predictions"].append(hdr)
            elif hdr == "voltage_level":
                if cat == "HT":
                    groups["ai_model_predictions"].append(hdr)
                elif cat == "DTC":
                    groups["sheet1_business_defaults"].append(hdr)
                else:
                    groups["unspecified_empty_optional"].append(hdr)
            elif hdr in {"address", "clearance_from_ground", "drone_image_reference", "verification_by", "verification_date"}:
                groups["derived_and_existing_rules"].append(hdr)
            elif hdr in cat_defaults and _clean_blank_string(cat_defaults[hdr]) is not None:
                if hdr in cat_preserved:
                    groups["preserved_legacy_mappings"].append(hdr)
                else:
                    groups["sheet1_business_defaults"].append(hdr)
            elif hdr in global_defaults and _clean_blank_string(global_defaults[hdr]) is not None:
                groups["sheet1_business_defaults"].append(hdr)
            else:
                groups["unspecified_empty_optional"].append(hdr)

        configured_populated_cols = (
            len(groups["sheet1_business_defaults"])
            + len(groups["preserved_legacy_mappings"])
            + len(groups["survey_metadata"])
            + len(groups["gps_coordinates"])
            + len(groups["ai_model_predictions"])
            + len(groups["derived_and_existing_rules"])
        )

        runtime_non_empty_counts: dict[str, Any] | None = None
        if sample_mapped_rows_by_category and sample_mapped_rows_by_category.get(cat):
            s_rows = sample_mapped_rows_by_category[cat]
            actual_non_empty = [
                sum(1 for col in columns if _clean_blank_string(sr.get(str(col["header"]))) is not None)
                for sr in s_rows
            ]
            mean_non_empty = round(sum(actual_non_empty) / len(actual_non_empty), 2)
            runtime_non_empty_counts = {
                "sample_row_count": len(s_rows),
                "min_non_empty_columns": min(actual_non_empty),
                "max_non_empty_columns": max(actual_non_empty),
                "mean_non_empty_columns": mean_non_empty,
                "actual_populated_percentage": round((mean_non_empty / float(total_cols)) * 100.0, 2),
            }

        per_category[cat] = {
            "total_columns": total_cols,
            "configured_populated_columns": configured_populated_cols,
            "configured_blank_or_vlm_columns": total_cols - configured_populated_cols,
            "vlm_owned_columns_count": len(groups["vlm_owned"]),
            "preserved_legacy_columns_count": len(groups["preserved_legacy_mappings"]),
            "configured_automation_percentage": round((configured_populated_cols / float(total_cols)) * 100.0, 2),
            "group_counts": {k: len(v) for k, v in groups.items()},
            "group_columns": groups,
            "runtime_actual_coverage": runtime_non_empty_counts,
        }

    return {
        "schema_version": sch.get("version"),
        "common_columns_count": len(sch.get("common_columns") or []),
        "lt_only_columns_count": len(sch.get("lt_only_columns") or []),
        "total_unique_columns": len(sch.get("all_unique_columns") or []),
        "category_column_counts": {c: per_category[c]["total_columns"] for c in VALID_WORKBOOK_CATEGORIES},
        "categories": per_category,
    }


def export_unified_category_workbook(
    output_path: str | Path,
    *,
    mapped_rows: list[dict[str, Any]],
    sheet_name: str,
    workbook_category: str = "HT",
    schema: dict[str, Any] | None = None,
) -> Path:
    """
    Write one clean category `.xlsx` workbook following its category-specific Sheet1 schema
    (`HT`/`DTC`/`HTLT`: 81 columns; `LT`: 107 columns).

    Guarantees:
    - Exact 1 header row, 0 embedded images, 0 merged cells, 0 formula-injection hazards.
    - Genuine empty cells (`None`) for all empty / VLM-owned / locked fields.
    - Header-only valid `.xlsx` with exact category column count when `mapped_rows` is empty.
    """
    sch = schema or load_unified_excel_schema()
    columns = get_category_columns(sch, workbook_category)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet_name[:31]

    headers = [str(c["header"]) for c in columns]
    ws.append(headers)

    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF", size=11)
    for col_idx, col_def in enumerate(columns, start=1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.column_dimensions[get_column_letter(col_idx)].width = int(col_def.get("width") or 18)

    ws.row_dimensions[1].height = 26
    ws.freeze_panes = "A2"

    for row_idx, rdict in enumerate(mapped_rows, start=2):
        for col_idx, col_def in enumerate(columns, start=1):
            hdr = str(col_def["header"])
            val = _clean_blank_string(rdict.get(hdr))
            cell = ws.cell(row=row_idx, column=col_idx)
            dtype = col_def.get("data_type")
            if val is None:
                cell.value = None
            elif dtype == "int":
                cell.value = int(round(float(val)))
            elif dtype == "float":
                cell.value = float(val)
            elif dtype == "text_or_int" and isinstance(val, int) and not isinstance(val, bool):
                cell.value = int(val)
            else:
                cell.value = sanitize_spreadsheet_text(str(val))
            if col_def.get("number_format") and cell.value is not None:
                cell.number_format = str(col_def["number_format"])
            cell.alignment = Alignment(vertical="center")
        ws.row_dimensions[row_idx].height = 20

    last_col = get_column_letter(len(columns))
    last_row = max(1, len(mapped_rows) + 1)
    ws.auto_filter.ref = f"A1:{last_col}{last_row}"

    wb.save(str(out))
    return out
