"""Phase 8: Centralized Unified 115-Column MSEDCL Business Excel Schema & Field Mapping Engine."""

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


def load_unified_excel_schema(schema_path: str | Path | None = None) -> dict[str, Any]:
    """
    Load and validate the single authoritative 115-column unified business Excel schema.

    Raises ValueError on duplicate headers, unsupported category rules, or blank-lock violations.
    """
    path = Path(schema_path) if schema_path else DEFAULT_UNIFIED_SCHEMA_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Unified Excel schema configuration not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    columns = raw.get("columns") or []
    if not isinstance(columns, list) or not columns:
        raise ValueError("Unified Excel schema must define a non-empty ordered 'columns' list.")

    seen_headers: set[str] = set()
    for idx, col in enumerate(columns, start=1):
        if not isinstance(col, dict) or not col.get("header"):
            raise ValueError(f"Column #{idx} in unified schema is missing 'header'.")
        hdr = str(col["header"])
        if hdr in seen_headers:
            raise ValueError(f"Duplicate column header in unified Excel schema: {hdr!r}")
        seen_headers.add(hdr)

    blank_locked = set(raw.get("blank_locked_columns") or [])
    required_locked = {"pole_number_id", "id", "nin", "asset_id"}
    if not required_locked.issubset(blank_locked):
        raise ValueError(
            f"Unified schema must lock required blank fields {sorted(required_locked)}; got {sorted(blank_locked)}"
        )
    for req_lock in required_locked:
        if req_lock not in seen_headers:
            raise ValueError(f"Required blank-locked column '{req_lock}' missing from schema headers.")

    global_defaults = raw.get("global_defaults") or {}
    cat_defaults = raw.get("category_defaults") or {}
    for col in blank_locked:
        if col in global_defaults:
            raise ValueError(f"Conflicting default for blank-locked column '{col}' in global_defaults.")
    for cat_key, cat_map in cat_defaults.items():
        if cat_key not in VALID_WORKBOOK_CATEGORIES:
            raise ValueError(f"Unsupported category in category_defaults: {cat_key!r}")
        if not isinstance(cat_map, dict):
            raise ValueError(f"category_defaults['{cat_key}'] must be a mapping.")
        for col in blank_locked:
            if col in cat_map:
                raise ValueError(f"Conflicting default for blank-locked column '{col}' in category '{cat_key}'.")

    return raw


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
    if not raw or raw.lower() in {"none", "null", "nan", "na", "n/a", "tbd", "unknown"}:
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
    """Convert literal placeholder strings (`None`, `null`, `NaN`, `N/A`, `TBD`, `Unknown`) to empty None."""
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
        if not s or s.lower() in {"none", "null", "nan", "na", "n/a", "tbd", "unknown"}:
            return None
        return sanitize_spreadsheet_text(s)
    return val


def map_asset_to_unified_row(
    asset_row: dict[str, Any],
    *,
    workbook_category: str,
    exported_image_filename: str | None,
    schema: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    """
    Map one physical asset into exact ordered 115-column values plus per-field provenance.

    Returns `(column_values, provenance_by_column)`.
    Never fabricates IDs, coordinates, drone-as-pole altitude, composite outputs, or PSJ typos.
    """
    if workbook_category not in VALID_WORKBOOK_CATEGORIES:
        raise ValueError(f"Invalid workbook category: {workbook_category}")

    columns = schema["columns"]
    blank_locked = set(schema.get("blank_locked_columns") or [])
    blank_pending = set(schema.get("blank_pending_columns") or [])
    global_defaults: dict[str, Any] = dict(schema.get("global_defaults") or {})
    cat_defaults: dict[str, Any] = dict((schema.get("category_defaults") or {}).get(workbook_category) or {})
    safety_sensitive = set(schema.get("safety_sensitive_default_columns") or [])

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
    x_source = str(coord_map.get("location_code_x") or "longitude").strip().lower()
    y_source = str(coord_map.get("location_code_y") or "latitude").strip().lower()
    coord_decimals = int(coord_map.get("decimal_places") or 8)

    folder_base = _clean_blank_string(asset_row.get("input_folder_name"))
    if folder_base is None and asset_row.get("source_folder") is not None:
        folder_base, _ = extract_input_folder_basename(asset_row.get("source_folder"))

    manual_overrides = dict(asset_row.get("manual_field_overrides") or {})

    voltage_level: str | None = None
    if workbook_category == "HT":
        if eff_class == "11kv_pole":
            voltage_level = "11kV"
        elif eff_class == "33kv_pole":
            voltage_level = "33kV"

    lat_val = round(float(lat), coord_decimals) if has_coords else None
    lon_val = round(float(lon), coord_decimals) if has_coords else None
    dgps_str = (
        f"{lat_val:.{coord_decimals}f}, {lon_val:.{coord_decimals}f}"
        if (lat_val is not None and lon_val is not None)
        else None
    )
    axis_lookup = {"latitude": lat_val, "longitude": lon_val}
    loc_x_raw = axis_lookup.get(x_source)
    loc_y_raw = axis_lookup.get(y_source)
    loc_x_str = f"{loc_x_raw:.{coord_decimals}f}" if loc_x_raw is not None else None
    loc_y_str = f"{loc_y_raw:.{coord_decimals}f}" if loc_y_raw is not None else None

    manual_reviewer = _clean_blank_string(asset_row.get("verification_by") or asset_row.get("reviewed_by"))
    manual_date = _clean_blank_string(asset_row.get("verification_date") or asset_row.get("reviewed_at"))

    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}

    for col in columns:
        hdr = str(col["header"])

        if hdr in blank_locked:
            values[hdr] = None
            provenance[hdr] = "blank_locked"
            continue

        if hdr in manual_overrides:
            ov = _clean_blank_string(manual_overrides[hdr])
            values[hdr] = ov
            provenance[hdr] = "manual_verified" if ov is not None else "unavailable_blank"
            continue

        if hdr in blank_pending:
            values[hdr] = None
            provenance[hdr] = "unavailable_pending_blank"
            continue

        if hdr in {"landmark", "address"}:
            man_val = _clean_blank_string(asset_row.get(hdr))
            if man_val is not None and asset_row.get(f"{hdr}_manually_verified"):
                values[hdr] = str(man_val)
                provenance[hdr] = "manual_verified"
            else:
                values[hdr] = str(folder_base) if folder_base is not None else None
                provenance[hdr] = "input_folder_metadata" if folder_base is not None else "unavailable_blank"
            continue

        is_image_source = str(asset_row.get("source_type") or "") == "geotagged_images"
        coord_prov = (
            "manual_verified"
            if coord_status == "verified"
            else ("image_metadata_exif_or_xmp" if is_image_source else "model_or_srt_estimate")
        )

        if hdr == "location_code_x":
            values[hdr] = loc_x_str
            provenance[hdr] = coord_prov if loc_x_str is not None else "unavailable_blank"
            continue

        if hdr == "location_code_y":
            values[hdr] = loc_y_str
            provenance[hdr] = coord_prov if loc_y_str is not None else "unavailable_blank"
            continue

        if hdr == "substation_code":
            v = _clean_blank_string(asset_row.get("substation_code"))
            values[hdr] = str(v) if v is not None else None
            provenance[hdr] = "survey_metadata" if v is not None else "unavailable_blank"
            continue

        if hdr == "feeder_code":
            v = _clean_blank_string(asset_row.get("feeder_code"))
            values[hdr] = str(v) if v is not None else None
            provenance[hdr] = "survey_metadata" if v is not None else "unavailable_blank"
            continue

        is_image_source = str(asset_row.get("source_type") or "") == "geotagged_images"
        if hdr == "latitude":
            values[hdr] = lat_val
            provenance[hdr] = (
                "manual_verified" if (lat_val is not None and coord_status == "verified")
                else (
                    ("image_metadata_exif_or_xmp" if is_image_source else "model_or_srt_estimate")
                    if lat_val is not None
                    else "unavailable_blank"
                )
            )
            continue

        if hdr == "longitude":
            values[hdr] = lon_val
            provenance[hdr] = (
                "manual_verified" if (lon_val is not None and coord_status == "verified")
                else (
                    ("image_metadata_exif_or_xmp" if is_image_source else "model_or_srt_estimate")
                    if lon_val is not None
                    else "unavailable_blank"
                )
            )
            continue

        if hdr == "dgps_coordinates":
            values[hdr] = dgps_str
            provenance[hdr] = (
                "manual_verified_coordinate_pair" if (dgps_str is not None and coord_status == "verified")
                else (
                    ("image_gps_coordinate_pair_not_survey_dgps" if is_image_source else "srt_derived_coordinate_pair_not_survey_dgps")
                    if dgps_str is not None
                    else "unavailable_blank"
                )
            )
            continue

        if hdr == "drone_image_reference":
            img_name = _clean_blank_string(exported_image_filename)
            values[hdr] = Path(str(img_name)).name if img_name is not None else None
            provenance[hdr] = "exported_full_pole_filename" if values[hdr] is not None else "unavailable_blank"
            continue

        if hdr == "pole_type":
            values[hdr] = display_mat
            if display_mat is not None:
                provenance[hdr] = (
                    "manual_verified"
                    if mat_verified
                    else "model_prediction"
                )
            else:
                provenance[hdr] = "unavailable_blank"
            continue

        if hdr == "voltage_level":
            values[hdr] = voltage_level
            if voltage_level is not None:
                provenance[hdr] = (
                    "manual_verified" if asset_row.get("class_manually_verified") else "model_prediction"
                )
            else:
                provenance[hdr] = "not_applicable_or_unavailable_blank"
            continue

        if hdr == "verification_by":
            values[hdr] = manual_reviewer
            provenance[hdr] = "manual_verified" if manual_reviewer is not None else "unavailable_blank"
            continue

        if hdr == "verification_date":
            values[hdr] = manual_date
            provenance[hdr] = "manual_verified" if manual_date is not None else "unavailable_blank"
            continue

        # Category-specific approved business defaults precede global defaults
        if hdr in cat_defaults:
            raw_cat_val = _clean_blank_string(cat_defaults[hdr])
            values[hdr] = raw_cat_val
            if raw_cat_val is None:
                provenance[hdr] = "unavailable_blank"
            else:
                provenance[hdr] = (
                    "business_default_safety_reviewable" if hdr in safety_sensitive else "business_default"
                )
            continue

        if hdr in global_defaults:
            raw_glob_val = _clean_blank_string(global_defaults[hdr])
            values[hdr] = raw_glob_val
            if raw_glob_val is None:
                provenance[hdr] = "unavailable_blank"
            else:
                provenance[hdr] = (
                    "business_default_safety_reviewable" if hdr in safety_sensitive else "business_default"
                )
            continue

        # Unsupported optional field -> strictly genuine empty cell
        values[hdr] = None
        provenance[hdr] = "unavailable_blank"

    return values, provenance


def compute_category_column_coverage_report(
    schema: dict[str, Any] | None = None,
    *,
    sample_mapped_rows_by_category: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """
    Partition all 115 unified schema columns into mutually exclusive configuration coverage buckets
    per category (`HT`, `LT`, `DTC`, `HTLT`), without double counting.
    """
    sch = schema or load_unified_excel_schema()
    columns = sch["columns"]
    total_cols = len(columns)
    blank_locked = set(sch.get("blank_locked_columns") or [])
    blank_pending = set(sch.get("blank_pending_columns") or [])
    global_defaults = sch.get("global_defaults") or {}
    cat_defaults_all = sch.get("category_defaults") or {}

    per_category: dict[str, Any] = {}
    for cat in VALID_WORKBOOK_CATEGORIES:
        cat_defaults = cat_defaults_all.get(cat) or {}
        groups: dict[str, list[str]] = {
            "business_defaults": [],
            "survey_metadata": [],
            "input_folder_metadata": [],
            "gps_coordinates": [],
            "ai_model_predictions": [],
            "other_existing_rules": [],
            "intentionally_blank": [],
            "remaining_for_vlm_or_manual": [],
        }
        for col in columns:
            hdr = str(col["header"])
            if hdr in blank_locked or hdr in blank_pending:
                groups["intentionally_blank"].append(hdr)
            elif hdr in {"substation_code", "feeder_code"}:
                groups["survey_metadata"].append(hdr)
            elif hdr in {"landmark", "address"}:
                groups["input_folder_metadata"].append(hdr)
            elif hdr in {"latitude", "longitude", "location_code_x", "location_code_y", "dgps_coordinates"}:
                groups["gps_coordinates"].append(hdr)
            elif hdr == "pole_type":
                groups["ai_model_predictions"].append(hdr)
            elif hdr == "voltage_level":
                # HT dynamically derives 11kV/33kV from classifier; LT/DTC/HTLT remain N/A blank
                if cat == "HT":
                    groups["ai_model_predictions"].append(hdr)
                else:
                    groups["intentionally_blank"].append(hdr)
            elif hdr in {"drone_image_reference", "verification_by", "verification_date"}:
                groups["other_existing_rules"].append(hdr)
            elif hdr in cat_defaults and _clean_blank_string(cat_defaults[hdr]) is not None:
                groups["business_defaults"].append(hdr)
            elif hdr in global_defaults and _clean_blank_string(global_defaults[hdr]) is not None:
                groups["business_defaults"].append(hdr)
            elif cat == "HTLT" and hdr in {"pole_height", "clearance_from_ground", "surveyor_remarks", "guarding", "jumper_type", "crossing_details"}:
                groups["intentionally_blank"].append(hdr)
            elif (
                (cat == "LT" and hdr in {"surveyor_remarks", "jumper_type"})
                or (cat == "DTC" and hdr in {"surveyor_remarks", "crossing_details"})
                or (cat == "HT" and hdr == "crossing_details")
            ):
                groups["intentionally_blank"].append(hdr)
            else:
                groups["remaining_for_vlm_or_manual"].append(hdr)

        configured_populated_cols = (
            len(groups["business_defaults"])
            + len(groups["survey_metadata"])
            + len(groups["input_folder_metadata"])
            + len(groups["gps_coordinates"])
            + len(groups["ai_model_predictions"])
            + len(groups["other_existing_rules"])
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
            "configured_automation_percentage": round((configured_populated_cols / float(total_cols)) * 100.0, 2),
            "group_counts": {k: len(v) for k, v in groups.items()},
            "group_columns": groups,
            "runtime_actual_coverage": runtime_non_empty_counts,
        }

    return {
        "total_columns": total_cols,
        "categories": per_category,
    }


def export_unified_category_workbook(
    output_path: str | Path,
    *,
    mapped_rows: list[dict[str, Any]],
    sheet_name: str,
    schema: dict[str, Any] | None = None,
) -> Path:
    """
    Write one clean category `.xlsx` workbook following the authoritative 115-column unified schema.

    Guarantees:
    - Exact 1 header row, 0 embedded images, 0 merged cells, 0 formula-injection hazards.
    - Genuine empty cells (`None`) for all unsupported / blank-locked fields.
    - Header-only valid `.xlsx` when `mapped_rows` is empty.
    """
    sch = schema or load_unified_excel_schema()
    columns = sch["columns"]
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
            if val is None:
                cell.value = None
            elif col_def.get("data_type") == "int":
                cell.value = int(round(float(val)))
            elif col_def.get("data_type") == "float":
                cell.value = float(val)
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
