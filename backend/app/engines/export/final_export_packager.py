"""Phase 9: Category-wise unified Excel, class-wise full-pole image, ZIP packaging, and reconciliation validator."""

from __future__ import annotations

import csv
import json
import re
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import openpyxl

from backend.app.engines.export.excel_exporter import export_technical_excel_workbook
from backend.app.engines.export.gis_exporter import export_csv, export_geojson, export_json, export_kml
from backend.app.engines.export.unified_schema import (
    VALID_WORKBOOK_CATEGORIES,
    VLM_OWNED_COLUMNS,
    compute_category_column_coverage_report,
    export_unified_category_workbook,
    get_category_columns,
    load_unified_excel_schema,
    map_asset_with_provenance,
    route_class_to_workbook_category,
)


IMAGE_SUBDIRS = ("11kv_pole", "33kv_pole", "lt_pole", "dtc", "ht_lt_composite", "all_poles")

CATEGORY_WORKBOOK_META = {
    "HT": ("HT_pole_import.xlsx", "HT_Pole_Import"),
    "LT": ("LT_pole_import.xlsx", "LT_Pole_Import"),
    "DTC": ("DTC_import.xlsx", "DTC_Import"),
    "HTLT": ("HT_LT_composite_pole_import.xlsx", "HT_LT_Composite_Import"),
}

_DISALLOWED_SOURCE_BASENAMES = {
    "top_view.jpg",
    "top_view.jpeg",
    "top_view.png",
    "annotated_frame.jpg",
    "annotated_frame.png",
    "material_view.jpg",
    "enhanced_view.jpg",
}


def _safe_slug(text: str | None, fallback: str = "survey") -> str:
    raw = re.sub(r"[^A-Za-z0-9_-]+", "_", str(text or fallback)).strip("_")
    return raw[:24] or fallback


def _is_eligible_full_pole_image(path_str: str | None) -> Path | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return None
    low_name = p.name.lower()
    if low_name in _DISALLOWED_SOURCE_BASENAMES or "annotated" in low_name:
        return None
    if any("annotated" in part.lower() for part in p.parts):
        return None
    return p


def _write_zip_from_files(zip_path: Path, files_with_arcnames: list[tuple[Path, str]]) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        seen_arc: set[str] = set()
        for src, arc in files_with_arcnames:
            if src.is_file() and arc not in seen_arc:
                zf.write(src, arcname=arc)
                seen_arc.add(arc)
    return zip_path


def _clean_directory_contents(folder: Path) -> None:
    if not folder.exists():
        return
    for item in folder.iterdir():
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)
        else:
            item.unlink(missing_ok=True)


def generate_final_export_package(
    *,
    survey_run_id: str,
    survey_name: str,
    out_dir: Path,
    asset_rows: list[dict[str, Any]],
    processing_summary: dict[str, Any],
    source_rows: list[dict[str, Any]],
    quality_issues: list[dict[str, Any]],
    export_policy: str = "draft_include_proposed",
    include_suspected_false_positives: bool = False,
    schema_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Build clean `final_exports/` deliverables inside `out_dir`:
    - `excel/`: 4 category `.xlsx` files following category-specific Sheet1 schemas
      (HT/DTC/Composite: 81 common columns; LT: 107 columns)
    - `images/`: class-wise full-pole folders + `all_poles/` (no top-view/annotated/duplicates)
    - `review/`: review-required & excluded asset reports
    - `gis/`: validated GeoJSON, KML, CSV, JSON (using lon, lat without fabrication)
    - `reports/`: processing_report, technical_report.xlsx, export_validation_report.json, mapping_provenance.jsonl, schema_mapping_provenance_report.json
    - `downloads/`: 9 ZIP archives (including 11kV, 33kV, combined HT, LT, DTC, HT-LT, all images, all Excels, complete package)
    """
    if export_policy not in {"draft_include_proposed", "approved_only"}:
        export_policy = "draft_include_proposed"

    schema = load_unified_excel_schema(schema_path)
    expected_headers_by_cat: dict[str, list[str]] = {
        cat: [str(c["header"]) for c in get_category_columns(schema, cat)]
        for cat in VALID_WORKBOOK_CATEGORIES
    }
    blank_locked = set(schema.get("blank_locked_columns") or [])
    vlm_owned = set(schema.get("vlm_owned_columns") or VLM_OWNED_COLUMNS)

    final_root = out_dir / "final_exports"
    final_root.mkdir(parents=True, exist_ok=True)

    # Track export version cleanly across regenerations without leaving stale artifacts inside final_exports
    prev_val_path = final_root / "reports" / "export_validation_report.json"
    export_version = 1
    if prev_val_path.is_file():
        try:
            prev_data = json.loads(prev_val_path.read_text(encoding="utf-8"))
            export_version = int(prev_data.get("export_version") or 1) + 1
        except Exception:
            export_version = 1

    for sub in ("excel", "images", "review", "gis", "reports", "downloads"):
        _clean_directory_contents(final_root / sub)
        (final_root / sub).mkdir(parents=True, exist_ok=True)

    excel_dir = final_root / "excel"
    images_dir = final_root / "images"
    review_dir = final_root / "review"
    gis_dir = final_root / "gis"
    reports_dir = final_root / "reports"
    downloads_dir = final_root / "downloads"

    for cls_sub in IMAGE_SUBDIRS:
        (images_dir / cls_sub).mkdir(parents=True, exist_ok=True)

    survey_prefix = _safe_slug(survey_run_id[:8] or survey_name, "survey")

    routed_excel_rows: dict[str, list[dict[str, Any]]] = {c: [] for c in VALID_WORKBOOK_CATEGORIES}
    class_image_counts: dict[str, int] = {k: 0 for k in IMAGE_SUBDIRS}
    included_rows: list[dict[str, Any]] = []
    included_asset_ids: list[str] = []
    excluded_assets: list[dict[str, Any]] = []
    missing_image_assets: list[str] = []
    provenance_entries: list[dict[str, Any]] = []
    manual_rule_conflicts: list[dict[str, Any]] = []
    manual_overridden_locked_keys: set[tuple[str, str]] = set()
    used_filenames: set[str] = set()
    filename_collisions: list[dict[str, str]] = []
    exported_files_by_class: dict[str, list[tuple[Path, str]]] = {
        "11kv_pole": [],
        "33kv_pole": [],
        "lt_pole": [],
        "dtc": [],
        "ht_lt_composite": [],
        "all_poles": [],
    }

    for row in asset_rows:
        asset_code = str(row.get("asset_id") or row.get("asset_code") or "")
        internal_id = str(row.get("internal_asset_id") or asset_code)
        eff_cls = str(row.get("predicted_asset_class") or row.get("predicted_class") or "").strip().lower()
        rev_decision = str(row.get("review_decision") or "").strip().lower()
        assoc_status = str(row.get("association_status") or "").strip().lower()
        verif_status = str(
            row.get("candidate_verification_status") or row.get("verification_status") or ""
        ).strip().lower()
        review_req = bool(row.get("review_required"))

        # Check exclusion rules cleanly and honestly
        excl_reason: str | None = None
        if rev_decision in {"rejected", "reject_non_pole"} or verif_status in {"manually_rejected_non_pole", "rejected_detection", "filtered_low_confidence"} or assoc_status in {"rejected_non_pole", "filtered_low_confidence"}:
            excl_reason = "rejected_non_pole_by_manual_review" if rev_decision != "rejected" else "rejected_by_manual_review"
        elif rev_decision == "confirm_duplicate" or assoc_status == "superseded_duplicate":
            excl_reason = "resolved_duplicate_superseded"
        elif not eff_cls or eff_cls not in {"11kv_pole", "33kv_pole", "lt_pole", "dtc", "ht_lt_composite"}:
            excl_reason = "missing_or_unclassified_electrical_class"
        elif eff_cls == "ht_lt_composite" and rev_decision not in {"approved", "corrected", "confirm_pole"} and not row.get("class_manually_verified"):
            # Never auto-route unverified composite classifications into final composite sheet
            excl_reason = "unverified_ht_lt_composite_requires_manual_approval"
        elif verif_status == "suspected_false_positive" and rev_decision not in {"approved", "confirm_pole"}:
            if export_policy == "approved_only" or not include_suspected_false_positives:
                excl_reason = "unresolved_suspected_false_positive"
        elif export_policy == "approved_only" and review_req and rev_decision not in {"approved", "confirm_pole"}:
            excl_reason = "pending_manual_review_under_approved_only_policy"

        target_cat = route_class_to_workbook_category(eff_cls)
        if excl_reason is not None or target_cat is None:
            excluded_assets.append(
                {
                    "asset_code": asset_code,
                    "internal_asset_id": internal_id,
                    "effective_class": eff_cls or None,
                    "review_required": review_req,
                    "review_reason": row.get("review_reason"),
                    "exclusion_reason": excl_reason or "unroutable_class",
                }
            )
            continue

        preserve_orig = bool(
            row.get("preserve_original_image_filename")
            or row.get("image_processing_mode") == "multi_view_dji_images"
        )
        # Copy canonical full-pole image (for multi-view DJI mode, export untouched original full-view image)
        src_img = _is_eligible_full_pole_image(
            (
                row.get("original_full_view_export_path")
                or row.get("full_view_image")
                or row.get("source_image_path")
                or row.get("classification_image")
            )
            if preserve_orig
            else (
                row.get("classification_image")
                or row.get("pole_image")
                or row.get("full_view_image")
            )
        )
        exported_filename: str | None = None
        if src_img is not None:
            ext = src_img.suffix or ".jpg"
            if preserve_orig:
                orig_fn = Path(str(row.get("source_image_filename") or src_img.name)).name
                orig_stem = Path(orig_fn).stem or _safe_slug(asset_code)
                orig_ext = Path(orig_fn).suffix or ext
                cand_name = orig_fn
                if cand_name in used_filenames:
                    cand_name = f"{orig_stem}_{_safe_slug(asset_code)}{orig_ext}"
                    suffix_idx = 2
                    while cand_name in used_filenames:
                        cand_name = f"{orig_stem}_{_safe_slug(asset_code)}_{suffix_idx}{orig_ext}"
                        suffix_idx += 1
                    filename_collisions.append(
                        {
                            "asset_code": asset_code,
                            "original_filename": orig_fn,
                            "resolved_filename": cand_name,
                            "reason": "duplicate_original_full_view_filename_disambiguated",
                        }
                    )
            else:
                ext_low = ext.lower()
                base_name = f"{survey_prefix}_{_safe_slug(asset_code)}_{eff_cls}{ext_low}"
                cand_name = base_name
                suffix_idx = 2
                while cand_name in used_filenames:
                    cand_name = f"{survey_prefix}_{_safe_slug(asset_code)}_{eff_cls}_{suffix_idx}{ext_low}"
                    suffix_idx += 1
            used_filenames.add(cand_name)
            exported_filename = cand_name

            cls_dst = images_dir / eff_cls / cand_name
            all_dst = images_dir / "all_poles" / cand_name
            shutil.copy2(src_img, cls_dst)
            shutil.copy2(src_img, all_dst)
            class_image_counts[eff_cls] += 1
            class_image_counts["all_poles"] += 1
            exported_files_by_class[eff_cls].append((cls_dst, f"{eff_cls}/{cand_name}"))
            exported_files_by_class["all_poles"].append((all_dst, f"all_poles/{cand_name}"))
        else:
            missing_image_assets.append(asset_code)

        mapped_vals, field_prov, row_conflicts = map_asset_with_provenance(
            row,
            workbook_category=target_cat,
            exported_image_filename=exported_filename,
            schema=schema,
        )
        routed_excel_rows[target_cat].append(mapped_vals)
        row_idx_in_cat = len(routed_excel_rows[target_cat]) + 1
        for cf in row_conflicts:
            manual_rule_conflicts.append(
                {
                    "asset_code": asset_code,
                    "internal_asset_id": internal_id,
                    "workbook_category": target_cat,
                    **cf,
                }
            )
            if cf.get("field") in blank_locked:
                manual_overridden_locked_keys.add((f"{target_cat}:row{row_idx_in_cat}", str(cf.get("field"))))
        included_rows.append(
            {
                **row,
                "final_workbook_category": target_cat,
                "exported_image_filename": exported_filename,
            }
        )
        included_asset_ids.append(internal_id)
        provenance_entries.append(
            {
                "asset_code": asset_code,
                "internal_asset_id": internal_id,
                "workbook_category": target_cat,
                "effective_class": eff_cls,
                "exported_image_filename": exported_filename,
                "provenance_by_column": field_prov,
                "manual_rule_conflicts": row_conflicts,
            }
        )

    # Write 4 category-specific Sheet1 workbooks (HT/DTC/HTLT: 81 cols; LT: 107 cols)
    excel_paths: dict[str, Path] = {}
    for cat in VALID_WORKBOOK_CATEGORIES:
        fname, sname = CATEGORY_WORKBOOK_META[cat]
        p = export_unified_category_workbook(
            excel_dir / fname,
            mapped_rows=routed_excel_rows[cat],
            sheet_name=sname,
            workbook_category=cat,
            schema=schema,
        )
        excel_paths[cat] = p

    # Review summaries & unresolved inventory
    review_rows = [r for r in asset_rows if r.get("review_required")]
    review_csv_path = review_dir / "review_required_assets.csv"
    with review_csv_path.open("w", encoding="utf-8", newline="") as f:
        rw = csv.DictWriter(
            f,
            fieldnames=["asset_code", "effective_class", "coordinate_status", "review_required", "review_reason"],
        )
        rw.writeheader()
        for r in review_rows:
            rw.writerow(
                {
                    "asset_code": r.get("asset_id"),
                    "effective_class": r.get("predicted_asset_class") or r.get("predicted_class"),
                    "coordinate_status": r.get("coordinate_status"),
                    "review_required": r.get("review_required"),
                    "review_reason": r.get("review_reason"),
                }
            )

    unresolved_path = review_dir / "unresolved_assets_summary.json"
    included_unreviewed_pre = sum(1 for r in included_rows if r.get("review_required"))
    policy_label = (
        "DRAFT DELIVERABLE (includes unreviewed proposals)"
        if export_policy == "draft_include_proposed" and included_unreviewed_pre > 0
        else (
            "APPROVED DELIVERABLE (reviewed poles only)"
            if export_policy == "approved_only" or included_unreviewed_pre == 0
            else "DRAFT DELIVERABLE"
        )
    )
    unresolved_path.write_text(
        json.dumps(
            {
                "survey_run_id": survey_run_id,
                "export_policy": export_policy,
                "policy_label": policy_label,
                "is_draft_deliverable": bool(export_policy == "draft_include_proposed" and included_unreviewed_pre > 0),
                "total_candidate_assets": len(asset_rows),
                "included_assets_count": len(included_rows),
                "included_assets_still_requiring_review": included_unreviewed_pre,
                "review_required_count": len(review_rows),
                "excluded_assets_count": len(excluded_assets),
                "excluded_assets": excluded_assets,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # GIS & legacy/technical reports inside final_exports/gis & reports
    geojson_p = export_geojson(included_rows, gis_dir / "assets.geojson")
    kml_p = export_kml(included_rows, gis_dir / "assets.kml")
    csv_p = export_csv(included_rows, gis_dir / "asset_inventory.csv")
    json_p = export_json(included_rows, gis_dir / "assets.json")

    tech_p = export_technical_excel_workbook(
        reports_dir / "technical_report.xlsx",
        asset_rows=asset_rows,
        processing_summary=processing_summary,
        source_files_rows=source_rows,
        quality_issues=quality_issues,
    )
    proc_src = out_dir / "processing_report.json"
    proc_dst = reports_dir / "processing_report.json"
    if proc_src.is_file():
        shutil.copy2(proc_src, proc_dst)
    else:
        proc_dst.write_text(json.dumps(processing_summary, indent=2), encoding="utf-8")

    prov_jsonl = reports_dir / "mapping_provenance.jsonl"
    provenance_summary_counts: dict[str, int] = {}
    with prov_jsonl.open("w", encoding="utf-8") as pfh:
        for entry in provenance_entries:
            pfh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            for p_src in (entry.get("provenance_by_column") or {}).values():
                provenance_summary_counts[p_src] = provenance_summary_counts.get(p_src, 0) + 1

    cov_summary = compute_category_column_coverage_report(
        schema, sample_mapped_rows_by_category=routed_excel_rows
    )
    prov_summary_path = reports_dir / "schema_mapping_provenance_report.json"
    prov_summary_path.write_text(
        json.dumps(
            {
                "survey_run_id": survey_run_id,
                "schema_version": schema.get("version"),
                "schema_status": schema.get("schema_status"),
                "schema_column_counts_by_category": {c: len(h) for c, h in expected_headers_by_cat.items()},
                "total_assets_mapped": len(provenance_entries),
                "provenance_cell_counts": provenance_summary_counts,
                "manual_rule_conflicts_count": len(manual_rule_conflicts),
                "manual_rule_conflicts": manual_rule_conflicts,
                "column_coverage_summary": cov_summary,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Programmatic Reconciliation & Validation across written workbooks & exported images
    header_mismatches: list[str] = []
    blank_violations: list[str] = []
    vlm_placeholder_violations: list[str] = []
    missing_image_refs: list[dict[str, str]] = []
    embedded_img_workbooks: list[str] = []
    merged_cell_workbooks: list[str] = []
    row_counts_verified: dict[str, int] = {}

    for cat, xp in excel_paths.items():
        wb = openpyxl.load_workbook(xp, data_only=True)
        ws = wb.active
        actual_headers = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
        if actual_headers != expected_headers_by_cat[cat]:
            header_mismatches.append(cat)
        if getattr(ws, "_images", []):
            embedded_img_workbooks.append(cat)
        if getattr(ws.merged_cells, "ranges", []):
            merged_cell_workbooks.append(cat)

        hdr_to_col = {h: idx for idx, h in enumerate(actual_headers, start=1)}
        row_counts_verified[cat] = max(0, ws.max_row - 1)
        for r_idx in range(2, ws.max_row + 1):
            for bl in blank_locked:
                c_i = hdr_to_col.get(bl)
                if c_i and ws.cell(row=r_idx, column=c_i).value is not None:
                    if (f"{cat}:row{r_idx}", bl) not in manual_overridden_locked_keys:
                        blank_violations.append(f"{cat}:row{r_idx}:{bl}")
            for vc in vlm_owned:
                c_i = hdr_to_col.get(vc)
                if c_i:
                    v_val = ws.cell(row=r_idx, column=c_i).value
                    if isinstance(v_val, str) and v_val.strip().lower() in {"vlm", "n/a", "na", "unknown", "pending", "tbd"}:
                        vlm_placeholder_violations.append(f"{cat}:row{r_idx}:{vc}={v_val!r}")
            img_ci = hdr_to_col.get("drone_image_reference")
            img_ref = ws.cell(row=r_idx, column=img_ci).value if img_ci else None
            if img_ref:
                if not (images_dir / "all_poles" / str(img_ref)).is_file():
                    missing_image_refs.append({"category": cat, "row": str(r_idx), "ref": str(img_ref)})
        wb.close()

    dup_asset_refs = len(included_asset_ids) - len(set(included_asset_ids))
    included_unreviewed = sum(1 for r in included_rows if r.get("review_required"))
    if len(header_mismatches) + len(blank_violations) + len(vlm_placeholder_violations) + len(missing_image_refs) + dup_asset_refs > 0:
        val_status = "validation_errors_detected"
    elif export_policy == "draft_include_proposed" and (included_unreviewed > 0 or len(excluded_assets) > 0):
        val_status = "draft_contains_unreviewed_or_excluded_assets"
    else:
        val_status = "validated_clean"

    validation_report = {
        "survey_run_id": survey_run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "export_version": export_version,
        "export_policy": export_policy,
        "policy_label": policy_label,
        "is_draft_deliverable": bool(export_policy == "draft_include_proposed" and included_unreviewed > 0),
        "export_status": val_status,
        "schema_version": schema.get("version"),
        "schema_status": schema.get("schema_status"),
        "schema_column_counts_by_category": {c: len(h) for c, h in expected_headers_by_cat.items()},
        "schema_common_column_count": len(schema.get("common_columns") or expected_headers_by_cat["HT"]),
        "schema_lt_column_count": len(expected_headers_by_cat["LT"]),
        "coordinate_mapping": schema.get("coordinate_mapping") or {},
        "column_coverage_summary": cov_summary,
        "provenance_cell_counts": provenance_summary_counts,
        "manual_rule_conflicts_count": len(manual_rule_conflicts),
        "manual_rule_conflicts": manual_rule_conflicts,
        "pole_type_unavailable_assets_count": sum(
            1
            for pe in provenance_entries
            if pe.get("provenance_by_column", {}).get("pole_type") in {"unavailable_blank", "missing_information"}
        ),
        "pole_type_unavailable_reasons": sorted(
            {
                str(r.get("material_unavailable_reason"))
                for r in included_rows
                if r.get("material_unavailable_reason")
            }
        ),
        "input_folder_metadata_missing_count": sum(
            1
            for pe in provenance_entries
            if pe.get("provenance_by_column", {}).get("landmark") in {"unavailable_blank", "missing_information"}
        ),
        "reference_files_inspected": schema.get("reference_files_inspected") or [],
        "missing_reference_files": schema.get("missing_reference_files") or [],
        "total_physical_asset_candidates": len(asset_rows),
        "included_assets_count": len(included_rows),
        "included_assets_still_requiring_review": included_unreviewed,
        "assets_pending_review_total": len(review_rows),
        "excluded_assets_count": len(excluded_assets),
        "excluded_assets": excluded_assets,
        "excel_row_counts_by_category": row_counts_verified,
        "image_counts_by_category": class_image_counts,
        "missing_image_source_count": len(missing_image_assets),
        "missing_image_refs_count": len(missing_image_refs),
        "filename_collisions_count": len(filename_collisions),
        "filename_collisions": filename_collisions,
        "duplicate_asset_references": dup_asset_refs,
        "header_mismatches": header_mismatches,
        "blank_locked_violations": blank_violations,
        "vlm_placeholder_violations": vlm_placeholder_violations,
        "embedded_image_workbooks": embedded_img_workbooks,
        "merged_cell_workbooks": merged_cell_workbooks,
        "validation_passed": val_status != "validation_errors_detected",
        "validation_limitation": (
            "Export reconciliation verifies structural consistency across rows, images, and schema; "
            "zero duplicate export rows does not guarantee zero physical detection errors without ground truth."
        ),
    }
    val_report_path = reports_dir / "export_validation_report.json"
    val_report_path.write_text(json.dumps(validation_report, indent=2), encoding="utf-8")

    # Build all 9 ZIP deliverable packages cleanly (strictly excluding weights/source/DB/raw videos)
    zip_paths: dict[str, Path] = {}
    for cls_key in ("11kv_pole", "33kv_pole", "lt_pole", "dtc", "ht_lt_composite", "all_poles"):
        zip_paths[f"images_{cls_key}"] = _write_zip_from_files(
            downloads_dir / f"images_{cls_key}.zip",
            exported_files_by_class[cls_key],
        )

    zip_paths["images_ht_combined"] = _write_zip_from_files(
        downloads_dir / "images_ht_combined.zip",
        exported_files_by_class["11kv_pole"] + exported_files_by_class["33kv_pole"],
    )

    zip_paths["all_excel_files"] = _write_zip_from_files(
        downloads_dir / "all_excel_files.zip",
        [(xp, f"excel/{xp.name}") for xp in excel_paths.values()],
    )

    complete_items: list[tuple[Path, str]] = []
    for xp in excel_paths.values():
        complete_items.append((xp, f"excel/{xp.name}"))
    for cls_key in ("11kv_pole", "33kv_pole", "lt_pole", "dtc", "ht_lt_composite", "all_poles"):
        for src_p, arc in exported_files_by_class[cls_key]:
            complete_items.append((src_p, f"images/{arc}"))
    for g_p in (geojson_p, kml_p, csv_p, json_p):
        complete_items.append((g_p, f"gis/{g_p.name}"))
    complete_items.append((review_csv_path, f"review/{review_csv_path.name}"))
    complete_items.append((unresolved_path, f"review/{unresolved_path.name}"))
    complete_items.append((val_report_path, f"reports/{val_report_path.name}"))
    complete_items.append((proc_dst, f"reports/{proc_dst.name}"))

    zip_paths["complete_survey_deliverables"] = _write_zip_from_files(
        downloads_dir / "complete_survey_deliverables.zip",
        complete_items,
    )

    return {
        "final_root": str(final_root),
        "excel_paths": {k: str(v) for k, v in excel_paths.items()},
        "zip_paths": {k: str(v) for k, v in zip_paths.items()},
        "gis_paths": {
            "geojson": str(geojson_p),
            "kml": str(kml_p),
            "csv": str(csv_p),
            "json": str(json_p),
        },
        "reports_paths": {
            "export_validation_report": str(val_report_path),
            "technical_xlsx": str(tech_p),
            "processing_report": str(proc_dst),
            "mapping_provenance": str(prov_jsonl),
            "schema_mapping_provenance_report": str(prov_summary_path),
            "review_csv": str(review_csv_path),
            "unresolved_summary": str(unresolved_path),
        },
        "validation_report": validation_report,
    }
