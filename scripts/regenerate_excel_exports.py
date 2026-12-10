"""Schema-version-aware Excel deliverable regeneration CLI without rerunning AI inference.

Usage:
  .venv\\Scripts\\python.exe scripts/regenerate_excel_exports.py --survey-id <SURVEY_ID> --dry-run
  .venv\\Scripts\\python.exe scripts/regenerate_excel_exports.py --survey-id <SURVEY_ID> --apply
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.app.core.config import settings
from backend.app.database.session import SessionLocal
from backend.app.engines.export.unified_schema import (
    EXPECTED_CATEGORY_COLUMN_COUNTS,
    load_unified_excel_schema,
    map_asset_with_provenance,
    route_class_to_workbook_category,
)
from backend.app.repositories import pipeline_repository as repo


def run_regeneration(
    *,
    survey_id: str,
    apply: bool = False,
    export_policy: str = "draft_include_proposed",
    include_suspected_false_positives: bool = False,
    backup_existing: bool = True,
    outputs_root: Path | None = None,
    processed_root: Path | None = None,
    db_session=None,
) -> dict[str, Any]:
    """Inspect or apply v4 Sheet1 Excel export regeneration for an existing SurveyRun."""
    close_db = db_session is None
    db = db_session or SessionLocal()
    try:
        ctx = repo.get_survey_context(db, survey_id)
        if ctx is None:
            raise ValueError(f"SurveyRun not found: {survey_id}")

        run = ctx["survey_run"]
        schema = load_unified_excel_schema()
        out_root = outputs_root or settings.output_dir
        proc_root = processed_root or settings.processed_data_dir
        out_dir = out_root / survey_id
        final_root = out_dir / "final_exports"
        prev_val_path = final_root / "reports" / "export_validation_report.json"

        prev_schema_info: dict[str, Any] = {}
        if prev_val_path.is_file():
            try:
                prev_rep = json.loads(prev_val_path.read_text(encoding="utf-8"))
                prev_schema_info = {
                    "previous_schema_version": prev_rep.get("schema_version"),
                    "previous_schema_column_count": prev_rep.get("schema_column_count"),
                    "previous_schema_column_counts_by_category": prev_rep.get("schema_column_counts_by_category"),
                    "previous_export_version": prev_rep.get("export_version"),
                }
            except Exception:
                prev_schema_info = {}

        asset_rows = repo.build_asset_export_rows(db, survey_id)
        counts_by_category = {"HT": 0, "LT": 0, "DTC": 0, "HTLT": 0}
        dry_conflicts: list[dict[str, Any]] = []
        for row in asset_rows:
            cat = route_class_to_workbook_category(
                row.get("predicted_asset_class") or row.get("predicted_class")
            )
            if cat is None:
                continue
            counts_by_category[cat] += 1
            _, _, cf = map_asset_with_provenance(
                row,
                workbook_category=cat,
                exported_image_filename=None,
                schema=schema,
            )
            dry_conflicts.extend(cf)

        summary: dict[str, Any] = {
            "mode": "apply" if apply else "dry_run",
            "survey_run_id": survey_id,
            "survey_name": run.name,
            "target_schema_version": schema.get("version"),
            "target_column_counts_by_category": dict(EXPECTED_CATEGORY_COLUMN_COUNTS),
            "persisted_assets_total": len(asset_rows),
            "estimated_rows_by_category": counts_by_category,
            "manual_rule_conflicts_detected": len(dry_conflicts),
            **prev_schema_info,
        }

        if not apply:
            return summary

        backup_path: Path | None = None
        if backup_existing and final_root.is_dir():
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            old_ver = prev_schema_info.get("previous_schema_version") or "legacy"
            backup_path = out_dir / f"final_exports_backup_schema_{old_ver}_{ts}"
            shutil.copytree(final_root, backup_path, dirs_exist_ok=True)
            summary["backup_created"] = str(backup_path)

        regen = repo.regenerate_exports_from_db(
            db,
            survey_id,
            outputs_root=out_root,
            processed_root=proc_root,
            export_policy=export_policy,
            include_suspected_false_positives=include_suspected_false_positives,
        )
        summary["regenerated"] = True
        summary["excel_paths"] = regen["final_exports"]["excel_paths"]
        summary["validation_report_path"] = regen["final_exports"]["reports_paths"]["export_validation_report"]
        summary["validation_passed"] = regen["validation_report"]["validation_passed"]
        summary["excel_row_counts_by_category"] = regen["validation_report"]["excel_row_counts_by_category"]
        return summary
    finally:
        if close_db:
            db.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Regenerate Sheet1 category-specific Excel exports from persisted SQLite asset records."
    )
    parser.add_argument("--survey-id", required=True, help="Target SurveyRun ID.")
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run", action="store_true", help="Inspect without writing files or DB records (default).")
    mode_grp.add_argument("--apply", action="store_true", help="Backup prior exports if present and regenerate Excel/ZIP outputs.")
    parser.add_argument(
        "--export-policy",
        choices=["draft_include_proposed", "approved_only"],
        default="draft_include_proposed",
        help="Export inclusion policy.",
    )
    parser.add_argument("--include-suspected-false-positives", action="store_true")
    parser.add_argument("--no-backup", action="store_true", help="Skip creating a backup copy of prior final_exports on --apply.")
    args = parser.parse_args()

    res = run_regeneration(
        survey_id=args.survey_id,
        apply=bool(args.apply),
        export_policy=args.export_policy,
        include_suspected_false_positives=bool(args.include_suspected_false_positives),
        backup_existing=not bool(args.no_backup),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
