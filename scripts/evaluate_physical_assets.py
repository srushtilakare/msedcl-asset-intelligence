"""Offline CLI utility for Phase 4D physical pole evaluation and configuration benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.engines.tracking.physical_evaluator import (
    GroundTruthValidationError,
    compare_configurations,
    evaluate_physical_assets,
    load_ground_truth_file,
    load_predicted_survey_artifacts,
    save_physical_evaluation_reports,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate saved MSEDCL physical pole assets and tracking outputs against manually "
            "verified ground-truth identities without running the API server or repeating inference."
        )
    )
    parser.add_argument(
        "-g",
        "--ground-truth",
        required=True,
        help="Path to ground-truth annotation file (.json or .csv).",
    )
    parser.add_argument(
        "-a",
        "--artifacts",
        required=True,
        help="Path to primary survey processed artifact directory (e.g. data/processed/<survey_id>).",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output directory where evaluation JSON/CSV reports will be written.",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.50,
        help="Observation bounding-box IoU matching threshold (0.0 < thresh <= 1.0; default: 0.50).",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help="Optional baseline artifact directory to compare against --artifacts.",
    )
    parser.add_argument(
        "--compare",
        nargs="+",
        default=None,
        help="Optional additional configuration artifact directories for side-by-side benchmarking.",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="Optional display labels matching [baseline, artifacts, compare...].",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if not (0.0 < args.iou_threshold <= 1.0):
            raise ValueError(f"--iou-threshold must be within (0.0, 1.0], got {args.iou_threshold}")

        gt_data = load_ground_truth_file(args.ground_truth)
        primary_artifacts = load_predicted_survey_artifacts(args.artifacts)
        evaluation = evaluate_physical_assets(
            gt_data,
            primary_artifacts,
            iou_threshold=args.iou_threshold,
            strict_gt=True,
        )

        comparison = None
        comp_entries: list[dict[str, str]] = []
        raw_labels = list(args.labels or [])

        if args.baseline or args.compare:
            idx = 0
            if args.baseline:
                lbl = raw_labels[idx] if idx < len(raw_labels) else f"baseline ({Path(args.baseline).name})"
                comp_entries.append({"label": lbl, "artifact_dir": args.baseline})
                idx += 1
            lbl_p = raw_labels[idx] if idx < len(raw_labels) else f"primary ({Path(args.artifacts).name})"
            comp_entries.append({"label": lbl_p, "artifact_dir": args.artifacts})
            idx += 1
            for extra_dir in args.compare or []:
                lbl_e = raw_labels[idx] if idx < len(raw_labels) else Path(extra_dir).name
                comp_entries.append({"label": lbl_e, "artifact_dir": extra_dir})
                idx += 1

            comparison = compare_configurations(
                gt_data,
                comp_entries,
                iou_threshold=args.iou_threshold,
            )

        written = save_physical_evaluation_reports(
            evaluation,
            args.output,
            comparison=comparison,
        )
        pm = evaluation["physical_asset_metrics"]
        print(
            json.dumps(
                {
                    "status": "completed",
                    "evaluation_scope": evaluation["evaluation_scope"],
                    "real_accuracy_measured": evaluation["real_accuracy_measured"],
                    "total_annotated_gt_physical_poles": pm["total_annotated_gt_physical_poles"],
                    "correct_one_to_one_matches": pm["correct_one_to_one_matches"],
                    "physical_pole_precision": pm["physical_pole_precision"],
                    "physical_pole_recall": pm["physical_pole_recall"],
                    "physical_pole_f1_score": pm["physical_pole_f1_score"],
                    "missed_physical_poles": pm["missed_physical_pole_count"],
                    "duplicate_asset_records": pm["extra_duplicate_asset_record_count"],
                    "false_positive_assets": pm["false_positive_asset_count"],
                    "incorrect_merges": pm["incorrect_merge_event_count"],
                    "incorrect_splits": pm["incorrect_split_event_count"],
                    "reports_written": {k: str(v) for k, v in written.items()},
                },
                indent=2,
            )
        )
        return 0
    except (FileNotFoundError, ValueError, GroundTruthValidationError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
