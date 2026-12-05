"""Phase 7 CLI: Offline physical asset classification A-F benchmarking & calibration evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import settings
from backend.app.engines.classification.classification_evaluator import (
    load_classification_ground_truth_records,
    run_pole_classification_benchmark,
)
from backend.app.engines.models.registry import ModelRegistry


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run Phase 7 offline electrical pole classification benchmarking (Experiments A-F) across a "
            "labeled physical asset ground-truth manifest or class-wise image directory."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional labeled class folder root (11kv_pole, 33kv_pole, dtc, lt_pole).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional physical asset ground-truth JSON manifest grouping multiple observation paths per physical pole.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where pole_classification_benchmark.json and CSV comparison tables will be written.",
    )
    parser.add_argument(
        "--models-config",
        type=Path,
        default=settings.models_config_path,
        help="Path to models.yaml (default: settings.models_config_path).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device to load classifier on (default: cpu).",
    )
    parser.add_argument(
        "--calibration-file",
        type=Path,
        default=None,
        help="Optional external temperature calibration JSON file applied in Experiment F.",
    )
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=None,
        help="Optional reproducible maximum sample limit.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible subsampling (default: 42).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.dataset_dir is None and args.manifest is None:
        parser.error("At least one of --dataset-dir or --manifest must be supplied.")

    records = load_classification_ground_truth_records(
        dataset_dir=args.dataset_dir,
        manifest_path=args.manifest,
        sample_limit=args.sample_limit,
        seed=args.seed,
    )
    if not records:
        print("No valid evaluation records found.", file=sys.stderr)
        return 2

    classifier = None
    try:
        reg = ModelRegistry(config_path=args.models_config, device=args.device)
        classifier = reg.get_classifier()
    except Exception as exc:
        print(
            f"Warning: classifier could not be loaded ({exc}); unavailable metrics will be reported cleanly.",
            file=sys.stderr,
        )

    bench = run_pole_classification_benchmark(
        records,
        classifier_adapter=classifier,
        calibration_path=args.calibration_file,
        output_dir=args.output_dir,
        evaluation_scope="offline_cli_benchmark",
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "classification_available": bench["classification_available"],
                "verified_physical_asset_count": bench.get("verified_physical_asset_count")
                or (bench.get("dataset_summary") or {}).get("verified_physical_asset_count"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
