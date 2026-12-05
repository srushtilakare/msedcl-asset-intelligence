"""Phase 6 CLI: Offline image enhancement and paired Experiment A/B/C classification benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import settings
from backend.app.engines.enhancement.enhancement_evaluator import (
    collect_benchmark_samples,
    run_enhancement_benchmark,
)
from backend.app.engines.models.registry import ModelRegistry


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Phase 6 classical image enhancement across a class-wise labeled image dataset "
            "or persisted survey assets directory (Experiments A/B/C)."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional labeled root folder with class subdirectories (11kv_pole, 33kv_pole, dtc, lt_pole).",
    )
    parser.add_argument(
        "--survey-assets-dir",
        type=Path,
        default=None,
        help="Optional persisted processed/<survey_id>/assets directory containing per-asset full_view.jpg files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where enhancement_benchmark.json and CSV reports will be written.",
    )
    parser.add_argument(
        "--profile",
        choices=["fast", "balanced", "quality_priority"],
        default="balanced",
        help="Enhancement profile to evaluate (default: balanced).",
    )
    parser.add_argument(
        "--evaluate-classification",
        action="store_true",
        help="Run paired classification comparison (Experiments A/B/C) using the existing classifier model.",
    )
    parser.add_argument(
        "--models-config",
        type=Path,
        default=settings.models_config_path,
        help="Path to models.yaml configuration (default: settings.models_config_path).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device to load classifier on when --evaluate-classification is set (default: cpu).",
    )
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=None,
        help="Optional reproducible maximum sample limit for lightweight evaluation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for reproducible subsampling when --sample-limit is set (default: 42).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.dataset_dir is None and args.survey_assets_dir is None:
        parser.error("At least one of --dataset-dir or --survey-assets-dir must be provided.")

    samples = collect_benchmark_samples(
        dataset_dir=args.dataset_dir,
        survey_assets_dir=args.survey_assets_dir,
        sample_limit=args.sample_limit,
        seed=args.seed,
    )
    if not samples:
        print("No valid image samples found in the supplied paths.", file=sys.stderr)
        return 2

    classifier = None
    if args.evaluate_classification:
        try:
            reg = ModelRegistry(config_path=args.models_config, device=args.device)
            classifier = reg.get_classifier()
        except Exception as exc:
            print(
                f"Warning: classifier could not be loaded ({exc}); reporting quality/enhancement metrics only.",
                file=sys.stderr,
            )

    benchmark = run_enhancement_benchmark(
        samples,
        profile=args.profile,
        classifier_adapter=classifier,
        output_dir=args.output_dir,
        evaluation_scope="offline_cli_benchmark",
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "profile": benchmark["profile"],
                "total_samples": benchmark["total_samples"],
                "labeled_evaluated_samples": benchmark["labeled_evaluated_samples"],
                "enhancement_accepted_count": benchmark["enhancement_accepted_count"],
                "classification_available": benchmark["classification_available"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
