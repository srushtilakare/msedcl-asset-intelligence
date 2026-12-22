"""CLI entrypoint for running the Priority 02 experimental pole height pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.engines.geometry.experimental_runner import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Priority 02 experimental pole height calculations.")
    parser.add_argument(
        "--selection",
        default="reports/height_estimation/selected_measurement_observations.csv",
    )
    parser.add_argument(
        "--annotations",
        default="reports/height_estimation/pole_endpoint_annotations.csv",
    )
    parser.add_argument("--out-dir", default="reports/height_estimation")
    args = parser.parse_args()

    summary = run_experiment(
        selection_csv=Path(args.selection),
        annotations_csv=Path(args.annotations),
        out_dir=Path(args.out_dir),
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "per_asset_summary"}, indent=2))


if __name__ == "__main__":
    main()
