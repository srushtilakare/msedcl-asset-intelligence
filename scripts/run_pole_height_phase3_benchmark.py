"""Execute Priority 02 Phase 3 automatic endpoint benchmark & quality reports on local data.

Usage on Windows:
    .venv\\Scripts\\python.exe scripts\\run_pole_height_phase3_benchmark.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.engines.geometry.phase3_benchmark import run_phase3_benchmark


def main() -> None:
    summary = run_phase3_benchmark()
    print(json.dumps(
        {
            "dedup": summary["physical_pole_deduplication"]["unique_physical_clusters"],
            "asset_quality": summary["manual_vs_auto_asset_quality_count"],
            "top_scopes": [r for r in summary["method_comparison_summary"] if not r["split_scope"].startswith("category:")],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
