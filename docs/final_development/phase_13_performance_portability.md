# Phase 13 — Performance, Reliability and Portability

> **Status:** Verified (`scripts/check_environment.py`, `.gitignore`, `recover_interrupted_jobs`, bounded frame caches, and Windows PowerShell startup scripts).

## Highlights
- **CPU-Friendly Bounds:** Shared singleton model adapters (`ModelRegistry`), bounded `BoundedFrameCache` (LRU), configurable `fixed_fps`/resolution sampling, budgeted adaptive recovery & secondary tiled inference, bounded multi-observation classification calls (`classification_max_calls_per_asset`), and stage-by-stage timing diagnostics in `processing_report.json`.
- **Job Lifecycle & Crash Recovery:** `recover_interrupted_jobs()` marks stale in-flight jobs safely after unclean restarts without corrupting DB state; completed status is prevented if required export files fail verification (`missing_exports` guard).
- **Cross-Machine Portability & Hygiene:**
  - Zero developer-specific absolute paths in code (`PROJECT_ROOT`-relative resolution).
  - Updated `.gitignore` excluding model weights (`*.pt`, `*.pth`), raw video/SRT files, generated deliverables (`*.xlsx`, `*.zip`, `*.csv`, `*.kml`, `*.geojson`), and SQLite DBs/WAL files while retaining directory `.gitkeep` structure and `.env.example` templates.
  - `scripts/setup_windows.ps1` and `scripts/start_*.ps1` use `npm.cmd` and PowerShell-safe path resolution.
