# Phase 1: Cross-Machine Compatibility and Reproducible Setup

> **Status:** Complete (Local Portability Hardening & Preflight Verification Complete; Second-Laptop Clean Setup & Full Functional Run Pending Transfer)  
> **Date:** 2026-12-05  
> **Baseline:** Phase 0 baseline (43 passing backend tests, 4 passing frontend tests, 0 TypeScript errors, 0 ESLint errors)

## Execution Log (Incremental Checkpoints)

- [x] Read Phase 0 reports (`docs/final_development/phase_00_system_audit.md`, `docs/final_development/requirements_gap_analysis.md`)
- [x] Created incremental Phase 1 report (`docs/final_development/phase_01_portability.md`)
- [x] Audited machine-specific dependencies, runtime versions (`Python 3.12.10`, `Node v26.14.0`, `npm 11.21.3`, `FFmpeg/FFprobe 9.1-full_build`), third-party imports, `.env.example`, and `.gitignore`
- [x] Updated backend/frontend config & path portability (relative `.env` `Path` resolution against `PROJECT_ROOT`, configurable `CORS_ORIGINS`, custom `MODELS_DIR` resolution in both `config_loader.py` and `registry.py`, `frontend/.env.example`, `.gitignore` rules, empty dir `.gitkeep` placeholders, `psutil==7.2.2` declaration)
- [x] Verified Scenario A (fresh temp DB at `0002` + FastAPI startup without model weights) and Scenario B (temp DB upgrade `0001 -> 0002` preserving existing records)
- [x] Created `scripts/check_environment.py` preflight script and verified JSON/console diagnostics
- [x] Created `scripts/setup_windows.ps1` and hardened `scripts/start_backend.ps1`, `scripts/start_frontend.ps1`, and `scripts/start_application.ps1` (validated PowerShell AST syntax without running full reinstallation on current laptop)
- [x] Updated `docs/model_drop_in_checklist.md`, updated `docs/local_setup.md` (Windows + Linux GPU server commands), and created `docs/final_development/second_laptop_setup.md`
- [x] Executed lightweight sequential checks (`_phase1_verify.py`, `test_health.py`, `test_models_and_exports.py`, `test_survey.py`, `tsc --noEmit`, `frontend npm test`, `scripts/check_environment.py --json`)
- [x] Finalized `docs/final_development/phase_01_portability.md` and updated `H.1`/`H.2` in `docs/final_development/requirements_gap_analysis.md`

---

## 1. Portability Problems Discovered

Based on Phase 0 findings and the Phase 1 portability audit across backend, frontend, scripts, manifests, and ignore rules:

1. **Relative `.env` Paths Were CWD-Sensitive (`backend/app/core/config.py`)**: Default paths used `PROJECT_ROOT`, but supplying relative overrides in `.env` (such as `DATABASE_PATH=data/msedcl.db` or `MODELS_DIR=models`) resolved against the current working directory instead of `PROJECT_ROOT`.
2. **`MODELS_DIR` Override Bypassed (`backend/app/engines/models/config_loader.py` & `registry.py`)**: `ModelSpec.resolve_weights_path()` resolved `weights_path` against `settings.project_root`, ignoring custom `MODELS_DIR`, and `ModelRegistry.__init__` defaulted `self.base_dir = base_dir or settings.project_root`, which prevented `settings.models_dir` from applying inside `ModelRegistry`.
3. **Hardcoded CORS Origins (`backend/app/main.py`)**: CORS origins were fixed in code rather than configurable via `.env` (`CORS_ORIGINS`), hindering non-localhost ports or LAN access on another machine.
4. **Undeclared Core Runtime Dependency (`requirements.txt`)**: AST import scanning across `backend/`, `tests/`, and `alembic/` identified `psutil` (`psutil==7.2.2` installed in `.venv` for CPU topology & RAM profiling) missing from `requirements.txt`.
5. **Missing Frontend Environment Template & Ignore Exception (`frontend/`)**: There was no `frontend/.env.example`, and `frontend/.gitignore` matched `.env*` without `!.env.example`.
6. **Git Hygiene Gaps for SQLite Sidecars, Logs, Temp Audit Files & Empty Directories (`.gitignore`)**:
   - WAL/SHM SQLite sidecar files (`*.db-wal`, `*.db-shm`, etc.), rotated logs (`*.log.*`), temp audit artifacts (`docs/final_development/_audit_*`), coverage/temp files, and additional video extensions were not explicitly listed.
   - Ignoring `data/`, `/models/`, and `logs/` directly prevented tracking `.gitkeep` directory placeholders. (Note: adding video extensions like `*.MTS` excluded global `*.ts` carefully so frontend TypeScript files remain tracked.)
7. **Setup Script & Documentation Gaps (`scripts/`, `docs/`)**:
   - No one-command reproducible `scripts/setup_windows.ps1` or lightweight `scripts/check_environment.py` preflight tool existed.
   - `scripts/start_*.ps1` needed CWD independence, `.env` host/port parsing, port-conflict checks, `.venv` isolation, and strict guardrails against silent auto-migration of existing databases.
   - `docs/local_setup.md` and `docs/model_drop_in_checklist.md` needed alignment with `configs/models.yaml`, Linux server commands, and safe DB backup/migration steps.
8. **Current Local Database Revision (`data/msedcl.db`)**: Left untouched at `alembic_version=0001_pipeline_extensions` per strict Phase 0/1 rules not to modify existing survey records on this laptop (`check_environment.py` reports `WARNING` until backed up and upgraded via `alembic upgrade head`).

---

## 2. Changes Implemented

- **Backend Path, Model Directory & CORS Portability**:
  - Added `cors_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]` and `@field_validator` `_resolve_project_relative_path` across all 10 `Path` settings in `backend/app/core/config.py` so relative paths in `.env` always anchor to `PROJECT_ROOT`.
  - Wired `allow_origins=settings.cors_origins` into `CORSMiddleware` in `backend/app/main.py`.
  - Updated `ModelSpec.resolve_weights_path` (`backend/app/engines/models/config_loader.py`) so custom `MODELS_DIR` overrides remap relative `models/...` entries while honoring explicit `base_dir` test arguments, and updated `ModelRegistry.__init__` (`backend/app/engines/models/registry.py`) to keep `self.base_dir = base_dir` (`None` by default) so `ModelRegistry` respects `MODELS_DIR`.
- **Dependency & Environment Configuration Templates**:
  - Declared `psutil==7.2.2` and documented Python 3.12+ / lightweight vs ML separation in `requirements.txt` and CPU vs CUDA GPU / optional `openvino` guidance in `requirements-ml.txt`.
  - Expanded `.env.example` with safe defaults covering environment, `API_HOST`, `API_PORT`, `CORS_ORIGINS`, SQLite DB path, data/logs paths, `ALLOWED_INPUT_ROOTS`, `MODELS_DIR`, `MODELS_CONFIG_PATH`, `EXCEL_COLUMN_MAPPING_PATH`, `FFMPEG_PATH`, `FFPROBE_PATH`, frame sampling defaults, annotated video settings, `INFERENCE_DEVICE`, `DEFAULT_DETECTION_RUNTIME`, and `LOG_LEVEL`.
  - Added `frontend/.env.example` (`NEXT_PUBLIC_API_URL=http://127.0.0.1:8000/api/v1`) and `!.env.example` to `frontend/.gitignore`.
- **Git Repository Hygiene & Empty Directory Preservation**:
  - Updated `.gitignore` to retain `.gitkeep` inside `data/*`, `/models/*`, and `logs/*`, exclude WAL/SHM SQLite sidecars, rotated logs, temp audit files, coverage/backup files, and common drone video formats (`*.AVI`, `*.MOV`, `*.mkv`, `*.m4v`, `*.mts`) while keeping TypeScript `.ts` tracked.
  - Added `.gitkeep` placeholders in `data/raw/`, `data/processed/`, `data/outputs/`, `models/detection/`, `models/classification/pole_type/`, `models/attributes/pole_material/`, and `logs/`.
- **Preflight Diagnostic & Windows Automation Scripts**:
  - Built `scripts/check_environment.py` (with `--json` flag) checking Python version, core/optional/ML dependencies, `PROJECT_ROOT` resolution, `.env`, `ffmpeg`/`ffprobe`, writable directories, SQLite Alembic revision, `configs/models.yaml`, model weights, CPU topology, CUDA driver presence (`nvidia-smi`), and frontend `node_modules`.
  - Built `scripts/setup_windows.ps1` supporting clean setup (`-InstallML`, `-ConfirmDbUpgrade`) without overwriting existing `.env` or auto-migrating an existing DB without backup/confirmation.
  - Hardened `scripts/start_backend.ps1`, `scripts/start_frontend.ps1`, and `scripts/start_application.ps1` for CWD-independent execution, `.env` host/port detection, active listener checks, `.venv` execution, `npm.cmd` usage, and safe `-AutoMigrate` opt-in.
- **Documentation**:
  - Updated `docs/model_drop_in_checklist.md`, `docs/local_setup.md` (Windows + Linux GPU commands + DB backup workflow), and `docs/final_development/requirements_gap_analysis.md` (`H.1`/`H.2`), and created `docs/final_development/second_laptop_setup.md`.

---

## 3. Exact Files Created and Modified

### Modified Files
- `backend/app/core/config.py`
- `backend/app/main.py`
- `backend/app/engines/models/config_loader.py`
- `backend/app/engines/models/registry.py`
- `requirements.txt`
- `requirements-ml.txt`
- `.env.example`
- `.gitignore`
- `frontend/.gitignore`
- `scripts/start_backend.ps1`
- `scripts/start_frontend.ps1`
- `scripts/start_application.ps1`
- `docs/model_drop_in_checklist.md`
- `docs/local_setup.md`
- `docs/final_development/requirements_gap_analysis.md`

### Created Files
- `frontend/.env.example`
- `scripts/check_environment.py`
- `scripts/setup_windows.ps1`
- `docs/final_development/second_laptop_setup.md`
- `docs/final_development/phase_01_portability.md`
- `data/raw/.gitkeep`
- `data/processed/.gitkeep`
- `data/outputs/.gitkeep`
- `models/detection/.gitkeep`
- `models/classification/pole_type/.gitkeep`
- `models/attributes/pole_material/.gitkeep`
- `logs/.gitkeep`

---

## 4. Dependency Management Status

- **Verified Runtime Versions on Current Laptop**: Python `3.12.10` (`.venv`), Node.js `v26.14.0`, npm `11.21.3`, FFmpeg/FFprobe `9.1-full_build-www.gyan.dev`.
- **Lightweight App Dependencies (`requirements.txt`)**: Covers FastAPI, Uvicorn, SQLAlchemy, Alembic, Pydantic/Pydantic-Settings, OpenCV-headless, Pillow, NumPy, OpenPyXL, PyYAML, `psutil==7.2.2`, HTTP/test utilities — enabling UI, API, DB, folder scanning, SRT parsing, and exports without installing PyTorch/Ultralytics.
- **Heavy ML Dependencies (`requirements-ml.txt`)**: Separated cleanly (`torch`, `torchvision`, `ultralytics`, `onnx`, `onnxruntime`, plus documented CUDA GPU index-url and optional `openvino`).
- **Frontend Reproducibility**: `frontend/package.json` and `frontend/package-lock.json` preserved untouched; `npm.cmd ci` documented in setup scripts and guides.
- **Constraint Compliance**: Existing `.venv` and `frontend/node_modules` were NOT reinstalled on this laptop.

---

## 5. Environment Configuration Status

- `.env.example` and `frontend/.env.example` contain only safe local development defaults and zero secrets or personal paths.
- Local `.env` was preserved untouched.
- Both backend (`backend/app/core/config.py`) and frontend (`frontend/services/api.ts`, `frontend/.env.example`) support changing API host/port, CORS origins, database location, storage folders, FFmpeg/FFprobe paths, model directories, and `INFERENCE_DEVICE` (`auto`/`cpu`/`cuda`) via environment variables without editing source code.

---

## 6. Git Ignore and Data Protection Status

- `.gitignore` excludes `.venv/`, `__pycache__/`, `node_modules/`, `.next/`, `.env`, `.env.local`, model weights (`*.pt`, `*.pth`, `*.onnx`, `*.engine`, `*.safetensors`), survey inputs/outputs under `data/*`, `models/*`, `logs/*`, SQLite databases (`*.db`, `*.sqlite`, `*.sqlite3`, `*.db-wal`, `*.db-shm`, etc.), video/SRT media, rotated logs, coverage artifacts, and `docs/final_development/_audit_*` temporary audit artifacts.
- `frontend/.gitignore` retains `!.env.example` so the frontend config template stays tracked while `.env.local` stays excluded.
- **Important Git Caveat**: `.gitignore` rules **do not untrack or remove files that were already committed to Git history** on earlier commits. Before pushing, manually inspect `git status` / `git ls-files` as outlined in Section 12.

---

## 7. Model Portability Status

- Configured weights in `configs/models.yaml` use project-relative paths:
  - `pole_detector` (required): `models/detection/RT-detr-best.pt` — currently `READY` on disk.
  - `pole_classifier` (required): `models/classification/pole_type/best.pt` — currently `READY` on disk.
  - `pole_material` (optional): `models/attributes/pole_material/best.pth` — currently `WARNING` (Missing; weights not fabricated).
  - `transformer_attributes` (optional): `models/attributes/transformer_attributes.pth` — currently `WARNING` (Missing; weights not fabricated).
- Custom `MODELS_DIR` overrides resolve cleanly through both `ModelSpec.resolve_weights_path()` and `ModelRegistry`.
- `docs/model_drop_in_checklist.md` reflects exact `configs/models.yaml` destinations and clarifies that model weights are gitignored and must be transferred manually to the second laptop.

---

## 8. Database Initialization and Migration Results

> **Real `data/msedcl.db` Untouched:** Existing `data/msedcl.db` (`alembic_version=0001_pipeline_extensions`) was never migrated or altered in this phase.

Using temporary SQLite databases in `_phase1_verify.py`:
- **Scenario A (Fresh Temp DB + Missing Models Startup)**:
  - Ran `alembic upgrade head` on empty temp SQLite DB -> initialized all 18 tables cleanly at `0002_cpu_opt_and_annotated_video`, including `processing_jobs.config_json` and `export_artifacts.metadata_json`.
  - Started FastAPI `TestClient` pointed at empty `empty_models` dir -> `/api/v1/health` returned `200`, `/api/v1/diagnostics` returned `200` with `database_connected: true`, `alembic_revision: "0002_cpu_opt_and_annotated_video"`, `models.inference_ready: false`, and `pole_detector` + `pole_classifier` listed in `models.required_missing`.
- **Scenario B (Temp DB Upgrade `0001 -> 0002` Data Preservation)**:
  - Initialized temp DB at `0001_pipeline_extensions`, inserted legacy rows across `substations`, `feeders`, `survey_workspaces`, `survey_runs`, `processing_jobs`, and `export_artifacts`, upgraded to `head` (`0002_cpu_opt_and_annotated_video`), and verified all legacy records remained intact alongside newly added `config_json` and `metadata_json` columns.
- **Real DB Backup & Upgrade Procedure** (documented in `docs/local_setup.md` & `docs/final_development/second_laptop_setup.md`): Always copy `data/msedcl.db` (plus `-wal`/`-shm` if present) before running `alembic upgrade head`.

---

## 9. Setup & Startup Scripts Verification

- **PowerShell AST Syntax Check**: Verified clean syntax (`SYNTAX_OK`) across `scripts/setup_windows.ps1`, `scripts/start_backend.ps1`, `scripts/start_frontend.ps1`, and `scripts/start_application.ps1`.
- **Preflight Script (`scripts/check_environment.py --json`)**:
  - Verified CWD-independent execution from `$env:TEMP` prior to the `registry.py` edit (`project_root` resolved correctly, `app_ready: true`).
  - Re-verified from project root after the final `registry.py` edit: exited `0` with `app_ready: true`, `inference_ready: true`, `detect_only_ready: true`, reporting `database: WARNING` (`alembic_version=0001_pipeline_extensions`), optional models `pole_material` & `transformer_attributes` as `WARNING (Missing)`, `cpu_topology: READY (2 physical cores, 4 logical processors)`, `gpu_cuda: NOT_CHECKED` (`nvidia-smi` not found), `frontend_env: READY`.
- **Deferred Live Script Execution**: End-to-end execution of `scripts/setup_windows.ps1` and live `start_application.ps1` server launches were intentionally deferred to avoid reinstalling packages or stressing the current low-RAM laptop.

---

## 10. Actual Test Results (Observed After Final Edit)

| Check / Command | Scope | Result |
|---|---|---|
| `_phase1_verify.py` (temp DBs) | Relative `Settings` resolution, `MODELS_DIR` resolution in `ModelSpec`/`ModelRegistry`, Scenario A fresh DB `0002` + missing-models startup, Scenario B `0001 -> 0002` upgrade preservation | **PASS** (4/4 assertions passed, exit code 0) |
| `pytest -v tests/unit/test_health.py` | Root & health endpoints + dependency readiness flags | **4 passed**, 1 Starlette `httpx2` warning (2.90s) |
| `pytest -v tests/unit/test_models_and_exports.py` | Model config validation, missing weights handling, confidence/exports | **3 passed** (1.76s) |
| `pytest -v tests/unit/test_survey.py` | Substation, feeder, HT/LT workspace, and survey CRUD isolation | **11 passed**, 1 Starlette `httpx2` warning (33.20s) |
| `Push-Location frontend; npx.cmd tsc --noEmit; Pop-Location` | Frontend TypeScript type check | **PASS** (0 errors, exit code 0) |
| `Push-Location frontend; npm.cmd test; Pop-Location` | Frontend route/API/store suite (`tests/frontend.test.mjs`) | **4 passed, 0 failed** (384.86ms) |
| `python scripts/check_environment.py --json` | Preflight portability, dependencies, storage, DB revision, models | **PASS** (exit code 0; expected `WARNING` on `alembic_version=0001` & missing optional models) |

---

## 11. Deferred Verification Tasks & Remaining Blockers

1. **Second-Laptop Live Setup & Build**: Running `git pull`, `scripts/setup_windows.ps1`, `alembic upgrade head` (on copied `msedcl.db` backup if transferring local DB), `npm run build`, and launching `scripts/start_application.ps1` on the second Windows laptop.
2. **Functional Video & Inference Benchmarks**: End-to-end pipeline processing, progressive annotated video generation, and CPU vs GPU throughput benchmarking on the second laptop (or future Linux GPU server).
3. **Optional Attribute Weights**: `models/attributes/pole_material/best.pth` and `models/attributes/transformer_attributes.pth` remain absent on disk.
4. **Linux GPU Service Wrappers**: `docs/local_setup.md` documents manual Linux bash/systemd equivalents; dedicated `.sh` launch wrappers and Linux CUDA server testing remain deferred to GPU deployment (`H.2` kept as `PARTIALLY_IMPLEMENTED`).

---

## 12. Manual Pre-Push Inspection Checklist

Run these commands manually on this laptop before pushing to your private GitHub repository:

1. Check tracked & staged status:
   - `git status`
   - Confirm `.venv/`, `frontend/node_modules/`, `frontend/.next/`, `.env`, `frontend/.env.local`, `data/msedcl.db*`, `logs/*.log`, videos, SRTs, and `models/**/*.pt`/`*.pth` do **not** appear as untracked/staged additions.
2. Verify no sensitive/binary files are already tracked in Git history:
   - `git ls-files | Select-String -Pattern "(\.db|\.pt$|\.pth$|\.onnx$|\.mp4$|\.srt$|\.env$)"`
   - Note: `.env.example` and `frontend/.env.example` **should** match and remain tracked; actual `.env`, `.db`, weights, videos, or SRTs must not. If any were committed previously, untrack them with `git rm --cached <path>` (without deleting the local file).
3. Verify `.gitkeep` directory structure is included:
   - Confirm `.gitignore`, `frontend/.gitignore`, `.env.example`, `frontend/.env.example`, `scripts/`, `docs/`, and `.gitkeep` files are staged as expected.

---

## 13. Second-Laptop Setup Summary & Transfer Readiness

- **Transfer Readiness:** **Ready for Git Push & Second-Laptop Pull**, subject to completing Section 12 manual pre-push checks and manually copying gitignored model weights (`models/detection/RT-detr-best.pt`, `models/classification/pole_type/best.pt`) and any desired test survey videos/DB backup.
- **Step-by-Step Guide:** Follow [second_laptop_setup.md](file:///C:/Users/Srushti%20Lakare/Desktop/msedcl-asset-intelligence/docs/final_development/second_laptop_setup.md) on the second Windows laptop (`git clone`/`pull` -> copy weights -> run `powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1 -InstallML` -> run `alembic upgrade head` if copying an existing DB -> start app via `scripts\start_application.ps1`).
