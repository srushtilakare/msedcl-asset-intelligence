# MSEDCL Asset Intelligence

Enterprise full-stack platform for electrical distribution asset inventory automation using DJI drone survey videos (`.MP4` / `.MOV`) and sidecar `.SRT` telemetry files.

## Architecture Overview

- **Frontend (`frontend/`)**: Next.js 16 (App Router), TypeScript, Tailwind CSS, shadcn/ui (`@base-ui/react`), Lucide icons.
- **Backend (`backend/`)**: FastAPI, SQLAlchemy ORM, SQLite + Alembic migrations, FFmpeg/FFprobe video & telemetry engines, pure-NumPy ByteTrack-style tracking, neighbouring GPS consistency geolocation, hierarchical ConvNeXt-Tiny classification adapter, OpenPyXL Excel & GIS exporters.
- **Standalone CLI (`python -m backend.app.pipeline`)**: Executes preparation and full pipelines offline without requiring the frontend or API server.

## Quick Start

### Option A — Windows Startup Scripts
```powershell
.\scripts\start_application.ps1
```
Or start each service independently:
```powershell
.\scripts\start_backend.ps1
.\scripts\start_frontend.ps1
```

### Option B — Manual Commands

1. **Apply Database Migrations**:
   ```powershell
   .\.venv\Scripts\alembic.exe upgrade head
   ```
2. **Start FastAPI Backend (`http://127.0.0.1:8000`)**:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
   ```
3. **Start Next.js Frontend (`http://localhost:3000`)**:
   ```powershell
   cd frontend
   npm.cmd run dev
   ```

### CLI Commands

```powershell
# Check model availability
.\.venv\Scripts\python.exe -m backend.app.pipeline --check-models

# Run data preparation only (no ML weights required)
.\.venv\Scripts\python.exe -m backend.app.pipeline --input "data\raw\Video" --prepare-only

# Run complete inference pipeline (after placing compatible weights + configs)
.\.venv\Scripts\python.exe -m backend.app.pipeline --input "data\raw\Video" --device cpu

# Resume an existing survey run
.\.venv\Scripts\python.exe -m backend.app.pipeline --survey-id "<survey-id>" --resume
```

### Automated Tests & Production Build

```powershell
# Backend tests
.\.venv\Scripts\python.exe -m pytest -v

# Frontend checks (from frontend/)
npx.cmd tsc --noEmit
npm.cmd run lint
npm.cmd test
npm.cmd run build
```

## Documentation

- [docs/user_guide.md](docs/user_guide.md) — Step-by-step UI workflow
- [docs/frontend_architecture.md](docs/frontend_architecture.md) — Frontend layout & components
- [docs/frontend_backend_integration.md](docs/frontend_backend_integration.md) — Complete API integration matrix
- [docs/model_drop_in_checklist.md](docs/model_drop_in_checklist.md) — Checklist for adding trained detection & ConvNeXt models
- [docs/ui_testing_guide.md](docs/ui_testing_guide.md) — UI & E2E verification guide
- [docs/known_limitations.md](docs/known_limitations.md) — Scope, geolocation & browser limitations
- [docs/architecture.md](docs/architecture.md) — Backend architecture
- [docs/pipeline_workflow.md](docs/pipeline_workflow.md) — 10-stage pipeline specification
- [docs/database_schema.md](docs/database_schema.md) — SQLite & Alembic schema
- [docs/model_integration.md](docs/model_integration.md) — Model adapter contracts
- [docs/geolocation_strategy.md](docs/geolocation_strategy.md) — Neighbouring GPS consistency & extension hooks
- [docs/api_documentation.md](docs/api_documentation.md) — FastAPI REST endpoints
- [docs/local_setup.md](docs/local_setup.md) & [docs/deployment_guide.md](docs/deployment_guide.md) — Windows & Linux GPU setup
- [docs/troubleshooting.md](docs/troubleshooting.md) — Common issues & fixes
- [docs/application_validation_report.md](docs/application_validation_report.md) — Historical baseline validation report
- [docs/final_development/final_system_completion_report.md](docs/final_development/final_system_completion_report.md) — Complete Phases 0–14 master completion report & verification matrix
- [docs/final_development/laptop_2_testing_guide.md](docs/final_development/laptop_2_testing_guide.md) — Step-by-step second-laptop transfer, setup, migration & field-testing playbook
- [docs/final_development/user_operation_guide.md](docs/final_development/user_operation_guide.md) — Operator guide for end-to-end survey processing, manual review, and unified Excel/ZIP exports
