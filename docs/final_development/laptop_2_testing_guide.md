# Laptop 2 Setup & Real-World Field Testing Guide

> Exact instructions for transferring `msedcl-asset-intelligence` to the second Windows testing laptop (~16 GB RAM, CPU-only) and running validation Tests 1–6 using actual DJI drone videos and `.SRT` files.

---

## 1. Authorized Repository & Weights Transfer
Because model checkpoints, `.env`, local SQLite DBs, videos, `.xlsx`, and `.zip` outputs are excluded by `.gitignore`:
1. Transfer the updated source repository to Laptop 2 via your organization's authorized workflow (`git pull` or approved archive).
2. Manually copy gitignored model files into exact target paths on Laptop 2:
   - Required Detector: `models/detection/RT-detr-best.pt`
   - Required Classifier: `models/classification/pole_type/best.pt`
   - Optional Material *(only if trained weights exist)*: `models/attributes/pole_material/best.pth`
3. Prepare `.env` & `frontend/.env.local` from templates:
   ```powershell
   Copy-Item .env.example .env
   Copy-Item frontend\.env.example frontend\.env.local
   ```

---

## 2. Environment Setup & Dependency Verification
Ensure **Python 3.12**, **Node.js v20+ LTS**, and **FFmpeg / FFprobe** are installed on Laptop 2, then run from repository root:
```powershell
.\scripts\setup_windows.ps1
```
Run the preflight check:
```powershell
.\.venv\Scripts\python.exe scripts\check_environment.py
```
Expected status:
- `Basic App Ready : True`
- `Detect-Only Ready: True`
- `Full Infer Ready : True` *(when both `RT-detr-best.pt` and `pole_type/best.pt` are present)*
- Note: Missing optional `pole_material/best.pth` displays a `[WARNING]` and does **not** block operation.

---

## 3. Safe Database Initialization / Migration
- **Fresh installation:**
  ```powershell
  .\.venv\Scripts\alembic.exe upgrade head
  ```
- **If copying an existing `data\msedcl.db`:** Back it up first (`Copy-Item data\msedcl.db data\msedcl.db.bak`), then upgrade non-destructively:
  ```powershell
  .\.venv\Scripts\alembic.exe upgrade head
  ```

---

## 4. Application Startup & Health Check
Start backend + frontend together:
```powershell
.\scripts\start_application.ps1
```
*(Or in two terminals: `.\scripts\start_backend.ps1` and `.\scripts\start_frontend.ps1` using `npm.cmd`).*

Verify in browser or PowerShell:
- **Frontend UI:** `http://localhost:3000`
- **Backend Swagger Docs:** `http://127.0.0.1:8000/docs`
- **Health Endpoint:** `http://127.0.0.1:8000/api/v1/health`

---

## 5. Structured Validation Test Plan (Tests 1–6)

### Test 1 — Application Readiness
Open **System Health** (`/health`) and **Model Management** (`/models`) in UI: verify Backend = Healthy, Database = Connected, FFmpeg/FFprobe = Available, `pole_detector` & `pole_classifier` = Ready on CPU.

### Test 2 — Short Real Video Smoke Test
1. Create **Substation** -> **Feeder** -> **HT (or LT) Survey**.
2. Select folder containing **1 real short DJI `.MP4` + `.SRT` pair** and run **Scan Input Folder**.
3. Open **Processing** tab, choose **Quick Test (1 FPS / 640px)** preset (or set Duration Cap = `20s`), and click **Complete Automation**.
4. Verify live preview frame & FPS update, progressive/final annotated video plays, and assets appear with coordinates, full-pole images, and classes.

### Test 3 — Multiple Video/SRT Pairs (Merging & Cross-Clip Continuity)
Run a survey folder with **2+ consecutive DJI clips + SRTs**:
1. Inspect **Input Validation** -> confirm multiple sessions/pairs and no blocking errors.
2. Start **Balanced (2 FPS / 960px)** Complete Automation.
3. Inspect **Video & Telemetry** -> play Original Merged Video and verify `Sync Report` & cross-clip unique `PhysicalAsset` grouping.

### Test 4 — Manual Review & Export Regeneration
1. Open **Review -> Classification Review** (or **Geolocation Review**):
   - Re-classify an asset (try `ht_lt_composite` and/or material `PSC`/`RSJ`), verify/correct coordinates, or switch full-pole observation frame, and save.
2. Open **Exports -> Final MSEDCL Deliverables** and click **Regenerate Final Exports**.
3. Verify audit history preserves the original model prediction and re-routed count updates immediately.

### Test 5 — Final Deliverables Inspection
1. Open all 4 downloaded Excel files (`HT_pole_import.xlsx`, `LT_pole_import.xlsx`, `DTC_import.xlsx`, `HT_LT_composite_pole_import.xlsx`):
   - Verify identical 115 columns, 0 embedded images, blank `id`/`nin`/`asset_id`/`pole_number_id`/`altitude`/`location_code_x`/`location_code_y`/`DTC Code`, `PSC`/`RSJ` (no `PSJ`), `15m` for HTLT, and 8-decimal coordinates.
2. Unzip class-wise image folders & `complete_survey_deliverables.zip`: confirm every `drone_image_reference` matches `images/all_poles/` and no top-view/annotated/raw videos/weights leaked.

### Test 6 — Offline Ground-Truth Accuracy Evaluation
After labeling real poles/classes/GPS, benchmark real model performance honestly via CLI:
```powershell
.\.venv\Scripts\python.exe scripts\evaluate_physical_assets.py --manifest path\to\physical_gt.json --output-dir data\evaluation\laptop2_tracking
.\.venv\Scripts\python.exe scripts\evaluate_pole_classification.py --manifest path\to\cls_gt.json --output-dir data\evaluation\laptop2_cls
```

---

## 6. Troubleshooting
- **PowerShell blocks `.ps1`:** Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` or invoke `powershell -ExecutionPolicy Bypass -File .\scripts\start_application.ps1`.
- **Port 3000 or 8000 busy:** Stop stale Python/Node processes or pass custom `-Port`.
- **Missing FFmpeg:** Install `Gyan.FFmpeg` (`winget install Gyan.FFmpeg`) and restart PowerShell.
- **Database interrupted after crash:** Restart backend; `recover_interrupted_jobs()` marks stale in-flight runs failed safely so surveys can be resumed (`--resume`) or retried (`Retry Failed`).
