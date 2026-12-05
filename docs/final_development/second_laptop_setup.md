# Second-Laptop Windows Setup Guide

This step-by-step guide walks through setting up **MSEDCL Asset Intelligence** on a second Windows laptop after pulling from your private GitHub repository.

> **Important:** Git stores source code, configs, migrations, and documentation. Confidential company drone videos, SRT files, SQLite databases, and large AI model weights are **excluded by `.gitignore`** and must be transferred separately.

---

## 1. Install Required Software

Install the following tools on the second laptop before cloning:

1. **Git for Windows** (`git --version`)
2. **Python 3.12** (during installation, check **"Add python.exe to PATH"**; verify `python --version`)
3. **Node.js 20 LTS or newer** (includes `npm`; verify `node -v` and `npm.cmd -v`)
4. **FFmpeg & FFprobe** (e.g., `winget install Gyan.FFmpeg` or extract to a folder on `PATH`; verify `ffmpeg -version` and `ffprobe -version`)
5. **VS Code** (recommended editor)

---

## 2. Clone or Pull the Private GitHub Repository

Open PowerShell in your chosen workspace directory (avoid restricted system folders):

```powershell
git clone https://github.com/<your-username>/msedcl-asset-intelligence.git
cd msedcl-asset-intelligence
```

*(If already cloned earlier, pull updates with `git pull`.)*

---

## 3. Open the Project in VS Code

```powershell
code .
```

Open an integrated PowerShell terminal in VS Code (`Ctrl + ~`). Make sure your terminal prompt is at the project root (`msedcl-asset-intelligence`).

---

## 4. Create the Python Virtual Environment

```powershell
python -m venv .venv
```

*(Automated alternative: Steps 4–12 can also be run together via `.\scripts\setup_windows.ps1 -InstallML`.)*

---

## 5. Install Backend Dependencies

Install the lightweight core application dependencies first:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## 6. Install ML Dependencies (CPU or CUDA GPU)

### Option A — CPU Laptop
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
```

### Option B — NVIDIA CUDA GPU Laptop
1. Install the CUDA-compatible PyTorch & TorchVision wheels from [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/) into `.venv`.
2. Install the remaining ML packages:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install ultralytics>=8.1.0 timm>=0.9.16 onnxruntime>=1.17.0
   ```

---

## 7. Install Frontend Dependencies

Use `npm.cmd ci` so exact versions from `frontend\package-lock.json` are installed cleanly:

```powershell
cd frontend
npm.cmd ci
cd ..
```

*(Using `npm.cmd` avoids Windows PowerShell execution-policy errors with `npm.ps1`.)*

---

## 8. Create Local Environment Configuration

Copy the template `.env.example` to `.env` (never overwrite an existing `.env` with customized settings):

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Optional: if the backend runs on a non-default host or port, also copy `frontend\.env.example` to `frontend\.env.local` and set `NEXT_PUBLIC_API_URL`.

For an NVIDIA GPU laptop, edit `.env` and set `INFERENCE_DEVICE=cuda` (or `auto`). Leave `INFERENCE_DEVICE=cpu` for CPU laptops.

---

## 9. Transfer Model Weights Separately

Because `models/` weights are gitignored, copy them manually (USB / secure internal transfer) from the primary machine into these exact paths:

```text
models/
├── detection/
│   └── RT-detr-best.pt
├── classification/
│   └── pole_type/
│       └── best.pt
└── attributes/
    └── pole_material/
        └── (optional; currently missing — leave empty until trained weights exist)
```

Verify model path recognition (without running heavy inference):

```powershell
.\.venv\Scripts\python.exe -m backend.app.pipeline --check-models
```

---

## 10. Prepare Local Input Video & SRT Folders

Place your test DJI drone `.MP4`/`.MOV` and matching `.SRT` files in a local folder, for example under `data\raw\<survey_folder>` (or any non-system local folder you will select in the UI).

---

## 11. Initialize the SQLite Database

For a **fresh installation** (no `data\msedcl.db` yet):

```powershell
.\.venv\Scripts\alembic.exe upgrade head
```

This creates `data\msedcl.db` at the latest schema revision (`0002_cpu_opt_and_annotated_video`).

---

## 12. Run the Environment Verification Script

```powershell
.\.venv\Scripts\python.exe scripts\check_environment.py
```

Confirm:
- `Basic App Ready : True`
- `ffmpeg` and `ffprobe`: `READY`
- `database`: `READY`
- `model:pole_detector` and `model:pole_classifier`: `READY` (once weights are copied)
- `model:pole_material`: `WARNING` (expected until weights are available)

---

## 13. Start the Backend

In Terminal 1 (from any directory):

```powershell
.\scripts\start_backend.ps1
```

Wait until you see: `Uvicorn running on http://127.0.0.1:8000`.

---

## 14. Start the Frontend

In Terminal 2:

```powershell
.\scripts\start_frontend.ps1
```

Wait until Next.js reports `Ready` on `http://localhost:3000`.

*(Alternatively, `.\scripts\start_application.ps1` launches both in separate PowerShell windows.)*

---

## 15. Check Health Endpoints & Model Readiness

1. Open [http://127.0.0.1:8000/api/v1/health](http://127.0.0.1:8000/api/v1/health) → verify `"status": "healthy"`, `"ffmpeg": true`, `"ffprobe": true`.
2. Open [http://localhost:3000/health](http://localhost:3000/health) → verify SQLite connected and Alembic revision `0002_cpu_opt_and_annotated_video`.
3. Open [http://localhost:3000/models](http://localhost:3000/models) → verify `pole_detector` and `pole_classifier` show **Ready** (`available`), click **Validate Config**, and optionally **Test Model Load**.

---

## 16. Create a Test Survey

1. Open [http://localhost:3000](http://localhost:3000) → **Substations** → create a test Substation.
2. Open the Substation → create a Feeder (automatically creates **HT** and **LT** workspaces).
3. Select the **HT** (or **LT**) workspace → create a **Survey Run**.

---

## 17. Run a Small Functional Test

1. Open the Survey Run → **Input Data** tab → browse/select your test drone folder → click **Register & Scan**.
2. Verify matched Video–SRT pairs and timestamps.
3. Open the **Processing** tab:
   - First test **Preparation Only** (verifies FFmpeg merge, master SRT, and frame sync).
   - Then select **Quick Demo (1 FPS / 640px)** preset (or a short 15-second cap) and run **Detection Only** or **Complete Automation** to verify live preview, progressive annotated video playback, and exports.
4. Also run the deferred Phase 0 checks on the second laptop:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v tests\integration\test_real_models_and_modes.py
   cd frontend
   npm.cmd run build
   ```

---

## 18. Troubleshooting Common Setup Errors

| Symptom | Likely Cause | Fix |
|---|---|---|
| `npm.ps1 cannot be loaded because running scripts is disabled` | PowerShell execution policy | Always use `npm.cmd` and `npx.cmd`, or run `.\scripts\start_frontend.ps1`. |
| `ffmpeg` / `ffprobe` missing in `/health` | FFmpeg not on system `PATH` | Install FFmpeg and restart terminal, or set `FFMPEG_PATH` / `FFPROBE_PATH` in `.env`. |
| `Model weights missing` in `/models` | Weights are gitignored | Copy `RT-detr-best.pt` and `pole_type/best.pt` into `models/` (Step 9). |
| Frontend cannot reach backend (`ECONNREFUSED` / CORS) | Backend not running or custom host/port | Start backend first; if using custom host/port, update `API_HOST`/`API_PORT`/`CORS_ORIGINS` in `.env` and `NEXT_PUBLIC_API_URL` in `frontend\.env.local`. |
| `Port 8000` or `3000` already in use | Duplicate terminal running server | Stop the existing server window before starting a new one. |

---

## 19. Pulling Future Code Updates Without Reinstalling Everything

```powershell
git pull
```

- Only re-run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` if `requirements.txt` changed.
- Only re-run `cd frontend; npm.cmd ci` if `frontend\package-lock.json` changed.
- Run `.\.venv\Scripts\python.exe scripts\check_environment.py` to confirm everything remains healthy.

---

## 20. Safely Applying Future Database Migrations

**Always back up `data\msedcl.db` before upgrading an existing database:**

```powershell
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
Copy-Item data\msedcl.db "data\msedcl.db.bak_$ts"
.\.venv\Scripts\alembic.exe upgrade head
```

Never delete `data\msedcl.db` to resolve a schema update—Alembic preserves all existing Substations, Feeders, Survey Runs, Assets, and Reviews.
