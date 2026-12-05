# Local Setup Guide (Windows & Linux)

## 1. Prerequisites

- **Python 3.12+** (tested on Python 3.12.10)
- **Node.js 20+ LTS** and **npm** (tested on Node v26.14.0 / npm 11.21.3)
- **FFmpeg and FFprobe** installed and available on `PATH` (or configured via `FFMPEG_PATH` / `FFPROBE_PATH` in `.env`)

## 2. Windows Quick Setup

From the project root:
```powershell
.\scripts\setup_windows.ps1
# Or include ML dependencies (PyTorch, Ultralytics, timm, onnxruntime):
.\scripts\setup_windows.ps1 -InstallML
```

Manual Windows setup:
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Optional ML inference packages:
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
copy .env.example .env
.\.venv\Scripts\alembic.exe upgrade head
cd frontend
npm.cmd ci
cd ..
.\.venv\Scripts\python.exe scripts\check_environment.py
```

## 3. Linux Equivalent Setup & Startup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
# For CPU ML inference:
python -m pip install -r requirements-ml.txt
# For NVIDIA CUDA GPU, install CUDA-matching torch/torchvision first, then ultralytics/timm/onnxruntime.
cp -n .env.example .env
alembic upgrade head
cd frontend && npm ci && cd ..
python scripts/check_environment.py
```

Start backend and frontend on Linux (two terminals):
```bash
# Terminal 1 (Backend):
source .venv/bin/activate
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# Terminal 2 (Frontend):
cd frontend
npm run dev
```

## 4. Database Migration Safety

Always back up an existing `data/msedcl.db` before running migrations:
```powershell
Copy-Item data\msedcl.db data\msedcl.db.bak
.\.venv\Scripts\alembic.exe upgrade head
```

## 5. Configuration Reference (`.env` / `Settings`)

All relative paths in `.env` resolve relative to the project root (`PROJECT_ROOT`), regardless of current working directory. See `.env.example` for the full list of variables (`API_HOST`, `API_PORT`, `CORS_ORIGINS`, `DATABASE_PATH`, `RAW_DATA_DIR`, `PROCESSED_DATA_DIR`, `OUTPUT_DIR`, `MODELS_DIR`, `INFERENCE_DEVICE`, `FFMPEG_PATH`, `FFPROBE_PATH`, `LOG_LEVEL`, etc.).
