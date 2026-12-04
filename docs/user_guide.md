# User Guide — MSEDCL Asset Intelligence

## 1. Starting the Application (Windows)

Start backend and frontend in separate terminals (or run `scripts/start_application.ps1`):

1. **Backend**:
   ```powershell
   .\.venv\Scripts\alembic.exe upgrade head
   .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
   ```
2. **Frontend**:
   ```powershell
   cd frontend
   npm.cmd run dev
   ```
3. Open `http://localhost:3000` in your browser. Backend Swagger UI is at `http://127.0.0.1:8000/docs`.

## 2. End-to-End Survey Workflow

1. **Substation & Feeder Setup**:
   - Open **Substations** → create or select a Substation.
   - Inside the Substation, create a Feeder (the backend automatically initializes separate **HT** and **LT** workspaces).
   - Open the Feeder and select either **HT Network** or **LT Network**, then create a **Survey Run**.
2. **Register & Scan Drone Survey Folder**:
   - Open the Survey Workspace → **Input Data** tab.
   - Enter an absolute local folder path (e.g., `data\raw\Video` or `D:\DroneSurvey\HT`) or click **Browse Folder** to navigate directories safely, then click **Register & Scan**.
   - Inspect matched pairs, missing/duplicate/empty file alerts, and recording sessions.
3. **Run Preparation Only (No ML Models Required)**:
   - Open **Processing** tab.
   - Choose **Physical Stream-Copy Merge** (recommended) or **Logical Timeline Only**, then click **Mode A: Start Preparation Only**.
   - Monitor live stage completion (`input_scan` → `metadata_and_srt` → `session_validation` → `video_merge` → `master_srt_and_sync`).
4. **Inspect Merged Video, Master SRT & Synchronization**:
   - Open **Video & Telemetry** tab.
   - Play/seek the merged video (if 4K 10-bit HEVC does not decode in your browser, click **Generate H.264 Preview** or download the authoritative MP4).
   - Observe synchronized frame coordinates updating dynamically on seek, check **Synchronization Quality**, and search/download `master.srt` and `frame_mapping.jsonl`.
5. **Model Placement & Complete Automation**:
   - Open **Model Management** (`/models`) to verify required weights and `architecture_module`.
   - Once models are placed, return to **Processing** and click **Mode B: Start Complete Automation** (or **Resume**).
6. **Review Assets, Coordinates & Classifications**:
   - Inspect deduplicated physical poles in **Assets**, review GPS neighbourhoods (`±6`, `±15`, `±30`, `±60`) in **Geolocation Review**, and verify/correct pole classes in **Classification Review**.
7. **Regenerate & Download Excel / GIS Exports**:
   - Open **Exports** tab (or **Reports & Exports**) → click **Regenerate Excel After Review** if manual reviews were recorded → download `asset_inventory.xlsx`, `asset_inventory.csv`, `assets.kml`, `assets.geojson`, and reports.
