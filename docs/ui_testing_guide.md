# UI Testing Guide

## 1. Automated Frontend Checks

From `frontend/`:
```powershell
npx.cmd tsc --noEmit
npm.cmd run lint
npm.cmd run build
npm.cmd test
```

## 2. Manual End-to-End UI Verification Checklist

With backend (`http://127.0.0.1:8000`) and frontend (`http://localhost:3000`) running:

1. **Dashboard**: Verify live counts, recent survey list, FFmpeg/FFprobe availability, and missing-model notice (no dummy numbers).
2. **Survey Hierarchy**: Create a Substation → create a Feeder → verify HT and LT tabs stay strictly isolated → create an HT Survey Run.
3. **Folder Registration**: Open Input Data → click **Browse Folder** → navigate to `data\raw\Video` → click **Select Current Folder** → verify `1` matched pair (`DJI_20261015103036_0002_D`).
4. **Preparation Processing**: Open Processing → click **Mode A: Start Preparation Only** → verify real-time polling updates stages cleanly to `completed`.
5. **Video & Telemetry**: Open Video & Telemetry → test video playback/preview, seek to update the synchronized frame readout, search Master SRT rows, and download `master.srt` and `sync_report.json`.
6. **Missing Model Blocking**: Open Model Management → verify `pole_detector` and `pole_classifier` show `missing_weights` / `missing_architecture` → attempt **Mode B: Start Complete Automation** → confirm stages 1–5 reuse/complete and stages 6–10 show `blocked` with zero fabricated assets.
7. **Complete Inference & Review (with trained models or isolated test fixture)**: Verify Asset Inventory (1 row per pole), Top-View vs Classification-View separation, Geolocation `±6/15/30/60` window review, Classification review, Excel preview, Regenerate Excel After Review, and `.xlsx`/`.csv`/`.kml`/`.geojson` downloads.
