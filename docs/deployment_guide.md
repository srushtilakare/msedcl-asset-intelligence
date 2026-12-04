# Deployment Guide (Linux GPU Server Transition)

## 1. Environment Preparation

1. Clone/copy repository onto target Linux server with NVIDIA drivers and CUDA installed.
2. Create Python 3.12 virtual environment and install `requirements.txt`.
3. Install CUDA-compatible PyTorch plus `timm`, `ultralytics`, and `onnxruntime` from `requirements-ml.txt`.
4. Ensure `ffmpeg` and `ffprobe` are installed (`apt install ffmpeg`).

## 2. Model & Config Setup

1. Place weights under `models/detection/`, `models/classification/`, and optional `models/attributes/`.
2. Update `configs/models.yaml` with exact `model_version`, `architecture_module` (for `.pth` ConvNeXt classifier), thresholds, and calibration parameters.
3. Verify model readiness:
   ```bash
   python -m backend.app.pipeline --check-models --device cuda
   ```

## 3. Database & Storage

- Run `alembic upgrade head` before starting workers/API.
- Ensure `data/processed/` and `data/outputs/` reside on high-throughput storage sized for multi-GB drone footage.
- Configure `INFERENCE_DEVICE=cuda` in `.env`.

## 4. Security Checklist

- Do not bind Uvicorn directly to `0.0.0.0` without a reverse proxy (Nginx/Caddy) with TLS.
- Add authentication/RBAC middleware before exposing survey, review, and download endpoints externally.
