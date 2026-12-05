# Model Placement & Integration Guide

Follow this checklist when placing trained models onto a new Windows laptop or Linux GPU server after cloning the repository (model weights are excluded from Git via `.gitignore`).

## 1. Expected Directory Structure

```text
models/
├── detection/
│   └── RT-detr-best.pt                  (Required for Detection Only & Full Automation)
├── classification/
│   └── pole_type/
│       └── best.pt                      (Required for Full Automation)
└── attributes/
    ├── pole_material/
    │   └── best.pth                     (Optional — currently missing; see note below)
    └── transformer_attributes.pth       (Optional — not configured)
```

## 2. Configured Model Contracts (`configs/models.yaml`)

| Key | Weights Path | Architecture | Input Size | Class Mapping | Required | Current Status |
|---|---|---|---|---|---|---|
| `pole_detector` | `models/detection/RT-detr-best.pt` | `rtdetr` (`ultralytics`) | `1280x1280` | `0: electrical_pole` | Yes | Weights exist locally (transfer separately from Git) |
| `pole_classifier` | `models/classification/pole_type/best.pt` | `hierarchical_convnext_tiny` (`backend.app.engines.models.hier_convnext`) | `384x768` | `0: 11kv_pole`, `1: 33kv_pole`, `2: dtc`, `3: lt_pole` | Yes (for `full` mode) | Weights exist locally (transfer separately from Git) |
| `pole_material` | `models/attributes/pole_material/best.pth` | `classifier` (`architecture_module: null`) | `224x224` | `0: rsj`, `1: psc` | No (`required: false`) | **Missing** — unavailable until weights & architecture module/ONNX are provided |
| `transformer_attributes` | `models/attributes/transformer_attributes.pth` | `classifier` (`architecture_module: null`) | `224x224` | `0: single_pole_mounted`, `1: double_pole_mounted`, `2: plinth_mounted` | No (`required: false`) | **Missing** |

### Important Notes

- **Startup & Preparation Mode:** Missing model weights never block FastAPI startup or `prepare_only` workflows.
- **No Fabricated Predictions:** When `pole_material` is missing, pole material fields remain empty rather than fabricated. The current `pole_classifier` supports `11kv_pole`, `33kv_pole`, `dtc`, and `lt_pole` only (HT-LT composite classification is a future phase).
- **Custom `MODELS_DIR` Override:** Setting `MODELS_DIR` in `.env` resolves relative `models/...` paths in `configs/models.yaml` under that configured directory.
- **Material Model Requirement:** Because `pole_material` uses format `pth` and `architecture_module: null`, dropping in a `.pth` `state_dict` alone also requires configuring `architecture_module` (exposing `build_model(spec)`) or exporting the model as TorchScript/ONNX.

## 3. Setup & Verification Checklist

1. **Install Optional ML Runtimes**:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
   ```
   *(On a CUDA GPU machine, install CUDA-matching `torch`/`torchvision` wheels first from pytorch.org.)*
2. **Copy Trained Weights** into `models\detection\RT-detr-best.pt` and `models\classification\pole_type\best.pt`.
3. **Run Safe Preflight Inspection** (does not run heavy inference):
   ```powershell
   .\.venv\Scripts\python.exe scripts\check_environment.py
   .\.venv\Scripts\python.exe -m backend.app.pipeline --check-models --device cpu
   ```
4. **Verify in UI (optional):** Open **Model Management** (`/models`) → click **Validate Config** → click **Test Model Load**.
