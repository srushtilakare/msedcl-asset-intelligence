# Model Drop-In Checklist

Follow this checklist when placing trained production models onto a local or Linux GPU machine:

- [ ] **1. Install Optional ML Runtimes**:
  ```powershell
  .\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
  ```
  (On Linux GPU server, install CUDA-enabled `torch` / `torchvision` + `timm`, `ultralytics`, `onnxruntime`.)
- [ ] **2. Place Pole Detector Weights**:
  - Path: `models/detection/pole_detector.pt` (or `.onnx` / `.torchscript` matching `configs/models.yaml`).
  - Verify `class_mapping` and thresholds (`confidence_threshold`, `iou_threshold`, `input_width`, `input_height`).
- [ ] **3. Place Hierarchical ConvNeXt-Tiny Classifier**:
  - Path: `models/classification/pole_classifier.pth` (or self-contained `.torchscript` / `.onnx`).
  - If using `.pth`, supply Python module path in `configs/models.yaml` → `models.pole_classifier.architecture_module` implementing `load_model(weights_path, spec, device)` or `build_model(spec)` with exact preprocessing & hierarchical head logic for `11kv_pole`, `33kv_pole`, `dtc`, `lt_pole`.
  - Set `requires_top_region: true` if the model forward pass takes `(full_tensor, top_tensor)`.
  - Update `calibration` parameters if calibrated.
- [ ] **4. Place Optional Attribute Models (Optional)**:
  - `models/attributes/pole_material.pth` and/or `transformer_attributes.pth` + `architecture_module`.
- [ ] **5. Validate Model Loading**:
  - CLI: `python -m backend.app.pipeline --check-models --device cpu` (or `--device cuda`)
  - UI: Open **Model Management** (`/models`) → click **Validate Config** → click **Test Model Load** for each model.
- [ ] **6. Execute End-to-End Inference**:
  - Run via UI (**Mode B: Start Complete Automation**) or CLI (`python -m backend.app.pipeline --input "<folder>" --device cuda`).
