# Model Integration Guide

The backend never fabricates detections, classifications, or attributes. Required models are configured in `configs/models.yaml` and managed by `ModelRegistry` (`backend/app/engines/models/registry.py`).

## 1. Expected Model Directory Structure

```text
models/
├── detection/
│   └── pole_detector.pt
├── classification/
│   └── pole_classifier.pth
└── attributes/
    ├── pole_material.pth              (optional)
    └── transformer_attributes.pth     (optional)
```

Optional ML runtime dependencies are listed in `requirements-ml.txt` (`torch`, `torchvision`, `timm`, `ultralytics`, `onnxruntime`).

## 2. Detection Model (`pole_detector`)

- **Expected path**: `models/detection/pole_detector.pt`
- **Supported formats**: `.pt` (Ultralytics YOLO), `.torchscript`, `.onnx`
- **Architecture**: YOLO-compatible pole detector (`architecture: "yolo"`)
- **Class mapping**: `{0: "electrical_pole"}` (or multi-class pole detection mapped in `configs/models.yaml`)
- **Preprocessing**: BGR frame resized/letterboxed according to `input_width` / `input_height` (default `640x640`), `color_space: "RGB"`, `scale: 1/255`.
- **Configuration fields**: `weights_path`, `format`, `input_width`, `input_height`, `confidence_threshold` (`0.25`), `iou_threshold` (`0.45`), `device` (`auto`/`cpu`/`cuda`), `model_version`.

## 3. Hierarchical Pole Classifier (`pole_classifier`)

- **Expected path**: `models/classification/pole_classifier.pth`
- **Supported formats**:
  1. `.pth` checkpoint paired with `architecture_module` in `configs/models.yaml` (recommended for trained PyTorch `state_dict` checkpoints)
  2. Self-contained `.torchscript`
  3. Self-contained `.onnx`
- **Required architecture contract for `.pth`**:
  Because a `.pth` `state_dict` cannot run independently without its model class and hierarchical head routing, supply a Python module in `architecture_module` (e.g. `backend.app.engines.models.custom_convnext`) exposing either:
  - `load_model(weights_path: Path, spec: ModelSpec, device: str)` returning a `nn.Module` or runner object with `.predict(full_image_bgr, top_region_bgr)`, OR
  - `build_model(spec: ModelSpec)` returning an `nn.Module` whose `forward(full_tensor)` (or `forward(full_tensor, top_tensor)` when `requires_top_region: true`) returns a dict containing `"final_logits"` or `"probabilities"` (or a logits tensor).
- **Required class mapping**:
  ```yaml
  class_mapping:
    0: "11kv_pole"
    1: "33kv_pole"
    2: "dtc"
    3: "lt_pole"
  ```
- **Preprocessing**: RGB conversion, resize to `224x224` (or trained input dimensions), scale `1/255`, ImageNet normalization (`mean: [0.485, 0.456, 0.406]`, `std: [0.229, 0.224, 0.225]`).
- **Top-region input**: Supported via `supports_top_region: true`, `requires_top_region: false|true`, `top_region_ratio: 0.40`.
- **Calibration**: Optional temperature scaling via `calibration: {enabled: true, temperature: <val>}`.

## 4. Optional Attribute Models (`pole_material`, `transformer_attributes`, ...)

- Set `required: false` and `task: "attribute"` in `configs/models.yaml`.
- Supported formats: `.pth` (with `architecture_module`), `.torchscript`, `.onnx`.
- If weights or runtimes are missing, attributes are explicitly recorded as `unavailable` and `pole_material` remains `null` without blocking the pipeline.

## 5. Validation & Execution Commands

Validate model configuration and availability:
```powershell
python -m backend.app.pipeline --check-models
```

Run preparation-only pipeline (works without model weights):
```powershell
python -m backend.app.pipeline --input "data\raw\Video" --prepare-only
```

Run complete inference pipeline on CPU or CUDA:
```powershell
python -m backend.app.pipeline --input "data\raw\Video" --device cpu
python -m backend.app.pipeline --input "data\raw\Video" --device cuda
```
