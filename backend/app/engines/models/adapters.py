"""Concrete inference adapters for detection, hierarchical classification, and attributes."""

from __future__ import annotations

import importlib
import logging
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.engines.models.base import (
    AttributePredictionResult,
    BaseAttributeAdapter,
    BaseClassifierAdapter,
    BaseDetectorAdapter,
    ClassificationPrediction,
    ModelLoadingError,
    ModelRuntimeUnavailableError,
    ModelValidationError,
    RawDetection,
)
from backend.app.engines.models.config_loader import EXPECTED_POLE_CLASSES, ModelSpec
from backend.app.engines.models.runtime_utils import (
    configure_cpu_threads,
    find_compatible_runtime_artifact,
)

logger = logging.getLogger(__name__)


def preprocess_image_nchw(image_bgr: np.ndarray, spec: ModelSpec) -> np.ndarray:
    """Resize, color-convert, and normalize a BGR image into NCHW float32."""
    if image_bgr is None or image_bgr.size == 0 or image_bgr.ndim != 3:
        raise ModelValidationError("Input image must be a non-empty 3-channel array.")

    resized = cv2.resize(
        image_bgr,
        (spec.input_width, spec.input_height),
        interpolation=cv2.INTER_LINEAR,
    )
    if spec.preprocessing.color_space == "RGB":
        resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    arr = resized.astype(np.float32)
    if spec.preprocessing.normalize:
        arr = arr * float(spec.preprocessing.scale)
        if spec.preprocessing.mean is not None:
            mean = np.asarray(spec.preprocessing.mean, dtype=np.float32).reshape(1, 1, 3)
            arr = arr - mean
        if spec.preprocessing.std is not None:
            std = np.asarray(spec.preprocessing.std, dtype=np.float32).reshape(1, 1, 3)
            arr = arr / std

    nchw = np.transpose(arr, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(nchw, dtype=np.float32)


def extract_top_region(image_bgr: np.ndarray, ratio: float = 0.4) -> np.ndarray:
    """Extract the upper fraction of a pole crop for top-region inspection."""
    h = image_bgr.shape[0]
    top_h = max(1, int(round(h * ratio)))
    return image_bgr[:top_h, :, :]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    denom = np.sum(exps)
    if denom <= 0 or not math.isfinite(float(denom)):
        raise ModelValidationError("Invalid logits produced non-finite softmax denominator.")
    return exps / denom


def _import_torch():
    try:
        import torch  # type: ignore
        return torch
    except ImportError as exc:
        raise ModelRuntimeUnavailableError(
            "PyTorch ('torch') is not installed. Install optional ML dependencies from requirements-ml.txt."
        ) from exc


def _import_onnxruntime():
    try:
        import onnxruntime as ort  # type: ignore
        return ort
    except ImportError as exc:
        raise ModelRuntimeUnavailableError(
            "ONNX Runtime ('onnxruntime') is not installed. Install optional ML dependencies from requirements-ml.txt."
        ) from exc


def _load_architecture_callable(architecture_module: str):
    try:
        mod = importlib.import_module(architecture_module)
    except ImportError as exc:
        raise ModelLoadingError(
            f"Cannot import architecture_module '{architecture_module}': {exc}"
        ) from exc
    return mod


class _BaseUltralyticsDetectorAdapter(BaseDetectorAdapter):
    """Shared adapter base for Ultralytics YOLO and RT-DETR detection checkpoints."""

    _loader_name: str = "YOLO"
    supports_iou_nms: bool = True

    def __init__(
        self,
        spec: ModelSpec,
        resolved_device: str = "cpu",
        base_dir: Path | None = None,
        runtime_preference: str | None = None,
        imgsz_override: int | None = None,
    ) -> None:
        super().__init__(spec, resolved_device=resolved_device)
        self.base_dir = base_dir
        self.runtime_preference = (runtime_preference or "auto").strip().lower()
        self.imgsz_override = imgsz_override
        self._model: Any = None
        self._backend_kind: str = spec.format
        self.active_runtime: str = "pytorch"
        self.resolved_weights_path: Path | None = None
        self.last_effective_imgsz: int = imgsz_override or max(spec.input_width, spec.input_height)
        self.last_infer_timings: dict[str, float] = {
            "preprocess_s": 0.0,
            "inference_s": 0.0,
            "postprocess_s": 0.0,
        }

    def get_capabilities(self) -> dict[str, Any]:
        return {
            "architecture": self.spec.architecture,
            "loader": self._loader_name,
            "active_runtime": self.active_runtime,
            "resolved_device": self.resolved_device,
            "supports_conf_threshold": True,
            "supports_imgsz": True,
            "supports_max_det": True,
            "supports_iou_nms": self.supports_iou_nms,
            "supports_batch_inference": False,
            "max_batch_size": 1,
            "default_imgsz": self.imgsz_override or max(self.spec.input_width, self.spec.input_height),
            "default_conf_threshold": self.spec.confidence_threshold,
            "supported_devices": ["cpu", "cuda"],
        }

    def load(self) -> None:
        weights_path = self.spec.resolve_weights_path(self.base_dir)
        if not weights_path.exists():
            raise ModelLoadingError(f"Detection weights file not found: {weights_path}")

        if self.resolved_device == "cpu":
            try:
                from backend.app.core.config import settings

                configure_cpu_threads(settings.cpu_inference_threads)
            except Exception:
                configure_cpu_threads()

        target_imgsz = self.imgsz_override or max(self.spec.input_width, self.spec.input_height)

        if self.spec.format in {"pt", "pth"}:
            try:
                import ultralytics  # type: ignore

                loader_cls = getattr(ultralytics, self._loader_name)
            except ImportError as exc:
                raise ModelRuntimeUnavailableError(
                    f"Ultralytics ('ultralytics') is required for {self._loader_name} .pt detection weights."
                ) from exc

            resolved_rt, resolved_path = find_compatible_runtime_artifact(
                weights_path, self.runtime_preference, target_imgsz
            )
            if resolved_rt in {"onnxruntime", "openvino"}:
                try:
                    self._model = loader_cls(str(resolved_path), task="detect")
                    self._backend_kind = "ultralytics"
                    self.active_runtime = resolved_rt
                    self.resolved_weights_path = resolved_path
                    self._loaded = True
                    return
                except Exception as exc:
                    logger.warning(
                        "Failed loading %s runtime artifact %s (%s); falling back to PyTorch .pt",
                        resolved_rt,
                        resolved_path,
                        exc,
                    )

            try:
                self._model = loader_cls(str(weights_path))
                if getattr(self._model, "model", None) is not None and hasattr(self._model.model, "eval"):
                    self._model.model.eval()
                self._backend_kind = "ultralytics"
                self.active_runtime = "pytorch"
                self.resolved_weights_path = weights_path
            except Exception as exc:
                raise ModelLoadingError(
                    f"Failed to load {self._loader_name} weights '{weights_path}': {exc}"
                ) from exc
        elif self.spec.format == "torchscript":
            torch = _import_torch()
            try:
                self._model = torch.jit.load(str(weights_path), map_location=self.resolved_device)
                self._model.eval()
                self._backend_kind = "torchscript"
                self.active_runtime = "torchscript"
                self.resolved_weights_path = weights_path
            except Exception as exc:
                raise ModelLoadingError(f"Failed to load TorchScript detector '{weights_path}': {exc}") from exc
        elif self.spec.format == "onnx":
            ort = _import_onnxruntime()
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if self.resolved_device.startswith("cuda")
                else ["CPUExecutionProvider"]
            )
            try:
                self._model = ort.InferenceSession(str(weights_path), providers=providers)
                self._backend_kind = "onnx"
                self.active_runtime = "onnxruntime"
                self.resolved_weights_path = weights_path
            except Exception as exc:
                raise ModelLoadingError(f"Failed to load ONNX detector '{weights_path}': {exc}") from exc
        else:
            raise ModelLoadingError(f"Unsupported detector format: {self.spec.format}")

        self._loaded = True

    def detect(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
        imgsz: int | None = None,
        max_det: int | None = None,
    ) -> list[RawDetection]:
        if not self._loaded:
            raise ModelLoadingError("Detector model is not loaded.")
        if image_bgr is None or image_bgr.size == 0:
            raise ModelValidationError("Input frame is empty.")

        conf = self.spec.confidence_threshold if conf_threshold is None else conf_threshold
        iou = self.spec.iou_threshold if iou_threshold is None else iou_threshold
        target_imgsz = imgsz or self.imgsz_override or max(self.spec.input_width, self.spec.input_height)
        self.last_effective_imgsz = int(target_imgsz)

        if self._backend_kind == "ultralytics":
            predict_kwargs: dict[str, Any] = {
                "source": image_bgr,
                "conf": conf,
                "imgsz": target_imgsz,
                "device": self.resolved_device,
                "verbose": False,
            }
            if self.supports_iou_nms:
                predict_kwargs["iou"] = iou
            if max_det is not None:
                predict_kwargs["max_det"] = int(max_det)

            t0 = time.perf_counter()
            results = self._model.predict(**predict_kwargs)
            wall_s = max(0.0, time.perf_counter() - t0)
            native_names = getattr(self._model, "names", None) or {}
            detections: list[RawDetection] = []
            pre_s = 0.0
            inf_s = 0.0
            post_s = 0.0
            has_speed = False
            for res in results:
                spd = getattr(res, "speed", None)
                if isinstance(spd, dict):
                    pre_s += float(spd.get("preprocess") or 0.0) / 1000.0
                    inf_s += float(spd.get("inference") or 0.0) / 1000.0
                    post_s += float(spd.get("postprocess") or 0.0) / 1000.0
                    has_speed = True
                boxes = getattr(res, "boxes", None)
                if boxes is None:
                    continue
                xyxy_list = boxes.xyxy.cpu().numpy().tolist()
                conf_list = boxes.conf.cpu().numpy().tolist()
                cls_list = boxes.cls.cpu().numpy().tolist()
                for xyxy, score, cls_val in zip(xyxy_list, conf_list, cls_list):
                    cid = int(cls_val)
                    cname = self.spec.class_mapping.get(
                        cid, native_names.get(cid, f"class_{cid}")
                    )
                    detections.append(
                        RawDetection(
                            bounding_box=[float(v) for v in xyxy],
                            confidence=float(score),
                            class_id=cid,
                            class_name=cname,
                        )
                    )
            self.last_infer_timings = (
                {"preprocess_s": pre_s, "inference_s": inf_s, "postprocess_s": post_s}
                if has_speed
                else {"preprocess_s": 0.0, "inference_s": wall_s, "postprocess_s": 0.0}
            )
            return detections

        raise ModelLoadingError(
            f"Direct inference parsing for detector backend '{self._backend_kind}' requires "
            "explicit output postprocessing configuration matching the exported graph."
        )


class YOLODetectorAdapter(_BaseUltralyticsDetectorAdapter):
    """Adapter for Ultralytics YOLO detection weights (.pt, .onnx, .torchscript)."""

    _loader_name = "YOLO"


class RTDETRDetectorAdapter(_BaseUltralyticsDetectorAdapter):
    """Adapter for Ultralytics RT-DETR detection checkpoints (.pt)."""

    _loader_name = "RTDETR"
    supports_iou_nms = False


class HierarchicalConvNeXtClassifierAdapter(BaseClassifierAdapter):
    """
    Adapter for the hierarchical ConvNeXt-Tiny electrical pole classifier.

    Supports:
    - PyTorch (.pth) checkpoints when paired with `architecture_module` implementing
      `build_model(spec)` or `load_model(weights_path, spec, device)`.
    - TorchScript (.torchscript) and ONNX (.onnx) self-contained artifacts.
    """

    def __init__(self, spec: ModelSpec, resolved_device: str = "cpu", base_dir: Path | None = None) -> None:
        super().__init__(spec, resolved_device=resolved_device)
        self.base_dir = base_dir
        self._model: Any = None
        self._custom_runner: Any = None
        self._backend_kind: str = spec.format

    def load(self) -> None:
        weights_path = self.spec.resolve_weights_path(self.base_dir)
        if not weights_path.exists():
            raise ModelLoadingError(f"Classifier weights file not found: {weights_path}")

        if self.spec.format in {"pth", "pt", "custom"}:
            if not self.spec.architecture_module:
                raise ModelLoadingError(
                    "PyTorch .pth classifier checkpoint cannot be executed without "
                    "'architecture_module' in configs/models.yaml defining the trained "
                    "hierarchical ConvNeXt-Tiny architecture and head routing."
                )
            torch = _import_torch()
            mod = _load_architecture_callable(self.spec.architecture_module)
            try:
                if hasattr(mod, "load_model"):
                    loaded = mod.load_model(weights_path, self.spec, self.resolved_device)
                    if callable(getattr(loaded, "predict", None)):
                        self._custom_runner = loaded
                    else:
                        self._model = loaded
                elif hasattr(mod, "build_model"):
                    model = mod.build_model(self.spec)
                    ckpt = torch.load(str(weights_path), map_location=self.resolved_device)
                    state_dict = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
                    model.load_state_dict(state_dict)
                    model.to(self.resolved_device)
                    model.eval()
                    self._model = model
                else:
                    raise ModelLoadingError(
                        f"architecture_module '{self.spec.architecture_module}' must expose "
                        "either load_model(weights_path, spec, device) or build_model(spec)."
                    )
                self._backend_kind = "pytorch_module"
            except ModelLoadingError:
                raise
            except Exception as exc:
                raise ModelLoadingError(f"Failed to load hierarchical classifier: {exc}") from exc
        elif self.spec.format == "torchscript":
            torch = _import_torch()
            try:
                self._model = torch.jit.load(str(weights_path), map_location=self.resolved_device)
                self._model.eval()
                self._backend_kind = "torchscript"
            except Exception as exc:
                raise ModelLoadingError(f"Failed to load TorchScript classifier '{weights_path}': {exc}") from exc
        elif self.spec.format == "onnx":
            ort = _import_onnxruntime()
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if self.resolved_device.startswith("cuda")
                else ["CPUExecutionProvider"]
            )
            try:
                self._model = ort.InferenceSession(str(weights_path), providers=providers)
                self._backend_kind = "onnx"
            except Exception as exc:
                raise ModelLoadingError(f"Failed to load ONNX classifier '{weights_path}': {exc}") from exc
        else:
            raise ModelLoadingError(f"Unsupported classifier format: {self.spec.format}")

        self._loaded = True

    def _calibrate_and_validate(
        self,
        probs_or_logits: np.ndarray,
        is_logits: bool = True,
        used_top_region: bool = False,
        raw_head_outputs: dict[str, Any] | None = None,
    ) -> ClassificationPrediction:
        arr = np.asarray(probs_or_logits, dtype=np.float32).reshape(-1)
        expected_len = len(self.spec.class_mapping)
        if arr.shape[0] != expected_len:
            raise ModelValidationError(
                f"Classifier output dimension {arr.shape[0]} does not match class_mapping size {expected_len}."
            )
        if not np.all(np.isfinite(arr)):
            raise ModelValidationError("Classifier produced non-finite output values.")

        if is_logits:
            if self.spec.calibration and self.spec.calibration.enabled:
                arr = arr / float(self.spec.calibration.temperature)
            probs = _softmax(arr)
        else:
            total = float(np.sum(arr))
            if total <= 0:
                raise ModelValidationError("Classifier probability vector sums to <= 0.")
            probs = arr / total

        probabilities: dict[str, float] = {}
        for idx in sorted(self.spec.class_mapping):
            label = self.spec.class_mapping[idx]
            probabilities[label] = float(probs[idx])

        if not EXPECTED_POLE_CLASSES.issubset(probabilities.keys()):
            raise ModelValidationError(
                f"Classifier output classes {set(probabilities.keys())} do not cover {EXPECTED_POLE_CLASSES}."
            )

        best_label = max(probabilities, key=lambda k: probabilities[k])
        best_conf = probabilities[best_label]
        return ClassificationPrediction(
            predicted_class=best_label,
            confidence=best_conf,
            probabilities=probabilities,
            model_name=self.spec.name,
            model_version=self.spec.model_version,
            used_top_region=used_top_region,
            raw_head_outputs=raw_head_outputs or {},
        )

    def classify(
        self,
        full_image_bgr: np.ndarray,
        top_region_bgr: np.ndarray | None = None,
    ) -> ClassificationPrediction:
        if not self._loaded:
            raise ModelLoadingError("Classifier model is not loaded.")

        full_nchw = preprocess_image_nchw(full_image_bgr, self.spec)
        use_top = False
        top_nchw: np.ndarray | None = None
        if self.spec.supports_top_region or self.spec.requires_top_region:
            top_img = (
                top_region_bgr
                if top_region_bgr is not None and top_region_bgr.size > 0
                else extract_top_region(full_image_bgr, self.spec.top_region_ratio)
            )
            top_nchw = preprocess_image_nchw(top_img, self.spec)
            use_top = True

        if self._custom_runner is not None:
            result = self._custom_runner.predict(full_image_bgr, top_region_bgr)
            if isinstance(result, ClassificationPrediction):
                return result
            raise ModelValidationError("Custom classifier runner must return ClassificationPrediction.")

        if self._backend_kind in {"pytorch_module", "torchscript"}:
            torch = _import_torch()
            with torch.inference_mode():
                t_full = torch.from_numpy(full_nchw).to(self.resolved_device)
                if use_top and top_nchw is not None and self.spec.requires_top_region:
                    t_top = torch.from_numpy(top_nchw).to(self.resolved_device)
                    output = self._model(t_full, t_top)
                else:
                    output = self._model(t_full)

                raw_heads: dict[str, Any] = {}
                is_logits = True
                if isinstance(output, dict):
                    if "probabilities" in output:
                        vec = output["probabilities"].detach().cpu().numpy()
                        is_logits = False
                    elif "final_logits" in output:
                        vec = output["final_logits"].detach().cpu().numpy()
                    elif "logits" in output:
                        vec = output["logits"].detach().cpu().numpy()
                    else:
                        raise ModelValidationError(
                            "Dict output from classifier must contain 'final_logits', 'logits', or 'probabilities'."
                        )
                    for k, v in output.items():
                        if k not in {"final_logits", "logits", "probabilities"} and hasattr(v, "detach"):
                            raw_heads[k] = v.detach().cpu().numpy().tolist()
                else:
                    vec = output.detach().cpu().numpy()

            return self._calibrate_and_validate(
                vec,
                is_logits=is_logits,
                used_top_region=use_top and self.spec.requires_top_region,
                raw_head_outputs=raw_heads,
            )

        if self._backend_kind == "onnx":
            inputs = self._model.get_inputs()
            feed = {inputs[0].name: full_nchw}
            if len(inputs) > 1 and top_nchw is not None:
                feed[inputs[1].name] = top_nchw
                use_top = True
            outputs = self._model.run(None, feed)
            return self._calibrate_and_validate(
                outputs[0],
                is_logits=True,
                used_top_region=use_top and len(inputs) > 1,
            )

        raise ModelLoadingError(f"Unsupported classifier backend: {self._backend_kind}")

    def classify_batch(
        self,
        images_bgr: list[np.ndarray],
    ) -> list[ClassificationPrediction]:
        """Run batched ConvNeXt inference using identical single-image preprocessing."""
        if not images_bgr:
            return []
        if not self._loaded:
            raise ModelLoadingError("Classifier model is not loaded.")
        if self._custom_runner is not None or self._backend_kind not in {"pytorch_module", "torchscript"}:
            return [self.classify(img, None) for img in images_bgr]

        torch = _import_torch()
        full_tensors = [preprocess_image_nchw(img, self.spec) for img in images_bgr]
        batch_full = np.concatenate(full_tensors, axis=0)

        use_top = bool(self.spec.supports_top_region or self.spec.requires_top_region)
        batch_top: np.ndarray | None = None
        if use_top and self.spec.requires_top_region:
            top_tensors = [
                preprocess_image_nchw(extract_top_region(img, self.spec.top_region_ratio), self.spec)
                for img in images_bgr
            ]
            batch_top = np.concatenate(top_tensors, axis=0)

        with torch.inference_mode():
            t_full = torch.from_numpy(batch_full).to(self.resolved_device)
            if batch_top is not None:
                t_top = torch.from_numpy(batch_top).to(self.resolved_device)
                output = self._model(t_full, t_top)
            else:
                output = self._model(t_full)

            raw_heads: dict[str, Any] = {}
            is_logits = True
            if isinstance(output, dict):
                if "probabilities" in output:
                    vec = output["probabilities"].detach().cpu().numpy()
                    is_logits = False
                elif "final_logits" in output:
                    vec = output["final_logits"].detach().cpu().numpy()
                elif "logits" in output:
                    vec = output["logits"].detach().cpu().numpy()
                else:
                    return [self.classify(img, None) for img in images_bgr]
                for k, v in output.items():
                    if k not in {"final_logits", "logits", "probabilities"} and hasattr(v, "detach"):
                        raw_heads[k] = v.detach().cpu().numpy().tolist()
            else:
                vec = output.detach().cpu().numpy()

        results: list[ClassificationPrediction] = []
        for idx in range(len(images_bgr)):
            sub_heads = {
                k: (v[idx] if isinstance(v, list) and len(v) > idx else v)
                for k, v in raw_heads.items()
            }
            results.append(
                self._calibrate_and_validate(
                    vec[idx : idx + 1],
                    is_logits=is_logits,
                    used_top_region=bool(batch_top is not None),
                    raw_head_outputs=sub_heads,
                )
            )
        return results


class GenericAttributeAdapter(BaseAttributeAdapter):
    """Adapter for optional electrical asset attribute models (e.g. ConvNeXt V2 Large RSJ/PSC)."""

    def __init__(self, spec: ModelSpec, resolved_device: str = "cpu", base_dir: Path | None = None) -> None:
        super().__init__(spec, resolved_device=resolved_device)
        self.base_dir = base_dir
        self._model: Any = None
        self._backend_kind: str = spec.format
        self.mapping_verified: bool = bool(
            True if getattr(spec, "class_mapping_verified", None) is None else spec.class_mapping_verified
        )
        self.checkpoint_metadata: dict[str, Any] = {}

    def load(self) -> None:
        weights_path = self.spec.resolve_weights_path(self.base_dir)
        if not weights_path.exists():
            raise ModelLoadingError(f"Optional attribute weights not found: {weights_path}")

        if self.spec.format in {"pth", "pt", "custom"}:
            if not self.spec.architecture_module:
                raise ModelLoadingError(
                    f"Attribute model '{self.spec.name}' requires 'architecture_module' for .pth loading."
                )
            torch = _import_torch()
            mod = _load_architecture_callable(self.spec.architecture_module)
            if hasattr(mod, "load_model"):
                loaded = mod.load_model(weights_path, self.spec, self.resolved_device)
                if isinstance(loaded, tuple) and len(loaded) == 2:
                    model, meta = loaded
                    self.checkpoint_metadata = dict(meta or {})
                else:
                    model = loaded
                    self.checkpoint_metadata = {}
                if "mapping_verified" in self.checkpoint_metadata:
                    self.mapping_verified = bool(self.checkpoint_metadata["mapping_verified"])
            elif hasattr(mod, "build_model"):
                model = mod.build_model(self.spec)
                ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=True)
                state_dict = (
                    ckpt.get("model_state") or ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
                    if isinstance(ckpt, dict)
                    else ckpt
                )
                model.load_state_dict(state_dict)
                model.to(self.resolved_device)
                model.eval()
            else:
                raise ModelLoadingError(
                    f"architecture_module '{self.spec.architecture_module}' must expose load_model or build_model."
                )
            self._model = model
            self._backend_kind = "pytorch_module"
        elif self.spec.format == "torchscript":
            torch = _import_torch()
            self._model = torch.jit.load(str(weights_path), map_location=self.resolved_device)
            self._model.eval()
            self._backend_kind = "torchscript"
        elif self.spec.format == "onnx":
            ort = _import_onnxruntime()
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if self.resolved_device.startswith("cuda")
                else ["CPUExecutionProvider"]
            )
            self._model = ort.InferenceSession(str(weights_path), providers=providers)
            self._backend_kind = "onnx"
        else:
            raise ModelLoadingError(f"Unsupported attribute format: {self.spec.format}")

        self._loaded = True

    def _build_prediction_from_logits(self, logits_vec: np.ndarray) -> AttributePredictionResult:
        attr_name = self.spec.attribute_name or self.spec.name
        arr = np.asarray(logits_vec, dtype=np.float32).reshape(-1)
        if arr.shape[0] != len(self.spec.class_mapping):
            raise ModelValidationError(
                f"Attribute model '{self.spec.name}' output dim {arr.shape[0]} != class_mapping size {len(self.spec.class_mapping)}."
            )
        if not np.all(np.isfinite(arr)):
            raise ModelValidationError(f"Attribute model '{self.spec.name}' produced non-finite logits.")
        probs = _softmax(arr)
        best_idx = int(np.argmax(probs))
        best_conf = float(probs[best_idx])
        label = self.spec.class_mapping.get(best_idx)
        details = None if self.mapping_verified else "unverified_class_mapping"
        return AttributePredictionResult(
            attribute_name=attr_name,
            predicted_value=label,
            confidence=best_conf,
            model_name=self.spec.name,
            model_version=self.spec.model_version,
            availability_status="available",
            details=details,
            mapping_verified=self.mapping_verified,
        )

    def predict_attribute(self, crop_bgr: np.ndarray) -> AttributePredictionResult:
        attr_name = self.spec.attribute_name or self.spec.name
        if not self._loaded:
            return AttributePredictionResult(
                attribute_name=attr_name,
                predicted_value=None,
                confidence=None,
                model_name=self.spec.name,
                model_version=self.spec.model_version,
                availability_status="unavailable",
                details="Optional attribute model not loaded.",
                mapping_verified=self.mapping_verified,
            )

        nchw = preprocess_image_nchw(crop_bgr, self.spec)
        if self._backend_kind in {"pytorch_module", "torchscript"}:
            torch = _import_torch()
            with torch.inference_mode():
                logits = self._model(torch.from_numpy(nchw).to(self.resolved_device)).detach().cpu().numpy()
        else:
            inp_name = self._model.get_inputs()[0].name
            logits = self._model.run(None, {inp_name: nchw})[0]

        return self._build_prediction_from_logits(logits)

    def predict_attribute_batch(self, crops_bgr: list[np.ndarray]) -> list[AttributePredictionResult]:
        if not crops_bgr:
            return []
        if not self._loaded or self._backend_kind not in {"pytorch_module", "torchscript"}:
            return [self.predict_attribute(crop) for crop in crops_bgr]

        torch = _import_torch()
        tensors = [preprocess_image_nchw(crop, self.spec) for crop in crops_bgr]
        batch = np.concatenate(tensors, axis=0)
        with torch.inference_mode():
            logits = self._model(torch.from_numpy(batch).to(self.resolved_device)).detach().cpu().numpy()
        return [self._build_prediction_from_logits(logits[i : i + 1]) for i in range(len(crops_bgr))]
