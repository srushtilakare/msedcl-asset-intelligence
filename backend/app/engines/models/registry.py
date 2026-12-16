"""Model registry, safe checkpoint inspection, availability checker, device selector, and adapter cache."""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import pickletools
import zipfile
from pathlib import Path
from typing import Any

from backend.app.core.config import settings
from backend.app.engines.models.adapters import (
    GenericAttributeAdapter,
    HierarchicalConvNeXtClassifierAdapter,
    RTDETRDetectorAdapter,
    YOLODetectorAdapter,
)
from backend.app.engines.models.base import (
    BaseAttributeAdapter,
    BaseClassifierAdapter,
    BaseDetectorAdapter,
    BaseModelAdapter,
    ModelAvailability,
    ModelLoadingError,
)
from backend.app.engines.models.config_loader import (
    ModelConfigError,
    ModelsConfig,
    ModelSpec,
    load_models_config,
)

logger = logging.getLogger(__name__)

# Cache static file inspection & SHA-256 by (path, size, mtime_ns)
_INSPECTION_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


def inspect_checkpoint_safely(weights_path: Path, spec: ModelSpec) -> dict[str, Any]:
    """
    Safely inspect a checkpoint archive without arbitrary pickle deserialization.

    Uses ZIP metadata, SHA-256 hashing, and pickle opcode globals/string scanning
    to verify framework, self-containedness, and architecture compatibility.
    """
    stat = weights_path.stat()
    cache_key = (str(weights_path), stat.st_size, stat.st_mtime_ns)
    if cache_key in _INSPECTION_CACHE:
        return _INSPECTION_CACHE[cache_key]

    sha = hashlib.sha256()
    with weights_path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            sha.update(chunk)
    sha256_short = sha.hexdigest()[:16]

    info: dict[str, Any] = {
        "file_size_bytes": stat.st_size,
        "checkpoint_sha256": sha256_short,
        "is_zip_archive": zipfile.is_zipfile(weights_path),
        "framework": "unknown",
        "self_contained": False,
        "requires_architecture_module": spec.format in {"pth", "pt", "custom"},
        "detected_globals": [],
        "inspected_classes": None,
        "inspected_imgsz": None,
        "compatibility_issue": None,
    }

    if spec.format == "onnx":
        info["framework"] = "onnx"
        info["self_contained"] = True
        info["requires_architecture_module"] = False
        _INSPECTION_CACHE[cache_key] = info
        return info

    if spec.format == "torchscript":
        info["framework"] = "torchscript"
        info["self_contained"] = True
        info["requires_architecture_module"] = False
        _INSPECTION_CACHE[cache_key] = info
        return info

    if info["is_zip_archive"]:
        try:
            with zipfile.ZipFile(weights_path) as zf:
                pkl_names = [n for n in zf.namelist() if n.endswith(".pkl")]
                globals_found: set[str] = set()
                has_rtdetr = False
                has_yolo = False
                has_hier = False
                has_metadata_keys = False
                ultralytics_ver = None
                yaml_file = None
                for pn in pkl_names:
                    ops = list(pickletools.genops(zf.read(pn)))
                    for i, (op, arg, _pos) in enumerate(ops):
                        if op.name in {"GLOBAL", "STACK_GLOBAL"}:
                            g_str = str(arg)
                            globals_found.add(g_str)
                            if "RTDETRDetectionModel" in g_str:
                                has_rtdetr = True
                            if "DetectionModel" in g_str or "ClassificationModel" in g_str:
                                has_yolo = True
                        elif isinstance(arg, str):
                            if arg in {"classes", "class_names", "architecture", "epoch", "probability_mode"}:
                                has_metadata_keys = True
                            if "group_head" in arg or "voltage_head" in arg:
                                has_hier = True
                            if arg == "yaml_file" and i + 2 < len(ops) and isinstance(ops[i + 2][1], str):
                                yaml_file = ops[i + 2][1]
                            if arg == "version" and i + 2 < len(ops) and isinstance(ops[i + 2][1], str):
                                if ops[i + 2][1].count(".") >= 1 and ultralytics_ver is None:
                                    ultralytics_ver = ops[i + 2][1]
                            if arg == "imgsz" and i + 2 < len(ops) and isinstance(ops[i + 2][1], int):
                                info["inspected_imgsz"] = ops[i + 2][1]

                info["detected_globals"] = sorted(globals_found)[:25]
                if has_rtdetr:
                    info["framework"] = "ultralytics_rtdetr"
                    info["self_contained"] = True
                    info["requires_architecture_module"] = False
                    info["yaml_file"] = yaml_file
                    info["ultralytics_version"] = ultralytics_ver
                    if spec.architecture.lower() != "rtdetr":
                        info["compatibility_issue"] = (
                            f"Checkpoint contains RTDETRDetectionModel ({yaml_file}), "
                            f"but models.yaml sets architecture='{spec.architecture}' instead of 'rtdetr'."
                        )
                elif has_yolo:
                    info["framework"] = "ultralytics_yolo"
                    info["self_contained"] = True
                    info["requires_architecture_module"] = False
                else:
                    info["framework"] = "pytorch_state_dict"
                    info["self_contained"] = False
                    info["requires_architecture_module"] = True
                    if has_hier:
                        info["detected_head_type"] = "hierarchical_group_voltage"
                    # Inspect lightweight pure-tensor dict metadata with weights_only=True only when metadata keys exist
                    if (
                        has_metadata_keys
                        and importlib.util.find_spec("torch") is not None
                        and all(
                            g.startswith(("collections", "torch")) or g.startswith("__builtin__")
                            for g in globals_found
                        )
                    ):
                        try:
                            import torch  # type: ignore

                            meta = torch.load(str(weights_path), map_location="cpu", weights_only=True)
                            if isinstance(meta, dict):
                                info["inspected_classes"] = meta.get("classes")
                                info["checkpoint_architecture"] = meta.get("architecture")
                                info["checkpoint_epoch"] = meta.get("epoch")
                                info["probability_mode"] = meta.get("probability_mode")
                        except Exception as exc:
                            info["compatibility_issue"] = f"Safe state_dict inspection failed: {exc}"
        except Exception as exc:
            info["compatibility_issue"] = f"Archive inspection failed: {exc}"

    _INSPECTION_CACHE[cache_key] = info
    return info


def resolve_inference_device(preferred: str | None = None) -> str:
    """Resolve 'auto', 'cpu', or 'cuda' safely without requiring torch to be installed."""
    req = (preferred or settings.inference_device or "cpu").strip().lower()
    if req == "cpu":
        return "cpu"
    if req in {"cuda", "auto"} or req.startswith("cuda:"):
        if importlib.util.find_spec("torch") is not None:
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    return "cuda:0" if req in {"cuda", "auto"} else req
            except Exception:
                pass
        if req == "auto":
            return "cpu"
        logger.warning("Requested CUDA device '%s' is unavailable; falling back to 'cpu'.", req)
        return "cpu"
    return req


def _check_runtime_available(spec: ModelSpec) -> tuple[bool, str]:
    if spec.format == "onnx":
        ok = importlib.util.find_spec("onnxruntime") is not None
        return ok, "onnxruntime installed" if ok else "onnxruntime not installed"
    if spec.task == "detection" and spec.format in {"pt", "pth"}:
        ok = importlib.util.find_spec("ultralytics") is not None
        return ok, "ultralytics installed" if ok else "ultralytics not installed"
    ok = importlib.util.find_spec("torch") is not None
    return ok, "torch installed" if ok else "torch not installed"


class ModelRegistry:
    """Central registry managing model specs, availability, loading, and caching."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        device: str | None = None,
        base_dir: Path | None = None,
        detector_runtime: str | None = None,
        detector_imgsz: int | None = None,
    ) -> None:
        self.config_path = Path(config_path or settings.models_config_path).expanduser().resolve()
        self.base_dir = base_dir
        self.requested_device = device or settings.inference_device
        self.resolved_device = resolve_inference_device(self.requested_device)
        self.detector_runtime = detector_runtime or settings.default_detection_runtime
        self.detector_imgsz = detector_imgsz
        self._config: ModelsConfig | None = None
        self._config_error: str | None = None
        self._adapters: dict[str, BaseModelAdapter] = {}
        self._load_errors: dict[str, str] = {}
        self._verified_inference: set[str] = set()
        self._load_config()

    def _load_config(self) -> None:
        try:
            self._config = load_models_config(self.config_path)
            self._config_error = None
        except ModelConfigError as exc:
            self._config = None
            self._config_error = str(exc)
            logger.error("Model config error: %s", exc)

    @property
    def config(self) -> ModelsConfig | None:
        return self._config

    @property
    def config_error(self) -> str | None:
        return self._config_error

    def register_custom_adapter(self, name: str, adapter: BaseModelAdapter) -> None:
        """Register an in-memory adapter instance (intended for isolated unit tests)."""
        self._adapters[name] = adapter

    def mark_inference_verified(self, name: str) -> None:
        """Record that real inference has succeeded for a loaded adapter."""
        self._verified_inference.add(name)

    def check_availability(self) -> dict:
        """Inspect availability and compatibility of all configured models safely."""
        if self._config is None:
            return {
                "config_path": str(self.config_path),
                "config_valid": False,
                "config_error": self._config_error,
                "resolved_device": self.resolved_device,
                "inference_ready": False,
                "detect_only_ready": False,
                "required_missing": ["models_config"],
                "models": {},
            }

        results: dict[str, dict] = {}
        required_missing: list[str] = []

        for name, spec in self._config.models.items():
            weights_path = spec.resolve_weights_path(self.base_dir)
            if name in self._adapters and self._adapters[name].is_loaded:
                fsize = weights_path.stat().st_size if weights_path.is_file() else 0
                adapter_obj = self._adapters[name]
                mapping_ok = bool(getattr(adapter_obj, "mapping_verified", True))
                if spec.task == "attribute" and getattr(spec, "class_mapping_verified", None) is False:
                    mapping_ok = bool(getattr(adapter_obj, "mapping_verified", False))
                r_state = (
                    ("Inference verified" if mapping_ok else "Inference verified (Unverified Mapping)")
                    if name in self._verified_inference
                    else ("Ready" if mapping_ok else "Ready (Unverified Mapping)")
                )
                avail = ModelAvailability(
                    name=name,
                    task=spec.task,
                    required=spec.required,
                    architecture=spec.architecture,
                    format=spec.format,
                    weights_path=str(weights_path),
                    weights_exists=True,
                    runtime_available=True,
                    architecture_ready=True,
                    status="available",
                    model_version=spec.model_version,
                    details=(
                        "Loaded adapter ready in memory."
                        if mapping_ok
                        else "Loaded adapter ready in memory; class-index mapping unverified."
                    ),
                    readiness_state=r_state,
                    file_size_bytes=fsize,
                    mapping_verified=mapping_ok,
                    inspected_metadata={"mapping_verified": mapping_ok},
                )
                results[name] = avail.to_dict()
                continue

            weights_exists = weights_path.is_file() and weights_path.stat().st_size > 0
            runtime_ok, runtime_msg = _check_runtime_available(spec)
            inspected: dict[str, Any] = {}
            arch_ready = True
            arch_msg = "Architecture self-contained or configured."

            if weights_exists:
                inspected = inspect_checkpoint_safely(weights_path, spec)
                if spec.task in {"classification", "attribute"} and spec.format in {"pth", "pt", "custom"}:
                    if not spec.architecture_module:
                        arch_ready = False
                        arch_msg = "Missing 'architecture_module' for PyTorch state_dict reconstruction."
                    else:
                        arch_ready = importlib.util.find_spec(spec.architecture_module) is not None
                        if not arch_ready:
                            arch_msg = f"Configured architecture_module '{spec.architecture_module}' not importable."
            else:
                if spec.task in {"classification", "attribute"} and spec.format in {"pth", "pt", "custom"}:
                    if not spec.architecture_module:
                        arch_ready = False
                        arch_msg = "Missing 'architecture_module' for .pth state_dict reconstruction."

            if not weights_exists:
                status = "missing_weights"
                readiness_state = "Missing"
                mapping_verified = False
                details = f"Weights file missing or empty at {weights_path}."
            elif inspected.get("compatibility_issue"):
                status = "invalid_config"
                readiness_state = "Configuration incomplete"
                mapping_verified = False
                details = str(inspected["compatibility_issue"])
            elif not arch_ready:
                status = "missing_architecture"
                readiness_state = "Architecture required"
                mapping_verified = False
                details = arch_msg
            elif not runtime_ok:
                status = "missing_runtime"
                readiness_state = "Dependency missing"
                mapping_verified = False
                details = runtime_msg
            elif name in self._load_errors:
                status = "load_error"
                readiness_state = "Load failed"
                mapping_verified = False
                details = self._load_errors[name]
            else:
                status = "available"
                mapping_verified = True
                if spec.task == "attribute":
                    ckpt_classes = inspected.get("inspected_classes")
                    if isinstance(ckpt_classes, (list, tuple)):
                        expected = [spec.class_mapping[i] for i in sorted(spec.class_mapping)]
                        mapping_verified = [str(c).strip().lower() for c in ckpt_classes] == [
                            str(e).strip().lower() for e in expected
                        ]
                    elif getattr(spec, "class_mapping_verified", None) is not None:
                        mapping_verified = bool(spec.class_mapping_verified)
                    inspected["mapping_verified"] = mapping_verified
                if name in self._verified_inference:
                    readiness_state = (
                        "Inference verified"
                        if mapping_verified
                        else "Inference verified (Unverified Mapping)"
                    )
                else:
                    readiness_state = "Ready" if mapping_verified else "Ready (Unverified Mapping)"
                details = (
                    f"Verified checkpoint & runtime ({runtime_msg})."
                    if mapping_verified
                    else f"Checkpoint & runtime ready ({runtime_msg}); class-index mapping unverified against checkpoint metadata."
                )

            if spec.required and status != "available":
                required_missing.append(name)

            avail = ModelAvailability(
                name=name,
                task=spec.task,
                required=spec.required,
                architecture=spec.architecture,
                format=spec.format,
                weights_path=str(weights_path),
                weights_exists=weights_exists,
                runtime_available=runtime_ok,
                architecture_ready=arch_ready,
                status=status,
                model_version=spec.model_version,
                details=details,
                readiness_state=readiness_state,
                file_size_bytes=inspected.get("file_size_bytes", 0),
                checkpoint_sha256=inspected.get("checkpoint_sha256"),
                mapping_verified=mapping_verified,
                inspected_metadata=inspected,
            )
            results[name] = avail.to_dict()

        detect_ready = results.get("pole_detector", {}).get("status") == "available"
        return {
            "config_path": str(self.config_path),
            "config_valid": True,
            "config_error": None,
            "resolved_device": self.resolved_device,
            "inference_ready": len(required_missing) == 0,
            "detect_only_ready": detect_ready,
            "required_missing": required_missing,
            "models": results,
        }

    def is_inference_ready(self) -> bool:
        return bool(self.check_availability()["inference_ready"])

    def _build_adapter(self, spec: ModelSpec) -> BaseModelAdapter:
        dev = self.resolved_device if spec.device == "auto" else resolve_inference_device(spec.device)
        if spec.task == "detection":
            if spec.architecture.lower() == "rtdetr":
                return RTDETRDetectorAdapter(
                    spec,
                    resolved_device=dev,
                    base_dir=self.base_dir,
                    runtime_preference=self.detector_runtime,
                    imgsz_override=self.detector_imgsz,
                )
            return YOLODetectorAdapter(
                spec,
                resolved_device=dev,
                base_dir=self.base_dir,
                runtime_preference=self.detector_runtime,
                imgsz_override=self.detector_imgsz,
            )
        if spec.task == "classification":
            return HierarchicalConvNeXtClassifierAdapter(spec, resolved_device=dev, base_dir=self.base_dir)
        return GenericAttributeAdapter(spec, resolved_device=dev, base_dir=self.base_dir)

    def get_model(self, name: str, auto_load: bool = True) -> BaseModelAdapter:
        if name in self._adapters:
            adapter = self._adapters[name]
            if auto_load and not adapter.is_loaded:
                adapter.load()
            return adapter

        if self._config is None or name not in self._config.models:
            raise ModelLoadingError(f"Model '{name}' is not configured in {self.config_path}.")

        spec = self._config.models[name]
        adapter = self._build_adapter(spec)
        if auto_load:
            try:
                adapter.load()
                self._load_errors.pop(name, None)
            except Exception as exc:
                self._load_errors[name] = str(exc)
                raise
        self._adapters[name] = adapter
        return adapter

    def get_detector(self, name: str = "pole_detector") -> BaseDetectorAdapter:
        adapter = self.get_model(name, auto_load=True)
        if not isinstance(adapter, BaseDetectorAdapter):
            raise ModelLoadingError(f"Model '{name}' is not a detection adapter.")
        return adapter

    def get_classifier(self, name: str = "pole_classifier") -> BaseClassifierAdapter:
        adapter = self.get_model(name, auto_load=True)
        if not isinstance(adapter, BaseClassifierAdapter):
            raise ModelLoadingError(f"Model '{name}' is not a classification adapter.")
        return adapter

    def get_optional_attribute_adapters(self) -> list[BaseAttributeAdapter]:
        """Return loaded optional attribute adapters; unavailable ones are logged and skipped cleanly."""
        if self._config is None:
            return []
        loaded: list[BaseAttributeAdapter] = []
        for name, spec in self._config.models.items():
            if spec.task != "attribute":
                continue
            try:
                adapter = self.get_model(name, auto_load=True)
                if isinstance(adapter, BaseAttributeAdapter):
                    loaded.append(adapter)
            except Exception as exc:
                logger.info("Optional attribute model '%s' unavailable: %s", name, exc)
        return loaded
