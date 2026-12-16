"""Base interfaces, exceptions, and result types for model adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from backend.app.engines.models.config_loader import ModelSpec


class ModelLoadingError(RuntimeError):
    """Raised when a model checkpoint or architecture fails to load."""


class ModelRuntimeUnavailableError(RuntimeError):
    """Raised when the required ML runtime package (e.g. torch, ultralytics, onnxruntime) is missing."""


class ModelValidationError(ValueError):
    """Raised when model inputs or outputs fail contract validation."""


@dataclass
class ModelAvailability:
    name: str
    task: str
    required: bool
    architecture: str
    format: str
    weights_path: str
    weights_exists: bool
    runtime_available: bool
    architecture_ready: bool
    status: str  # available | missing_weights | missing_runtime | missing_architecture | invalid_config | load_error
    model_version: str
    details: str
    readiness_state: str = "Missing"  # Missing | Inspection required | Dependency missing | Architecture required | Configuration incomplete | Ready | Load failed | Inference verified
    file_size_bytes: int = 0
    checkpoint_sha256: str | None = None
    mapping_verified: bool = True
    inspected_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RawDetection:
    bounding_box: list[float]  # [x1, y1, x2, y2] in input image pixel coordinates
    confidence: float
    class_id: int
    class_name: str


@dataclass
class ClassificationPrediction:
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    model_name: str
    model_version: str
    used_top_region: bool = False
    raw_head_outputs: dict[str, Any] = field(default_factory=dict)


@dataclass
class AttributePredictionResult:
    attribute_name: str
    predicted_value: str | None
    confidence: float | None
    model_name: str
    model_version: str
    availability_status: str  # available | unavailable | failed | uncertain
    details: str | None = None
    mapping_verified: bool = True


class BaseModelAdapter(ABC):
    """Common interface for all model inference adapters."""

    def __init__(self, spec: ModelSpec, resolved_device: str = "cpu") -> None:
        self.spec = spec
        self.resolved_device = resolved_device
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @abstractmethod
    def load(self) -> None:
        """Load weights and prepare model for inference."""

    def unload(self) -> None:
        """Release model resources."""
        self._loaded = False


class BaseDetectorAdapter(BaseModelAdapter):
    """Interface for electrical pole detection adapters."""

    @abstractmethod
    def detect(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
        imgsz: int | None = None,
    ) -> list[RawDetection]:
        """Run pole detection on a BGR numpy image."""


class BaseClassifierAdapter(BaseModelAdapter):
    """Interface for hierarchical electrical pole classification adapters."""

    @abstractmethod
    def classify(
        self,
        full_image_bgr: np.ndarray,
        top_region_bgr: np.ndarray | None = None,
    ) -> ClassificationPrediction:
        """Run classification on a cropped pole image (and optional top-region crop)."""


class BaseAttributeAdapter(BaseModelAdapter):
    """Interface for optional pole/transformer attribute prediction adapters."""

    @abstractmethod
    def predict_attribute(
        self,
        crop_bgr: np.ndarray,
    ) -> AttributePredictionResult:
        """Predict an optional infrastructure attribute from a crop."""

    def predict_attribute_batch(
        self,
        crops_bgr: list[np.ndarray],
    ) -> list[AttributePredictionResult]:
        """Predict an optional infrastructure attribute across a batch of crops."""
        return [self.predict_attribute(crop) for crop in crops_bgr]
