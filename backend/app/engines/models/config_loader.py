"""Model configuration loader and Pydantic schema validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from backend.app.core.config import settings


EXPECTED_POLE_CLASSES = {"11kv_pole", "33kv_pole", "dtc", "lt_pole"}


class ModelConfigError(ValueError):
    """Raised when configs/models.yaml fails schema or semantic validation."""


class PreprocessingSpec(BaseModel):
    color_space: Literal["RGB", "BGR"] = "RGB"
    normalize: bool = True
    scale: float = 1.0 / 255.0
    mean: list[float] | None = None
    std: list[float] | None = None

    @field_validator("std")
    @classmethod
    def validate_std(cls, value: list[float] | None) -> list[float] | None:
        if value is not None and any(v <= 0 for v in value):
            raise ValueError("Normalization std values must be positive.")
        return value


class CalibrationSpec(BaseModel):
    enabled: bool = False
    temperature: float = Field(default=1.0, gt=0.0)
    class_bias: dict[str, float] = Field(default_factory=dict)


class HierarchySpec(BaseModel):
    strategy: str = "checkpoint_defined"
    expected_classes: list[str] = Field(default_factory=lambda: sorted(EXPECTED_POLE_CLASSES))
    extra: dict[str, Any] = Field(default_factory=dict)


class ModelSpec(BaseModel):
    name: str = Field(min_length=1)
    task: Literal["detection", "classification", "attribute"]
    architecture: str = Field(min_length=1)
    format: Literal["pt", "pth", "torchscript", "onnx", "custom"]
    weights_path: str = Field(min_length=1)
    architecture_module: str | None = None
    required: bool = True
    device: str = "auto"
    batch_size: int = Field(default=1, ge=1)
    input_width: int = Field(gt=0)
    input_height: int = Field(gt=0)
    confidence_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    candidate_collection_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    acceptance_confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    model_version: str = "unconfigured"
    supported_classes: list[str] | None = None
    attribute_name: str | None = None
    supports_top_region: bool = False
    requires_top_region: bool = False
    top_region_ratio: float = Field(default=0.4, gt=0.0, le=1.0)
    class_mapping: dict[int, str]
    class_mapping_verified: bool | None = None
    preprocessing: PreprocessingSpec = Field(default_factory=PreprocessingSpec)
    hierarchy: HierarchySpec | None = None
    calibration: CalibrationSpec | None = None

    @field_validator("class_mapping")
    @classmethod
    def validate_class_mapping(cls, value: dict[int, str]) -> dict[int, str]:
        if not value:
            raise ValueError("class_mapping cannot be empty.")
        cleaned: dict[int, str] = {}
        for k, v in value.items():
            idx = int(k)
            label = str(v).strip()
            if not label:
                raise ValueError(f"Empty class label for index {idx}.")
            cleaned[idx] = label
        if len(set(cleaned.values())) != len(cleaned):
            raise ValueError("class_mapping contains duplicate class labels.")
        return cleaned

    @model_validator(mode="after")
    def validate_task_specific(self) -> "ModelSpec":
        if self.task == "classification":
            labels = set(self.class_mapping.values())
            if not EXPECTED_POLE_CLASSES.issubset(labels):
                missing = sorted(EXPECTED_POLE_CLASSES - labels)
                raise ValueError(
                    f"Classification model '{self.name}' class_mapping missing required classes: {missing}"
                )
        if self.task == "attribute" and not self.attribute_name:
            self.attribute_name = self.name
        return self

    def resolve_weights_path(self, base_dir: Path | None = None) -> Path:
        p = Path(self.weights_path).expanduser()
        if p.is_absolute():
            return p.resolve()
        if base_dir is not None:
            return (base_dir / p).resolve()
        default_models_dir = (settings.project_root / "models").resolve()
        if (
            settings.models_dir.resolve() != default_models_dir
            and p.parts
            and p.parts[0] == "models"
        ):
            return (settings.models_dir / Path(*p.parts[1:])).resolve()
        return (settings.project_root / p).resolve()


class ModelsConfig(BaseModel):
    version: str = "1.0"
    models: dict[str, ModelSpec] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_keys(self) -> "ModelsConfig":
        for key, spec in self.models.items():
            if spec.name != key:
                raise ValueError(
                    f"Model entry key '{key}' does not match spec.name '{spec.name}'."
                )
        return self


def load_models_config(config_path: str | Path | None = None) -> ModelsConfig:
    """Load and validate models.yaml configuration."""
    path = Path(config_path or settings.models_config_path).expanduser().resolve()
    if not path.exists():
        raise ModelConfigError(f"Model configuration file not found: {path}")

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ModelConfigError(f"Invalid YAML in {path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ModelConfigError(f"Model configuration in {path} must be a YAML mapping.")

    try:
        return ModelsConfig.model_validate(raw)
    except Exception as exc:
        raise ModelConfigError(f"Model configuration validation failed: {exc}") from exc
