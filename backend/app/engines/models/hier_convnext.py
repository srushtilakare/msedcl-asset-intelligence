"""Exact hierarchical ConvNeXt-Tiny classifier architecture (B_hier_full) and safe loader."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm

from backend.app.engines.models.base import (
    ClassificationPrediction,
    ModelLoadingError,
    ModelValidationError,
)
from backend.app.engines.models.config_loader import ModelSpec

GROUP_NAMES = ("ht", "dtc", "lt_pole")
VOLTAGE_NAMES = ("11kv_pole", "33kv_pole")


class HierarchicalConvNeXtFull(nn.Module):
    """Hierarchical ConvNeXt-Tiny with 3-way group head (ht/dtc/lt) and 2-way HT voltage head (11kV/33kV)."""

    def __init__(self, dropout: float = 0.2) -> None:
        super().__init__()
        self.features = tvm.convnext_tiny(weights=None).features
        self.norm = nn.LayerNorm(768, eps=1e-6)
        self.group_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(768, len(GROUP_NAMES)))
        self.voltage_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(768, len(VOLTAGE_NAMES)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = self.features(x)
        pooled = feats.mean([-2, -1])
        normed = self.norm(pooled)
        return self.group_head(normed), self.voltage_head(normed)


class HierarchicalConvNeXtRunner:
    """Self-contained inference runner preserving preprocessing, hierarchy, and calibration."""

    def __init__(
        self,
        model: HierarchicalConvNeXtFull,
        spec: ModelSpec,
        device: str,
        metadata: dict[str, Any],
    ) -> None:
        self.model = model
        self.spec = spec
        self.device = device
        self.metadata = metadata

    def _preprocess(self, image_bgr: np.ndarray) -> torch.Tensor:
        if image_bgr is None or image_bgr.size == 0 or image_bgr.ndim != 3:
            raise ModelValidationError("Classification crop must be a non-empty 3-channel BGR image.")

        resized = cv2.resize(
            image_bgr,
            (self.spec.input_width, self.spec.input_height),
            interpolation=cv2.INTER_LINEAR,
        )
        if self.spec.preprocessing.color_space == "RGB":
            resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        arr = resized.astype(np.float32)
        if self.spec.preprocessing.normalize:
            arr = arr * float(self.spec.preprocessing.scale)
            mean = (
                np.asarray(self.spec.preprocessing.mean, dtype=np.float32).reshape(1, 1, 3)
                if self.spec.preprocessing.mean
                else np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
            )
            std = (
                np.asarray(self.spec.preprocessing.std, dtype=np.float32).reshape(1, 1, 3)
                if self.spec.preprocessing.std
                else np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
            )
            arr = (arr - mean) / std

        nchw = np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...], dtype=np.float32)
        return torch.from_numpy(nchw).to(self.device)

    @torch.inference_mode()
    def predict(
        self,
        full_image_bgr: np.ndarray,
        top_region_bgr: np.ndarray | None = None,
    ) -> ClassificationPrediction:
        tensor_in = self._preprocess(full_image_bgr)
        group_logits, voltage_logits = self.model(tensor_in)

        temp = 1.0
        if self.spec.calibration and self.spec.calibration.enabled:
            temp = max(1e-4, float(self.spec.calibration.temperature))

        group_probs = torch.softmax(group_logits / temp, dim=-1)[0].detach().cpu().numpy()
        voltage_probs = torch.softmax(voltage_logits / temp, dim=-1)[0].detach().cpu().numpy()

        p_ht = float(group_probs[0])
        p_dtc = float(group_probs[1])
        p_lt = float(group_probs[2])
        p_11kv_given_ht = float(voltage_probs[0])
        p_33kv_given_ht = float(voltage_probs[1])

        probabilities = {
            "11kv_pole": p_ht * p_11kv_given_ht,
            "33kv_pole": p_ht * p_33kv_given_ht,
            "dtc": p_dtc,
            "lt_pole": p_lt,
        }
        total = sum(probabilities.values())
        if not math.isfinite(total) or total <= 0:
            raise ModelValidationError("Hierarchical classifier produced invalid non-finite probabilities.")
        probabilities = {k: float(v / total) for k, v in probabilities.items()}

        best_label = max(probabilities, key=lambda k: probabilities[k])
        best_conf = probabilities[best_label]

        return ClassificationPrediction(
            predicted_class=best_label,
            confidence=best_conf,
            probabilities=probabilities,
            model_name=self.spec.name,
            model_version=self.spec.model_version,
            used_top_region=False,
            raw_head_outputs={
                "architecture_meta": self.metadata.get("architecture"),
                "probability_mode": self.metadata.get("probability_mode"),
                "epoch": self.metadata.get("epoch"),
                "group_logits": [round(float(x), 5) for x in group_logits[0].detach().cpu().tolist()],
                "voltage_logits": [round(float(x), 5) for x in voltage_logits[0].detach().cpu().tolist()],
                "group_probs": {
                    GROUP_NAMES[i]: round(float(group_probs[i]), 5) for i in range(len(GROUP_NAMES))
                },
                "voltage_probs": {
                    VOLTAGE_NAMES[i]: round(float(voltage_probs[i]), 5) for i in range(len(VOLTAGE_NAMES))
                },
            },
        )


def load_model(weights_path: Path, spec: ModelSpec, device: str) -> HierarchicalConvNeXtRunner:
    """Safely deserialize checkpoint state dict and verify strict compatibility."""
    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict):
        raise ModelLoadingError("Expected dictionary checkpoint for hierarchical pole classifier.")

    ckpt_classes = ckpt.get("classes")
    expected_classes = ["11kv_pole", "33kv_pole", "dtc", "lt_pole"]
    if ckpt_classes is not None and list(ckpt_classes) != expected_classes:
        raise ModelLoadingError(
            f"Checkpoint class list {ckpt_classes} does not match expected {expected_classes}."
        )

    state_dict = ckpt.get("model_state") or ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
    if not isinstance(state_dict, dict):
        raise ModelLoadingError("Checkpoint does not contain a valid state_dict.")

    model = HierarchicalConvNeXtFull()
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    meta = {
        "experiment": ckpt.get("experiment"),
        "epoch": ckpt.get("epoch"),
        "architecture": ckpt.get("architecture"),
        "classes": ckpt_classes,
        "probability_mode": ckpt.get("probability_mode"),
    }
    return HierarchicalConvNeXtRunner(model=model, spec=spec, device=device, metadata=meta)
