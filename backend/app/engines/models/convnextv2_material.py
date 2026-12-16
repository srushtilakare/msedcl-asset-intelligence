"""ConvNeXt V2 Large architecture and safe loader for optional RSJ/PSC pole material classification."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.app.engines.models.base import ModelLoadingError
from backend.app.engines.models.config_loader import ModelSpec

logger = logging.getLogger(__name__)


class LayerNorm2d(nn.Module):
    """Channels-first LayerNorm over (N, C, H, W) matching timm ConvNeXtV2 state_dict keys."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_perm = x.permute(0, 2, 3, 1)
        x_norm = F.layer_norm(x_perm, (x_perm.shape[-1],), self.weight, self.bias, self.eps)
        return x_norm.permute(0, 3, 1, 2)


class GRN(nn.Module):
    """Global Response Normalization layer matching timm ConvNeXtV2 parameter layout."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input x is channels-last (N, H, W, C)
        gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * (x * nx) + self.bias + x


class ConvNeXtV2MLP(nn.Module):
    """Inverted bottleneck MLP with GELU and GRN."""

    def __init__(self, dim: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.grn = GRN(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.fc2(x)
        return x


class ConvNeXtV2Block(nn.Module):
    """Single ConvNeXt V2 residual block matching timm state_dict keys."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.conv_dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = ConvNeXtV2MLP(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv_dw(x)
        x = x.permute(0, 2, 3, 1)  # (N, H, W, C)
        x = self.norm(x)
        x = self.mlp(x)
        x = x.permute(0, 3, 1, 2)  # (N, C, H, W)
        return residual + x


class ConvNeXtV2Stage(nn.Module):
    """ConvNeXt V2 stage with optional spatial downsampling and repeated blocks."""

    def __init__(self, in_chs: int, out_chs: int, depth: int, downsample: bool) -> None:
        super().__init__()
        if downsample:
            self.downsample: nn.Module = nn.Sequential(
                LayerNorm2d(in_chs, eps=1e-6),
                nn.Conv2d(in_chs, out_chs, kernel_size=2, stride=2),
            )
        else:
            self.downsample = nn.Identity()
        self.blocks = nn.Sequential(*[ConvNeXtV2Block(out_chs) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.downsample(x)
        return self.blocks(x)


class ConvNeXtV2Head(nn.Module):
    """Global average pooling + LayerNorm + linear classification head."""

    def __init__(self, in_features: int, num_classes: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_features, eps=1e-6)
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.mean(dim=[-2, -1])
        x = self.norm(x)
        return self.fc(x)


class ConvNeXtV2Large(nn.Module):
    """Pure-PyTorch ConvNeXt V2 Large (depths=[3,3,27,3], dims=[192,384,768,1536])."""

    def __init__(
        self,
        num_classes: int = 2,
        depths: tuple[int, ...] = (3, 3, 27, 3),
        dims: tuple[int, ...] = (192, 384, 768, 1536),
    ) -> None:
        super().__init__()
        if len(depths) != len(dims) or not dims:
            raise ValueError("depths and dims must be non-empty sequences of equal length")

        self.stem = nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=4, stride=4),
            LayerNorm2d(dims[0], eps=1e-6),
        )
        stages = []
        prev_dim = dims[0]
        for idx, (dim, depth) in enumerate(zip(dims, depths)):
            stages.append(
                ConvNeXtV2Stage(
                    in_chs=prev_dim,
                    out_chs=dim,
                    depth=depth,
                    downsample=(idx > 0),
                )
            )
            prev_dim = dim
        self.stages = nn.Sequential(*stages)
        self.head = ConvNeXtV2Head(dims[-1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        return self.head(x)


def build_model(spec: ModelSpec) -> nn.Module:
    """Build ConvNeXt V2 Large matching the configured class_mapping output dimension."""
    num_classes = max(2, len(spec.class_mapping))
    return ConvNeXtV2Large(num_classes=num_classes)


def inspect_material_checkpoint_metadata(ckpt: Any, spec: ModelSpec) -> dict[str, Any]:
    """Inspect whether checkpoint carries class-mapping metadata matching spec.class_mapping."""
    if isinstance(ckpt, dict) and any(k in ckpt for k in ("model_state", "model_state_dict", "state_dict")):
        ckpt_classes = ckpt.get("classes") or ckpt.get("class_names")
        if isinstance(ckpt_classes, (list, tuple)):
            expected = [spec.class_mapping[i] for i in sorted(spec.class_mapping)]
            matches = [str(c).strip().lower() for c in ckpt_classes] == [
                str(e).strip().lower() for e in expected
            ]
            return {
                "has_embedded_classes": True,
                "embedded_classes": list(ckpt_classes),
                "mapping_verified": matches,
            }
    return {
        "has_embedded_classes": False,
        "embedded_classes": None,
        "mapping_verified": bool(getattr(spec, "class_mapping_verified", False)),
    }


def load_model(weights_path: Path, spec: ModelSpec, device: str) -> tuple[nn.Module, dict[str, Any]]:
    """Safely load ConvNeXt V2 Large state_dict with strict=True and inspect mapping verification."""
    try:
        ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ModelLoadingError(f"Failed safe weights_only load for '{weights_path}': {exc}") from exc

    meta = inspect_material_checkpoint_metadata(ckpt, spec)
    if isinstance(ckpt, dict) and any(k in ckpt for k in ("model_state", "model_state_dict", "state_dict")):
        state_dict = ckpt.get("model_state") or ckpt.get("model_state_dict") or ckpt.get("state_dict")
    else:
        state_dict = ckpt

    if not isinstance(state_dict, dict):
        raise ModelLoadingError("Pole material checkpoint does not contain a valid state_dict.")

    # Strip optional 'module.' prefix from DDP checkpoints if present
    cleaned_sd = {
        (k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()
    }

    model = build_model(spec)
    try:
        model.load_state_dict(cleaned_sd, strict=True)
    except Exception as exc:
        raise ModelLoadingError(
            f"ConvNeXt V2 Large state_dict mismatch for '{weights_path}': {exc}"
        ) from exc

    model.to(device)
    model.eval()
    return model, meta
