"""CPU thread configuration, runtime discovery, and optimized model export utilities."""

from __future__ import annotations

import importlib.util
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_TORCH_THREADS_CONFIGURED = False


def detect_cpu_topology() -> dict[str, int]:
    """Detect physical and logical CPU core counts safely."""
    logical = os.cpu_count() or 2
    physical = max(1, logical // 2)
    try:
        import psutil  # type: ignore

        p_cnt = psutil.cpu_count(logical=False)
        l_cnt = psutil.cpu_count(logical=True)
        if p_cnt and p_cnt >= 1:
            physical = int(p_cnt)
        if l_cnt and l_cnt >= 1:
            logical = int(l_cnt)
    except Exception:
        pass
    return {"physical_cores": physical, "logical_processors": logical}


def resolve_optimal_cpu_threads(requested: int | None = None) -> int:
    """
    Choose an appropriate CPU intra-op thread count.

    On dual-core/4-thread CPUs (such as Intel Core i3-7020U), using logical_processors
    or physical_cores avoids OpenMP oversubscription while keeping UI/OS responsive.
    """
    if requested is not None and requested >= 1:
        return int(requested)
    topo = detect_cpu_topology()
    logical = topo["logical_processors"]
    physical = topo["physical_cores"]
    # For small 2-core/4-thread CPUs, cap at logical count (4) or physical (2) depending on runtime;
    # defaulting to logical (up to 4) gives best single-frame PyTorch/OpenVINO throughput unless overridden.
    return max(1, min(logical, max(physical, 4)))


def configure_cpu_threads(num_threads: int | None = None) -> int:
    """Configure PyTorch/OMP/OpenCV CPU threads safely once per process."""
    global _TORCH_THREADS_CONFIGURED
    threads = resolve_optimal_cpu_threads(num_threads)

    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))

    if importlib.util.find_spec("torch") is not None:
        try:
            import torch  # type: ignore

            torch.set_num_threads(threads)
            if not _TORCH_THREADS_CONFIGURED:
                try:
                    torch.set_num_interop_threads(1)
                except RuntimeError:
                    pass
                _TORCH_THREADS_CONFIGURED = True
        except Exception as exc:
            logger.debug("Could not configure PyTorch CPU threads: %s", exc)

    return threads


def get_runtime_capabilities() -> dict[str, bool]:
    """Check installed Python inference runtimes without importing heavy packages."""
    return {
        "torch": importlib.util.find_spec("torch") is not None,
        "torchvision": importlib.util.find_spec("torchvision") is not None,
        "ultralytics": importlib.util.find_spec("ultralytics") is not None,
        "onnx": importlib.util.find_spec("onnx") is not None,
        "onnxruntime": importlib.util.find_spec("onnxruntime") is not None,
        "openvino": importlib.util.find_spec("openvino") is not None,
    }


def resolve_exported_artifact_path(
    weights_path: Path,
    runtime: str,
    imgsz: int,
) -> Path:
    """Return canonical path for exported ONNX or OpenVINO IR artifact beside weights/exports/."""
    exports_dir = weights_path.parent / "exports"
    stem = weights_path.stem
    if runtime == "onnxruntime":
        return exports_dir / f"{stem}_{imgsz}.onnx"
    if runtime == "openvino":
        return exports_dir / f"{stem}_{imgsz}_openvino_model"
    return weights_path


def find_compatible_runtime_artifact(
    weights_path: Path,
    runtime: str,
    imgsz: int,
) -> tuple[str, Path]:
    """
    Resolve the requested runtime ('auto', 'pytorch', 'onnxruntime', 'openvino')
    to an available (resolved_runtime, artifact_path), always falling back to PyTorch.
    """
    req = (runtime or "auto").strip().lower()
    caps = get_runtime_capabilities()

    def _onnx_ready(p: Path) -> bool:
        return caps["onnxruntime"] and p.is_file() and p.stat().st_size > 0

    def _ov_ready(p: Path) -> bool:
        return caps["openvino"] and p.is_dir() and any(p.glob("*.xml")) and any(p.glob("*.bin"))

    if req == "pytorch":
        return "pytorch", weights_path

    if req == "onnxruntime":
        cand = resolve_exported_artifact_path(weights_path, "onnxruntime", imgsz)
        if _onnx_ready(cand):
            return "onnxruntime", cand
        # Also check if weights_path itself is .onnx
        if weights_path.suffix.lower() == ".onnx" and _onnx_ready(weights_path):
            return "onnxruntime", weights_path
        logger.warning(
            "Requested ONNX Runtime artifact %s not ready; falling back to PyTorch.", cand
        )
        return "pytorch", weights_path

    if req == "openvino":
        cand = resolve_exported_artifact_path(weights_path, "openvino", imgsz)
        if _ov_ready(cand):
            return "openvino", cand
        logger.warning(
            "Requested OpenVINO IR artifact %s not ready; falling back to PyTorch.", cand
        )
        return "pytorch", weights_path

    # Auto mode: prefer OpenVINO -> ONNX Runtime -> PyTorch if exported artifacts & runtimes exist
    ov_cand = resolve_exported_artifact_path(weights_path, "openvino", imgsz)
    if _ov_ready(ov_cand):
        return "openvino", ov_cand

    onnx_cand = resolve_exported_artifact_path(weights_path, "onnxruntime", imgsz)
    if _onnx_ready(onnx_cand):
        return "onnxruntime", onnx_cand

    return "pytorch", weights_path


def export_detector_runtime(
    weights_path: Path,
    target_runtime: str,
    imgsz: int,
    overwrite: bool = False,
) -> dict[str, Any]:
    """
    Export an existing Ultralytics .pt detection checkpoint into ONNX or OpenVINO IR
    without modifying or retraining the original checkpoint.
    """
    rt = target_runtime.strip().lower()
    if rt not in {"onnxruntime", "onnx", "openvino"}:
        raise ValueError(f"Unsupported export target runtime: {target_runtime}")
    norm_rt = "onnxruntime" if rt in {"onnxruntime", "onnx"} else "openvino"

    if not weights_path.is_file():
        raise FileNotFoundError(f"Source checkpoint not found: {weights_path}")

    dest_path = resolve_exported_artifact_path(weights_path, norm_rt, imgsz)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if not overwrite:
        if norm_rt == "onnxruntime" and dest_path.is_file() and dest_path.stat().st_size > 0:
            return {"runtime": norm_rt, "imgsz": imgsz, "artifact_path": str(dest_path), "cached": True}
        if norm_rt == "openvino" and dest_path.is_dir() and any(dest_path.glob("*.xml")):
            return {"runtime": norm_rt, "imgsz": imgsz, "artifact_path": str(dest_path), "cached": True}

    import shutil
    import ultralytics  # type: ignore

    # Load model safely without modifying source checkpoint
    loader_cls = getattr(ultralytics, "RTDETR", None) or getattr(ultralytics, "YOLO")
    model = loader_cls(str(weights_path))
    ul_fmt = "onnx" if norm_rt == "onnxruntime" else "openvino"

    exported_str = model.export(
        format=ul_fmt,
        imgsz=int(imgsz),
        dynamic=False,
        simplify=False,
        half=False,
    )
    exported = Path(str(exported_str)).resolve()

    # Move exported output to canonical exports/ path so original models/detection/ stays tidy
    if norm_rt == "onnxruntime":
        if exported != dest_path.resolve():
            if dest_path.exists():
                dest_path.unlink()
            shutil.move(str(exported), str(dest_path))
    else:
        if exported != dest_path.resolve():
            if dest_path.exists():
                shutil.rmtree(dest_path)
            shutil.move(str(exported), str(dest_path))

    return {
        "runtime": norm_rt,
        "imgsz": int(imgsz),
        "artifact_path": str(dest_path),
        "cached": False,
    }
