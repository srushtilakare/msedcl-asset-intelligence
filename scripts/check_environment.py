"""Lightweight environment preflight check for MSEDCL Asset Intelligence.

Supports execution from any working directory without loading heavy ML weights
or importing heavy ML libraries. Never prints secret environment values.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

StatusLevel = Literal["READY", "WARNING", "MISSING", "NOT_CHECKED"]

CORE_PACKAGES: tuple[tuple[str, str], ...] = (
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("sqlalchemy", "SQLAlchemy"),
    ("alembic", "alembic"),
    ("pydantic", "pydantic"),
    ("pydantic_settings", "pydantic-settings"),
    ("dotenv", "python-dotenv"),
    ("yaml", "PyYAML"),
    ("cv2", "opencv-python-headless"),
    ("numpy", "numpy"),
    ("PIL", "pillow"),
    ("openpyxl", "openpyxl"),
    ("multipart", "python-multipart"),
    ("httpx", "httpx"),
    ("pytest", "pytest"),
)

OPTIONAL_UTIL_PACKAGES: tuple[tuple[str, str], ...] = (
    ("psutil", "psutil"),
)


def _check_dir_writable(path: Path) -> bool:
    if not path.is_dir():
        return False
    try:
        with tempfile.NamedTemporaryFile(dir=path, prefix=".write_check_", delete=True):
            pass
        return True
    except OSError:
        return False


def _detect_gpu_safely() -> dict[str, Any]:
    """Detect NVIDIA GPU presence via `nvidia-smi` without importing torch."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {
            "status": "NOT_CHECKED",
            "detail": "nvidia-smi not found on PATH (CPU-only or NVIDIA drivers not installed).",
            "cuda_driver_detected": False,
        }
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            gpus = [line.strip() for line in proc.stdout.strip().splitlines() if line.strip()]
            return {
                "status": "READY",
                "detail": f"Detected NVIDIA GPU(s): {'; '.join(gpus)}",
                "cuda_driver_detected": True,
                "gpus": gpus,
            }
        return {
            "status": "WARNING",
            "detail": "nvidia-smi present but returned no GPU devices.",
            "cuda_driver_detected": False,
        }
    except Exception as exc:
        return {
            "status": "WARNING",
            "detail": f"nvidia-smi check failed: {exc}",
            "cuda_driver_detected": False,
        }


def run_preflight_checks(strict: bool = False) -> dict[str, Any]:
    """Run all lightweight environment checks without loading AI models."""
    checks: list[dict[str, Any]] = []

    def add(
        name: str,
        status: StatusLevel,
        detail: str,
        required_for_app: bool = True,
        extra: dict[str, Any] | None = None,
    ) -> None:
        checks.append(
            {
                "name": name,
                "status": status,
                "detail": detail,
                "required_for_app": required_for_app,
                **(extra or {}),
            }
        )

    # 1. Python version
    py_ver = sys.version_info
    py_str = f"{py_ver.major}.{py_ver.minor}.{py_ver.micro}"
    if py_ver >= (3, 12):
        add("python_version", "READY", f"Python {py_str} ({platform.system()} {platform.machine()})")
    elif py_ver >= (3, 10):
        add(
            "python_version",
            "WARNING",
            f"Python {py_str} detected; Python 3.12+ is recommended.",
        )
    else:
        add("python_version", "MISSING", f"Python {py_str} is below supported minimum (3.12+).")

    # 2. Required core dependencies (importlib check only)
    missing_core: list[str] = []
    for mod_name, pkg_name in CORE_PACKAGES:
        if importlib.util.find_spec(mod_name) is None:
            missing_core.append(pkg_name)
    if missing_core:
        add(
            "core_dependencies",
            "MISSING",
            f"Missing core packages from requirements.txt: {', '.join(missing_core)}",
        )
        # Cannot safely import backend settings if pydantic_settings is missing
        return {
            "project_root": str(PROJECT_ROOT),
            "cwd": str(Path.cwd()),
            "app_ready": False,
            "inference_ready": False,
            "checks": checks,
        }
    add("core_dependencies", "READY", f"All {len(CORE_PACKAGES)} core packages available.")

    # Optional system utility package
    missing_opt_util = [
        pkg for mod, pkg in OPTIONAL_UTIL_PACKAGES if importlib.util.find_spec(mod) is None
    ]
    if missing_opt_util:
        add(
            "optional_system_utils",
            "WARNING",
            f"Optional packages not installed ({', '.join(missing_opt_util)}); falling back to stdlib.",
            required_for_app=False,
        )
    else:
        add("optional_system_utils", "READY", "psutil available for CPU topology & RAM profiling.", required_for_app=False)

    from backend.app.core.config import settings
    from backend.app.engines.models.registry import ModelRegistry
    from backend.app.engines.models.runtime_utils import (
        detect_cpu_topology,
        get_runtime_capabilities,
    )

    # 3. Project root resolution
    root_ok = settings.project_root.is_dir() and (settings.project_root / "backend" / "app").is_dir()
    add(
        "project_root",
        "READY" if root_ok else "MISSING",
        f"Resolved project root: {settings.project_root} (invoked from CWD: {Path.cwd()})",
    )

    # 4. Environment configuration (no secrets printed)
    env_file = settings.project_root / ".env"
    env_example = settings.project_root / ".env.example"
    if env_file.is_file():
        add(
            "environment_config",
            "READY",
            f".env present; environment={settings.environment}, api={settings.api_host}:{settings.api_port}, device={settings.inference_device}",
        )
    elif env_example.is_file():
        add(
            "environment_config",
            "WARNING",
            ".env not found; using safe defaults from Settings (copy .env.example to .env to customize).",
            required_for_app=False,
        )
    else:
        add("environment_config", "WARNING", "Neither .env nor .env.example found; using built-in defaults.", required_for_app=False)

    # 5 & 6. FFmpeg & FFprobe
    ffmpeg_bin = shutil.which(settings.ffmpeg_path)
    ffprobe_bin = shutil.which(settings.ffprobe_path)
    add(
        "ffmpeg",
        "READY" if ffmpeg_bin else "MISSING",
        f"Found at {ffmpeg_bin}" if ffmpeg_bin else f"Executable '{settings.ffmpeg_path}' not found on PATH.",
        required_for_app=False,
    )
    add(
        "ffprobe",
        "READY" if ffprobe_bin else "MISSING",
        f"Found at {ffprobe_bin}" if ffprobe_bin else f"Executable '{settings.ffprobe_path}' not found on PATH.",
        required_for_app=False,
    )

    # 7 & 8. Required directories & writability
    required_dirs = {
        "raw_data_dir": settings.raw_data_dir,
        "processed_data_dir": settings.processed_data_dir,
        "output_dir": settings.output_dir,
        "models_dir": settings.models_dir,
        "configs_dir": settings.configs_dir,
        "logs_dir": settings.logs_dir,
    }
    missing_dirs = [k for k, p in required_dirs.items() if not p.is_dir()]
    if missing_dirs:
        add(
            "directories_exist",
            "WARNING",
            f"Missing directories (created automatically on app startup): {', '.join(missing_dirs)}",
            required_for_app=False,
        )
    else:
        add("directories_exist", "READY", "All required data, models, configs, and logs directories exist.")

    writable_targets = [p for p in (settings.processed_data_dir, settings.output_dir, settings.logs_dir) if p.is_dir()]
    unwritable = [str(p) for p in writable_targets if not _check_dir_writable(p)]
    if not writable_targets:
        add("storage_writable", "NOT_CHECKED", "Storage directories do not exist yet.", required_for_app=False)
    elif unwritable:
        add("storage_writable", "MISSING", f"Storage directories not writable: {', '.join(unwritable)}")
    else:
        add("storage_writable", "READY", f"Verified writable storage directories ({len(writable_targets)} checked).")

    # 9. Database configuration (read-only inspection if file exists)
    db_path = settings.database_path
    if not db_path.is_file():
        add(
            "database",
            "WARNING",
            f"SQLite file not initialized yet at {db_path}; run alembic upgrade head.",
            required_for_app=False,
        )
    else:
        try:
            conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
            try:
                cur = conn.cursor()
                rev_row = cur.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='alembic_version'"
                ).fetchone()
                rev = None
                if rev_row:
                    ver = cur.execute("SELECT version_num FROM alembic_version LIMIT 1").fetchone()
                    rev = ver[0] if ver else None
                if rev == "0002_cpu_opt_and_annotated_video":
                    add("database", "READY", f"SQLite ready at {db_path} (alembic={rev}).")
                else:
                    add(
                        "database",
                        "WARNING",
                        f"SQLite at {db_path} has alembic_version={rev}; backup DB and run `alembic upgrade head`.",
                        required_for_app=False,
                    )
            finally:
                conn.close()
        except Exception as exc:
            add("database", "WARNING", f"Could not inspect SQLite DB {db_path}: {exc}", required_for_app=False)

    # 10. Optional ML dependencies (importlib.util.find_spec only, zero heavy imports)
    ml_caps = get_runtime_capabilities()
    installed_ml = [k for k, ok in ml_caps.items() if ok]
    missing_req_ml = [k for k in ("torch", "torchvision", "ultralytics") if not ml_caps.get(k)]
    if missing_req_ml:
        add(
            "ml_dependencies",
            "WARNING",
            f"ML runtime packages not installed ({', '.join(missing_req_ml)}); preparation-only & API modes work, ML inference requires requirements-ml.txt.",
            required_for_app=False,
            extra={"ml_runtimes": ml_caps},
        )
    else:
        add(
            "ml_dependencies",
            "READY",
            f"ML runtime packages installed: {', '.join(installed_ml)}",
            required_for_app=False,
            extra={"ml_runtimes": ml_caps},
        )

    # 11. Model config & weights availability (no model loading)
    registry = ModelRegistry(device=settings.inference_device)
    avail = registry.check_availability()
    if not avail.get("config_valid"):
        add(
            "models_config",
            "MISSING",
            f"Invalid configs/models.yaml: {avail.get('config_error')}",
            required_for_app=False,
        )
    else:
        add("models_config", "READY", f"Valid model config at {avail.get('config_path')}.")

    for model_name, info in (avail.get("models") or {}).items():
        is_req = bool(info.get("required"))
        w_exists = bool(info.get("weights_exists"))
        m_status = info.get("status")
        if m_status == "available":
            st: StatusLevel = "READY"
        elif not w_exists:
            st = "MISSING" if is_req else "WARNING"
        elif m_status in {"missing_runtime", "missing_architecture", "invalid_config"}:
            st = "WARNING"
        else:
            st = "WARNING"
        add(
            f"model:{model_name}",
            st,
            f"{info.get('readiness_state')} — {info.get('details')}",
            required_for_app=False,
            extra={"required_for_inference": is_req, "weights_path": info.get("weights_path")},
        )

    # 12. CPU & GPU capability (no torch import)
    topo = detect_cpu_topology()
    add(
        "cpu_topology",
        "READY",
        f"{topo['physical_cores']} physical core(s), {topo['logical_processors']} logical processor(s).",
        required_for_app=False,
        extra=topo,
    )
    gpu_info = _detect_gpu_safely()
    add("gpu_cuda", gpu_info["status"], gpu_info["detail"], required_for_app=False, extra=gpu_info)

    # 13. Frontend tooling check (node / npm / node_modules)
    node_bin = shutil.which("node")
    fe_dir = settings.project_root / "frontend"
    fe_mods = fe_dir / "node_modules"
    if node_bin and fe_mods.is_dir():
        add("frontend_env", "READY", f"Node.js found ({node_bin}) and frontend/node_modules present.", required_for_app=False)
    elif node_bin:
        add("frontend_env", "WARNING", f"Node.js found ({node_bin}), but frontend/node_modules missing (run `npm.cmd ci` in frontend/).", required_for_app=False)
    else:
        add("frontend_env", "WARNING", "Node.js not found on PATH (needed for Next.js UI).", required_for_app=False)

    app_ready = all(
        c["status"] != "MISSING" for c in checks if c.get("required_for_app", True)
    )
    if strict:
        app_ready = app_ready and all(c["status"] == "READY" for c in checks)

    return {
        "project_root": str(settings.project_root),
        "cwd": str(Path.cwd()),
        "app_ready": app_ready,
        "inference_ready": bool(avail.get("inference_ready")),
        "detect_only_ready": bool(avail.get("detect_only_ready")),
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Lightweight environment preflight check for MSEDCL Asset Intelligence"
    )
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return non-zero if any check (including optional models/ML) is not READY.",
    )
    args = parser.parse_args(argv)

    report = run_preflight_checks(strict=args.strict)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("=" * 72)
        print("MSEDCL Asset Intelligence — Environment Preflight Check")
        print("=" * 72)
        print(f"Project Root : {report['project_root']}")
        print(f"Current CWD  : {report['cwd']}")
        print("-" * 72)
        for item in report["checks"]:
            print(f"[{item['status']:11s}] {item['name']:24s} : {item['detail']}")
        print("-" * 72)
        print(f"Basic App Ready : {report['app_ready']}")
        print(f"Detect-Only Ready: {report['detect_only_ready']}")
        print(f"Full Infer Ready : {report['inference_ready']}")
        print("=" * 72)

    return 0 if report["app_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
