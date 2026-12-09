"""Dedicated image folder scanner for Geotagged Pole Image Processing mode.

Validates file readability, image format support (JPG/JPEG/PNG/TIFF + Pillow-supported
extensions), decoded pixel dimensions, corrupted/empty files, exact binary hashes, decoded
content hashes, duplicate filenames, and embedded EXIF/XMP GPS availability.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from backend.app.engines.input.image_metadata import extract_image_metadata

CORE_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
IGNORED_NON_IMAGE_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".mts", ".ts", ".srt", ".json", ".txt", ".db", ".xlsx"}


def supported_image_extensions() -> set[str]:
    """Return core formats plus any additional image formats actually decoded by Pillow."""
    exts = set(CORE_IMAGE_EXTENSIONS)
    for ext, fmt in Image.registered_extensions().items():
        low = ext.lower()
        if fmt in Image.OPEN and low not in IGNORED_NON_IMAGE_EXTENSIONS:
            exts.add(low)
    return exts


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _decoded_content_sha256(path: Path) -> str:
    with Image.open(path) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        h = hashlib.sha256()
        h.update(f"{rgb.width}x{rgb.height}|".encode("utf-8"))
        h.update(rgb.tobytes())
        return h.hexdigest()


def scan_image_folder(
    folder_path: str | Path,
    *,
    recursive: bool = True,
    image_processing_mode: str = "individual_pole_images",
    gps_conflict_threshold_meters: float = 5.0,
) -> dict[str, Any]:
    """
    Scan a directory of pole images without modifying any input files.

    Produces a comprehensive validation manifest suitable for UI display, DB persistence,
    and `image_input_validation_report.json`.
    """
    folder = Path(folder_path).expanduser().resolve()
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Invalid directory: {folder}")

    allowed_exts = supported_image_extensions()
    iterator = sorted(folder.rglob("*")) if recursive else sorted(folder.iterdir())

    valid_images: list[dict[str, Any]] = []
    invalid_images: list[dict[str, Any]] = []
    ignored_files: list[str] = []
    empty_files: list[str] = []
    unreadable_files: list[str] = []
    corrupted_files: list[str] = []

    by_filename: dict[str, list[str]] = {}
    by_file_hash: dict[str, list[str]] = {}
    by_decoded_hash: dict[str, list[str]] = {}

    total_candidates = 0

    for fpath in iterator:
        if not fpath.is_file():
            continue

        ext = fpath.suffix.lower()
        if ext in IGNORED_NON_IMAGE_EXTENSIONS or ext not in allowed_exts:
            ignored_files.append(str(fpath))
            continue

        total_candidates += 1
        rel_dir = fpath.parent.relative_to(folder).as_posix()

        try:
            fsize = fpath.stat().st_size
        except OSError as exc:
            unreadable_files.append(str(fpath))
            invalid_images.append(
                {
                    "filename": fpath.name,
                    "file_path": str(fpath),
                    "relative_directory": rel_dir,
                    "status": "unreadable",
                    "reason": str(exc),
                }
            )
            continue

        if fsize == 0:
            empty_files.append(str(fpath))
            invalid_images.append(
                {
                    "filename": fpath.name,
                    "file_path": str(fpath),
                    "relative_directory": rel_dir,
                    "status": "empty_file",
                    "reason": "Zero-byte file.",
                }
            )
            continue

        # Verify readability and decode integrity cleanly using Pillow
        try:
            with fpath.open("rb") as fh:
                fh.read(1)
        except OSError as exc:
            unreadable_files.append(str(fpath))
            invalid_images.append(
                {
                    "filename": fpath.name,
                    "file_path": str(fpath),
                    "relative_directory": rel_dir,
                    "status": "unreadable",
                    "reason": str(exc),
                }
            )
            continue

        try:
            with Image.open(fpath) as verify_img:
                verify_img.verify()
            file_hash = _file_sha256(fpath)
            decoded_hash = _decoded_content_sha256(fpath)
            meta = extract_image_metadata(
                fpath,
                conflict_threshold_meters=gps_conflict_threshold_meters,
            )
        except Exception as exc:
            corrupted_files.append(str(fpath))
            invalid_images.append(
                {
                    "filename": fpath.name,
                    "file_path": str(fpath),
                    "relative_directory": rel_dir,
                    "status": "corrupted",
                    "reason": f"Image verification/decoding failed: {exc}",
                }
            )
            continue

        if not meta.get("width") or not meta.get("height") or int(meta["width"]) <= 0 or int(meta["height"]) <= 0:
            corrupted_files.append(str(fpath))
            invalid_images.append(
                {
                    "filename": fpath.name,
                    "file_path": str(fpath),
                    "relative_directory": rel_dir,
                    "status": "invalid_dimensions",
                    "reason": "Decoded image has zero/invalid dimensions.",
                }
            )
            continue

        by_filename.setdefault(fpath.name.casefold(), []).append(str(fpath))
        by_file_hash.setdefault(file_hash, []).append(str(fpath))
        by_decoded_hash.setdefault(decoded_hash, []).append(str(fpath))

        valid_images.append(
            {
                "image_index": len(valid_images) + 1,
                "filename": fpath.name,
                "file_path": str(fpath),
                "relative_directory": rel_dir,
                "relative_file_path": fpath.relative_to(folder).as_posix(),
                "file_size_bytes": int(fsize),
                "file_sha256": file_hash,
                "decoded_sha256": decoded_hash,
                "image_format": meta.get("image_format") or ext.lstrip(".").upper(),
                "width": meta["width"],
                "height": meta["height"],
                "exif_orientation": meta["exif_orientation"],
                "camera_make": meta.get("camera_make"),
                "camera_model": meta.get("camera_model"),
                "capture_timestamp": meta.get("capture_timestamp"),
                "exif_datetime_original": meta.get("exif_datetime_original"),
                "dji_sequence_number": meta.get("dji_sequence_number"),
                "timestamp_source": meta.get("timestamp_source"),
                "timestamp_conflict": meta.get("timestamp_conflict"),
                "has_dji_metadata": meta.get("has_dji_metadata"),
                "has_valid_gps": meta["has_valid_gps"],
                "latitude": meta["latitude"],
                "longitude": meta["longitude"],
                "coordinate_source": meta["coordinate_source"],
                "coordinate_status": meta["coordinate_status"],
                "gps_conflict": meta["gps_conflict"],
                "conflict_distance_meters": meta.get("conflict_distance_meters"),
                "gps_candidates": meta["gps_candidates"],
                "extraction_methods": meta["extraction_methods"],
                "telemetry": meta["telemetry"],
                "review_required": meta["review_required"],
                "review_reasons": meta["review_reasons"],
                "validation_status": "valid",
                "metadata": meta,
            }
        )

    dup_filename_groups = [
        {"filename_key": k, "paths": paths}
        for k, paths in by_filename.items()
        if len(paths) > 1
    ]
    exact_file_dup_groups = [
        {"file_sha256": h, "paths": paths}
        for h, paths in by_file_hash.items()
        if len(paths) > 1
    ]
    decoded_dup_groups = [
        {"decoded_sha256": h, "paths": paths}
        for h, paths in by_decoded_hash.items()
        if len(paths) > 1
    ]

    exact_dup_paths = {p for g in exact_file_dup_groups for p in g["paths"][1:]}
    decoded_dup_paths = {p for g in decoded_dup_groups for p in g["paths"][1:]}
    dup_fn_paths = {p for g in dup_filename_groups for p in g["paths"]}

    for rec in valid_images:
        fp = rec["file_path"]
        rec["is_exact_file_duplicate"] = fp in exact_dup_paths
        rec["is_decoded_content_duplicate"] = fp in decoded_dup_paths
        rec["has_duplicate_filename"] = fp in dup_fn_paths

    with_gps = sum(1 for r in valid_images if r["has_valid_gps"])
    without_gps = len(valid_images) - with_gps
    conflicting_cnt = sum(1 for r in valid_images if r["gps_conflict"])
    with_dji = sum(1 for r in valid_images if r.get("has_dji_metadata"))
    top_view_pitch_cnt = sum(
        1
        for r in valid_images
        if (r.get("telemetry") or {}).get("gimbal_pitch_degree") is not None
        and -90.5 <= float((r.get("telemetry") or {})["gimbal_pitch_degree"]) <= -85.0
    )

    status = "ready" if valid_images else "blocked"
    return {
        "input_type": "geotagged_images",
        "image_processing_mode": image_processing_mode or "individual_pole_images",
        "recursive_scan": bool(recursive),
        "folder_path": str(folder),
        "status": status,
        "summary": {
            "total_images_found": total_candidates,
            "valid_images": len(valid_images),
            "invalid_images": len(invalid_images),
            "images_with_gps": with_gps,
            "images_without_gps": without_gps,
            "images_with_dji_metadata": with_dji,
            "top_view_pitch_candidates": top_view_pitch_cnt,
            "conflicting_metadata": conflicting_cnt,
            "exact_duplicates": len(exact_dup_paths),
            "decoded_content_duplicates": len(decoded_dup_paths),
            "duplicate_filenames": len(dup_filename_groups),
            "possible_duplicate_groups": len(exact_file_dup_groups) + len(
                [g for g in decoded_dup_groups if g["paths"] not in [e["paths"] for e in exact_file_dup_groups]]
            ),
            "empty_files": len(empty_files),
            "unreadable_files": len(unreadable_files),
            "corrupted_files": len(corrupted_files),
            "ignored_non_image_files": len(ignored_files),
        },
        "images": valid_images,
        "invalid_images": invalid_images,
        "duplicate_filename_groups": dup_filename_groups,
        "exact_file_duplicate_groups": exact_file_dup_groups,
        "decoded_content_duplicate_groups": decoded_dup_groups,
        "empty_files": empty_files,
        "unreadable_files": unreadable_files,
        "corrupted_files": corrupted_files,
        "ignored_files": ignored_files,
    }


def save_image_input_validation_report(report: dict[str, Any], output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Strip heavy raw_metadata dict when writing top-level manifest to keep JSON fast & clean
    serializable = dict(report)
    compact_imgs = []
    for item in report.get("images") or []:
        c = {k: v for k, v in item.items() if k != "metadata"}
        compact_imgs.append(c)
    serializable["images"] = compact_imgs
    out.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
