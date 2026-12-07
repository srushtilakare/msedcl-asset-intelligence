"""Unit tests for EXIF/XMP metadata extraction, image scanning, orientation, and duplicate checks."""

from __future__ import annotations

import hashlib
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image

from backend.app.engines.input.image_deduplicator import analyze_image_duplicates
from backend.app.engines.input.image_metadata import (
    dms_to_decimal,
    extract_image_metadata,
    load_orientation_corrected_bgr,
)
from backend.app.engines.input.image_scanner import scan_image_folder


def _make_exif_bytes(
    *,
    lat_dms: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None = None,
    lat_ref: str | None = None,
    lon_dms: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None = None,
    lon_ref: str | None = None,
    orientation: int | None = None,
    dt_orig: str | None = "2026:12:07 11:30:00",
    make: str = "DJI",
    model: str = "FC3582",
) -> bytes:
    exif = Image.Exif()
    if make:
        exif[271] = make
    if model:
        exif[272] = model
    if orientation is not None:
        exif[274] = orientation
    if dt_orig:
        exif[306] = dt_orig
        exif.get_ifd(ExifTags.IFD.Exif)[36867] = dt_orig

    gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
    if lat_ref is not None:
        gps_ifd[1] = lat_ref
    if lat_dms is not None:
        gps_ifd[2] = tuple(Fraction(n, d) for n, d in lat_dms)
    if lon_ref is not None:
        gps_ifd[3] = lon_ref
    if lon_dms is not None:
        gps_ifd[4] = tuple(Fraction(n, d) for n, d in lon_dms)
    return exif.tobytes()


def _save_jpeg(
    path: Path,
    arr_rgb: np.ndarray,
    *,
    exif_bytes: bytes | None = None,
    xmp_xml: str | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(arr_rgb.astype(np.uint8), mode="RGB")
    save_kwargs: dict = {"format": "JPEG", "quality": 95}
    if exif_bytes:
        save_kwargs["exif"] = exif_bytes
    if xmp_xml:
        save_kwargs["xmp"] = xmp_xml.encode("utf-8")
    img.save(path, **save_kwargs)


def test_exif_dms_conversion_hemispheres_and_metadata_variants(tmp_path: Path):
    # Direct DMS conversion across N, S, E, W and invalid bounds
    assert dms_to_decimal(((19, 1), (50, 1), (1397, 100)), "N") == round(19 + 50 / 60 + 13.97 / 3600, 8)
    assert dms_to_decimal(((33, 1), (52, 1), (0, 1)), "S") < 0
    assert dms_to_decimal(((75, 1), (52, 1), (0, 1)), "E", is_longitude=True) > 0
    assert dms_to_decimal(((122, 1), (25, 1), (940, 100)), "W", is_longitude=True) < 0
    assert dms_to_decimal(((95, 1), (0, 1), (0, 1)), "N") is None  # Invalid latitude > 90
    assert dms_to_decimal(((185, 1), (0, 1), (0, 1)), "E", is_longitude=True) is None  # Invalid lon > 180

    arr = np.full((120, 80, 3), 140, dtype=np.uint8)
    # Southern + Western hemisphere EXIF GPS + Orientation=6 (90 CW)
    sw_path = tmp_path / "sw_oriented.jpg"
    exif_sw = _make_exif_bytes(
        lat_dms=((33, 1), (51, 1), (5400, 100)),
        lat_ref="S",
        lon_dms=((70, 1), (40, 1), (3600, 100)),
        lon_ref="W",
        orientation=6,
    )
    _save_jpeg(sw_path, arr, exif_bytes=exif_sw)
    before_sha = hashlib.sha256(sw_path.read_bytes()).hexdigest()

    meta_sw = extract_image_metadata(sw_path)
    assert meta_sw["has_valid_gps"] is True
    assert meta_sw["latitude"] < 0 and meta_sw["longitude"] < 0
    assert meta_sw["exif_orientation"] == 6
    assert meta_sw["capture_timestamp"] == "2026-12-07T11:30:00"

    # EXIF orientation swaps dimensions to upright 120w x 80h for inference WITHOUT altering source file
    upright_bgr, ori = load_orientation_corrected_bgr(sw_path)
    assert ori == 6
    assert upright_bgr.shape[:2] == (80, 120)
    assert hashlib.sha256(sw_path.read_bytes()).hexdigest() == before_sha

    # DJI XMP only (with GpsLongtitude typo) + drone altitude preserved strictly in telemetry
    xmp_str = (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/" '
        'drone-dji:GpsLatitude="+19.83951000" '
        'drone-dji:GpsLongtitude="+75.87607000" '
        'drone-dji:RelativeAltitude="+28.4" '
        'drone-dji:AbsoluteAltitude="+512.1" '
        'drone-dji:GimbalPitchDegree="-35.2" '
        'drone-dji:FlightYawDegree="110.5"/>'
        "</rdf:RDF></x:xmpmeta>"
    )
    xmp_path = tmp_path / "dji_xmp_only.jpg"
    _save_jpeg(xmp_path, arr, exif_bytes=_make_exif_bytes(), xmp_xml=xmp_str)
    meta_xmp = extract_image_metadata(xmp_path)
    assert meta_xmp["has_valid_gps"] is True
    assert meta_xmp["latitude"] == 19.83951
    assert meta_xmp["longitude"] == 75.87607
    assert meta_xmp["coordinate_source"] == "dji_xmp_gps"
    assert meta_xmp["telemetry"]["relative_altitude"] == 28.4
    assert meta_xmp["telemetry"]["gimbal_pitch_degree"] == -35.2

    # Conflicting EXIF vs XMP GPS (>5m apart)
    conflict_path = tmp_path / "conflict.jpg"
    exif_c = _make_exif_bytes(
        lat_dms=((19, 1), (50, 1), (0, 1)),
        lat_ref="N",
        lon_dms=((75, 1), (52, 1), (0, 1)),
        lon_ref="E",
    )
    _save_jpeg(conflict_path, arr, exif_bytes=exif_c, xmp_xml=xmp_str)
    meta_c = extract_image_metadata(conflict_path, conflict_threshold_meters=5.0)
    assert meta_c["gps_conflict"] is True
    assert meta_c["coordinate_source"] == "exif_xmp_conflict"
    assert meta_c["coordinate_status"] == "requires_review"
    assert len(meta_c["gps_candidates"]) == 2

    # Missing GPS & invalid GPS
    missing_path = tmp_path / "no_gps.png"
    Image.fromarray(arr).save(missing_path)
    meta_m = extract_image_metadata(missing_path)
    assert meta_m["has_valid_gps"] is False
    assert meta_m["coordinate_status"] == "unavailable"

    invalid_path = tmp_path / "bad_gps.jpg"
    exif_bad = _make_exif_bytes(
        lat_dms=((99, 1), (0, 1), (0, 1)),
        lat_ref="N",
        lon_dms=((75, 1), (0, 1), (0, 1)),
        lon_ref="E",
    )
    _save_jpeg(invalid_path, arr, exif_bytes=exif_bad)
    meta_b = extract_image_metadata(invalid_path)
    assert meta_b["has_valid_gps"] is False
    assert meta_b["malformed_gps_notes"]


def test_image_folder_scanning_and_duplicate_distinction(tmp_path: Path):
    folder = tmp_path / "images"
    sub = folder / "feeder_batch"
    sub.mkdir(parents=True)

    # Pole 1 PNG + TIFF
    arr1 = np.zeros((160, 90, 3), dtype=np.uint8)
    arr1[:, 38:52, :] = 220
    exif1 = _make_exif_bytes(
        lat_dms=((19, 1), (50, 1), (2200, 100)),
        lat_ref="N",
        lon_dms=((75, 1), (52, 1), (3300, 100)),
        lon_ref="E",
    )
    p1 = folder / "pole_01.jpg"
    _save_jpeg(p1, arr1, exif_bytes=exif1)
    # Exact binary copy in subfolder with same filename -> exact duplicate + duplicate filename
    p1_dup = sub / "pole_01.jpg"
    p1_dup.write_bytes(p1.read_bytes())

    # Visually DIFFERENT Pole 2 sharing identical camera GPS -> must remain distinct!
    arr2 = np.full((160, 90, 3), 60, dtype=np.uint8)
    arr2[20:140, 15:75, 1] = 200
    p2 = folder / "pole_02.png"
    Image.fromarray(arr2).save(p2)

    p3 = sub / "pole_03.tiff"
    arr3 = np.full((160, 90, 3), 180, dtype=np.uint8)
    arr3[:, 10:20, 0] = 30
    Image.fromarray(arr3).save(p3, exif=exif1)

    # Empty & corrupted files
    (folder / "empty.jpg").write_bytes(b"")
    (folder / "corrupted.jpg").write_bytes(b"NOT_A_VALID_JPEG_STREAM")
    (folder / "notes.txt").write_text("ignored", encoding="utf-8")

    # Non-recursive scan finds only top-level valid + invalid
    scan_top = scan_image_folder(folder, recursive=False)
    assert scan_top["summary"]["valid_images"] == 2
    assert scan_top["summary"]["invalid_images"] == 2

    # Recursive scan finds all 4 valid + 2 invalid + exact duplicate
    scan_rec = scan_image_folder(folder, recursive=True)
    assert scan_rec["summary"]["valid_images"] == 4
    assert scan_rec["summary"]["invalid_images"] == 2
    assert scan_rec["summary"]["exact_duplicates"] == 1
    assert scan_rec["summary"]["duplicate_filenames"] == 1
    assert scan_rec["summary"]["ignored_non_image_files"] == 1

    # Duplicate check consolidates p1 + p1_dup automatically while keeping pole_03 distinct despite identical EXIF GPS
    p1_rec = next(im for im in scan_rec["images"] if im["filename"] == "pole_01.jpg")
    # Inject identical camera GPS onto a copy of p3 to verify GPS alone never merges distinct images
    p3_rec = next(im for im in scan_rec["images"] if im["filename"] == "pole_03.tiff")
    p3_rec["latitude"] = p1_rec["latitude"]
    p3_rec["longitude"] = p1_rec["longitude"]
    p3_rec["has_valid_gps"] = True

    dup_out = analyze_image_duplicates(scan_rec["images"], enabled=True)
    assert dup_out["report"]["exact_duplicates_consolidated"] == 1
    assert dup_out["report"]["resolved_groups"] == 3  # {p1, p1_dup}, {p2}, {p3}
