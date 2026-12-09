"""EXIF, DJI XMP, and optional ExifTool metadata extraction for geotagged pole images.

Extracts telemetry directly from original untouched source images before any resizing,
cropping, or EXIF rotation. Handles rational/DMS/signed-decimal GPS values, validates
geographical bounds, preserves raw metadata, flags EXIF vs XMP conflicts cleanly, and
never fabricates missing coordinates.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

from backend.app.engines.geolocation.geo_utils import haversine_meters, is_valid_coordinate

_EXIF_TAG_NAMES = {k: v for k, v in ExifTags.TAGS.items()}
_GPS_TAG_NAMES = {k: v for k, v in ExifTags.GPSTAGS.items()}

_DMS_XMP_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s*[,°d\s]+\s*(\d+(?:\.\d+)?)(?:\s*[,m'\s]+\s*(\d+(?:\.\d+)?))?\s*([NSEWnsew])?\s*$"
)
_XMP_ATTR_RE = re.compile(r'([A-Za-z0-9_-]+:[A-Za-z0-9_-]+)\s*=\s*"([^"]*)"')
_XMP_TAG_RE = re.compile(r"<([A-Za-z0-9_-]+:[A-Za-z0-9_-]+)>([^<]+)</\1>")
_DJI_FILENAME_FULL_RE = re.compile(r"(?i)^DJI_(\d{14})_(\d{1,6})(?:_[A-Za-z0-9]+)?")
_DJI_FILENAME_SEQ_RE = re.compile(r"(?i)(?:DJI_|_)(\d{3,6})(?:_[A-Za-z])?$")


def parse_dji_filename_info(filename: str) -> dict[str, Any]:
    """Extract optional capture timestamp and sequence integer from original DJI filenames."""
    stem = Path(filename).stem
    m_full = _DJI_FILENAME_FULL_RE.match(stem)
    if m_full:
        ts_digits, seq_digits = m_full.group(1), m_full.group(2)
        fn_ts: str | None = None
        try:
            fn_ts = datetime.strptime(ts_digits, "%Y%m%d%H%M%S").isoformat()
        except ValueError:
            fn_ts = None
        return {
            "dji_sequence_number": int(seq_digits),
            "filename_timestamp": fn_ts,
        }
    m_seq = _DJI_FILENAME_SEQ_RE.search(stem)
    if m_seq:
        return {
            "dji_sequence_number": int(m_seq.group(1)),
            "filename_timestamp": None,
        }
    return {"dji_sequence_number": None, "filename_timestamp": None}


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    if hasattr(val, "numerator") and hasattr(val, "denominator"):
        den = float(val.denominator)
        return float(val.numerator) / den if den != 0.0 else None
    if isinstance(val, (tuple, list)) and len(val) == 2 and all(
        isinstance(x, (int, float)) for x in val
    ):
        den = float(val[1])
        return float(val[0]) / den if den != 0.0 else None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        if "/" in s and s.count("/") == 1:
            a_s, b_s = s.split("/", 1)
            try:
                num, den = float(a_s), float(b_s)
                return num / den if den != 0.0 else None
            except ValueError:
                return None
        s = s.lstrip("+")
        try:
            f = float(s)
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


def _clean_str(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, bytes):
        val = val.decode("utf-8", errors="ignore")
    s = str(val).strip().rstrip("\x00")
    return s or None


def _normalize_timestamp(raw_ts: Any) -> str | None:
    s = _clean_str(raw_ts)
    if not s:
        return None
    for fmt in (
        "%Y:%m:%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y:%m:%d %H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%S%z",
    ):
        try:
            dt = datetime.strptime(s, fmt)
            return dt.isoformat()
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt.isoformat()
    except ValueError:
        return s


def dms_to_decimal(
    value: Any,
    ref: Any = None,
    *,
    is_longitude: bool = False,
) -> float | None:
    """Convert EXIF rational DMS, XMP DMS string, or signed decimal into validated degrees."""
    ref_str = (_clean_str(ref) or "").upper()
    if ref_str:
        ref_str = ref_str[0]

    dec: float | None = None
    inferred_ref: str | None = None

    if isinstance(value, (int, float)):
        dec = _to_float(value)
    elif isinstance(value, str):
        s = value.strip()
        m = _DMS_XMP_RE.match(s)
        if m:
            deg = _to_float(m.group(1))
            mins = _to_float(m.group(2)) or 0.0
            secs = _to_float(m.group(3)) or 0.0
            inferred_ref = m.group(4).upper() if m.group(4) else None
            if deg is not None:
                sign = -1.0 if deg < 0 else 1.0
                dec = sign * (abs(deg) + (mins / 60.0) + (secs / 3600.0))
        else:
            if s.endswith(("N", "S", "E", "W", "n", "s", "e", "w")):
                inferred_ref = s[-1].upper()
                s = s[:-1].strip()
            dec = _to_float(s)
    elif isinstance(value, (tuple, list)):
        if len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
            dec = _to_float(value)
        elif len(value) >= 3:
            deg = _to_float(value[0])
            mins = _to_float(value[1]) or 0.0
            secs = _to_float(value[2]) or 0.0
            if deg is not None:
                sign = -1.0 if deg < 0 else 1.0
                dec = sign * (abs(deg) + (mins / 60.0) + (secs / 3600.0))

    if dec is None or not math.isfinite(dec):
        return None

    eff_ref = ref_str or inferred_ref
    if eff_ref in {"S", "W"}:
        dec = -abs(dec)
    elif eff_ref in {"N", "E"} and dec < 0:
        # Preserve negative coordinate only if no positive hemisphere conflict, otherwise apply hemisphere
        dec = abs(dec)

    limit = 180.0 if is_longitude else 90.0
    if abs(dec) > limit:
        return None
    return round(dec, 8)


def _extract_raw_xmp_text(image_path: Path, pil_img: Image.Image) -> str | None:
    """Extract XMP XML text from Pillow info or JPEG/TIFF/PNG byte container."""
    for key in ("XML:com.adobe.xmp", "xmp", "Raw profile type xmp"):
        val = pil_img.info.get(key)
        if isinstance(val, bytes):
            txt = val.decode("utf-8", errors="ignore")
            if "<x:xmpmeta" in txt or "<rdf:RDF" in txt:
                return txt
        elif isinstance(val, str) and ("<x:xmpmeta" in val or "<rdf:RDF" in val):
            return val

    # Inspect raw image bytes bounded to first 2 MB where APP1/XMP lives
    try:
        with image_path.open("rb") as fh:
            chunk = fh.read(2 * 1024 * 1024)
        start = chunk.find(b"<x:xmpmeta")
        end_tag = b"</x:xmpmeta>"
        if start == -1:
            start = chunk.find(b"<rdf:RDF")
            end_tag = b"</rdf:RDF>"
        if start != -1:
            end = chunk.find(end_tag, start)
            if end != -1:
                return chunk[start : end + len(end_tag)].decode("utf-8", errors="ignore")
    except OSError:
        return None
    return None


def _parse_xmp_fields(xmp_text: str) -> dict[str, Any]:
    """Parse DJI XMP and standard EXIF XMP fields safely without external XML dependencies."""
    parsed: dict[str, Any] = {}
    if not xmp_text:
        return parsed

    # Safe XML parsing (strip DOCTYPE/ENTITY lines defensively before ElementTree)
    safe_xml = re.sub(r"<!(?:DOCTYPE|ENTITY)[^>]*>", "", xmp_text, flags=re.IGNORECASE)
    try:
        root = ET.fromstring(safe_xml)
        for elem in root.iter():
            for attr_k, attr_v in elem.attrib.items():
                short_k = attr_k.split("}", 1)[-1] if "}" in attr_k else attr_k
                ns_part = attr_k[1:].split("}", 1)[0] if attr_k.startswith("{") and "}" in attr_k else ""
                if "dji" in ns_part.lower():
                    parsed[f"dji:{short_k}"] = attr_v
                else:
                    parsed[short_k] = attr_v
            if elem.text and elem.text.strip():
                short_tag = elem.tag.split("}", 1)[-1] if "}" in elem.tag else elem.tag
                ns_part = elem.tag[1:].split("}", 1)[0] if elem.tag.startswith("{") and "}" in elem.tag else ""
                if "dji" in ns_part.lower():
                    parsed[f"dji:{short_tag}"] = elem.text.strip()
                else:
                    parsed[short_tag] = elem.text.strip()
    except ET.ParseError:
        pass

    # Regex fallback preserves exact prefixed keys like drone-dji:GpsLongtitude / exif:GPSLatitude
    for m in _XMP_ATTR_RE.finditer(xmp_text):
        parsed[m.group(1)] = m.group(2)
    for m in _XMP_TAG_RE.finditer(xmp_text):
        parsed[m.group(1)] = m.group(2)
    return parsed


def _run_optional_exiftool(image_path: Path) -> dict[str, Any] | None:
    exe = shutil.which("exiftool")
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [exe, "-json", "-n", str(image_path)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            if isinstance(data, list) and data and isinstance(data[0], dict):
                return data[0]
    except Exception:
        return None
    return None


def _json_safe(val: Any) -> Any:
    if isinstance(val, (str, int, float, bool)) or val is None:
        return val
    if hasattr(val, "numerator") and hasattr(val, "denominator"):
        return _to_float(val)
    if isinstance(val, bytes):
        return f"<bytes:{len(val)}>"
    if isinstance(val, dict):
        return {str(k): _json_safe(v) for k, v in val.items() if str(k) != "MakerNote"}
    if isinstance(val, (list, tuple)):
        return [_json_safe(v) for v in val[:16]]
    return str(val)


def extract_image_metadata(
    image_path: str | Path,
    *,
    conflict_threshold_meters: float = 5.0,
    use_exiftool: bool = True,
) -> dict[str, Any]:
    """
    Extract normalized EXIF, DJI XMP, and optional ExifTool metadata from an original image.

    Returns a dictionary preserving raw metadata, validated latitude/longitude,
    EXIF vs XMP conflict diagnostics, orientation, capture timestamp, and camera telemetry.
    """
    path = Path(image_path)
    exif_raw: dict[str, Any] = {}
    gps_raw: dict[str, Any] = {}
    xmp_raw: dict[str, Any] = {}
    methods_used: list[str] = []

    width: int | None = None
    height: int | None = None
    image_format: str | None = None
    orientation: int = 1
    camera_make: str | None = None
    camera_model: str | None = None
    capture_ts: str | None = None
    xmp_text: str | None = None

    with Image.open(path) as img:
        width, height = img.size
        image_format = img.format
        exif_obj = img.getexif()
        if exif_obj:
            methods_used.append("pillow_exif")
            for tag_id, val in exif_obj.items():
                tname = _EXIF_TAG_NAMES.get(tag_id, f"Tag_{tag_id}")
                exif_raw[tname] = _json_safe(val)
            try:
                sub_exif = exif_obj.get_ifd(ExifTags.IFD.Exif)
                for tid, val in sub_exif.items():
                    tname = _EXIF_TAG_NAMES.get(tid, f"Tag_{tid}")
                    exif_raw[tname] = _json_safe(val)
            except Exception:
                pass
            try:
                gps_ifd = exif_obj.get_ifd(ExifTags.IFD.GPSInfo)
                for gid, val in gps_ifd.items():
                    gname = _GPS_TAG_NAMES.get(gid, f"GPSTag_{gid}")
                    gps_raw[gname] = _json_safe(val)
            except Exception:
                pass

        # Fallback to _getexif() on older JPEGs if IFD GPSInfo empty
        if not gps_raw and hasattr(img, "_getexif"):
            try:
                legacy = img._getexif() or {}
                if 34853 in legacy and isinstance(legacy[34853], dict):
                    methods_used.append("pillow_legacy_exif")
                    for gid, val in legacy[34853].items():
                        gname = _GPS_TAG_NAMES.get(gid, f"GPSTag_{gid}")
                        gps_raw[gname] = _json_safe(val)
                for tid, val in legacy.items():
                    tname = _EXIF_TAG_NAMES.get(tid, f"Tag_{tid}")
                    if tname not in exif_raw and tid != 34853:
                        exif_raw[tname] = _json_safe(val)
            except Exception:
                pass

        xmp_text = _extract_raw_xmp_text(path, img)
        if xmp_text:
            xmp_raw = _parse_xmp_fields(xmp_text)
            if xmp_raw:
                methods_used.append("dji_or_adobe_xmp")

    exiftool_data = _run_optional_exiftool(path) if use_exiftool else None
    if exiftool_data:
        methods_used.append("exiftool")

    orientation_val = exif_raw.get("Orientation")
    if isinstance(orientation_val, int) and 1 <= orientation_val <= 8:
        orientation = orientation_val

    camera_make = _clean_str(exif_raw.get("Make") or (exiftool_data or {}).get("Make"))
    camera_model = _clean_str(exif_raw.get("Model") or (exiftool_data or {}).get("Model"))
    fn_info = parse_dji_filename_info(path.name)
    exif_dt_orig = _normalize_timestamp(exif_raw.get("DateTimeOriginal"))
    exif_dt_dig = _normalize_timestamp(exif_raw.get("DateTimeDigitized"))
    xmp_dt = _normalize_timestamp(
        xmp_raw.get("drone-dji:CreateDate")
        or xmp_raw.get("xmp:CreateDate")
        or xmp_raw.get("dji:CreateDate")
        or xmp_raw.get("CreateDate")
    )
    exif_dt_generic = _normalize_timestamp(
        exif_raw.get("DateTime") or (exiftool_data or {}).get("DateTimeOriginal")
    )
    if exif_dt_orig:
        capture_ts = exif_dt_orig
        ts_source = "exif_datetime_original"
    elif exif_dt_dig:
        capture_ts = exif_dt_dig
        ts_source = "exif_datetime_digitized"
    elif xmp_dt:
        capture_ts = xmp_dt
        ts_source = "xmp_create_date"
    elif exif_dt_generic:
        capture_ts = exif_dt_generic
        ts_source = "exif_datetime"
    elif fn_info["filename_timestamp"]:
        capture_ts = fn_info["filename_timestamp"]
        ts_source = "filename_timestamp"
    else:
        capture_ts = None
        ts_source = "missing"

    ts_conflict = False
    if exif_dt_orig and fn_info["filename_timestamp"]:
        try:
            dt_a = datetime.fromisoformat(exif_dt_orig.replace("Z", "+00:00")).replace(tzinfo=None)
            dt_b = datetime.fromisoformat(fn_info["filename_timestamp"]).replace(tzinfo=None)
            if abs((dt_a - dt_b).total_seconds()) > 60.0:
                ts_conflict = True
        except ValueError:
            pass

    # 1. Resolve EXIF GPS candidate
    exif_lat = dms_to_decimal(gps_raw.get("GPSLatitude"), gps_raw.get("GPSLatitudeRef"), is_longitude=False)
    exif_lon = dms_to_decimal(gps_raw.get("GPSLongitude"), gps_raw.get("GPSLongitudeRef"), is_longitude=True)
    exif_alt_raw = _to_float(gps_raw.get("GPSAltitude"))
    exif_alt_ref = gps_raw.get("GPSAltitudeRef")
    if exif_alt_raw is not None and exif_alt_ref in {1, b"\x01"}:
        exif_alt_raw = -abs(exif_alt_raw)
    exif_valid = is_valid_coordinate(exif_lat, exif_lon)

    # 2. Resolve DJI/Adobe XMP GPS candidate (including DJI's historical GpsLongtitude spelling)
    xmp_lat_raw = (
        xmp_raw.get("drone-dji:GpsLatitude")
        or xmp_raw.get("dji:GpsLatitude")
        or xmp_raw.get("GpsLatitude")
        or xmp_raw.get("exif:GPSLatitude")
        or xmp_raw.get("GPSLatitude")
    )
    xmp_lon_raw = (
        xmp_raw.get("drone-dji:GpsLongtitude")
        or xmp_raw.get("drone-dji:GpsLongitude")
        or xmp_raw.get("dji:GpsLongtitude")
        or xmp_raw.get("dji:GpsLongitude")
        or xmp_raw.get("GpsLongtitude")
        or xmp_raw.get("GpsLongitude")
        or xmp_raw.get("exif:GPSLongitude")
        or xmp_raw.get("GPSLongitude")
    )
    xmp_lat = dms_to_decimal(xmp_lat_raw, xmp_raw.get("exif:GPSLatitudeRef"), is_longitude=False)
    xmp_lon = dms_to_decimal(xmp_lon_raw, xmp_raw.get("exif:GPSLongitudeRef"), is_longitude=True)
    xmp_valid = is_valid_coordinate(xmp_lat, xmp_lon)

    # 3. Optional ExifTool fallback only if Pillow/XMP missed fields
    et_lat = dms_to_decimal((exiftool_data or {}).get("GPSLatitude"), is_longitude=False) if exiftool_data else None
    et_lon = dms_to_decimal((exiftool_data or {}).get("GPSLongitude"), is_longitude=True) if exiftool_data else None
    et_valid = is_valid_coordinate(et_lat, et_lon)

    malformed_gps_notes: list[str] = []
    if (gps_raw.get("GPSLatitude") is not None or gps_raw.get("GPSLongitude") is not None) and not exif_valid:
        malformed_gps_notes.append("EXIF GPS tags present but out-of-range, zero-placeholder, or unparseable.")
    if (xmp_lat_raw is not None or xmp_lon_raw is not None) and not xmp_valid:
        malformed_gps_notes.append("XMP GPS tags present but out-of-range, zero-placeholder, or unparseable.")

    gps_candidates: list[dict[str, Any]] = []
    if exif_valid:
        gps_candidates.append(
            {
                "source": "exif_gps",
                "latitude": exif_lat,
                "longitude": exif_lon,
                "altitude": exif_alt_raw,
            }
        )
    if xmp_valid:
        gps_candidates.append(
            {
                "source": "dji_xmp_gps" if any("dji" in k.lower() for k in xmp_raw) else "xmp_gps",
                "latitude": xmp_lat,
                "longitude": xmp_lon,
                "relative_altitude": _to_float(
                    xmp_raw.get("drone-dji:RelativeAltitude")
                    or xmp_raw.get("dji:RelativeAltitude")
                    or xmp_raw.get("RelativeAltitude")
                ),
                "absolute_altitude": _to_float(
                    xmp_raw.get("drone-dji:AbsoluteAltitude")
                    or xmp_raw.get("dji:AbsoluteAltitude")
                    or xmp_raw.get("AbsoluteAltitude")
                ),
            }
        )
    if et_valid and not exif_valid and not xmp_valid:
        gps_candidates.append(
            {
                "source": "exiftool_gps",
                "latitude": et_lat,
                "longitude": et_lon,
                "altitude": _to_float((exiftool_data or {}).get("GPSAltitude")),
            }
        )

    gps_conflict = False
    conflict_distance_m: float | None = None
    if exif_valid and xmp_valid:
        assert exif_lat is not None and exif_lon is not None and xmp_lat is not None and xmp_lon is not None
        conflict_distance_m = round(haversine_meters(exif_lat, exif_lon, xmp_lat, xmp_lon), 3)
        if conflict_distance_m > float(conflict_threshold_meters):
            gps_conflict = True

    selected_lat: float | None = None
    selected_lon: float | None = None
    coord_source: str = "unavailable"
    coord_status: str = "unavailable"
    review_required: bool = False
    review_reasons: list[str] = list(malformed_gps_notes)

    if gps_conflict:
        # Preserve primary EXIF candidate for display while flagging material EXIF/XMP conflict
        selected_lat = exif_lat
        selected_lon = exif_lon
        coord_source = "exif_xmp_conflict"
        coord_status = "requires_review"
        review_required = True
        review_reasons.append(
            f"Conflicting EXIF GPS ({exif_lat:.8f}, {exif_lon:.8f}) vs XMP GPS ({xmp_lat:.8f}, {xmp_lon:.8f}); "
            f"difference={conflict_distance_m:.2f}m exceeds {conflict_threshold_meters:.1f}m threshold."
        )
    elif exif_valid:
        selected_lat = exif_lat
        selected_lon = exif_lon
        coord_source = "exif_gps"
        coord_status = "extracted_image_metadata"
        review_required = True
        review_reasons.append("Camera metadata GPS extracted from EXIF; requires confirmation vs physical pole position.")
    elif xmp_valid:
        selected_lat = xmp_lat
        selected_lon = xmp_lon
        coord_source = "dji_xmp_gps"
        coord_status = "extracted_image_metadata"
        review_required = True
        review_reasons.append("Camera metadata GPS extracted from DJI/Adobe XMP; requires confirmation vs physical pole position.")
    elif et_valid:
        selected_lat = et_lat
        selected_lon = et_lon
        coord_source = "exiftool_gps"
        coord_status = "extracted_image_metadata"
        review_required = True
        review_reasons.append("Camera metadata GPS extracted via ExifTool; requires confirmation.")
    else:
        coord_source = "unavailable"
        coord_status = "unavailable"
        review_required = True
        review_reasons.append("No valid GPS metadata embedded in EXIF or XMP; manual coordinate entry required.")

    rel_alt = _to_float(
        xmp_raw.get("drone-dji:RelativeAltitude")
        or xmp_raw.get("dji:RelativeAltitude")
        or xmp_raw.get("RelativeAltitude")
        or (exiftool_data or {}).get("RelativeAltitude")
    )
    abs_alt = _to_float(
        xmp_raw.get("drone-dji:AbsoluteAltitude")
        or xmp_raw.get("dji:AbsoluteAltitude")
        or xmp_raw.get("AbsoluteAltitude")
        or (exiftool_data or {}).get("AbsoluteAltitude")
        or exif_alt_raw
    )
    telemetry = {
        "relative_altitude": rel_alt,
        "absolute_altitude": abs_alt,
        "exif_gps_altitude": exif_alt_raw,
        "gimbal_pitch_degree": _to_float(
            xmp_raw.get("drone-dji:GimbalPitchDegree")
            or xmp_raw.get("dji:GimbalPitchDegree")
            or xmp_raw.get("GimbalPitchDegree")
        ),
        "gimbal_roll_degree": _to_float(
            xmp_raw.get("drone-dji:GimbalRollDegree")
            or xmp_raw.get("dji:GimbalRollDegree")
            or xmp_raw.get("GimbalRollDegree")
        ),
        "gimbal_yaw_degree": _to_float(
            xmp_raw.get("drone-dji:GimbalYawDegree")
            or xmp_raw.get("dji:GimbalYawDegree")
            or xmp_raw.get("GimbalYawDegree")
        ),
        "flight_pitch_degree": _to_float(
            xmp_raw.get("drone-dji:FlightPitchDegree")
            or xmp_raw.get("dji:FlightPitchDegree")
            or xmp_raw.get("FlightPitchDegree")
        ),
        "flight_roll_degree": _to_float(
            xmp_raw.get("drone-dji:FlightRollDegree")
            or xmp_raw.get("dji:FlightRollDegree")
            or xmp_raw.get("FlightRollDegree")
        ),
        "flight_yaw_degree": _to_float(
            xmp_raw.get("drone-dji:FlightYawDegree")
            or xmp_raw.get("dji:FlightYawDegree")
            or xmp_raw.get("FlightYawDegree")
        ),
        "altitude_note": "Drone/camera sensor altitude preserved as telemetry only; never assigned as physical pole altitude.",
    }

    return {
        "source_path": str(path),
        "filename": path.name,
        "image_format": image_format,
        "width": width,
        "height": height,
        "exif_orientation": orientation,
        "camera_make": camera_make,
        "camera_model": camera_model,
        "capture_timestamp": capture_ts,
        "exif_datetime_original": exif_dt_orig,
        "dji_sequence_number": fn_info["dji_sequence_number"],
        "filename_timestamp": fn_info["filename_timestamp"],
        "timestamp_source": ts_source,
        "timestamp_conflict": ts_conflict,
        "has_dji_metadata": bool(
            telemetry["gimbal_pitch_degree"] is not None
            or telemetry["relative_altitude"] is not None
            or any("dji" in str(k).lower() for k in xmp_raw)
        ),
        "has_valid_gps": selected_lat is not None and selected_lon is not None,
        "latitude": selected_lat,
        "longitude": selected_lon,
        "coordinate_source": coord_source,
        "coordinate_status": coord_status,
        "extraction_methods": list(dict.fromkeys(methods_used)),
        "gps_conflict": gps_conflict,
        "conflict_distance_meters": conflict_distance_m,
        "gps_candidates": gps_candidates,
        "malformed_gps_notes": malformed_gps_notes,
        "review_required": review_required,
        "review_reasons": list(dict.fromkeys(review_reasons)),
        "telemetry": telemetry,
        "raw_metadata": {
            "exif": exif_raw,
            "exif_gps": gps_raw,
            "xmp": xmp_raw,
            "exiftool_available": exiftool_data is not None,
        },
    }


def apply_exif_orientation_bgr(image_bgr: np.ndarray, orientation: int | None) -> np.ndarray:
    """Apply EXIF orientation (1..8) to a BGR numpy array without touching any file on disk."""
    ori = int(orientation or 1)
    if ori == 2:
        return cv2.flip(image_bgr, 1)
    if ori == 3:
        return cv2.rotate(image_bgr, cv2.ROTATE_180)
    if ori == 4:
        return cv2.flip(image_bgr, 0)
    if ori == 5:
        return cv2.transpose(image_bgr)
    if ori == 6:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_CLOCKWISE)
    if ori == 7:
        return cv2.flip(cv2.transpose(image_bgr), -1)
    if ori == 8:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image_bgr


def load_orientation_corrected_bgr(image_path: str | Path) -> tuple[np.ndarray, int]:
    """
    Decode an image into upright BGR pixels using EXIF orientation (non-destructive to input file).

    Returns `(bgr_array, applied_orientation)`.
    """
    p = Path(image_path)
    with Image.open(p) as img:
        ori = int((img.getexif().get(274) or 1) if img.getexif() else 1)
        transposed = ImageOps.exif_transpose(img)
        rgb = transposed.convert("RGB")
        arr_rgb = np.asarray(rgb, dtype=np.uint8)
    return cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR), ori
