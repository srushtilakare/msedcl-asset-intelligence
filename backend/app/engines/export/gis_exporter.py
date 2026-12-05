"""CSV, KML, GeoJSON, and JSON exporters for electrical asset inventories."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from backend.app.engines.geolocation.geo_utils import is_valid_coordinate


CSV_FIELDS = [
    "asset_id",
    "substation_name",
    "substation_code",
    "feeder_name",
    "feeder_code",
    "network_type",
    "survey_run_id",
    "predicted_asset_class",
    "detection_confidence",
    "classification_confidence",
    "latitude",
    "longitude",
    "coordinate_method",
    "coordinate_status",
    "coordinate_quality_score",
    "gps_dispersion_meters",
    "pole_material",
    "additional_attributes",
    "top_view_image",
    "classification_image",
    "source_video",
    "source_srt",
    "source_frame_index",
    "global_frame_index",
    "recording_timestamp",
    "association_status",
    "review_required",
    "review_reason",
    "detection_model_version",
    "classification_model_version",
]


def _sanitize_csv_value(val: Any) -> Any:
    if isinstance(val, str) and val and val[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + val
    return val


def export_csv(asset_rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    """Export one row per unique physical pole to CSV without substituting missing coordinates."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in asset_rows:
            serialized = {}
            for k in CSV_FIELDS:
                v = row.get(k)
                if isinstance(v, (dict, list)):
                    v = json.dumps(v, ensure_ascii=False)
                serialized[k] = _sanitize_csv_value(v)
            writer.writerow(serialized)
    return out


def export_geojson(asset_rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    """
    Export valid geolocated assets to GeoJSON using [longitude, latitude] coordinate order.

    Assets without valid coordinates are excluded from geographic features.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    features: list[dict[str, Any]] = []
    excluded_count = 0

    for row in asset_rows:
        lat = row.get("latitude")
        lon = row.get("longitude")
        if not is_valid_coordinate(lat, lon):
            excluded_count += 1
            continue

        props = {k: v for k, v in row.items() if k not in {"latitude", "longitude"}}
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(lon), float(lat)],
                },
                "properties": props,
            }
        )

    payload = {
        "type": "FeatureCollection",
        "metadata": {
            "total_assets": len(asset_rows),
            "exported_features": len(features),
            "excluded_invalid_or_unavailable_coordinates": excluded_count,
            "coordinate_order": "longitude,latitude",
        },
        "features": features,
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def export_kml(
    asset_rows: list[dict[str, Any]],
    output_path: str | Path,
    document_name: str = "MSEDCL Electrical Asset Inventory",
) -> Path:
    """
    Export valid geolocated assets to KML using longitude,latitude,0 coordinate order.

    Assets without valid coordinates are excluded from KML Placemarks.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    placemarks: list[str] = []
    for row in asset_rows:
        lat = row.get("latitude")
        lon = row.get("longitude")
        if not is_valid_coordinate(lat, lon):
            continue

        name = escape(str(row.get("asset_id") or "Asset"))
        pred_cls = escape(str(row.get("predicted_asset_class") or "unclassified"))
        coord_status = escape(str(row.get("coordinate_status") or "unknown"))
        review_req = escape(str(bool(row.get("review_required"))))
        review_reason = escape(str(row.get("review_reason") or ""))

        placemarks.append(
            f"""    <Placemark>
      <name>{name} ({pred_cls})</name>
      <ExtendedData>
        <Data name="asset_id"><value>{name}</value></Data>
        <Data name="predicted_asset_class"><value>{pred_cls}</value></Data>
        <Data name="coordinate_status"><value>{coord_status}</value></Data>
        <Data name="coordinate_method"><value>{escape(str(row.get("coordinate_method") or ""))}</value></Data>
        <Data name="review_required"><value>{review_req}</value></Data>
        <Data name="review_reason"><value>{review_reason}</value></Data>
        <Data name="network_type"><value>{escape(str(row.get("network_type") or ""))}</value></Data>
      </ExtendedData>
      <Point>
        <coordinates>{float(lon):.7f},{float(lat):.7f},0</coordinates>
      </Point>
    </Placemark>"""
        )

    kml_text = f"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>{escape(document_name)}</name>
{chr(10).join(placemarks)}
  </Document>
</kml>
"""
    out.write_text(kml_text, encoding="utf-8")
    return out


def export_json(asset_rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    """Export complete structured asset records to JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "total_assets": len(asset_rows),
        "assets": asset_rows,
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def export_processing_report(report: dict[str, Any], output_path: str | Path) -> Path:
    """Write processing_report.json."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
