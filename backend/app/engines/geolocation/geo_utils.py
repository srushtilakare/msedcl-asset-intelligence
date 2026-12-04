"""Geospatial utility functions shared across session validation and geolocation."""

from __future__ import annotations

import math


EARTH_RADIUS_METERS = 6_371_000.0


def is_valid_coordinate(latitude: float | None, longitude: float | None) -> bool:
    """Validate geographic coordinates in decimal degrees."""
    if latitude is None or longitude is None:
        return False
    if not (math.isfinite(latitude) and math.isfinite(longitude)):
        return False
    if latitude < -90.0 or latitude > 90.0:
        return False
    if longitude < -180.0 or longitude > 180.0:
        return False
    # Reject null-island (0, 0) unless legitimately near equator+prime meridian
    # (DJI writes 0.0 when GPS lock is absent)
    if abs(latitude) < 1e-7 and abs(longitude) < 1e-7:
        return False
    return True


def haversine_meters(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    """Compute great-circle distance in meters between two WGS84 points."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return EARTH_RADIUS_METERS * c
