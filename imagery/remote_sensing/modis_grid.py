"""Explicit MODLAND spherical sinusoidal coordinates for native MODIS products.

NASA MODLAND grid: https://modis-land.gsfc.nasa.gov/GCTP.html
Only the documented zero-origin, metre, radius 6371007.181 m product
projection is accepted. The geolocation convention maps geographic
longitude/latitude directly onto the MODLAND sphere. This is not a
general datum conversion and does not enable PROJ ballpark operations.
"""

import re

import numpy as np
from pyproj import CRS

RADIUS = 6371007.181
CANONICAL_CRS = (
    "+proj=sinu +R=6371007.181 +lon_0=0 +x_0=0 +y_0=0 +units=m +no_defs"
)


def verified_crs(value):
    crs = CRS.from_user_input(value)
    op = crs.coordinate_operation
    if (
        not crs.is_projected
        or op is None
        or "sinusoidal" not in op.method_name.lower()
    ):
        raise ValueError("MODIS source is not a sinusoidal projection")
    if len(crs.axis_info) != 2 or any(
        abs(x.unit_conversion_factor - 1) > 1e-10 for x in crs.axis_info
    ):
        raise ValueError("MODIS source axes must be in metres")
    params = {
        p.name.lower().replace("_", " "): float(p.value) for p in op.params
    }
    if any(
        abs(v) > 1e-8
        for k, v in params.items()
        if k
        in (
            "longitude of natural origin",
            "longitude of projection centre",
            "longitude of origin",
            "central meridian",
            "longitude of center",
            "longitude of centre",
            "false easting",
            "false northing",
        )
    ):
        raise ValueError(
            "MODIS sinusoidal origin differs from the published grid"
        )
    # Some COG WKT1 encodings use WGS84 in GEOGCS and carry explicit
    # semi_major/semi_minor projection parameters. Accept only the
    # documented radius, not the unrelated WGS84 ellipsoid.
    wkt = crs.to_wkt(version="WKT1_GDAL")
    radii = []
    for key, attr in (
        ("semi_major", "semi_major_metre"),
        ("semi_minor", "semi_minor_metre"),
    ):
        match = re.search(
            r'PARAMETER\["' + key + r'",\s*([0-9.]+)\]', wkt, re.I
        )
        named = params.get(key.replace("_", " "))
        radii.append(
            float(match[1])
            if match
            else named
            if named is not None
            else float(getattr(crs.ellipsoid, attr))
        )
    if not all(abs(r - RADIUS) <= 0.01 for r in radii):
        raise ValueError(
            "MODIS source sphere differs from the published radius"
        )
    return CRS.from_proj4(CANONICAL_CRS)


def lonlat_to_native(lon, lat):
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    if not (
        np.isfinite(lon).all()
        and np.isfinite(lat).all()
        and np.all(np.abs(lon) <= 180)
        and np.all(np.abs(lat) <= 90)
    ):
        raise ValueError("Invalid MODLAND longitude/latitude")
    phi = np.deg2rad(lat)
    return RADIUS * np.deg2rad(lon) * np.cos(phi), RADIUS * phi
