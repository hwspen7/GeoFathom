"""Bounded optical stack construction with native reflectance and explicit QA.

Spectral bands are never resampled. Coarser, nested QA grids may be expanded
by exact pixel containment only; no additional quality information is created.
"""

from datetime import date
import math
from pathlib import Path

import numpy as np
import rasterio
from .harmonize import _grid, digest, MAX_BYTES

ROLES = {"blue", "green", "red", "nir", "swir1", "swir2", "rededge"}
SCHEMES = {"binary", "sentinel_clear", "landsat_clear"}
MAX_CELLS = 250000
MAX_TOTAL_BYTES = 256 * 1024**2
QUALIFICATION = (
    "Declared same-acquisition optical stack; native reflectance grids unchanged, "
    "QA expanded only on integer-nested grids. No independent scene identity, "
    "radiometric accuracy, cloud completeness or scientific approval established."
)


def _integer(value):
    if not math.isfinite(value):
        raise ValueError("Nonfinite QA grid ratio or offset.")
    rounded = round(value)
    if abs(value - rounded) > 1e-8:
        raise ValueError(
            "QA grid must be integer-nested in the native reflectance grid."
        )
    return rounded


def _read(ds, band):
    if type(band) is not int or not 1 <= band <= min(ds.count, 64):
        raise ValueError("Band identity is outside the approved source.")
    if ds.dtypes[band - 1] not in (
        "uint8",
        "int8",
        "uint16",
        "int16",
        "uint32",
        "int32",
        "float32",
        "float64",
    ):
        raise ValueError(
            "Require real, losslessly representable source values."
        )
    data = ds.read(band, masked=True).astype("float64").filled(np.nan)
    data[~np.isfinite(data)] = np.nan
    return data


def _quality(data, scheme):
    finite = np.isfinite(data)
    v = data[finite]
    if not np.all((v >= 0) & (v <= 65535) & (v == np.floor(v))):
        raise ValueError("Quality values must be raw unsigned 16-bit codes.")
    maximum = {"binary": 1, "sentinel_clear": 11, "landsat_clear": 65535}[
        scheme
    ]
    if np.any(v > maximum):
        raise ValueError("Quality code outside its declared scheme.")
    out = np.zeros(data.shape, dtype=bool)
    codes = v.astype(np.uint16)
    if scheme == "binary":
        out[finite] = codes == 1
    elif scheme == "sentinel_clear":
        out[finite] = np.isin(codes, [4, 5, 6])
    else:
        out[finite] = (codes & 63) == 0
    return out


def assemble(
    bindings,
    qa,
    output,
    *,
    scheme,
    acquisition_date,
    minimum_valid_fraction=0.95,
):
    """bindings: role -> (private snapshot Path, one-based band), qa same tuple."""
    if (
        not isinstance(bindings, dict)
        or not 2 <= len(bindings) <= 7
        or set(bindings) - ROLES
        or scheme not in SCHEMES
    ):
        raise ValueError(
            "Require 2–7 distinct known optical roles and a supported QA scheme."
        )
    if (
        not isinstance(acquisition_date, str)
        or date.fromisoformat(acquisition_date).isoformat() != acquisition_date
    ):
        raise ValueError("Declare one ISO acquisition day.")
    if (
        type(minimum_valid_fraction) not in (int, float)
        or not 0 < minimum_valid_fraction <= 1
    ):
        raise ValueError("Minimum common clear fraction must be in (0,1].")
    output = Path(output)
    pairs = {role: (Path(p), band) for role, (p, band) in bindings.items()}
    qa = (Path(qa[0]), qa[1])
    ids = [(p.resolve(), b) for p, b in [*pairs.values(), qa]]
    if len(set(ids)) != len(ids):
        raise ValueError(
            "Every role and QA must identify a distinct source band."
        )
    paths = {p for p, b in [*pairs.values(), qa]}
    if output.exists() or output.resolve() in {p.resolve() for p in paths}:
        raise ValueError("Output must be a new file.")
    sizes = [p.stat().st_size for p in paths]
    if (
        any(not 0 < s <= MAX_BYTES for s in sizes)
        or sum(sizes) > MAX_TOTAL_BYTES
    ):
        raise ValueError(
            "Optical stack source bytes exceed the bounded snapshot budget."
        )
    hashes = {p: digest(p) for p in paths}
    arrays = {}
    sources = {}
    target = None
    profile = None
    common = None
    for role, (path, band) in sorted(pairs.items()):
        with rasterio.open(path) as ds:
            _grid(ds, True)
            if ds.width * ds.height > MAX_CELLS:
                raise ValueError("Optical stack exceeds 250,000 target cells.")
            grid = (ds.crs, ds.transform, ds.width, ds.height)
            if target is None:
                target = grid
                profile = {
                    "crs": ds.crs,
                    "transform": ds.transform,
                    "width": ds.width,
                    "height": ds.height,
                }
            elif grid != target:
                raise ValueError(
                    "Reflectance bands require exactly identical native grids."
                )
            data = _read(ds, band)
            scale, offset = ds.scales[band - 1], ds.offsets[band - 1]
            if (
                not math.isfinite(scale)
                or not math.isfinite(offset)
                or scale <= 0
            ):
                raise ValueError(
                    "Invalid physical reflectance calibration metadata."
                )
            with np.errstate(over="ignore", invalid="ignore"):
                data = data * scale + offset
            usable = np.isfinite(data) & (data >= 0) & (data <= 1)
            common = usable if common is None else common & usable
            arrays[role] = data
            sources[role] = {
                "sha256": hashes[path],
                "band": band,
                "scale": scale,
                "offset": offset,
            }
    crs, affine, w, h = target
    with rasterio.open(qa[0]) as ds:
        _grid(ds, True)
        if ds.crs != crs:
            raise ValueError(
                "Quality grid must share the native projected CRS."
            )
        raw = _read(ds, qa[1])
        if ds.scales[qa[1] - 1] != 1 or ds.offsets[qa[1] - 1] != 0:
            raise ValueError("Quality codes must be unscaled.")
        # Validate raw codes before selecting any subset.
        _quality(raw, scheme)
        rx = _integer(ds.transform.a / affine.a)
        ry = _integer(ds.transform.e / affine.e)
        if rx < 1 or ry < 1:
            raise ValueError("Quality grid must be same or coarser resolution.")
        ox = _integer((affine.c - ds.transform.c) / affine.a)
        oy = _integer((ds.transform.f - affine.f) / (-affine.e))
        cols = (np.arange(w) + ox) // rx
        rows = (np.arange(h) + oy) // ry
        if (
            cols.min() < 0
            or rows.min() < 0
            or cols.max() >= ds.width
            or rows.max() >= ds.height
        ):
            raise ValueError(
                "Quality grid must cover the entire reflectance grid."
            )
        quality = raw[np.ix_(rows, cols)]
    good = common & _quality(quality, scheme)
    count = int(good.sum())
    fraction = count / good.size
    if fraction < minimum_valid_fraction:
        raise ValueError(
            "Common clear valid fraction is below the approved minimum."
        )
    if any(digest(p) != value for p, value in hashes.items()):
        raise ValueError("Optical source snapshot changed during assembly.")
    roles = sorted(pairs)
    try:
        with rasterio.open(
            output,
            "w",
            driver="GTiff",
            count=len(roles) + 1,
            dtype="float64",
            nodata=np.nan,
            compress="deflate",
            **profile,
        ) as dst:
            for i, role in enumerate(roles, 1):
                dst.write(np.where(good, arrays[role], np.nan), i)
                dst.set_band_description(i, role)
                dst.set_band_unit(i, "reflectance")
            dst.write(quality, len(roles) + 1)
            dst.set_band_description(len(roles) + 1, "quality_" + scheme)
            dst.update_tags(
                ACQUISITION_DATE=acquisition_date,
                ACQUISITION_DATE_STATUS="operator_declared",
            )
        if output.stat().st_size > MAX_BYTES:
            raise ValueError("Derived optical stack exceeds file budget.")
        receipt = {
            "schema": "geofathom-optical-stack-1",
            "sources": sources,
            "quality": {
                "sha256": hashes[qa[0]],
                "band": qa[1],
                "scheme": scheme,
                "nested_ratio": [rx, ry],
            },
            "acquisition_date": acquisition_date,
            "acquisition_date_status": "operator_declared",
            "output_sha256": digest(output),
            "shape": [h, w],
            "valid_pixels": count,
            "valid_fraction": fraction,
            "minimum_valid_fraction": minimum_valid_fraction,
            "band_roles": {role: i for i, role in enumerate(roles, 1)},
            "qa_band": len(roles) + 1,
            "qualification": QUALIFICATION,
            "research_approval": False,
        }
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return receipt
