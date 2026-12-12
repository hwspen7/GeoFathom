"""Loss-aware assembly of independently identified native scientific rasters."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

from contextlib import ExitStack
from datetime import date
from hashlib import sha256
import math
from pathlib import Path
import numpy as np
from tooling.atlas_render_runtime import digest_file

MAX_CELLS = 2_000_000
MAX_UNCOMPRESSED = 48 * 1024**2


def validate_stack(bands):
    if not isinstance(bands, list) or not 1 <= len(bands) <= 24:
        raise ValueError("Scientific stack requires 1-24 ordered source bands")
    keys = []
    for row in bands:
        if (
            not isinstance(row, dict)
            or not {"source", "band", "meaning"} <= set(row)
            or set(row)
            - {
                "source",
                "band",
                "meaning",
                "component",
                "date",
                "wavelength_nm",
            }
        ):
            raise ValueError("Invalid ordered stack band")
        src = row["source"]
        if not isinstance(src, dict) or "stack" in src or "asset_id" in src:
            raise ValueError(
                "Stack constituents must be reviewed individual files or pinned URLs"
            )
        if (
            type(row["band"]) is not int
            or not 1 <= row["band"] <= 64
            or not isinstance(row["meaning"], str)
            or not row["meaning"].strip()
        ):
            raise ValueError(
                "Explicit band number and physical meaning are required"
            )
        component = row.get("component")
        if component not in (None, "real", "imag"):
            raise ValueError("Invalid complex component")
        if (
            "date" in row
            and date.fromisoformat(row["date"]).isoformat() != row["date"]
        ):
            raise ValueError("Use actual ISO acquisition days")
        if "wavelength_nm" in row and (
            not isinstance(row["wavelength_nm"], (int, float))
            or not math.isfinite(row["wavelength_nm"])
            or row["wavelength_nm"] <= 0
        ):
            raise ValueError("Invalid wavelength metadata")
        keys.append((src.get("sha256"), row["band"], component))
    if len(set(keys)) != len(keys):
        raise ValueError(
            "Repeated input band cannot represent distinct observations"
        )


def stack_rasters(bands, base, work, capture):
    """Exact native grid only; preserve calibrated values and NoData support."""
    import rasterio

    validate_stack(bands)
    work = Path(work)
    assets = {}
    records = []
    target = work / "scientific-stack.tif"
    with ExitStack() as scope:
        datasets = []
        for i, row in enumerate(bands):
            source = row["source"]
            digest = source["sha256"]
            if digest not in assets:
                folder = work / ("band-source-" + str(i))
                folder.mkdir()
                path = capture(source, base, folder)
                if digest_file(path) != digest:
                    raise ValueError("Scientific constituent changed")
                ds = scope.enter_context(rasterio.open(path))
                if (
                    len(ds.files) != 1
                    or ds.driver != "GTiff"
                    or not ds.crs
                    or ds.gcps[0]
                    or ds.rpcs
                ):
                    raise ValueError(
                        "Use a self-contained georeferenced GeoTIFF constituent"
                    )
                assets[digest] = ds
            ds = assets[digest]
            if row["band"] > ds.count:
                raise ValueError("Stack band exceeds source band count")
            datasets.append(ds)
        ref = datasets[0]
        h, w = ref.shape
        if (
            not 0 < h * w <= MAX_CELLS
            or h * w * len(bands) * 8 > MAX_UNCOMPRESSED
            or not ref.crs.is_projected
            or ref.crs.linear_units.lower()
            not in ("metre", "meter", "metres", "meters")
        ):
            raise ValueError(
                "Stack grid exceeds budget or is not projected in metres"
            )
        t = ref.transform
        if abs(t.b) > 1e-9 or abs(t.d) > 1e-9 or t.a <= 0 or t.e >= 0:
            raise ValueError("Use north-up native grid")
        for ds in datasets:
            if (
                ds.shape != ref.shape
                or ds.crs != ref.crs
                or ds.transform != ref.transform
            ):
                raise ValueError(
                    "Stack grids differ; explicitly align source data before assembly"
                )
        profile = {
            "driver": "GTiff",
            "height": h,
            "width": w,
            "count": len(bands),
            "dtype": "float64",
            "crs": ref.crs,
            "transform": t,
            "nodata": np.nan,
            "compress": "deflate",
        }
        with rasterio.open(target, "w", **profile) as out:
            for j, (row, ds) in enumerate(zip(bands, datasets), 1):
                k = row["band"]
                raw = ds.read(k, masked=True)
                component = row.get("component")
                complex_input = np.issubdtype(raw.dtype, np.complexfloating)
                if complex_input != (component is not None):
                    raise ValueError(
                        "Real/imaginary components require actual complex source samples"
                    )
                scale = float(ds.scales[k - 1])
                offset = float(ds.offsets[k - 1])
                if (
                    not math.isfinite(scale)
                    or not math.isfinite(offset)
                    or scale <= 0
                ):
                    raise ValueError("Invalid source calibration")
                if complex_input:
                    if offset != 0:
                        raise ValueError(
                            "Complex calibration offset is unsupported"
                        )
                    raw = raw.real if component == "real" else raw.imag
                values = raw.astype(np.float64).filled(np.nan) * scale + offset
                if np.isinf(values).any() or not np.isfinite(values).any():
                    raise ValueError("Invalid or empty scientific band support")
                out.write(values, j)
                out.set_band_description(j, row["meaning"])
                tags = {
                    k: str(row[k])
                    for k in ("date", "wavelength_nm", "component")
                    if k in row
                }
                if tags:
                    out.update_tags(j, **tags)
                records.append(
                    {
                        "source_sha256": row["source"]["sha256"],
                        "source_band": k,
                        "meaning": row["meaning"],
                        "scale": scale,
                        "offset": offset,
                        "valid_pixels": int(np.isfinite(values).sum()),
                        **{
                            k: row[k]
                            for k in ("date", "wavelength_nm", "component")
                            if k in row
                        },
                    }
                )
    return target, {
        "schema": "geofathom-real-raster-stack-1",
        "output_sha256": digest_file(target),
        "shape": [h, w],
        "bands": records,
        "resampled": False,
        "dtype": "float64",
    }
