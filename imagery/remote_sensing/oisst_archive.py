"""Final NOAA/NCEI OISST v2.1 daily archive, independent of ERDDAP.

Read the original NetCDF4/HDF5 objects, verify the actual time coordinate,
native grid, packing, product identity and published analysis-error field.
The persistent cache stores original globally reusable daily bytes, not
synthetic frames or a resampled AOI. No date substitution or interpolation.
"""

from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from io import BytesIO
import hashlib
import json
import math
import os
import time

import httpx
import numpy as np
from .research_acquisition import _stream, PublicResponseError

DATASET = "NOAA/NCEI OISST v2.1 final AVHRR daily"
ORIGINS = (
    "https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/",
    "https://www.ncei.noaa.gov/thredds/fileServer/OisstBase/NetCDF/V2.1/AVHRR/",
)
UCAR_ORIGIN = (
    "https://tds.gdex.ucar.edu/thredds/fileServer/files/d277007/avhrr_v2.1/"
)
MAX_DAILY_BYTES = 8 * 1024**2
MAX_CACHE_ENTRIES = 256
MAX_CACHE_BYTES = 2 * 1024**3
CACHE_SCHEMA = "geofathom-oisst-final-day-1"


def urls(day):
    if type(day) is not date or not date(1981, 9, 1) <= day < date.today():
        raise ValueError(
            "OISST requires an explicit historical observation day."
        )
    name = "oisst-avhrr-v02r01." + day.strftime("%Y%m%d") + ".nc"
    return [root + day.strftime("%Y%m") + "/" + name for root in ORIGINS] + [
        UCAR_ORIGIN + day.strftime("%Y") + "/" + name
    ]


def _text(value):
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    if isinstance(value, str):
        return value
    raise ValueError("OISST attribute must be text.")


def _number(value):
    a = np.asarray(value)
    if a.size != 1:
        raise ValueError("OISST packing attribute must be scalar.")
    v = float(a.reshape(-1)[0])
    if not math.isfinite(v):
        raise ValueError("OISST packing attribute is nonfinite.")
    return v


def parse_day(raw, day, bounds):
    import h5py

    if not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_DAILY_BYTES:
        raise ValueError("OISST native daily byte budget exceeded.")
    w, s, e, n = map(float, bounds)
    if not -180 < w < e < 180 or not -90 < s < n < 90 or max(e - w, n - s) > 7:
        raise ValueError("Invalid OISST native window.")
    with h5py.File(BytesIO(raw), "r") as ds:
        # Reject external or soft-linked datasets, virtual datasets and
        # external raw storage. Only bounded in-file arrays are decoded.
        def field(name, dimensions):
            if not isinstance(ds.get(name, getlink=True), h5py.HardLink):
                raise ValueError(
                    "OISST field is not an in-file hard link: " + name
                )
            obj = ds[name]
            if (
                not isinstance(obj, h5py.Dataset)
                or obj.shape != dimensions
                or obj.is_virtual
                or obj.external
                or obj.dtype.kind not in "iuf"
            ):
                raise ValueError(
                    "OISST field has incompatible native shape or type: " + name
                )
            return obj

        title = _text(ds.attrs["title"])
        version = _text(ds.attrs["product_version"])
        if (
            "OISST" not in title
            or "Version 2.1" not in title
            or "Final" not in title
            or version != "Version v02r01"
            or _text(ds.attrs["id"])
            != "oisst-avhrr-v02r01." + day.strftime("%Y%m%d") + ".nc"
        ):
            raise ValueError("OISST final product identity differs.")
        t = field("time", (1,))
        if (
            _text(t.attrs["units"]) != "days since 1978-01-01 12:00:00"
            or _number(t[...]) != (day - date(1978, 1, 1)).days
        ):
            raise ValueError("OISST native observation date differs.")
        z = field("zlev", (1,))
        if _number(z[...]) != 0:
            raise ValueError("OISST depth is not the surface.")
        lat = field("lat", (720,))
        lon = field("lon", (1440,))
        if (
            _text(lat.attrs["units"]) != "degrees_north"
            or _text(lon.attrs["units"]) != "degrees_east"
        ):
            raise ValueError("OISST coordinate units differ.")
        yy = lat[...].astype(float)
        xx = lon[...].astype(float)
        if not np.array_equal(
            yy, np.arange(720) * 0.25 - 89.875
        ) or not np.array_equal(xx, np.arange(1440) * 0.25 + 0.125):
            raise ValueError("OISST native grid differs.")
        x = ((xx + 180) % 360) - 180
        rows = np.flatnonzero((yy >= s) & (yy <= n))[::-1]
        cols = np.flatnonzero((x >= w) & (x <= e))
        cols = cols[np.argsort(x[cols])]
        if not len(rows) or not len(cols) or len(rows) * len(cols) > 4096:
            raise ValueError("OISST window lacks bounded native cells.")
        xs = x[cols]
        ys = yy[rows]
        if not np.array_equal([xs[0], ys[-1], xs[-1], ys[0]], [w, s, e, n]):
            raise ValueError("OISST actual coordinate window differs.")

        def unpack(name):
            v = field(name, (1, 1, 720, 1440))
            if (
                v.dtype.kind != "i"
                or v.dtype.itemsize != 2
                or _text(v.attrs["units"])
                not in ("Celsius", "degree_C", "degrees_C", "degC")
                or _number(v.attrs["scale_factor"]) != 0.01
                or _number(v.attrs["add_offset"]) != 0
            ):
                # Float32 metadata represents .01 approximately.
                if (
                    v.dtype.kind != "i"
                    or v.dtype.itemsize != 2
                    or _text(v.attrs["units"])
                    not in ("Celsius", "degree_C", "degrees_C", "degC")
                    or not math.isclose(
                        _number(v.attrs["scale_factor"]), 0.01, rel_tol=1e-6
                    )
                    or _number(v.attrs["add_offset"]) != 0
                ):
                    raise ValueError(
                        "OISST native packing or physical units differ: " + name
                    )
            # Whole native daily field is bounded to 1,036,800 int16 cells.
            packed = v[0, 0][np.ix_(rows, cols)]
            fill = _number(v.attrs["_FillValue"])
            low = _number(v.attrs["valid_min"])
            high = _number(v.attrs["valid_max"])
            good = (packed != fill) & (packed >= low) & (packed <= high)
            return np.where(
                good,
                packed.astype(float) * _number(v.attrs["scale_factor"]),
                np.nan,
            )

        sst = unpack("sst")
        err = unpack("err")
    good = (
        np.isfinite(sst)
        & np.isfinite(err)
        & (sst >= -3)
        & (sst <= 45)
        & (err > 0)
        & (err <= 10)
    )
    frame = np.where(good, sst, np.nan)
    if not np.isfinite(frame).any():
        raise ValueError("No quality-supported OISST SST on " + str(day))
    return (xs.tolist(), ys.tolist()), frame


def cache_root():
    from .store import imagery_dir

    return imagery_dir() / ".oisst-final-day-cache"


def _restore(root, day, bounds):
    entry = root / day.isoformat()
    if entry.is_symlink() or not entry.is_dir():
        return None
    side = entry / "receipt.json"
    path = entry / "day.nc"
    if (
        side.is_symlink()
        or path.is_symlink()
        or not side.is_file()
        or not path.is_file()
        or side.stat().st_size > 65536
        or not 0 < path.stat().st_size <= MAX_DAILY_BYTES
    ):
        return None
    receipt = json.loads(side.read_text(encoding="utf-8"))
    raw = path.read_bytes()
    if (
        receipt.get("schema") != CACHE_SCHEMA
        or receipt.get("day") != str(day)
        or receipt.get("url") not in urls(day)
        or receipt.get("bytes") != len(raw)
        or receipt.get("sha256") != hashlib.sha256(raw).hexdigest()
    ):
        return None
    grid, frame = parse_day(raw, day, bounds)
    return grid, frame, {**receipt, "cache": "verified_hit"}


def _publish(root, day, raw, receipt):
    root.mkdir(parents=True, exist_ok=True)
    entry = root / day.isoformat()
    from .cache_integrity import state, replace, plain

    if not plain(root, "directory"):
        return "unsafe_cache_root"
    # A single cross-process publisher bounds storage and avoids exposing
    # incomplete bytes. A busy or full cache is not an acquisition failure.
    lock = root / ".publish-lock"
    try:
        lock.mkdir()
    except FileExistsError:
        return "publication_busy"
    try:
        previous = state(
            entry,
            "day.nc",
            lambda doc: doc.get("schema") == CACHE_SCHEMA
            and doc.get("day") == str(day)
            and doc.get("url") in urls(day),
            "sha256",
            MAX_DAILY_BYTES,
            65536,
        )
        if previous == "valid":
            return "existing_entry"
        if previous == "unsafe":
            return "unsafe_existing_entry"
        entries = [
            p
            for p in root.iterdir()
            if p != entry
            and plain(p, "directory")
            and not p.name.startswith(".")
        ]
        if (
            len(entries) >= MAX_CACHE_ENTRIES
            or sum(
                (p / "day.nc").stat().st_size
                for p in entries
                if plain(p / "day.nc", "file")
            )
            + len(raw)
            > MAX_CACHE_BYTES
        ):
            return "capacity_reached"
        with TemporaryDirectory(prefix=".pending-", dir=root) as tmp:
            staged = Path(tmp) / "entry"
            staged.mkdir()
            (staged / "day.nc").write_bytes(raw)
            (staged / "receipt.json").write_text(
                json.dumps(receipt, allow_nan=False, sort_keys=True),
                encoding="utf-8",
            )
            return replace(
                entry, staged, Path(tmp) / "previous", previous, "day.nc"
            )
    finally:
        lock.rmdir()


def acquire_daily(session, day, bounds, root, deadline, *, circuit=None):
    from .provider_health import Circuit

    circuit = circuit or Circuit()
    failures = []
    try:
        hit = _restore(root, day, bounds)
        if hit is not None:
            return *hit, failures
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        failures.append(
            {"provider": "local_daily_cache", "reason": type(error).__name__}
        )
    for url in urls(day):
        for attempt in range(2):
            remaining = circuit.remaining(url)
            if remaining > 0:
                failures.append(
                    {
                        "url": url,
                        "status": "provider_cooldown",
                        "remaining_seconds": round(remaining, 3),
                    }
                )
                break
            try:
                buffer = BytesIO()
                count, digest = _stream(
                    session,
                    url,
                    MAX_DAILY_BYTES,
                    buffer,
                    deadline=deadline,
                    attempt_seconds=60,
                )
                circuit.observe(url, 200)
                raw = buffer.getvalue()
                grid, frame = parse_day(raw, day, bounds)
                receipt = {
                    "schema": CACHE_SCHEMA,
                    "day": str(day),
                    "url": url,
                    "bytes": count,
                    "sha256": digest,
                }
                try:
                    status = _publish(root, day, raw, receipt)
                except OSError:
                    status = "publication_failed"
                return grid, frame, {**receipt, "cache": status}, failures
            except (
                ValueError,
                OSError,
                KeyError,
                TypeError,
                httpx.HTTPError,
            ) as error:
                failures.append(
                    {
                        "url": url,
                        "attempt": attempt + 1,
                        "reason": str(error)[:180],
                    }
                )
                if isinstance(error, PublicResponseError):
                    circuit.observe(url, error.status, error.retry_after)
                elif isinstance(error, httpx.TransportError):
                    circuit.observe(url, 0)
                retryable = isinstance(error, httpx.TransportError) or (
                    isinstance(error, PublicResponseError)
                    and error.status in (408, 429, 500, 502, 503, 504)
                )
                if not retryable or attempt:
                    break
                from .usgs_lidar_sources import retry_delay

                delay = max(
                    circuit.remaining(url),
                    retry_delay(error, attempt)
                    if isinstance(error, PublicResponseError)
                    else 1,
                )
                if time.monotonic() + delay >= deadline or delay > 60:
                    break
                time.sleep(delay)
    raise ValueError(
        "No verified final OISST day " + str(day) + ": " + json.dumps(failures)
    )


def acquire_series(days, bounds, *, root=None, session=None):
    """All dates must be present; no partial result or synthetic fill."""
    from contextlib import nullcontext

    if not 4 <= len(days) <= 24 or sorted(set(days)) != list(days):
        raise ValueError("OISST requires distinct ordered approved days.")
    root = Path(root) if root is not None else cache_root()
    manager = (
        nullcontext(session)
        if session is not None
        else httpx.Client(
            timeout=httpx.Timeout(45, connect=10), follow_redirects=False
        )
    )
    grid = None
    frames = []
    receipts = []
    failures = []
    from .provider_health import Circuit

    circuit = Circuit()
    deadline = time.monotonic() + 600
    with manager as http:
        for day in days:
            actual, frame, receipt, errors = acquire_daily(
                http, day, bounds, root, deadline, circuit=circuit
            )
            if grid is None:
                grid = actual
            elif grid != actual:
                raise ValueError("OISST daily native grids differ.")
            frames.append(frame)
            receipts.append(receipt)
            failures.extend(errors)
    stack = np.stack(frames)
    if not np.isfinite(stack).all(axis=0).any():
        raise ValueError("No common complete NOAA temporal cell.")
    if any(
        np.array_equal(stack[i], stack[j], equal_nan=True)
        for i in range(len(stack))
        for j in range(i)
    ):
        raise ValueError(
            "Duplicate NOAA observation grids cannot replace distinct dates."
        )
    return (
        grid,
        stack,
        {
            "dataset": DATASET,
            "endpoint": "official_final_daily_archive",
            "native_daily_receipts": receipts,
            "failed_requests": failures,
            "cache_hits": sum(r["cache"] == "verified_hit" for r in receipts),
        },
    )
