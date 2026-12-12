"""Independent real NOAA OISST daily time-series admission.

NOAA/NCEI OISST v2.1 final 0.25-degree daily analysed SST, not raw
individual in-situ observations. Fixed date schedules and open-ocean AOI
are selected before analysis; no interpolation across time or substitution
of missing frames. Both mirrors expose the same published product.
"""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import csv
from datetime import date, timedelta, datetime, timezone
import io
from urllib.parse import quote

import numpy as np

DATASET = "oisst_rclone_LonPM180"
SERVERS = (
    "https://upwell.pfeg.noaa.gov/erddap/griddap/",
    "https://coastwatch.pfeg.noaa.gov/erddap/griddap/",
)
from tooling.research_public_specialty import (
    SST_CENTER as CENTER,
    SST_SIDE as SIDE,
    SST_CELL as CELL,
    SST_EPSG as EPSG,
    SST_QUERY_BOUNDS,
    complete_multiscale_support,
)

REGULAR_TOOLS = {
    "raster_trend",
    "raster_forecast",
    "raster_temporal_persistence",
    "raster_temporal_inference",
}
SEASONAL_TOOL = "raster_seasonal_break"


def dates_for(kind):
    if kind == "regular":
        start = date(2022, 4, 1)
        step = 16
        count = 16
    elif kind == "seasonal":
        start = date(2019, 1, 1)
        step = 91
        count = 16
    else:
        raise ValueError("Unknown temporal case")
    return [start + timedelta(days=i * step) for i in range(count)]


def query_for(days):
    if len(days) < 2:
        raise ValueError("Need at least two dates")
    step = (days[1] - days[0]).days
    if step < 1 or any((b - a).days != step for a, b in zip(days, days[1:])):
        raise ValueError("Explicit regular dates required")
    selection = f"[({days[0]}T12:00:00Z):{step}:({days[-1]}T12:00:00Z)]"
    suffix = selection + "[(0)]" + SST_QUERY_BOUNDS
    return "sst" + suffix + ",err" + suffix


def parse_series(raw, days):
    """Read actual dates and full native grid; never squeeze missing dates."""
    from tooling.research_public_specialty import csv_grid

    rows = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    header = next(rows)
    units = next(rows)
    if (
        len(set(header)) != len(header)
        or len(units) != len(header)
        or "time" not in header
    ):
        raise ValueError("Invalid NOAA time-series header")
    index = header.index("time")
    grouped = {day: [] for day in days}
    for row in rows:
        if len(row) != len(header):
            raise ValueError("Malformed NOAA time-series row")
        when = datetime.fromisoformat(row[index].replace("Z", "+00:00"))
        if when.tzinfo is None:
            raise ValueError("NOAA timestamp lacks timezone")
        when = when.astimezone(timezone.utc)
        if when.date() not in grouped or (
            when.hour,
            when.minute,
            when.second,
            when.microsecond,
        ) != (12, 0, 0, 0):
            raise ValueError("Unexpected NOAA observation date or time")
        group = grouped[when.date()]
        group.append(row)
        if len(group) > 4096:
            raise ValueError("NOAA daily grid exceeds budget")
    frames = []
    grid = None
    for day in days:
        if not grouped[day]:
            raise ValueError("Missing NOAA observation " + str(day))
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(header)
        writer.writerow(units)
        writer.writerows(grouped[day])
        xs, ys, data, when = csv_grid(
            buf.getvalue().encode(), ("sst", "err"), day
        )
        if grid is None:
            grid = (xs, ys)
        elif grid != (xs, ys):
            raise ValueError("NOAA daily source grids differ")
        good = (
            np.isfinite(data).all(axis=0)
            & (data[0] >= -3)
            & (data[0] <= 45)
            & (data[1] > 0)
            & (data[1] <= 10)
        )
        frame = np.where(good, data[0], np.nan)
        if not np.isfinite(frame).any():
            raise ValueError("No quality-supported NOAA SST on " + str(day))
        frames.append(frame)
    stack = np.stack(frames)
    if not np.isfinite(stack).all(axis=0).any():
        raise ValueError("No common complete NOAA temporal cell")
    if any(
        np.array_equal(stack[i], stack[j], equal_nan=True)
        for i in range(len(stack))
        for j in range(i)
    ):
        raise ValueError(
            "Duplicate NOAA observation grids cannot replace distinct dates"
        )
    return grid, stack


def acquire(http, folder, days):
    from tooling.research_public_specialty import fetch
    from tooling.research_public_sources import save, safe_error
    from tooling.atlas_render_runtime import digest_file
    from time import sleep

    query = query_for(days)
    errors = []
    for server in SERVERS:
        url = server + DATASET + ".csv?" + quote(query, safe=":,")
        for attempt in range(2):
            try:
                raw = fetch(http, url, 4_000_000)
                grid, stack = parse_series(raw, days)
                path = folder / "observations.csv"
                path.write_bytes(raw)
                save(
                    folder / "acquisition.json",
                    {
                        "dataset": DATASET,
                        "endpoint": server,
                        "query": query,
                        "sha256": digest_file(path),
                        "dates": [str(day) for day in days],
                        "failed_requests": errors,
                    },
                )
                return grid, stack, path
            except Exception as error:
                errors.append(
                    {
                        "endpoint": server,
                        "attempt": attempt + 1,
                        "detail": safe_error(error),
                    }
                )
                if attempt == 0:
                    sleep(1)
    save(folder / "acquisition-rejected.json", errors)
    raise ValueError("NOAA OISST mirrors failed: " + str(errors))


def oisst_temporal_cases(client, folder, identity, pending):
    import httpx
    import rasterio
    from rasterio.transform import from_origin
    from tooling.research_public_specialty import write_grid, project_bands
    from tooling.research_public_sources import case, spec, save, metric_area, safe_error
    from tooling.atlas_render_runtime import digest_file

    folder.mkdir(parents=True, exist_ok=True)
    area = metric_area(CENTER, SIDE, EPSG)
    failures = []
    with httpx.Client(
        timeout=httpx.Timeout(45, connect=10), follow_redirects=False
    ) as http:
        for kind, targets in (
            ("regular", REGULAR_TOOLS),
            ("seasonal", {SEASONAL_TOOL}),
        ):
            if not pending.intersection(targets):
                continue
            work = folder / kind
            work.mkdir()
            try:
                days = dates_for(kind)
                (xs, ys), stack, csv_path = acquire(http, work, days)
                native = work / "native-sst.tif"
                target = work / "sst-timeseries.tif"
                names = ["NOAA OISST " + str(day) for day in days]
                write_grid(
                    native,
                    stack,
                    "EPSG:4326",
                    from_origin(xs[0] - 0.125, ys[0] + 0.125, 0.25, 0.25),
                    names,
                )
                project_bands(native, target, CENTER, SIDE, CELL, EPSG, names)
                support = complete_multiscale_support(target)
                with rasterio.open(target, "r+") as ds:
                    complete = np.isfinite(ds.read()).all(axis=0)
                    if complete.sum() < 16:
                        raise ValueError(
                            "Insufficient common complete NOAA projected support"
                        )
                    ds.update_tags(
                        SOURCE_COLLECTION=DATASET,
                        QUANTITY="analysed sea surface temperature",
                        NATIVE_GRID="0.25 degree",
                        ALIGNMENT_METHOD="nearest",
                    )
                    for i, day in enumerate(days, 1):
                        ds.update_tags(
                            i, date=str(day), SOURCE_COLLECTION=DATASET
                        )
                        ds.set_band_unit(i, "degree_C")
                save(
                    work / "stack-receipt.json",
                    {
                        "dataset": DATASET,
                        "csv_sha256": digest_file(csv_path),
                        "native_sha256": digest_file(native),
                        "output_sha256": digest_file(target),
                        "dates": [str(day) for day in days],
                        "time_semantics": "actual daily OISST analysis at 12 UTC",
                        "native_resolution_degrees": 0.25,
                        "derived_cell_m": CELL,
                        "resampling": "nearest",
                        "quality": "finite SST in [-3,45] C; finite published error SD in (0,10] C",
                        "complete_projected_cells": int(complete.sum()),
                        "multiscale_support": support,
                        "scope": "Daily analysed SST; no time interpolation, no increased native resolution or independent field accuracy claim.",
                    },
                )
                src = spec(
                    target,
                    "raster",
                    "NOAA/NCEI OISST v2.1 final analysed SST; actual dated observations and published error screening",
                )
                cfg = {
                    "raster_config": {
                        "mode": "timeseries",
                        "bands": list(range(1, len(days) + 1)),
                        "unit": "degree_C",
                        "semantics_confirmed": True,
                        "times_days": [
                            float((day - days[0]).days) for day in days
                        ],
                    }
                }
                if kind == "regular":
                    tools = sorted(
                        pending.intersection(
                            REGULAR_TOOLS - {"raster_temporal_inference"}
                        )
                    )
                    if tools:
                        yield case(
                            "public-oisst-temporal",
                            "temporal",
                            area,
                            {"image": src},
                            cfg,
                            tools=tools,
                            parameters={
                                "raster_temporal_persistence": {
                                    "threshold": 25.0
                                }
                            }
                            if "raster_temporal_persistence" in tools
                            else None,
                        )
                    if "raster_temporal_inference" in pending:
                        yield case(
                            "public-oisst-inference",
                            "seasonal",
                            area,
                            {"image": src},
                            cfg,
                            tools=["raster_temporal_inference"],
                        )
                else:
                    yield case(
                        "public-oisst-seasonal-break",
                        "seasonal",
                        area,
                        {"image": src},
                        cfg,
                        tools=[SEASONAL_TOOL],
                        parameters={SEASONAL_TOOL: {"period": 365.25}},
                    )
            except Exception as error:
                failures.append({"profile": kind, "detail": safe_error(error)})
    if failures:
        save(folder / "rejected.json", failures)
        raise ValueError("Independent OISST profiles blocked: " + str(failures))
