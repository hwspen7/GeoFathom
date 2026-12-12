"""Specialized public inputs for hydrology, fusion, hyperspectral and complex SAR.

No substitution of intensity SAR, simulated spectra or fabricated uncertainty.
Conditional model parameters are distinguished from observed source values.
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
from datetime import datetime, date, timezone
import gzip
import io
import json
import os
from pathlib import Path
import re
from time import monotonic
from urllib.parse import quote, urlsplit, urljoin

import numpy as np
from shapely.geometry import box, mapping, shape
from shapely.ops import transform
from pyproj import CRS, Transformer
from tooling.atlas_render_runtime import digest_file


def fetch(client, url, limit, *, params=None):
    raw = bytearray()
    start = monotonic()
    with client.stream("GET", url, params=params, follow_redirects=False) as r:
        if r.is_error or r.is_redirect:
            raise ValueError("Source HTTP status " + str(r.status_code))
        for chunk in r.iter_bytes():
            raw.extend(chunk)
            if len(raw) > limit or monotonic() - start > 120:
                raise ValueError("Source response exceeds acquisition budget")
    if not raw:
        raise ValueError("Empty public source")
    return bytes(raw)


def write_grid(path, values, crs, affine, names):
    import rasterio

    a = np.asarray(values, dtype=np.float64)
    if (
        a.ndim != 3
        or len(names) != len(a)
        or not np.isfinite(a).all(axis=0).any()
    ):
        raise ValueError("No complete real-source grid support")
    if a.nbytes > 48 * 1024**2 or np.isinf(a).any():
        raise ValueError("Invalid or oversized source grid")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        count=a.shape[0],
        height=a.shape[1],
        width=a.shape[2],
        dtype="float64",
        crs=crs,
        transform=affine,
        nodata=np.nan,
        compress="deflate",
    ) as ds:
        ds.write(a)
        for j, name in enumerate(names, 1):
            ds.set_band_description(j, name)


def project_bands(src, dst, center, side, cell, epsg, names):
    import rasterio
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_origin

    x, y = Transformer.from_crs("EPSG:4326", epsg, always_xy=True).transform(
        *center
    )
    n = int(round(side / cell))
    if not 2 <= n <= 500:
        raise ValueError("Invalid derived grid budget")
    grid = from_origin(x - n * cell / 2, y + n * cell / 2, cell, cell)
    with rasterio.open(src) as ds:
        data = np.full((ds.count, n, n), np.nan)
        for k in range(ds.count):
            reproject(
                ds.read(k + 1),
                data[k],
                src_transform=ds.transform,
                src_crs=ds.crs,
                dst_transform=grid,
                dst_crs=f"EPSG:{epsg}",
                src_nodata=np.nan,
                dst_nodata=np.nan,
                resampling=Resampling.nearest,
            )
    write_grid(dst, data, f"EPSG:{epsg}", grid, names)


def csv_grid(raw, fields, day):
    """Validate actual coordinate and observation identities from ERDDAP CSV."""
    stream = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    header = next(stream)
    units = next(stream)
    keys = ["time", "latitude", "longitude", *fields]
    if not all(k in header for k in keys):
        raise ValueError("ERDDAP variable identity differs")
    if (
        units[header.index("latitude")] != "degrees_north"
        or units[header.index("longitude")] != "degrees_east"
    ):
        raise ValueError("ERDDAP coordinate units differ")
    if any(
        units[header.index(k)]
        not in ("degree_C", "degrees_C", "degree Celsius")
        for k in fields
    ):
        raise ValueError("ERDDAP temperature or uncertainty units differ")
    records = {}
    times = set()
    for r in stream:
        if len(r) != len(header):
            raise ValueError("Malformed ERDDAP row")
        get = lambda k: r[header.index(k)]
        when = datetime.fromisoformat(get("time").replace("Z", "+00:00"))
        times.add(when.isoformat())
        if when.date() != day:
            raise ValueError("ERDDAP observation day differs")
        lat, lon = float(get("latitude")), float(get("longitude"))
        if (
            not (-90 <= lat <= 90 and -180 <= lon <= 180)
            or (lat, lon) in records
        ):
            raise ValueError("Duplicate or invalid ERDDAP cell")
        records[lat, lon] = [float(get(k)) for k in fields]
        if len(records) > 4096:
            raise ValueError("ERDDAP subset exceeds cell budget")
    ys = sorted({k[0] for k in records}, reverse=True)
    xs = sorted({k[1] for k in records})
    if (
        len(times) != 1
        or len(xs) < 3
        or len(ys) < 3
        or len(records) != len(xs) * len(ys)
    ):
        raise ValueError("Incomplete ERDDAP rectilinear grid")
    if not np.allclose(np.diff(xs), 0.25, rtol=0, atol=1e-9) or not np.allclose(
        np.diff(ys), -0.25, rtol=0, atol=1e-9
    ):
        raise ValueError("Expected native quarter-degree SST grid")
    a = np.array(
        [[records[y, x] for x in xs] for y in ys], dtype=float
    ).transpose(2, 0, 1)
    return xs, ys, a, next(iter(times))


# Keep the native-resolution analysis cell size, enlarge the actual AOI.
SST_CENTER = (-50.5, 10.5)
SST_CELL = 28000
SST_SIDE = 336000
SST_EPSG = 32622
SST_QUERY_BOUNDS = "[(8.625):(12.375)][(-52.375):(-48.625)]"


def complete_multiscale_support(path):
    """Require common finite full 9x9 support; never pad or fill observations."""
    import rasterio

    with rasterio.open(path) as ds:
        shape = ds.shape
        common = np.isfinite(ds.read()).all(axis=0)
    if min(shape) < 9:
        raise ValueError(
            f"Multiscale source requires at least 9x9 actual cells; got {shape}"
        )
    windows = np.lib.stride_tricks.sliding_window_view(common, (9, 9))
    count = int(windows.all(axis=(-1, -2)).sum())
    if count < 4:
        raise ValueError(
            f"Insufficient complete 9x9 common source windows: {count}"
        )
    return {
        "grid_shape": list(shape),
        "complete_common_cells": int(common.sum()),
        "complete_9x9_centers": count,
        "required_window_cells": [3, 9],
    }


def fusion_cases(client, folder, identity):
    from tooling.research_public_sources import case, spec, save, metric_area
    import httpx
    from rasterio.transform import from_origin

    folder.mkdir(parents=True, exist_ok=True)
    day = date(2024, 7, 15)
    # Both products provide daily 0.25-degree estimates and actual product
    # error standard deviations. They share some input sensors: correlation
    # is a conditional model choice, not measured independence.
    datasets = (
        (
            "oisst_rclone_LonPM180",
            ("sst", "err"),
            "12:00:00Z",
            "[(0)]",
            (
                "https://upwell.pfeg.noaa.gov/erddap/griddap/",
                "https://coastwatch.pfeg.noaa.gov/erddap/griddap/",
            ),
        ),
        (
            "jplMURSST42",
            ("analysed_sst", "analysis_error"),
            "09:00:00Z",
            "",
            (
                "https://coastwatch.pfeg.noaa.gov/erddap/griddap/",
                "https://upwell.pfeg.noaa.gov/erddap/griddap/",
            ),
        ),
    )
    observed = []
    with httpx.Client(
        timeout=httpx.Timeout(45, connect=10), follow_redirects=False
    ) as http:
        for name, fields, clock, depth, servers in datasets:
            suffix = f"[({day.isoformat()}T{clock})]" + depth + SST_QUERY_BOUNDS
            query = ",".join(k + suffix for k in fields)
            errors = []
            for server in servers:
                try:
                    url = server + name + ".csv?" + quote(query, safe=":,")
                    raw = fetch(http, url, 2_000_000)
                    xs, ys, data, when = csv_grid(raw, fields, day)
                    break
                except Exception as error:
                    errors.append({"server": server, "error": str(error)[:300]})
            else:
                raise ValueError(
                    "Unable to acquire " + name + ": " + str(errors)
                )
            path = folder / (name + ".csv")
            path.write_bytes(raw)
            save(
                folder / (name + "-receipt.json"),
                {
                    "endpoint": server,
                    "dataset": name,
                    "query": query,
                    "sha256": digest_file(path),
                    "failed_endpoints": errors,
                },
            )
            good = (
                np.isfinite(data).all(axis=0)
                & (data[0] >= -3)
                & (data[0] <= 45)
                & (data[1] > 0)
                & (data[1] <= 10)
            )
            data[:, ~good] = np.nan
            observed.append((xs, ys, data, when, digest_file(path), name))
    a, b = observed
    if a[:2] != b[:2]:
        raise ValueError("Daily SST product grids differ")
    stack = np.stack([a[2][0], b[2][0], a[2][1], b[2][1]])
    names = [
        "NOAA OISST",
        "NASA MUR",
        "OISST published error SD",
        "MUR published error SD",
    ]
    raw = folder / "native-sst.tif"
    write_grid(
        raw,
        stack,
        "EPSG:4326",
        from_origin(a[0][0] - 0.125, a[1][0] + 0.125, 0.25, 0.25),
        names,
    )
    target = folder / "sst-fusion.tif"
    center = SST_CENTER
    side = SST_SIDE
    cell = SST_CELL
    epsg = SST_EPSG
    project_bands(raw, target, center, side, cell, epsg, names)
    support = complete_multiscale_support(target)
    save(
        folder / "source-receipt.json",
        {
            "products": [
                {"id": r[5], "date": r[3], "csv_sha256": r[4]} for r in observed
            ],
            "output_sha256": digest_file(target),
            "native_grid_degrees": 0.25,
            "derived_grid_m": cell,
            "multiscale_support": support,
            "correlation": 0.5,
            "scope": "Same-day analysed SST comparison; correlation 0.5 is a declared scenario, not measured; shared sensors and definition differences may cause bias.",
        },
    )
    yield case(
        "public-sst-fusion",
        "fusion_uncertainty",
        metric_area(center, side, epsg),
        {
            "image": spec(
                target,
                "raster",
                "NOAA OISST and NASA MUR daily analysed SST and published error standard deviations; conditional correlation",
            )
        },
        {
            "raster_config": {
                "mode": "multiband",
                "bands": [1, 2, 3, 4],
                "unit": "degree_C",
                "semantics_confirmed": True,
            }
        },
        {"sensor_fusion": {"correlation": 0.5}},
    )


def runoff_cases(client, folder, identity):
    from tooling.research_public_sources import case, spec, save, metric_area, catalog_crop, recode
    import httpx
    import rasterio
    from rasterio.windows import Window, from_bounds
    from imagery.harmonize import align

    folder.mkdir(parents=True, exist_ok=True)
    center = (-83.085, 40.105)
    area = metric_area(center, 1500)
    cover = folder / "cover.tif"
    catalog_crop(
        "io-lulc-annual-v02",
        "data",
        area,
        "2021-01-01T00:00:00Z/2021-12-31T23:59:59Z",
        cover,
        classes=[1, 2, 4, 5, 7, 8, 9, 10, 11],
    )
    # TR-55 conditional HSG B and AMC II: woods good, row crops straight
    # row good, range good. Other classes excluded rather than guess soil,
    # wetland or impervious fraction. This is an explicit scenario model.
    cn = folder / "curve-number.tif"
    lookup = {2: 55, 5: 78, 11: 61}
    recode(cover, cn, lookup)
    day = "2021.07.17"
    rel = f"global_daily/tifs/p05/2021/chirps-v2.0.{day}.tif.gz"
    roots = [
        "https://data.chc.ucsb.edu/products/CHIRPS/v2.0/",
        "https://data.chc.ucsb.edu/products/CHIRPS-2.0/",
    ]
    compressed = None
    url = None
    errors = []
    with httpx.Client(
        timeout=httpx.Timeout(45, connect=10), follow_redirects=False
    ) as http:
        for root in roots:
            try:
                url = root + rel
                compressed = fetch(http, url, 64 * 1024**2)
                break
            except Exception as e:
                errors.append(str(e))
    if compressed is None:
        raise ValueError(
            "CHIRPS daily precipitation unavailable: " + str(errors)
        )
    archive = folder / "rain.tif.gz"
    archive.write_bytes(compressed)
    full = folder / "rain-original.tif"
    n = 0
    with (
        gzip.GzipFile(fileobj=io.BytesIO(compressed)) as source,
        full.open("xb") as out,
    ):
        while chunk := source.read(1024 * 1024):
            n += len(chunk)
            if n > 256 * 1024**2:
                raise ValueError("CHIRPS expanded file exceeds budget")
            out.write(chunk)
    cropped = folder / "rain-crop.tif"
    with rasterio.open(full) as ds:
        f = from_bounds(*shape(area).bounds, transform=ds.transform)
        import math

        col, row = math.floor(f.col_off) - 2, math.floor(f.row_off) - 2
        win = Window(
            col,
            row,
            math.ceil(f.col_off + f.width) + 2 - col,
            math.ceil(f.row_off + f.height) + 2 - row,
        )
        if (
            col < 0
            or row < 0
            or win.col_off + win.width > ds.width
            or win.row_off + win.height > ds.height
        ):
            raise ValueError("Rainfall study outside source")
        values = (
            ds.read(1, window=win, masked=True)
            .astype(np.float64)
            .filled(np.nan)
        )
        values[values < 0] = np.nan
        write_grid(
            cropped,
            values[None],
            ds.crs,
            ds.window_transform(win),
            ["CHIRPS daily rainfall mm"],
        )
    rain = folder / "rain-aligned.tif"
    save(
        folder / "rain-alignment.json",
        align(
            cropped,
            cn,
            rain,
            kind="continuous",
            method="nearest",
            minimum_valid_fraction=0.9,
        ),
    )
    target = folder / "runoff-input.tif"
    with rasterio.open(rain) as a, rasterio.open(cn) as b:
        v = a.read(1)
        q = b.read(1)
        valid = np.isfinite(v) & np.isfinite(q)
        if not np.any(valid & (v > 0)):
            raise ValueError("No positive rainfall in admitted scenario cells")
        write_grid(
            target,
            np.stack([np.where(valid, v, np.nan), np.where(valid, q, np.nan)]),
            a.crs,
            a.transform,
            ["Rainfall mm", "Conditional TR-55 CN"],
        )
    save(
        folder / "runoff-receipt.json",
        {
            "rain_url": url,
            "source_sha256": digest_file(archive),
            "raw_sha256": digest_file(full),
            "cover_sha256": digest_file(cover),
            "output_sha256": digest_file(target),
            "curve_numbers": lookup,
            "reference": "USDA NRCS TR-55, Table 2-2; HSG B, antecedent condition II",
            "scope": "Actual daily precipitation estimate and observed mapped land cover; soil and cover condition assumptions are conditional, not measured soil data; coarse rainfall grid does not gain resolution.",
        },
    )
    full.unlink()
    yield case(
        "public-distributed-runoff",
        "rainfall_cn",
        area,
        {
            "image": spec(
                target,
                "raster",
                "CHIRPS daily rainfall estimate and TR-55 conditional curve-number mapping",
            )
        },
        {
            "raster_config": {
                "mode": "multiband",
                "bands": [1, 2],
                "unit": "mm and curve number",
                "semantics_confirmed": True,
            }
        },
    )


def neon_clear_weather(values, shape):
    """NEON rev .001 RGB stoplight and rev .002 scalar quality codes.

    Official NEON documentation: green (0,255,0) means <10% cloud.
    Never reduce RGB by comparing just one channel or by averaging.
    """
    v = np.asarray(values)
    if v.shape == shape:
        return v == 1
    if v.shape == (*shape, 3):
        return np.all(v == [0, 255, 0], axis=-1)
    raise ValueError("Unexpected NEON weather-quality grid shape")


def hyperspectral_cases(client, folder, identity):
    from tooling.research_public_sources import case, spec, save
    import httpx
    import h5py
    from rasterio.transform import from_origin
    from imagery.fusion_ranges import RangeReader

    folder.mkdir(parents=True, exist_ok=True)
    api = "https://data.neonscience.org/api/v0"
    product = "DP3.30006.001"
    site = "SJER"
    filename = "NEON_D17_SJER_DP3_257000_4112000_reflectance.h5"
    token = os.getenv("NEON_API_TOKEN")
    if not token:
        raise ValueError(
            "NEON API token required for authenticated hyperspectral data downloads; configure NEON_API_TOKEN"
        )
    headers = {"X-API-Token": token}
    with httpx.Client(
        timeout=httpx.Timeout(45, connect=10),
        follow_redirects=False,
        headers=headers,
    ) as meta:
        product_doc = json.loads(
            fetch(meta, api + "/products/" + product, 4 * 1024**2)
        )["data"]
        months = sorted(
            m
            for s in product_doc["siteCodes"]
            if s["siteCode"] == site
            for m in s["availableMonths"]
            if m.startswith("2021-")
        )
        selected = None
        for month in months[:12]:
            listing = json.loads(
                fetch(
                    meta,
                    api + "/data/" + product + "/" + site + "/" + month,
                    16 * 1024**2,
                )
            )["data"]
            matching = [f for f in listing["files"] if f["name"] == filename]
            if len(matching) == 1:
                selected = matching[0]
                break
        if selected is None:
            raise ValueError("Published NEON tutorial tile not available")
    url = selected["url"]
    u = urlsplit(url)
    if (
        u.scheme != "https"
        or u.netloc != "storage.googleapis.com"
        or not u.path.startswith(
            ("/neon-aop-products/", "/neon-aop-provisional-products/")
        )
        or not u.path.endswith("/" + filename)
    ):
        raise ValueError("NEON object origin or filename differs")
    with httpx.Client(
        timeout=httpx.Timeout(35, connect=10), follow_redirects=False
    ) as http:
        with RangeReader(
            http,
            url,
            folder / "ranges",
            expected_size=int(selected["size"]),
            byte_budget=160 * 1024**2,
            block_bytes=1048576,
        ) as reader:
            with h5py.File(reader, "r", driver="fileobj") as h:
                root = h[site + "/Reflectance"]
                md = root["Metadata"]
                sp = md["Spectral_Data"]
                coords = md["Coordinate_System"]
                wave = np.asarray(sp["Wavelength"][...], dtype=float).reshape(
                    -1
                )
                idx = np.flatnonzero((wave >= 650) & (wave <= 720))
                if not 6 <= len(idx) <= 20 or not np.all(
                    np.diff(wave[idx]) > 0
                ):
                    raise ValueError("NEON wavelength band contract differs")
                data = root["Reflectance_Data"]
                epsg = int(coords["EPSG Code"][()])
                info = coords["Map_Info"][()].decode("utf-8").split(",")
                if (
                    info[0].strip() != "UTM"
                    or float(info[1]) != 1
                    or float(info[2]) != 1
                ):
                    raise ValueError(
                        "NEON native map origin convention differs"
                    )
                x0, y0, dx, dy = map(float, info[3:7])
                if (
                    not dx > 0
                    or not dy > 0
                    or not CRS.from_epsg(epsg).is_projected
                ):
                    raise ValueError("NEON grid not metric")
                hgt, wd, bands = data.shape
                if bands != len(wave) or min(hgt, wd) < 64:
                    raise ValueError("NEON reflectance cube shape differs")
                r, c = hgt // 2 - 16, wd // 2 - 16
                scale = float(
                    np.asarray(data.attrs["Scale_Factor"]).reshape(-1)[0]
                )
                nodata = float(
                    np.asarray(data.attrs["Data_Ignore_Value"]).reshape(-1)[0]
                )
                if scale <= 0:
                    raise ValueError("NEON calibration invalid")
                raw = np.asarray(
                    data[r : r + 32, c : c + 32, idx.tolist()], dtype=float
                )
                qa = md["Ancillary_Imagery"]
                clear = (
                    np.asarray(
                        qa["Haze_Cloud_Water_Map"][r : r + 32, c : c + 32]
                    )
                    == 5
                )
                if clear.shape != raw.shape[:2]:
                    raise ValueError(
                        "NEON land quality grid differs from native reflectance window"
                    )
                weather = neon_clear_weather(
                    qa["Weather_Quality_Indicator"][r : r + 32, c : c + 32],
                    raw.shape[:2],
                )
                values = raw / scale
                values[
                    (raw == nodata)
                    | (values < 0)
                    | (values > 1)
                    | ~np.isfinite(values)
                ] = np.nan
                values[~(clear & weather)] = np.nan
                if not np.any(np.all(np.isfinite(values), axis=-1)):
                    raise ValueError(
                        "NEON window contains no complete quality-screened spectrum"
                    )
                target = folder / "reflectance.tif"
                affine = from_origin(x0 + c * dx, y0 - r * dy, dx, dy)
                write_grid(
                    target,
                    values.transpose(2, 0, 1),
                    f"EPSG:{epsg}",
                    affine,
                    [f"{v:.5f} nm" for v in wave[idx]],
                )
                bounds = box(
                    x0 + c * dx,
                    y0 - (r + 32) * dy,
                    x0 + (c + 32) * dx,
                    y0 - r * dy,
                )
                area = mapping(
                    transform(
                        Transformer.from_crs(
                            epsg, "EPSG:4326", always_xy=True
                        ).transform,
                        bounds.buffer(-max(dx, dy)),
                    )
                )
            receipt = reader.receipt()
    save(
        folder / "neon-receipt.json",
        {
            "product": product,
            "name": filename,
            "metadata": {
                "size": selected["size"],
                "crc32c": selected.get("crc32c"),
            },
            "range_receipt": receipt,
            "source_bands": idx.tolist(),
            "wavelengths_nm": wave[idx].tolist(),
            "scale": scale,
            "quality": {
                "clear_land_code": 5,
                "weather_code": 1,
                "weather_rgb": [0, 255, 0],
            },
            "output_sha256": digest_file(target),
            "native_window": [r, c, 32, 32],
        },
    )
    yield case(
        "public-hyperspectral",
        "hyperspectral",
        area,
        {
            "image": spec(
                target,
                "raster",
                "NEON L3 native calibrated hyperspectral reflectance, actual wavelengths and quality masks",
            )
        },
        {
            "raster_config": {
                "mode": "multiband",
                "bands": list(range(1, len(idx) + 1)),
                "unit": "reflectance",
                "semantics_confirmed": True,
                "wavelengths_nm": wave[idx].tolist(),
            }
        },
    )


OPERA_NAME = re.compile(
    r"^OPERA_L2_CSLC-S1_(T\d{3}-\d+-IW[123])_(\d{8}T\d{6}Z)_\d{8}T\d{6}Z_S1[ABC]_VV_(v\d+\.\d+)(?:\.h5)?$"
)


def choose_opera_pair(entries):
    groups = {}
    for e in entries:
        name = e.get("producer_granule_id") or e.get("title", "")
        match = OPERA_NAME.fullmatch(name)
        if not match:
            continue
        burst, when, version = match.groups()
        links = []
        for l in e.get("links", []):
            url = l.get("href", "")
            u = urlsplit(url)
            if (
                not l.get("inherited")
                and u.scheme == "https"
                and u.netloc in ASF_DATA_HOSTS
                and u.path.endswith("/" + name.removesuffix(".h5") + ".h5")
                and not u.query
            ):
                links.append(url)
        if links:
            groups.setdefault((burst, version), {})[when] = {
                "name": name,
                "date": when,
                "url": sorted(links)[0],
                "cmr_id": e.get("id"),
            }
    options = [(k, sorted(v.items())) for k, v in groups.items() if len(v) >= 2]
    if not options:
        raise ValueError(
            "No same-burst, same-version VV pair with distinct actual dates"
        )
    key, entries = sorted(options, key=lambda r: r[0])[0]
    return key, [entries[0][1], entries[1][1]]


def opera_identity(h, item):
    """Match actual HDF5 sensing metadata to the CMR-selected granule."""
    match = OPERA_NAME.fullmatch(item["name"])
    if not match:
        raise ValueError("Invalid OPERA granule identity")

    def read(name):
        raw = h["identification"][name][()]
        if isinstance(raw, (bytes, np.bytes_)):
            return raw.decode("utf-8").strip()
        return str(raw).strip()

    burst = read("burst_id").upper().replace("_", "-")
    observed = datetime.fromisoformat(
        read("zero_doppler_start_time").replace("Z", "+00:00")
    )
    if observed.tzinfo is not None:
        observed = observed.astimezone(timezone.utc)
    when = observed.strftime("%Y%m%dT%H%M%SZ")
    if burst != match[1] or when != match[2] or when != item["date"]:
        raise ValueError(
            "OPERA internal burst or acquisition time differs from CMR selection"
        )
    return {"burst": burst, "date": when}


def opera_grid(h, center):
    from rasterio.transform import from_origin

    g = h["data"]
    x = np.asarray(g["x_coordinates"][...], dtype=float)
    y = np.asarray(g["y_coordinates"][...], dtype=float)
    if (
        x.ndim != 1
        or y.ndim != 1
        or min(len(x), len(y)) < 64
        or max(len(x), len(y)) > 50000
    ):
        raise ValueError("Unexpected CSLC coordinate axis")
    dx = float(g["x_spacing"][()])
    dy = float(g["y_spacing"][()])
    if not (
        dx > 0
        and dy < 0
        and np.allclose(np.diff(x), dx, rtol=0, atol=1e-5)
        and np.allclose(np.diff(y), dy, rtol=0, atol=1e-5)
    ):
        raise ValueError("CSLC coordinate spacing differs")
    epsg = int(g["projection"].attrs["epsg_code"])
    xx, yy = Transformer.from_crs("EPSG:4326", epsg, always_xy=True).transform(
        *center
    )
    c = int(np.argmin(np.abs(x - xx))) - 32
    r = int(np.argmin(np.abs(y - yy))) - 32
    if (
        r < 0
        or c < 0
        or r + 64 > len(y)
        or c + 64 > len(x)
        or abs(x[c + 32] - xx) > dx
        or abs(y[r + 32] - yy) > -dy
    ):
        raise ValueError("Fixed geographic SAR window not covered")
    ds = g["VV"]
    if ds.shape != (len(y), len(x)) or not np.issubdtype(
        ds.dtype, np.complexfloating
    ):
        raise ValueError("CSLC must contain actual complex VV values")
    z = np.asarray(ds[r : r + 64, c : c + 64], dtype=np.complex128)
    z[(~np.isfinite(z)) | (np.abs(z) == 0)] = np.nan + 1j * np.nan
    return epsg, from_origin(x[c] - dx / 2, y[r] - dy / 2, dx, -dy), z


ASF_DATA_HOSTS = frozenset(
    (
        "cumulus.asf.earthdatacloud.nasa.gov",
        "cumulus.asf.alaska.edu",
        "datapool.asf.alaska.edu",
    )
)
EARTHDATA_HOST = "urs.earthdata.nasa.gov"


def nasa_redirect(url):
    """Only specific ASF/EDL origins or signed AWS delivery; no userinfo."""
    u = urlsplit(url)
    host = u.hostname or ""
    if (
        u.scheme != "https"
        or u.username
        or u.password
        or u.fragment
        or u.netloc != host
    ):
        raise ValueError("Unapproved NASA data URL")
    if host in ASF_DATA_HOSTS or host == EARTHDATA_HOST:
        return host
    if host.endswith(".cloudfront.net") or host.endswith(".amazonaws.com"):
        return host
    raise ValueError("Unapproved NASA data redirect host: " + host[:160])


def resolve_range(client, url, token):
    """Preserve the EDL session and restrict credentials to explicit origins."""
    visited = set()
    for _ in range(10):
        host = nasa_redirect(url)
        if url in visited:
            raise ValueError(
                "Earthdata login redirect loop; confirm ASF EULA and study area"
            )
        visited.add(url)
        auth = (
            {"Authorization": "Bearer " + token}
            if token and (host in ASF_DATA_HOSTS or host == EARTHDATA_HOST)
            else {}
        )
        with client.stream(
            "GET",
            url,
            headers={
                **auth,
                "Range": "bytes=0-0",
                "Accept-Encoding": "identity",
            },
            follow_redirects=False,
        ) as response:
            if response.status_code == 206 and host != EARTHDATA_HOST:
                return url, auth
            if not response.is_redirect:
                raise ValueError(
                    "NASA Earthdata range access HTTP "
                    + str(response.status_code)
                    + " at "
                    + host
                    + "; confirm ASF data access authorization and EULA"
                )
            url = urljoin(url, response.headers["location"])
            nasa_redirect(url)
    raise ValueError("NASA data redirect budget exceeded")


def asf_cookie_login(http):
    """Optional official ASF username/password authentication, in-memory only."""
    import getpass
    import asf_search
    from copy import copy

    username = input("Earthdata username (ASF access): ").strip()
    password = getpass.getpass("Earthdata password (not stored): ")
    if not username or not password:
        raise ValueError("ASF credential login cancelled")
    try:
        with asf_search.ASFSession() as session:
            session.auth_with_creds(username, password)
            admitted = 0
            for cookie in session.cookies:
                domain = cookie.domain.lstrip(".").lower()
                if (
                    domain == "asf.alaska.edu"
                    or domain.endswith(".asf.alaska.edu")
                    or domain == "earthdata.nasa.gov"
                    or domain.endswith(".earthdata.nasa.gov")
                    or domain == "earthdatacloud.nasa.gov"
                    or domain.endswith(".earthdatacloud.nasa.gov")
                ):
                    if not cookie.is_expired():
                        http.cookies.jar.set_cookie(copy(cookie))
                        admitted += 1
            if not admitted:
                raise ValueError("No valid scoped ASF authentication cookies")
            authorization = session.headers.get("Authorization", "")
            return (
                authorization.removeprefix("Bearer ")
                if authorization.startswith("Bearer ")
                else None
            )
    except Exception:
        # Never include passwords, tokens or authentication response bodies.
        raise ValueError(
            "Official ASF credential authentication failed; confirm Earthdata account and ASF EULA"
        ) from None
    finally:
        del password


def sar_cases(client, folder, identity):
    from tooling.research_public_sources import case, spec, save
    from imagery.fusion_ranges import RangeReader
    import httpx
    import h5py
    from rasterio.transform import array_bounds

    folder.mkdir(parents=True, exist_ok=True)
    token = os.getenv("EARTHDATA_TOKEN")
    interactive = os.getenv("GEOFATHOM_ASF_INTERACTIVE") == "1"
    local_dir = os.getenv("GEOFATHOM_OPERA_DIRECTORY")
    if not token and not interactive and not local_dir:
        raise ValueError(
            "NASA Earthdata token, interactive ASF login, or operator-downloaded OPERA pair required"
        )
    center = (-83.085, 40.105)
    with httpx.Client(
        timeout=httpx.Timeout(45, connect=10), follow_redirects=False
    ) as http:
        doc = json.loads(
            fetch(
                http,
                "https://cmr.earthdata.nasa.gov/search/granules.json",
                8 * 1024**2,
                params={
                    "short_name": "OPERA_L2_CSLC-S1_V1",
                    "bounding_box": "-83.086,40.104,-83.084,40.106",
                    "temporal": "2024-06-01T00:00:00Z,2024-07-31T23:59:59Z",
                    "page_size": 100,
                },
            )
        )
        key, pair = choose_opera_pair(doc["feed"]["entry"])
        save(
            folder / "pair-selection.json",
            {"burst": key[0], "version": key[1], "pair": pair},
        )
        results = []
        receipts = []
        cookie_login = False
        for item in pair:
            if local_dir:
                source = Path(local_dir) / (
                    item["name"].removesuffix(".h5") + ".h5"
                )
                if (
                    not source.is_file()
                    or not 0 < source.stat().st_size <= 16 * 1024**3
                ):
                    raise ValueError(
                        "Missing or oversized operator-downloaded CMR granule: "
                        + source.name
                    )
                source_hash = digest_file(source)
                with h5py.File(source, "r") as h:
                    metadata = opera_identity(h, item)
                    results.append(opera_grid(h, center))
                if digest_file(source) != source_hash:
                    raise ValueError("Local CSLC changed during decoding")
                receipts.append(
                    {
                        "href": item["url"],
                        "cmr_id": item["cmr_id"],
                        "whole_object_sha256": source_hash,
                        "object_bytes": source.stat().st_size,
                        "observation": metadata,
                        "identity_scope": "Operator-downloaded CMR-matching file; local SHA-256, not independently verified publisher checksum.",
                    }
                )
                continue
            if not token and interactive and not cookie_login:
                token = asf_cookie_login(http)
                cookie_login = True
            try:
                url, headers = resolve_range(http, item["url"], token)
            except ValueError as error:
                if (
                    not interactive
                    or cookie_login
                    or not any(
                        code in str(error) for code in ("HTTP 401", "HTTP 403")
                    )
                ):
                    raise
                token = asf_cookie_login(http)
                cookie_login = True
                try:
                    url, headers = resolve_range(http, item["url"], token)
                except ValueError as retry_error:
                    if not any(
                        code in str(retry_error)
                        for code in ("HTTP 401", "HTTP 403")
                    ):
                        raise
                    # ASF may require the session cookie rather than a bearer.
                    token = None
                    url, headers = resolve_range(http, item["url"], None)
            # Bearer is sent only to the approved ASF origin, never persisted.
            with httpx.Client(
                timeout=httpx.Timeout(35, connect=10),
                follow_redirects=False,
                headers=headers,
                cookies=http.cookies,
            ) as ranged:
                with RangeReader(
                    ranged,
                    url,
                    folder / "ranges",
                    byte_budget=96 * 1024**2,
                    block_bytes=1048576,
                ) as reader:
                    with h5py.File(reader, "r", driver="fileobj") as h:
                        metadata = opera_identity(h, item)
                        results.append(opera_grid(h, center))
                    receipts.append(
                        {
                            **reader.receipt(),
                            "observation": metadata,
                            "cmr_id": item["cmr_id"],
                        }
                    )
    a, b = results
    if receipts[0].get("whole_object_sha256") and receipts[0][
        "whole_object_sha256"
    ] == receipts[1].get("whole_object_sha256"):
        raise ValueError(
            "Duplicate local CSLC file cannot represent distinct acquisitions"
        )
    if np.array_equal(a[2], b[2], equal_nan=True):
        raise ValueError(
            "Duplicate complex windows cannot represent distinct acquisitions"
        )
    if a[0] != b[0] or a[1] != b[1]:
        raise ValueError(
            "Same-burst CSLC native windows differ; no phase resampling allowed"
        )
    valid = np.isfinite(a[2]) & np.isfinite(b[2])
    if int(valid.sum()) < 100:
        raise ValueError("Insufficient common complex SAR support")
    target = folder / "complex-pair.tif"
    values = np.stack([a[2].real, a[2].imag, b[2].real, b[2].imag])
    values[:, ~valid] = np.nan
    write_grid(
        target,
        values,
        f"EPSG:{a[0]}",
        a[1],
        ["Master real", "Master imaginary", "Slave real", "Slave imaginary"],
    )
    area = mapping(
        transform(
            Transformer.from_crs(a[0], "EPSG:4326", always_xy=True).transform,
            box(*array_bounds(64, 64, a[1])).buffer(-max(a[1].a, -a[1].e)),
        )
    )
    save(
        folder / "complex-pair-receipt.json",
        {
            "pair": pair,
            "burst": key[0],
            "version": key[1],
            "ranges": receipts,
            "output_sha256": digest_file(target),
            "common_complex_cells": int(valid.sum()),
            "resampled": False,
        },
    )
    yield case(
        "public-sar-coherence",
        "sar_complex",
        area,
        {
            "image": spec(
                target,
                "raster",
                "NASA OPERA same-burst actual coregistered complex VV SLC pair; no phase resampling",
            )
        },
        {
            "raster_config": {
                "mode": "multiband",
                "bands": [1, 2, 3, 4],
                "unit": "complex backscatter components",
                "semantics_confirmed": True,
            }
        },
    )
