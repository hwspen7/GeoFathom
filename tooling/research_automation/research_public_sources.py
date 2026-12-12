"""Bounded public-source case preparation for the real scientific campaign.

Each provider is independent. Acquisition receipts are retained even if a
scientific tool later fails. No provider substitutes synthetic observations.
"""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

from datetime import date, datetime, timezone, timedelta
import json
from pathlib import Path
from urllib.parse import urlsplit
from time import monotonic

import numpy as np
from shapely.geometry import box, mapping, shape
from shapely.ops import transform
from pyproj import CRS, Transformer
from tooling.atlas_render_runtime import atomic, digest_file
from intelligence.research_real_protocols import PROFILES

PUBLIC_GROUPS = {
    "buildings": ("building", "building_dem", "building_reference"),
    "roads": ("vector", "network"),
    "lidar": ("cloud", "cloud_stream", "cloud_ground"),
    "landcover": ("categorical", "categorical_pair", "categorical_reference"),
    "landcover-training": ("landcover_training",),
    "temporal": ("temporal", "seasonal"),
    "kriging": ("kriging_observations",),
    "lidar-pair": ("cloud_pair",),
    "runoff": ("rainfall_cn",),
    "fusion": ("fusion_uncertainty",),
    "hyperspectral": ("hyperspectral",),
    "sar": ("sar_complex",),
}
PUBLIC_TARGETS = {
    g: tuple(t for profile in profiles for t in PROFILES[profile])
    for g, profiles in PUBLIC_GROUPS.items()
}


def public_catalog():
    targets = [t for ts in PUBLIC_TARGETS.values() for t in ts]
    if (
        set(PUBLIC_TARGETS) != set(PROVIDERS)
        or len(targets) != 30
        or len(set(targets)) != 30
    ):
        raise ValueError(
            "Public source registry must cover exactly 30 distinct tools"
        )
    return {g: list(ts) for g, ts in PUBLIC_TARGETS.items()}


def safe_error(error):
    import os, re

    detail = str(error)
    for key in (
        "EARTHDATA_TOKEN",
        "NEON_API_TOKEN",
        "GEOFATHOM_MODEL_ADMIN_TOKEN",
    ):
        value = os.getenv(key)
        if value:
            detail = detail.replace(value, "[REDACTED]")
    return re.sub(
        r"(https?://[^\s?'\"<>]+)\?[^\s'\"<>]+", r"\1?[REDACTED]", detail
    )[:2000]


# Predeclared sites, before any model predictions or numerical evaluation.
BOSTON = (-71.118, 42.375)
OHIO = (-83.036, 40.024)
LAND = (-83.085, 40.105)
TIME = (-83.20, 40.15)


def save(path, value):
    atomic(Path(path), json.dumps(value, indent=2, allow_nan=False).encode())


def spec(path, kind, provenance, **extra):
    path = Path(path).resolve()
    return {
        "kind": kind,
        "path": str(path),
        "sha256": digest_file(path),
        "provenance": provenance,
        **extra,
    }


def case(
    name, profile, area, sources, context=None, parameters=None, tools=None
):
    result = {
        "name": name,
        "profile": profile,
        "area": area,
        "sources": sources,
        "context": context or {},
    }
    if parameters:
        result["parameters"] = parameters
    if tools:
        result["tools"] = tools
    return result


def metric_area(center, side, epsg=26917):
    tr = Transformer.from_crs("EPSG:4326", epsg, always_xy=True)
    x, y = tr.transform(*center)
    inv = Transformer.from_crs(epsg, "EPSG:4326", always_xy=True)
    return mapping(
        transform(
            inv.transform,
            box(x - side / 2, y - side / 2, x + side / 2, y + side / 2),
        )
    )


def inner_area(path, side=None):
    import rasterio

    with rasterio.open(path) as ds:
        x, y = ds.xy(ds.height // 2, ds.width // 2)
        if side is None:
            side = (
                min(
                    ds.width * abs(ds.transform.a),
                    ds.height * abs(ds.transform.e),
                )
                * 0.80
            )
        b = box(x - side / 2, y - side / 2, x + side / 2, y + side / 2)
        if not box(*ds.bounds).covers(b):
            raise ValueError("Study exceeds acquired raster")
        return mapping(
            transform(
                Transformer.from_crs(
                    ds.crs, "EPSG:4326", always_xy=True
                ).transform,
                b,
            )
        )


def new_study(client, folder, area, identity):
    from tooling.research_area_publication import Study

    folder.mkdir(parents=True, exist_ok=True)
    r = client.post(
        "/projects", json={"name": "Public source acquisition: " + folder.name}
    )
    r.raise_for_status()
    return Study(client, r.json()["id"], area, folder, 256, identity)


def building_cases(client, folder, identity):
    """Reuse the repository's official MassGIS source adapter, not RGB screenshots."""
    import rasterio
    from rasterio.transform import Affine
    from rasterio.windows import Window
    from tooling.building_urban20_data import source_metadata, window_for, download_image, download_features

    folder.mkdir(parents=True, exist_ok=True)
    meta = source_metadata()
    site = ("public-cambridge", "greater-boston", "campus", *BOSTON, 19, 1024)
    w = window_for(site, meta)
    cache = folder / "tiles"
    cache.mkdir()
    rgb, valid, hashes = download_image(w, cache)
    # Fixed central 512px native-grid chip, not selected from model outputs.
    window = Window(256, 256, 512, 512)
    t = rasterio.windows.transform(window, Affine(*w["transform"]))
    image = folder / "aerial.tif"
    support = valid[256:768, 256:768]
    if support.mean() < 0.95:
        raise ValueError("Official aerial imagery lacks adequate support")
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(
            image,
            "w",
            driver="GTiff",
            width=512,
            height=512,
            count=3,
            dtype="uint8",
            crs="EPSG:3857",
            transform=t,
            compress="deflate",
        ) as ds:
            ds.write(np.moveaxis(rgb[256:768, 256:768], -1, 0))
            ds.write_mask(support.astype(np.uint8) * 255)
    bounds = rasterio.transform.array_bounds(512, 512, t)
    reference = download_features(bounds)
    path = folder / "footprints.geojson"
    save(path, reference)
    save(
        folder / "acquisition.json",
        {
            "metadata": meta,
            "window": w,
            "tile_hashes": hashes,
            "image_sha256": digest_file(image),
            "reference_sha256": digest_file(path),
            "reference_scope": "Official mapped building inventory; query completeness, not surveyed field completeness",
        },
    )
    area = inner_area(image)
    r = client.get("/vision/models/segmentation")
    r.raise_for_status()
    models = r.json()
    choices = sorted(
        m["id"]
        for m in models["models"]
        if m.get("task") == "building_extraction"
        and m.get("classes") == ["background", "building"]
        and m.get("bands")
        and max(m["bands"]) <= 3
        and m.get("output_type") in ("binary_logits", "binary_probability")
    )
    if not models.get("runtime_available") or not choices:
        raise ValueError("No installed compatible building model")
    source = spec(
        image,
        "raster",
        "MassGIS 2025 official rendered aerial imagery, fixed native chip; source tile hashes retained",
    )
    ctx = {"model_ids": choices[:1], "max_pixels": 1_000_000}
    yield case("public-buildings", "building", area, {"image": source}, ctx)
    # The source is an official comparison map, not independent surveyed
    # accuracy. Only mark completeness for the queried mapped inventory.
    if not reference["features"]:
        raise ValueError("Official building comparison inventory empty")
    ref = spec(
        path,
        "vector",
        "MassGIS Building Structures official complete query inventory; not a survey accuracy certificate",
    )
    yield case(
        "public-building-reference",
        "building_reference",
        area,
        {"image": source, "reference_layer": ref},
        {**ctx, "reference_complete_confirmed": True},
    )
    study = new_study(client, folder / "elevation", area, identity)
    dem = study.dem(list(shape(area).bounds))
    a = client.get("/imagery/" + dem["dem_id"])
    a.raise_for_status()
    a = a.json()
    yield case(
        "public-building-terrain",
        "building_dem",
        area,
        {
            "image": source,
            "dem": {
                "kind": "raster",
                "asset_id": a["id"],
                "sha256": a["sha256"],
                "provenance": "Public DSM acquisition, metre heights; not bare-earth building heights",
            },
        },
        {**ctx, "dem_meters_confirmed": True},
    )


def road_cases(client, folder, identity):
    """Actual OSM node IDs establish junctions; never node geometric crossings."""
    import httpx
    from analysis.network_import import build_osm

    folder.mkdir(parents=True, exist_ok=True)
    area = metric_area(OHIO, 350)
    w, s, e, n = shape(area).bounds
    bbox = "(" + ",".join(format(v, ".8f") for v in (s, w, n, e)) + ")"
    classes = {
        "residential": 30.0,
        "unclassified": 30.0,
        "tertiary": 40.0,
        "secondary": 50.0,
        "primary": 50.0,
    }
    query = (
        '[out:json][timeout:40][maxsize:16777216];way["highway"~"^('
        + "|".join(classes)
        + ')$"]'
        + bbox
        + '; (._;>;);out body;'
    )
    errors = []
    data = None
    # Official OSM small-area map API is an independent fallback, preserving
    # real node identities and full referenced way nodes.
    endpoints = (
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
        "https://api.openstreetmap.org/api/0.6/map.json",
    )
    for endpoint in endpoints:
        raw = bytearray()
        start = monotonic()
        try:
            with httpx.Client(
                timeout=httpx.Timeout(40, connect=10),
                follow_redirects=False,
                headers={
                    "User-Agent": "GeoFathom bounded scientific road topology"
                },
            ) as session:
                method = "GET" if endpoint.endswith("map.json") else "POST"
                options = (
                    {"params": {"bbox": ",".join(map(str, (w, s, e, n)))}}
                    if method == "GET"
                    else {"data": {"data": query}}
                )
                with session.stream(method, endpoint, **options) as response:
                    response.raise_for_status()
                    for chunk in response.iter_bytes():
                        raw.extend(chunk)
                        if len(raw) > 8_000_000 or monotonic() - start > 70:
                            raise ValueError("Road acquisition exceeded budget")
            candidate = json.loads(raw)
            if candidate.get("remark"):
                raise ValueError("Incomplete OSM road query")
            graph = build_osm(candidate, classes)
            if (
                sum(
                    shape(f["geometry"]).intersects(shape(area))
                    for f in graph["network"]["features"]
                )
                > 500
            ):
                raise ValueError(
                    "Road subset exceeds network topology work limit"
                )
            data = candidate
            break
        except Exception as error:
            errors.append({"endpoint": endpoint, "detail": safe_error(error)})
            save(folder / "rejected.json", errors)
    if data is None:
        raise ValueError("No admitted OSM road source: " + str(errors)[:1500])
    original = folder / "osm.json"
    original.write_bytes(raw)
    graph = build_osm(data, classes)
    g = graph["network"]
    path = folder / "roads.geojson"
    save(path, g)
    save(
        folder / "acquisition.json",
        {
            "endpoint": endpoint,
            "query": query,
            "raw_sha256": digest_file(original),
            "network_sha256": digest_file(path),
            "retrieved_utc": datetime.now(timezone.utc).isoformat(),
            "attribution": "OpenStreetMap contributors, ODbL",
            "graph": graph["receipt"],
        },
    )
    if (
        sum(shape(f["geometry"]).intersects(shape(area)) for f in g["features"])
        > 500
    ):
        raise ValueError("Road subset exceeds network topology work limit")
    src = spec(
        path,
        "vector",
        "OpenStreetMap road network, real node identity and direction tags; speed assumptions not used for topology",
    )
    yield case("public-vector", "vector", area, {"vector": src})
    yield case(
        "public-network",
        "network",
        area,
        {"network_layer": src},
        {"network_topology_confirmed": True},
    )


def cloud_crs(header):
    crs = header.parse_crs()
    if crs is None:
        raise ValueError("Point cloud lacks embedded CRS")
    horizontal = next((c for c in crs.sub_crs_list if c.is_projected), crs)
    vertical = next((c for c in crs.sub_crs_list if c.is_vertical), None)
    epsg = horizontal.to_epsg()
    if (
        not epsg
        or not horizontal.is_projected
        or any(
            abs(a.unit_conversion_factor - 1) > 1e-10
            for a in horizontal.axis_info[:2]
        )
    ):
        raise ValueError("Point cloud lacks a metric horizontal EPSG")
    if (
        vertical is None
        or not vertical.axis_info
        or abs(vertical.axis_info[0].unit_conversion_factor - 1) > 1e-10
    ):
        raise ValueError(
            "Explicit embedded metric vertical datum required; do not guess NAVD88"
        )
    return epsg, vertical.name


def crop_cloud(path, center, out, *, max_points=60000, side=40.0):
    """Fixed spatial crop of native returns, class 2 ground split, no sampling."""
    import laspy
    from analysis.lidar_disk import _points

    out.mkdir(parents=True, exist_ok=True)
    with laspy.open(path) as reader:
        epsg, datum = cloud_crs(reader.header)
        x, y = Transformer.from_crs(
            "EPSG:4326", epsg, always_xy=True
        ).transform(*center)
        header = reader.header
        if not (
            header.mins[0] <= x - side / 2
            and x + side / 2 <= header.maxs[0]
            and header.mins[1] <= y - side / 2
            and y + side / 2 <= header.maxs[1]
        ):
            raise ValueError("Fixed cloud crop outside tile")
        # New plain LAS header: avoid stale COPC spatial-index VLRs.
        dst = laspy.LasHeader(
            point_format=header.point_format.id, version=str(header.version)
        )
        dst.scales = header.scales.copy()
        dst.offsets = header.offsets.copy()
        dst.add_crs(header.parse_crs())
        count = ground_count = 0
        main = out / "returns.las"
        ground = out / "ground.las"
        with (
            laspy.open(main, mode="w", header=dst) as full,
            laspy.open(ground, mode="w", header=dst) as bare,
        ):
            for record in reader.chunk_iterator(100000):
                p = _points(record)
                select = (np.abs(p[:, 0] - x) <= side / 2) & (
                    np.abs(p[:, 1] - y) <= side / 2
                )
                n = int(select.sum())
                count += n
                if count > max_points:
                    raise ValueError(
                        "Fixed cloud crop exceeds non-streamed work budget"
                    )
                if n:
                    chosen = record[select]
                    # Convert to the plain header point format, preserving XYZ and classifications.
                    z = laspy.ScaleAwarePointRecord.zeros(n, header=dst)
                    z.X = chosen.X
                    z.Y = chosen.Y
                    z.Z = chosen.Z
                    z.classification = chosen.classification
                    full.write_points(z)
                    g = np.asarray(z.classification) == 2
                    if g.any():
                        bare.write_points(z[g])
                        ground_count += int(g.sum())
        if count < 30:
            raise ValueError("Insufficient real cloud returns")
    area = metric_area(center, side, epsg)
    return area, epsg, datum, main, ground, count, ground_count


def lidar_cases(client, folder, identity):
    from imagery.trusted_sources import search, download
    from imagery.research_acquisition import client as source_client

    folder.mkdir(parents=True, exist_ok=True)
    area = metric_area(LAND, 40)
    with source_client() as session:
        found = search(session, "3dep-lidar-copc", list(shape(area).bounds))
        save(folder / "discovery.json", found)
        candidates = sorted(
            found["candidates"],
            key=lambda x: (x["start_datetime"], x["item"]),
            reverse=True,
        )
        errors = []
        for i, item in enumerate(candidates[:3]):
            path = folder / f"survey-{i}.laz"
            try:
                receipt = download(session, item, path, 128)
                save(folder / f"survey-{i}-receipt.json", receipt)
                area, epsg, datum, main, ground, n, g = crop_cloud(
                    path, LAND, folder / f"crop-{i}"
                )
                save(
                    folder / f"crop-{i}-receipt.json",
                    {
                        "parent_sha256": digest_file(path),
                        "returns": n,
                        "ground": g,
                        "horizontal_epsg": epsg,
                        "vertical_datum": datum,
                        "crop_area": area,
                        "returns_sha256": digest_file(main),
                        "ground_sha256": digest_file(ground),
                    },
                )
                src = spec(
                    main,
                    "cloud",
                    "USGS 3DEP native survey crop, embedded CRS and vertical datum verified",
                    epsg=epsg,
                    vertical_datum=datum,
                )
                yield case("public-lidar", "cloud", area, {"cloud": src})
                yield case(
                    "public-lidar-stream", "cloud_stream", area, {"cloud": src}
                )
                if 3 <= g < n:
                    bare = spec(
                        ground,
                        "cloud",
                        "USGS 3DEP class 2 native ground returns from the same acquisition",
                        epsg=epsg,
                        vertical_datum=datum,
                    )
                    yield case(
                        "public-lidar-canopy",
                        "cloud_ground",
                        area,
                        {"cloud": src, "reference_cloud": bare},
                    )
                return
            except Exception as e:
                errors.append({"item": item["item"], "error": str(e)[:1000]})
                save(folder / "rejected.json", errors)
        raise ValueError("No admitted metric 3DEP crop: " + str(errors)[:1500])


def annual_product_year(item):
    """Impact Observatory item identity is tile-year, not a timestamp year."""
    import re

    if item.get("collection") != "io-lulc-annual-v02":
        raise ValueError("Wrong annual collection")
    match = re.fullmatch(r"[0-9]{1,2}[A-Z]-([0-9]{4})", item.get("id", ""))
    if not match:
        raise ValueError("Unrecognized Impact Observatory annual item identity")
    year = int(match[1])
    # The published product year is in its STAC ID. A representative
    # datetime can differ; preserve full observation interval in receipts.
    return year


def modis_product_day(item):
    """The MOD13Q1 granule ID encodes its actual composite start (Ayyyyddd)."""
    import re

    if item.get("collection") != "modis-13Q1-061":
        raise ValueError("Wrong MODIS collection")
    match = re.fullmatch(
        r"MOD13Q1\.A(\d{4})(\d{3})\.h\d{2}v\d{2}\.061(?:\.\d+)?",
        item.get("id", ""),
    )
    if not match:
        raise ValueError("Unrecognized MOD13Q1 granule identity")
    year, ordinal = map(int, match.groups())
    if not 1 <= ordinal <= 366:
        raise ValueError("Invalid MODIS acquisition ordinal")
    day = date(year, 1, 1) + timedelta(days=ordinal - 1)
    if day.year != year or (ordinal - 1) % 16:
        raise ValueError("Invalid Terra MOD13Q1 composite start")
    return day


def catalog_search_parameters(collection, bounds, interval, item_id=None):
    """Annual map identity must not be excluded by representative timestamps."""
    params = {"collections": collection, "bbox": ",".join(map(str, bounds))}
    if collection == "io-lulc-annual-v02":
        # The fixed small AOI intersects only a few tiles. Search all published
        # years, then admit the exact tile-year in catalog_crop.
        params["limit"] = 100
    elif collection == "modis-13Q1-061":
        # Search a bounded surrounding interval: a representative timestamp
        # or the adjacent composite can overlap the requested day.
        lo, hi = (
            datetime.fromisoformat(v.replace("Z", "+00:00"))
            for v in interval.split("/")
        )
        utc = lambda v: v.astimezone(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        params.update(
            datetime=utc(lo - timedelta(days=16))
            + "/"
            + utc(hi + timedelta(days=16)),
            limit=12,
        )
    else:
        params.update(datetime=interval, limit=12)
    if item_id is not None:
        params["ids"] = item_id
    return params


def catalog_crop(
    collection,
    asset,
    area,
    interval,
    out,
    *,
    classes=None,
    expected_scale=None,
    item_id=None,
):
    """Bounded native COG window; keep STAC item and actual window digest."""
    import rasterio
    from rasterio.windows import Window, from_bounds
    from imagery.trusted_sources import API, signed_href
    from imagery.research_acquisition import client as source_client
    from imagery.trusted_sources import document
    from urllib.parse import urlencode

    bounds = list(shape(area).bounds)
    q = urlencode(
        catalog_search_parameters(collection, bounds, interval, item_id)
    )
    with source_client() as session:
        try:
            if item_id is not None:
                import re

                if (
                    not re.fullmatch(
                        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,249}", item_id
                    )
                    or ".." in item_id
                ):
                    raise ValueError("Invalid exact catalog granule identity")
                item = document(
                    session,
                    API + "/collections/" + collection + "/items/" + item_id,
                )
                response = {"features": [item]}
            else:
                response = document(session, API + "/search?" + q)
        except Exception as error:
            raise ValueError(
                "Catalog discovery "
                + collection
                + " "
                + asset
                + " "
                + interval
                + ": "
                + safe_error(error)
            ) from None
        options = []
        for item in response.get("features", []):
            if (
                item.get("collection") != collection
                or asset not in item.get("assets", {})
                or (item_id is not None and item.get("id") != item_id)
            ):
                continue
            props = item.get("properties", {})
            lo, hi = interval.split("/")
            parse = lambda value: datetime.fromisoformat(
                value.replace("Z", "+00:00")
            )
            if collection == "io-lulc-annual-v02":
                try:
                    if annual_product_year(item) != parse(lo).year:
                        continue
                except ValueError:
                    continue
            elif collection == "modis-13Q1-061":
                try:
                    if modis_product_day(item) != parse(lo).date():
                        continue
                except ValueError:
                    continue
            else:
                start = props.get("start_datetime") or props.get("datetime")
                end = props.get("end_datetime") or props.get("datetime")
                if not start or not end:
                    continue
                if parse(end) < parse(lo) or parse(start) > parse(hi):
                    continue
            if item.get("geometry") and shape(item["geometry"]).covers(
                shape(area)
            ):
                options.append(item)
        if not options:
            raise ValueError(
                "No covering catalog item for " + collection + " " + interval
            )
        item = sorted(options, key=lambda x: x["id"])[0]
        raw = item["assets"][asset]["href"]
        u = urlsplit(raw)
        if (
            u.scheme != "https"
            or not u.hostname
            or not u.hostname.endswith(".blob.core.windows.net")
            or u.username
            or u.password
            or u.query
            or u.fragment
        ):
            raise ValueError("Unexpected public COG source origin")
        try:
            url = signed_href(session, raw)
        except Exception as error:
            raise ValueError(
                "Catalog signing "
                + collection
                + " "
                + asset
                + " "
                + item["id"]
                + ": "
                + safe_error(error)
            ) from None
    from imagery.fusion_ranges import RangeReader

    with (
        source_client() as session,
        RangeReader(
            session,
            url,
            Path(out).parent / "ranges",
            byte_budget=64 * 1024**2,
            block_bytes=1048576,
        ) as reader,
    ):
        with rasterio.open("approved-object.tif", opener=reader.opener) as ds:
            if (
                ds.driver != "GTiff"
                or not ds.crs
                or ds.count < 1
                or ds.transform.b
                or ds.transform.d
            ):
                raise ValueError("Unexpected catalog grid")
            output_crs = ds.crs
            if collection == "modis-13Q1-061":
                from imagery.modis_grid import verified_crs, lonlat_to_native

                output_crs = verified_crs(ds.crs)
                local = transform(lonlat_to_native, shape(area))
            else:
                local = transform(
                    Transformer.from_crs(
                        "EPSG:4326", ds.crs, always_xy=True
                    ).transform,
                    shape(area),
                )
            f = from_bounds(*local.bounds, transform=ds.transform)
            import math

            x, y = math.floor(f.col_off) - 2, math.floor(f.row_off) - 2
            X, Y = (
                math.ceil(f.col_off + f.width) + 2,
                math.ceil(f.row_off + f.height) + 2,
            )
            win = Window(x, y, X - x, Y - y)
            if (
                x < 0
                or y < 0
                or X > ds.width
                or Y > ds.height
                or not 0 < win.width * win.height <= 250000
            ):
                raise ValueError(
                    "Public window outside source or over cell budget"
                )
            raw_values = (
                ds.read(1, window=win, masked=True)
                .astype(np.float64)
                .filled(np.nan)
            )
            scale = float(ds.scales[0])
            offset = float(ds.offsets[0])
            if expected_scale is not None:
                declared = item["assets"][asset].get("raster:bands", [{}])[0]
                stac_scale = declared.get("scale")
                scale = modis_scale(
                    raw_values,
                    ds.dtypes[0],
                    scale,
                    offset,
                    expected_scale,
                    stac_scale,
                )
            values = raw_values * scale + offset
            if classes is not None:
                valid = np.isfinite(values)
                if np.any(valid & ~np.isin(values, list(classes) + [0])):
                    raise ValueError("Unrecognized categorical class")
                values[values == 0] = np.nan
            if not np.isfinite(values).any() or np.isinf(values).any():
                raise ValueError("No usable catalog window")
            with rasterio.open(
                out,
                "w",
                driver="GTiff",
                width=int(win.width),
                height=int(win.height),
                count=1,
                dtype="float64",
                crs=output_crs,
                transform=ds.window_transform(win),
                nodata=np.nan,
                compress="deflate",
            ) as dst:
                dst.write(values, 1)
                # Authentic acquisition identity travels with the actual crop.
                # Identical class values from different years are scientifically
                # valid; retain distinct source metadata without altering values.
                dst.update_tags(
                    SOURCE_COLLECTION=collection,
                    SOURCE_ITEM=item["id"],
                    SOURCE_ASSET=asset,
                    SOURCE_HREF=raw,
                    SOURCE_OBSERVATION=json.dumps(
                        item["properties"], sort_keys=True
                    ),
                )
            receipt = {
                "collection": collection,
                "item": item["id"],
                "asset": asset,
                "href": raw,
                "observation": item.get("properties", {}),
                "window": [
                    int(v)
                    for v in (win.col_off, win.row_off, win.width, win.height)
                ],
                "source_crs": str(ds.crs),
                "source_crs_wkt": ds.crs.to_wkt(),
                "normalized_crs": str(output_crs),
                "source_scale": float(ds.scales[0]),
                "applied_scale": scale,
                "source_offset": offset,
                "output_sha256": digest_file(out),
                "resampled": False,
            }
        receipt["range_receipt"] = reader.receipt()
    save(Path(out).with_suffix(".receipt.json"), receipt)
    return receipt


def modis_scale(values, dtype, scale, offset, expected, stac_scale):
    """Distinguish encoded integers from already calibrated floating COGs."""
    if offset != 0 or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Unexpected MODIS offset or scale")
    declared = None if stac_scale is None else float(stac_scale)
    if declared is not None and not (
        np.isclose(declared, expected, rtol=1e-6, atol=0)
        or declared == 1
        or np.isclose(declared, 1 / expected, rtol=1e-6, atol=0)
    ):
        raise ValueError(
            "Catalog scale differs from approved physical calibration"
        )
    # MOD13Q1 integer COGs can expose the encoding divisor (10000)
    # rather than the physical multiplier (0.0001). The product's
    # documented int16 range and calibration are authoritative.
    if np.isclose(scale, 1 / expected, rtol=1e-6, atol=0):
        finite = np.asarray(values)[np.isfinite(values)]
        if (
            np.issubdtype(np.dtype(dtype), np.integer)
            and len(finite)
            and np.all((finite >= -3000) & (finite <= 10000))
        ):
            return float(expected)
        raise ValueError(
            "MODIS reciprocal scale requires encoded integer values"
        )
    if np.isclose(scale, expected, rtol=1e-6, atol=0):
        if declared == 1:
            raise ValueError("Conflicting MODIS scale metadata")
        return float(expected)
    if scale == 1:
        if np.issubdtype(np.dtype(dtype), np.integer):
            if declared == 1:
                raise ValueError("Conflicting MODIS integer encoding")
            return float(expected)
        finite = np.asarray(values)[np.isfinite(values)]
        if np.issubdtype(np.dtype(dtype), np.floating) and len(finite):
            if np.all((finite >= -0.20001) & (finite <= 1.00001)):
                # Physical NDVI delivered as floats: never apply scale twice.
                return 1.0
            if (
                np.all(
                    (finite >= -2000)
                    & (finite <= 10000)
                    & (finite == np.rint(finite))
                )
                and declared is not None
                and np.isclose(declared, expected)
            ):
                return float(expected)
    raise ValueError(
        f"Unexpected MODIS scale or encoding: dtype={dtype}, scale={scale}, offset={offset}"
    )


def landcover_cases(client, folder, identity):
    from imagery.harmonize import align

    folder.mkdir(parents=True, exist_ok=True)
    area = metric_area(LAND, 640)
    config = {
        "raster_config": {
            "mode": "categorical",
            "bands": [1],
            "unit": "Impact Observatory class code",
            "semantics_confirmed": True,
        }
    }

    def annual(year):
        path = folder / f"impact-{year}.tif"
        receipt = catalog_crop(
            "io-lulc-annual-v02",
            "data",
            area,
            f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z",
            path,
            classes=[1, 2, 4, 5, 7, 8, 9, 10, 11],
        )
        if (
            annual_product_year(
                {"collection": receipt["collection"], "id": receipt["item"]}
            )
            != year
        ):
            raise ValueError("Annual mapped product identity differs")
        return path, receipt

    second_path, second_receipt = annual(2021)
    second = spec(
        second_path,
        "raster",
        "Impact Observatory annual land-cover mapped classes, 2021",
    )
    yield case(
        "public-landscape", "categorical", area, {"image": second}, config
    )
    failures = []
    try:
        first_path, first_receipt = annual(2020)
        if (
            first_receipt["item"] == second_receipt["item"]
            or first_receipt["href"] == second_receipt["href"]
        ):
            raise ValueError("Annual maps resolve to the same catalog source")
        save(
            folder / "transition-source-identity.json",
            {"before": first_receipt, "after": second_receipt},
        )
        first = spec(
            first_path,
            "raster",
            "Impact Observatory annual land-cover mapped classes, 2020",
        )
        # The same product legend is used. Explicitly align if needed.
        import rasterio

        with rasterio.open(first_path) as a, rasterio.open(second_path) as b:
            same = (
                a.crs == b.crs
                and a.transform == b.transform
                and a.shape == b.shape
            )
        if not same:
            derived = folder / "impact-2021-aligned.tif"
            alignment = align(
                second_path,
                first_path,
                derived,
                kind="categorical",
                method="nearest",
                minimum_valid_fraction=0.85,
            )
            with rasterio.open(derived, "r+") as dst:
                dst.update_tags(
                    SOURCE_ITEM=second_receipt["item"],
                    SOURCE_HREF=second_receipt["href"],
                    SOURCE_OBSERVATION=json.dumps(
                        second_receipt["observation"], sort_keys=True
                    ),
                )
            save(
                folder / "landcover-alignment.json",
                {
                    "alignment": alignment,
                    "final_output_sha256": digest_file(derived),
                    "metadata_update": "Preserved verified annual acquisition identity; pixel values unchanged",
                },
            )
            second = spec(
                derived,
                "raster",
                "Impact Observatory 2021 class map explicitly nearest-neighbor aligned to 2020 grid",
            )
        yield case(
            "public-landcover-transition",
            "categorical_pair",
            area,
            {"image": first, "after_image": second},
            config,
        )
    except Exception as error:
        failures.append(
            {"tool": "landcover_transition", "detail": safe_error(error)}
        )
    try:
        # Compare only explicitly comparable class meanings. Ambiguous classes
        # and clouds are unknown, not converted into artificial agreement.
        world = folder / "worldcover-2021.tif"
        catalog_crop(
            "esa-worldcover",
            "map",
            area,
            "2021-01-01T00:00:00Z/2021-12-31T23:59:59Z",
            world,
            classes=[10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100],
        )
        a = folder / "impact-common.tif"
        b = folder / "esa-common.tif"
        impact = {1: 1, 2: 2, 5: 3, 7: 4, 8: 5, 9: 6}
        esa = {80: 1, 10: 2, 40: 3, 50: 4, 60: 5, 70: 6}
        recode(second_path, a, impact)
        recode(world, b, esa)
        aligned = folder / "esa-common-aligned.tif"
        save(
            folder / "agreement-alignment.json",
            align(
                b,
                a,
                aligned,
                kind="categorical",
                method="nearest",
                minimum_valid_fraction=0.1,
            ),
        )
        save(
            folder / "agreement-crosswalk.json",
            {
                "impact": impact,
                "esa": esa,
                "common": {
                    "1": "water",
                    "2": "trees",
                    "3": "crops",
                    "4": "built",
                    "5": "bare",
                    "6": "snow",
                },
                "excluded": "All other classes unknown; map-product comparison, not field accuracy",
                "sources": [digest_file(second_path), digest_file(world)],
            },
        )
        common = {
            "raster_config": {
                "mode": "categorical",
                "bands": [1],
                "unit": "Common mapped class code",
                "semantics_confirmed": True,
            }
        }
        yield case(
            "public-landcover-agreement",
            "categorical_reference",
            area,
            {
                "image": spec(
                    a,
                    "raster",
                    "Impact Observatory 2021 explicit shared legend",
                ),
                "after_image": spec(
                    aligned,
                    "raster",
                    "ESA WorldCover 2021 explicit shared legend, nearest aligned",
                ),
            },
            common,
        )
    except Exception as error:
        failures.append(
            {"tool": "landcover_agreement", "detail": safe_error(error)}
        )
    if failures:
        save(folder / "landcover-rejected.json", failures)
        raise ValueError(
            "Independent land-cover source cases blocked: " + str(failures)
        )


def landcover_training_cases(client, folder, identity):
    # Same-year observed surface reflectance and published map labels;
    # the latter are comparison labels, not independently surveyed truth.
    from imagery.harmonize import align
    from imagery.store import image_file

    folder.mkdir(parents=True, exist_ok=True)
    # Predeclared mixed developed/agricultural study area, not chosen
    # using classifier predictions. A wider AOI supplies separate blocks.
    area = metric_area((-83.139, 40.091), 1920)
    bbox = list(shape(area).bounds)
    labels = folder / "classes.tif"
    catalog_crop(
        "io-lulc-annual-v02",
        "data",
        area,
        "2021-01-01T00:00:00Z/2021-12-31T23:59:59Z",
        labels,
        classes=[1, 2, 4, 5, 7, 8, 9, 10, 11],
    )
    reviewed = folder / "reviewed-classes.tif"
    recode(labels, reviewed, {k: k for k in (1, 2, 4, 5, 7, 8, 9, 11)})
    study = new_study(client, folder / "optical", area, identity)
    scenes = study.post(
        study.root + "/data/discover",
        {
            "bbox": bbox,
            "collection": "sentinel-2-l2a",
            "start_date": "2021-06-01",
            "end_date": "2021-08-31",
            "max_cloud_percent": 35,
            "min_bbox_overlap": 0.99,
            "limit": 12,
        },
    )["candidates"]
    errors = []
    for i, scene in enumerate(
        sorted(scenes, key=lambda x: (x["reported_cloud_percent"], x["id"]))[:3]
    ):
        try:
            ctx = study.optical(
                bbox,
                scene,
                ["blue", "green", "red", "nir"],
                "red",
                "training-" + str(i),
            )
            response = client.get("/imagery/" + ctx["image_id"])
            response.raise_for_status()
            asset = response.json()
            image = image_file(ctx["image_id"])
            if digest_file(image) != asset["sha256"]:
                raise ValueError("Local imagery differs from API catalog")
            target = folder / "aligned-labels.tif"
            receipt = align(
                reviewed,
                image,
                target,
                kind="categorical",
                method="nearest",
                minimum_valid_fraction=0.5,
            )
            save(folder / "label-alignment.json", receipt)
            import rasterio
            from intelligence.research_fusion import splits

            with rasterio.open(image) as a, rasterio.open(target) as b:
                observed = (
                    a.read(
                        list(ctx["optical_config"]["bands"].values()),
                        masked=True,
                    )
                    .astype(float)
                    .filled(np.nan)
                )
                classes = b.read(1, masked=True).astype(float).filled(np.nan)
                valid = (
                    np.isfinite(observed).all(axis=0)
                    & np.isfinite(classes)
                    & (classes > 0)
                )
                codes = np.unique(classes[valid])
                if not 2 <= len(codes) <= 32:
                    raise ValueError(
                        "Real comparison labels lack at least two supported classes"
                    )
                for _, train, test in splits(valid, 8, 3, 1):
                    if any(
                        np.count_nonzero(train & (classes == code)) < 2
                        for code in codes
                    ):
                        raise ValueError(
                            "Real labels lack per-class training support in spatial folds"
                        )
            yield case(
                "public-landcover-training",
                "landcover_training",
                area,
                {
                    "image": {
                        "kind": "raster",
                        "asset_id": asset["id"],
                        "sha256": asset["sha256"],
                        "provenance": "Calibrated QA-screened 2021 Sentinel-2 reflectance",
                    },
                    "after_image": spec(
                        target,
                        "raster",
                        "Impact Observatory same-year mapped class labels; within-scene comparison only",
                    ),
                },
                {
                    "optical_config": ctx["optical_config"],
                    "raster_config": {
                        "mode": "categorical",
                        "bands": [1],
                        "unit": "Mapped class code",
                        "semantics_confirmed": True,
                    },
                },
                parameters={
                    "landcover_classification": {
                        "block_cells": 8,
                        "folds": 3,
                        "buffer_cells": 1,
                    }
                },
            )
            return
        except Exception as e:
            errors.append(str(e)[:1000])
            save(folder / "rejected.json", errors)
    raise ValueError(
        "No admitted same-year reflectance and label pair: "
        + str(errors)[:1500]
    )


def recode(path, out, crosswalk):
    import rasterio

    with rasterio.open(path) as src:
        values = src.read(1, masked=True).astype(np.float64).filled(np.nan)
        result = np.full(values.shape, np.nan)
        for source, target in crosswalk.items():
            result[values == source] = target
        if not np.isfinite(result).any():
            raise ValueError("No comparable mapped land cover")
        profile = src.profile.copy()
        profile.update(dtype="float64", nodata=np.nan)
        with rasterio.open(out, "w", **profile) as dst:
            dst.write(result, 1)
    return out


def modis_temporal_cases(client, folder, identity):
    """Actual MOD13Q1 16-day composites, no fabricated or compressed dates."""
    import rasterio
    from rasterio.transform import from_origin
    from imagery.harmonize import align
    from tooling.research_campaign_inputs import stack_rasters
    from tooling.research_real_campaign import capture_source

    folder.mkdir(parents=True, exist_ok=True)
    center = (-110.90, 32.12)
    epsg = 32612
    area = metric_area(center, 4000, epsg)
    x, y = Transformer.from_crs("EPSG:4326", epsg, always_xy=True).transform(
        *center
    )
    # Explicit derived grid, nearest native composite observation, no
    # resolution gain. The template provides coordinates only.
    template = folder / "grid.tif"
    with rasterio.open(
        template,
        "w",
        driver="GTiff",
        width=16,
        height=16,
        count=1,
        dtype="uint8",
        crs=f"EPSG:{epsg}",
        transform=from_origin(x - 2000, y + 2000, 250, 250),
    ) as dst:
        dst.write(np.ones((16, 16), np.uint8), 1)
    dates_regular = [
        date(2022, 1, 1) + timedelta(days=i * 16) for i in range(5, 17)
    ]
    dates_seasonal = [
        date(year, 1, 1) + timedelta(days=i * 16)
        for year in (2019, 2020, 2021, 2022)
        for i in (0, 6, 12, 18)
    ]
    acquired = {}

    def get(day):
        if day in acquired:
            return acquired[day]
        key = day.isoformat()
        interval = key + "T00:00:00Z/" + key + "T23:59:59Z"
        ndvi = folder / (key + "-ndvi.tif")
        qa = folder / (key + "-qa.tif")
        rec = catalog_crop(
            "modis-13Q1-061",
            "250m_16_days_NDVI",
            area,
            interval,
            ndvi,
            expected_scale=0.0001,
        )
        q = catalog_crop(
            "modis-13Q1-061",
            "250m_16_days_pixel_reliability",
            area,
            interval,
            qa,
            item_id=rec["item"],
        )
        if (
            modis_product_day(
                {"collection": rec["collection"], "id": rec["item"]}
            )
            != day
            or q["item"] != rec["item"]
        ):
            raise ValueError("MODIS composite date or QA identity differs")
        masked = folder / (key + "-screened.tif")
        with rasterio.open(ndvi) as src, rasterio.open(qa) as quality:
            if (
                src.crs != quality.crs
                or src.transform != quality.transform
                or src.shape != quality.shape
            ):
                raise ValueError("MODIS NDVI and reliability grids differ")
            values = src.read(1, masked=True).filled(np.nan)
            flags = quality.read(1, masked=True).filled(np.nan)
            values[
                ~np.isin(flags, [0, 1])
                | ~np.isfinite(values)
                | (values < -0.2)
                | (values > 1)
            ] = np.nan
            if not np.isfinite(values).any():
                raise ValueError("No quality-screened MODIS composite support")
            with rasterio.open(masked, "w", **src.profile) as dst:
                dst.write(values, 1)
                dst.update_tags(
                    ACQUISITION_DATE=key,
                    SOURCE_COLLECTION=rec["collection"],
                    SOURCE_ITEM=rec["item"],
                )
        derived = folder / (key + "-aligned.tif")
        receipt = align(
            masked,
            template,
            derived,
            kind="continuous",
            method="nearest",
            minimum_valid_fraction=0.1,
            source_grid="modland-sinusoidal",
        )
        save(
            folder / (key + "-alignment.json"),
            {
                **receipt,
                "ndvi_sha256": digest_file(ndvi),
                "qa_sha256": digest_file(qa),
                "date": key,
                "date_semantics": "MOD13Q1 granule composite start; not individual pixel observation date",
                "quality_codes": [0, 1],
                "catalog_item": rec["item"],
                "qa_item": q["item"],
            },
        )
        acquired[day] = derived
        return derived

    def assemble(name, days):
        bands = []
        for day in days:
            path = get(day)
            bands.append(
                {
                    "source": spec(
                        path,
                        "raster",
                        "MODIS MOD13Q1 actual QA-screened NDVI composite",
                    ),
                    "band": 1,
                    "meaning": "NDVI",
                    "date": day.isoformat(),
                }
            )
        work = folder / name
        work.mkdir()
        path, r = stack_rasters(bands, folder, work, capture_source)
        from tooling.research_public_specialty import complete_multiscale_support

        if name == "regular":
            r["multiscale_support"] = complete_multiscale_support(path)
        save(work / "stack-receipt.json", r)
        cfg = {
            "mode": "timeseries",
            "bands": list(range(1, len(days) + 1)),
            "unit": "NDVI",
            "semantics_confirmed": True,
            "times_days": [float((d - days[0]).days) for d in days],
        }
        return spec(
            path,
            "raster",
            "QA-screened MOD13Q1 real composite time series with actual acquisition dates",
        ), {"raster_config": cfg}

    failures = []
    try:
        src, ctx = assemble("regular", dates_regular)
        yield case(
            "public-temporal",
            "temporal",
            area,
            {"image": src},
            ctx,
            parameters={"raster_temporal_persistence": {"threshold": 0.3}},
        )
        yield case(
            "public-temporal-inference",
            "seasonal",
            area,
            {"image": src},
            ctx,
            tools=["raster_temporal_inference"],
        )
    except Exception as error:
        failures.append(
            {
                "tools": [
                    "raster_trend",
                    "raster_forecast",
                    "raster_temporal_persistence",
                    "raster_temporal_inference",
                ],
                "detail": safe_error(error),
            }
        )
    try:
        src, ctx = assemble("seasonal", dates_seasonal)
        yield case(
            "public-seasonal-break",
            "seasonal",
            area,
            {"image": src},
            ctx,
            parameters={"raster_seasonal_break": {"period": 365.25}},
            tools=["raster_seasonal_break"],
        )
    except Exception as error:
        failures.append(
            {"tools": ["raster_seasonal_break"], "detail": safe_error(error)}
        )
    if failures:
        save(folder / "temporal-rejected.json", failures)
        raise ValueError(
            "Independent temporal source cases blocked: " + str(failures)
        )


def temporal_cases(client, folder, identity):
    """Recover missing temporal profiles with an independent real product."""
    from tooling.research_public_temporal import oisst_temporal_cases

    folder.mkdir(parents=True, exist_ok=True)
    pending = set(PUBLIC_TARGETS["temporal"])
    failures = []
    for provider, name in (
        (modis_temporal_cases, "modis"),
        (oisst_temporal_cases, "oisst"),
    ):
        if not pending:
            break
        try:
            iterator = (
                provider(client, folder / name, identity)
                if name == "modis"
                else provider(client, folder / name, identity, pending.copy())
            )
            for row in iterator:
                tools = pending.intersection(
                    row.get("tools", PROFILES[row["profile"]])
                )
                if not tools:
                    continue
                yield {
                    **row,
                    "tools": sorted(tools),
                    "parameters": {
                        k: v
                        for k, v in row.get("parameters", {}).items()
                        if k in tools
                    },
                }
                pending.difference_update(tools)
        except Exception as error:
            failures.append({"provider": name, "detail": safe_error(error)})
        save(
            folder / "provider-selection.json",
            {
                "failed_providers": failures,
                "remaining": sorted(pending),
                "policy": "Separate observed physical products; no mixing or fabrication of time series.",
            },
        )
    if pending:
        raise ValueError(
            "Temporal public sources exhausted: "
            + str(failures)
            + "; missing "
            + str(sorted(pending))
        )


def kriging_cases(client, folder, identity):
    """Real DEM spatially withheld sampling, not an independent field survey."""
    import rasterio
    from imagery.store import image_file

    folder.mkdir(parents=True, exist_ok=True)
    area = metric_area(LAND, 480)
    study = new_study(client, folder / "dem", area, identity)
    ctx = study.dem(list(shape(area).bounds))
    r = client.get("/imagery/" + ctx["dem_id"])
    r.raise_for_status()
    asset = r.json()
    path = image_file(asset["id"])
    if digest_file(path) != asset["sha256"]:
        raise ValueError("Local DEM differs from registered bytes")
    with rasterio.open(path) as ds:
        z = ds.read(1, masked=True).astype(np.float64).filled(np.nan)
        if not ds.crs.is_projected or z.size > 10000:
            raise ValueError("Kriging requires bounded metric source")
        valid = np.isfinite(z)
        yy, xx = np.indices(z.shape)
        # Fixed deterministic sampling design; all other actual cells withheld.
        known = valid & (yy % 3 == 1) & (xx % 3 == 1)
        n = int(known.sum())
        if not 3 <= n <= 200:
            raise ValueError(
                "Insufficient or excessive observed sampling support"
            )
        observations = np.where(known, z, np.nan)
        sill = float(np.var(z[known], ddof=1))
        if not np.isfinite(sill) or sill <= 0:
            raise ValueError("Observed sample variance is not positive")
        range_m = float(5 * max(abs(ds.transform.a), abs(ds.transform.e)))
        target = folder / "kriging-observations.tif"
        profile = ds.profile.copy()
        profile.update(
            count=2, dtype="float64", nodata=np.nan, compress="deflate"
        )
        with rasterio.open(target, "w", **profile) as dst:
            dst.write(np.where(valid, 1.0, np.nan), 1)
            dst.write(observations, 2)
            dst.set_band_description(1, "Target validity only")
            dst.set_band_description(2, "Observed DEM sample")
    save(
        folder / "sampling-receipt.json",
        {
            "source_sha256": asset["sha256"],
            "sample_count": n,
            "withheld_cells": int(valid.sum()) - n,
            "output_sha256": digest_file(target),
            "design": "Every third native row and column, offset one; fixed before values are inspected",
            "parameters": {"range_m": range_m, "sill": sill},
            "scope": "Spatially withheld real DEM observations; not independent survey accuracy",
        },
    )
    yield case(
        "public-kriging",
        "kriging_observations",
        area,
        {
            "image": spec(
                target,
                "raster",
                "Sparse actual DEM samples and disjoint withheld cell support; no invented elevations",
            )
        },
        {
            "raster_config": {
                "mode": "multiband",
                "bands": [1, 2],
                "unit": "m",
                "semantics_confirmed": True,
            }
        },
        {"raster_kriging": {"range_m": range_m, "sill": sill}},
    )


def ahn_pair_cases(client, folder, identity):
    """Repeat AHN2/AHN3 airborne surveys, same published GeoTiles tile and NAP datum."""
    import httpx
    from tooling.research_public_specialty import fetch

    folder.mkdir(parents=True, exist_ok=True)
    center = Transformer.from_crs(28992, 4326, always_xy=True).transform(
        148500, 373125
    )
    rows = []
    # TU Delft GeoTiles: 57AN2_09, AHN2 61.5 MiB and AHN3 98.7 MiB.
    # Both published headers declare EPSG:7415 (RD New + NAP).
    with httpx.Client(
        timeout=httpx.Timeout(60, connect=15), follow_redirects=False
    ) as session:
        for version, years in (("AHN2", [2007, 2012]), ("AHN3", [2014, 2019])):
            url = f"https://geotiles.citg.tudelft.nl/{version}_T/57AN2_09.LAZ"
            header_url = url.removesuffix(".LAZ") + ".txt"
            header = fetch(session, header_url, 256 * 1024)
            (folder / (version + "-header.txt")).write_bytes(header)
            if b"28992" not in header or b"5709" not in header:
                raise ValueError(
                    "Published AHN header lacks RD New and NAP datum"
                )
            raw = folder / (version + ".laz")
            raw.write_bytes(fetch(session, url, 128 * 1024**2))
            area, epsg, datum, main, ground, n, g = crop_cloud(
                raw, center, folder / version, side=30.0
            )
            if epsg != 28992 or "NAP" not in datum:
                raise ValueError("AHN native CRS or vertical datum differs")
            rows.append((area, epsg, datum, main))
            save(
                folder / (version + "-receipt.json"),
                {
                    "url": url,
                    "header_url": header_url,
                    "header_sha256": digest_file(
                        folder / (version + "-header.txt")
                    ),
                    "raw_sha256": digest_file(raw),
                    "crop_sha256": digest_file(main),
                    "survey_interval_years": years,
                    "points": n,
                    "area": area,
                    "epsg": epsg,
                    "vertical_datum": datum,
                    "license": "AHN public data, GeoTiles remixed CC-BY",
                    "survey_reference": "https://www.ahn.nl/kwaliteitsbeschrijving",
                },
            )
    a, b = rows
    if a[:3] != b[:3] or digest_file(a[3]) == digest_file(b[3]):
        raise ValueError(
            "AHN epochs differ in grid or are duplicate observations"
        )

    def src(row, version):
        return spec(
            row[3],
            "cloud",
            version
            + " actual airborne LiDAR, GeoTiles 57AN2_09, common RD New/NAP datum",
            epsg=row[1],
            vertical_datum=row[2],
        )

    sources = {"cloud": src(b, "AHN3"), "reference_cloud": src(a, "AHN2")}
    yield case(
        "public-ahn-pair",
        "cloud_pair",
        a[0],
        sources,
        tools=["lidar_surface_change", "lidar_registration"],
    )
    uncertainty = {
        "horizontal_sigma_m": 0.1,
        "vertical_sigma_m": 0.1,
        "registration_sigma_m": 0.1,
    }
    save(
        folder / "covariance-scenario.json",
        {
            "parameters": uncertainty,
            "scope": "Conditional covariance sensitivity on real repeat surveys; assumed standard deviations, not survey-calibrated uncertainty",
        },
    )
    yield case(
        "public-ahn-covariance",
        "cloud_pair",
        a[0],
        sources,
        parameters={"lidar_covariance_change": uncertainty},
        tools=["lidar_covariance_change"],
    )


def paired_lidar_cases(client, folder, identity):
    # Prefer a documented repeat-survey pair with common vertical datum.
    # Retain the USGS catalog route as a bounded independent fallback.
    try:
        yield from ahn_pair_cases(client, folder / "ahn", identity)
        return
    except Exception as error:
        folder.mkdir(parents=True, exist_ok=True)
        save(folder / "ahn-rejected.json", {"detail": safe_error(error)})
    yield from usgs_paired_lidar_cases(client, folder / "usgs", identity)


def usgs_paired_lidar_cases(client, folder, identity):
    """Discover separate overlapping survey intervals; never pair same-epoch tiles."""
    from imagery.trusted_sources import search, download, instant
    from imagery.research_acquisition import client as source_client

    folder.mkdir(parents=True, exist_ok=True)
    # Coastal storm-recovery regions have repeat survey programmes.
    # Fixed site and interval ordering, never select by change results.
    sites = (
        LAND,
        (-75.646, 35.252),
        (-75.604, 35.957),
        (-77.804, 34.213),
        (-85.805, 30.188),
    )
    intervals = ((2014, 2017), (2018, 2020), (2021, 2023), (2024, 2025))
    errors = []
    accepted = []
    with source_client() as session:
        for site_index, center in enumerate(sites):
            accepted = []
            area = metric_area(
                center, 40, 32600 + int((center[0] + 180) // 6) + 1
            )
            candidates = {}
            for first, last in intervals:
                # The trusted-source search limits requests to one year.
                for year in range(first, last + 1):
                    try:
                        found = search(
                            session,
                            "3dep-lidar-copc",
                            list(shape(area).bounds),
                            start=f"{year}-01-01T00:00:00Z",
                            end=f"{year}-12-31T23:59:59Z",
                        )
                        save(
                            folder / f"discovery-{site_index}-{year}.json",
                            found,
                        )
                        candidates.update(
                            {v["item"]: v for v in found["candidates"]}
                        )
                    except Exception as e:
                        errors.append(
                            {
                                "site": site_index,
                                "year": year,
                                "error": safe_error(e),
                            }
                        )
                # Avoid downloading unless genuinely separate epochs exist.
                if any(
                    instant(v["start_datetime"]) > instant(w["end_datetime"])
                    for v in candidates.values()
                    for w in candidates.values()
                    if v.get("start_datetime") and w.get("end_datetime")
                ):
                    break
            ordered = sorted(
                candidates.values(),
                key=lambda x: (x["start_datetime"], x["item"]),
            )
            if not any(
                instant(v["start_datetime"]) > instant(w["end_datetime"])
                for v in ordered
                for w in ordered
                if v.get("start_datetime") and w.get("end_datetime")
            ):
                continue
            site_folder = folder / f"site-{site_index}"
            site_folder.mkdir()
            trials = list(
                {v["item"]: v for v in ordered[:2] + ordered[-3:]}.values()
            )
            for i, item in enumerate(trials):
                # A separate catalog interval is necessary, not sufficient for
                # independent accuracy. Source receipts retain actual dates.
                if not item.get("start_datetime") or not item.get(
                    "end_datetime"
                ):
                    continue
                if accepted and not (
                    instant(item["start_datetime"])
                    > instant(accepted[0][0]["end_datetime"])
                    or instant(item["end_datetime"])
                    < instant(accepted[0][0]["start_datetime"])
                ):
                    continue
                path = site_folder / f"epoch-{i}.laz"
                try:
                    receipt = download(session, item, path, 128)
                    save(site_folder / f"epoch-{i}-receipt.json", receipt)
                    a, epsg, datum, main, ground, n, g = crop_cloud(
                        path, center, site_folder / f"epoch-{i}"
                    )
                    if accepted and (epsg, datum) != (
                        accepted[0][2],
                        accepted[0][3],
                    ):
                        raise ValueError("Survey CRS or vertical datum differs")
                    accepted.append((item, a, epsg, datum, main, n))
                    save(
                        site_folder / f"epoch-{i}-crop.json",
                        {
                            "parent_sha256": digest_file(path),
                            "output_sha256": digest_file(main),
                            "area": a,
                            "points": n,
                            "epsg": epsg,
                            "datum": datum,
                        },
                    )
                    if len(accepted) == 2:
                        break
                except Exception as e:
                    errors.append(
                        {"item": item["item"], "error": str(e)[:1000]}
                    )
                    save(folder / "rejected.json", errors)
            if len(accepted) == 2:
                break
    if len(accepted) != 2:
        raise ValueError(
            "No two distinct overlapping metric survey intervals across fixed candidate sites: "
            + str(errors[-4:])[:1200]
        )
    a, b = accepted

    def cloud(row):
        return spec(
            row[4],
            "cloud",
            "USGS 3DEP real crop from separate catalog observation interval "
            + row[0]["start_datetime"],
            epsg=row[2],
            vertical_datum=row[3],
        )

    yield case(
        "public-lidar-pair",
        "cloud_pair",
        a[1],
        {"cloud": cloud(b), "reference_cloud": cloud(a)},
        tools=["lidar_surface_change", "lidar_registration"],
    )
    # Conditional uncertainty scenario, not claimed actual survey accuracy.
    # The explicit parameters are retained with the source and plan. A
    # surveyed covariance calibration remains a separate qualification.
    uncertainty = {
        "horizontal_sigma_m": 0.1,
        "vertical_sigma_m": 0.1,
        "registration_sigma_m": 0.1,
    }
    save(
        folder / "covariance-scenario.json",
        {
            "parameters": uncertainty,
            "scope": "Assumed 0.1 m component standard deviations for conditional sensitivity; not measured survey uncertainty",
            "source_items": [a[0]["item"], b[0]["item"]],
        },
    )
    yield case(
        "public-lidar-covariance",
        "cloud_pair",
        a[1],
        {"cloud": cloud(b), "reference_cloud": cloud(a)},
        tools=["lidar_covariance_change"],
        parameters={"lidar_covariance_change": uncertainty},
    )


from tooling.research_public_specialty import fusion_cases, runoff_cases, hyperspectral_cases, sar_cases

PROVIDERS = {
    "buildings": building_cases,
    "roads": road_cases,
    "lidar": lidar_cases,
    "landcover": landcover_cases,
    "landcover-training": landcover_training_cases,
    "temporal": temporal_cases,
    "kriging": kriging_cases,
    "lidar-pair": paired_lidar_cases,
    "runoff": runoff_cases,
    "fusion": fusion_cases,
    "hyperspectral": hyperspectral_cases,
    "sar": sar_cases,
}


def prepare(client, folder, identity, groups=None):
    from tooling.research_real_campaign import validate_cases

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cases = []
    events = []
    for group in PROVIDERS if groups is None else groups:
        if group not in PROVIDERS:
            raise ValueError("Unknown automatic source provider: " + group)
        expected = set(PUBLIC_TARGETS.get(group, ()))
        prepared = set()
        print("PUBLIC SOURCE:", group, flush=True)
        try:
            for row in PROVIDERS[group](client, folder / group, identity):
                tools = set(row.get("tools", PROFILES[row["profile"]]))
                try:
                    validate_cases([row])
                    if expected and not tools <= expected:
                        raise ValueError(
                            "Provider returned unregistered targets"
                        )
                except Exception as e:
                    events.append(
                        {
                            "group": group,
                            "status": "ACQUISITION_BLOCKED",
                            "tools": sorted(tools),
                            "detail": safe_error(e),
                        }
                    )
                    continue
                cases.append(row)
                prepared.update(tools)
                events.append(
                    {
                        "group": group,
                        "case": row["name"],
                        "status": "PREPARED",
                        "profile": row["profile"],
                        "tools": sorted(tools),
                    }
                )
                save(
                    folder / "prepared-manifest.json",
                    {"schema": "geofathom-real-campaign-1", "cases": cases},
                )
        except Exception as e:
            events.append(
                {
                    "group": group,
                    "status": "ACQUISITION_BLOCKED",
                    "tools": sorted(expected - prepared),
                    "detail": safe_error(e),
                }
            )
        missing = expected - prepared
        if missing and not any(
            e["group"] == group and e["status"] == "ACQUISITION_BLOCKED"
            for e in events
        ):
            events.append(
                {
                    "group": group,
                    "status": "ACQUISITION_BLOCKED",
                    "tools": sorted(missing),
                    "detail": "Provider did not admit all required real observations",
                }
            )
        save(folder / "acquisition-status.json", events)
    return cases, events
