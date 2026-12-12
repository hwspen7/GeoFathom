"""Explicit, replayable geographic context. No tile scraping or hidden downloads."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import math

import numpy as np

PROVIDER = "https://overpass-api.de/api/interpreter"
ATTRIBUTION = (
    "© OpenStreetMap contributors · ODbL · openstreetmap.org/copyright"
)
MAX_BYTES = 32 * 1024**2
MAX_FEATURES = 20000
MAX_VERTICES = 400000
SCHEMA = "geofathom-osm-context-1"


def bounds_for(area):
    from shapely.geometry import shape

    g = shape(area)
    if (
        g.geom_type not in ("Polygon", "MultiPolygon")
        or g.is_empty
        or not g.is_valid
    ):
        raise ValueError("Context requires a valid polygon AOI")
    x, y, X, Y = g.bounds
    if not (-180 < x < X < 180 and -85 < y < Y < 85):
        raise ValueError("Unsupported context bounds")
    margin = max(0.003, 0.15 * max(X - x, Y - y))
    b = [x - margin, y - margin, X + margin, Y + margin]
    if (
        b[2] - b[0] > 0.5
        or b[3] - b[1] > 0.5
        or not (-180 < b[0] < b[2] < 180 and -85 < b[1] < b[3] < 85)
    ):
        raise ValueError(
            "Public context acquisition is limited to 0.5 degree local envelopes"
        )
    return b


def query_for(bounds):
    w, s, e, n = bounds
    box = "(" + ",".join(format(x, ".8f") for x in (s, w, n, e)) + ")"
    return (
        "[out:json][timeout:40][maxsize:67108864];("
        'way["highway"~"^(motorway|trunk|primary|secondary|tertiary|residential|unclassified)$"]'
        + box
        + ";"
        'way["natural"~"^(coastline|water)$"]' + box + ";"
        'way["waterway"~"^(river|stream|canal|drain)$"]' + box + ";"
        'way["boundary"="administrative"]["admin_level"~"^(4|5|6|7|8)$"]'
        + box
        + ";"
        'way["leisure"="park"]' + box + ";"
        'node["place"~"^(city|town|suburb|village|neighbourhood|island)$"]'
        + box
        + ";"
        ");out tags geom;"
    )


def category(tags):
    if tags.get("natural") == "coastline":
        return "coastline"
    if tags.get("natural") == "water":
        return "water"
    if tags.get("waterway") in ("river", "stream", "canal", "drain"):
        return "waterway"
    if tags.get("boundary") == "administrative":
        return "boundary"
    if tags.get("leisure") == "park":
        return "park"
    if tags.get("highway") in ("motorway", "trunk", "primary", "secondary"):
        return "major_road"
    if tags.get("highway") in ("tertiary", "residential", "unclassified"):
        return "local_road"
    if tags.get("place") in (
        "city",
        "town",
        "suburb",
        "village",
        "neighbourhood",
        "island",
    ):
        return "place"
    return None


def _coord(obj):
    x, y = obj.get("lon"), obj.get("lat")
    if (
        type(x) not in (int, float)
        or type(y) not in (int, float)
        or not (
            math.isfinite(x)
            and math.isfinite(y)
            and -180 <= x <= 180
            and -90 <= y <= 90
        )
    ):
        raise ValueError("Invalid geographic context coordinate")
    return [float(x), float(y)]


def parse_response(data):
    if (
        not isinstance(data, dict)
        or data.get("remark")
        or not isinstance(data.get("elements"), list)
    ):
        raise ValueError("Incomplete or invalid Overpass response")
    elements = data["elements"]
    if len(elements) > MAX_FEATURES:
        raise ValueError("Context feature budget exceeded")
    result = []
    ids = set()
    vertices = 0
    for e in elements:
        tags = e.get("tags", {})
        kind = category(tags)
        if kind is None:
            continue
        typ = e.get("type")
        oid = e.get("id")
        if (
            type(oid) is not int
            or oid <= 0
            or typ not in ("node", "way")
            or (typ, oid) in ids
        ):
            raise ValueError("Invalid or duplicate context object")
        ids.add((typ, oid))
        if typ == "node":
            if kind != "place":
                continue
            coords = [_coord(e)]
        else:
            if kind == "place":
                continue
            coords = [_coord(p) for p in e.get("geometry", [])]
            if len(coords) < 2:
                raise ValueError("Mapped way has incomplete geometry")
        vertices += len(coords)
        if vertices > MAX_VERTICES:
            raise ValueError("Context coordinate budget exceeded")
        name = tags.get("name:en") or tags.get("name") or ""
        if not isinstance(name, str):
            raise ValueError("Invalid place name")
        name = " ".join(name.split())[:100]
        if not name.isascii():
            name = (
                ""  # English display names only; raw source remains immutable.
            )
        result.append(
            {
                "id": f"{typ}:{oid}",
                "category": kind,
                "coordinates": coords,
                "name": name,
                "place": tags.get("place") if typ == "node" else None,
            }
        )
    if not result:
        raise ValueError("No mapped geographic context returned")
    return result


@dataclass
class Context:
    bounds: list
    features: list
    receipt: dict


def fetch(area, path):
    """One bounded operator-authorized query, no automatic retry."""
    import httpx
    from datetime import datetime, timezone
    import time

    path = Path(path)
    bounds = bounds_for(area)
    query = query_for(bounds)
    if path.exists():
        raise ValueError("Context snapshot already exists")
    started = time.monotonic()
    raw = bytearray()
    with httpx.Client(
        timeout=httpx.Timeout(45.0, connect=10.0),
        follow_redirects=False,
        headers={
            "User-Agent": "GeoFathom scientific cartography (bounded operator query)"
        },
    ) as client:
        with client.stream("POST", PROVIDER, data={"data": query}) as response:
            response.raise_for_status()
            for block in response.iter_bytes():
                if time.monotonic() - started > 90:
                    raise TimeoutError("Context acquisition deadline exceeded")
                raw.extend(block)
                if len(raw) > MAX_BYTES:
                    raise ValueError("Context response exceeds byte cap")
    data = json.loads(raw)
    parse_response(data)
    payload = {
        "schema": SCHEMA,
        "provider": PROVIDER,
        "bounds": bounds,
        "query": query,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "response": data,
    }
    blob = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()
    if len(blob) > MAX_BYTES:
        raise ValueError("Context snapshot exceeds byte cap")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(blob)
    return load(path, area)


def load(path, area):
    from shapely.geometry import shape, box

    path = Path(path)
    with path.open("rb") as f:
        raw = f.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Context snapshot exceeds byte cap")
    d = json.loads(raw)
    b = d.get("bounds")
    if (
        d.get("schema") != SCHEMA
        or d.get("provider") != PROVIDER
        or not isinstance(b, list)
        or len(b) != 4
        or not all(type(x) in (int, float) and math.isfinite(x) for x in b)
    ):
        raise ValueError("Unsupported context snapshot")
    if not (
        -180 <= b[0] < b[2] <= 180
        and -85 <= b[1] < b[3] <= 85
        and b[2] - b[0] <= 0.5
        and b[3] - b[1] <= 0.5
        and box(*b).covers(shape(area))
    ):
        raise ValueError("Context envelope does not cover the approved AOI")
    if d.get("query") != query_for(b):
        raise ValueError("Context query identity differs")
    features = parse_response(d["response"])
    receipt = {
        "schema": SCHEMA,
        "provider": PROVIDER,
        "attribution": ATTRIBUTION,
        "snapshot_sha256": sha256(raw).hexdigest(),
        "query_sha256": sha256(d["query"].encode()).hexdigest(),
        "bounds": b,
        "retrieved_utc": d.get("retrieved_utc"),
        "osm_base_timestamp": d["response"]
        .get("osm3s", {})
        .get("timestamp_osm_base"),
        "features": len(features),
        "qualification": "Mapped context snapshot; not a complete or independently surveyed inventory.",
    }
    return Context(b, features, receipt)


def project(context, crs, extent):
    """Project only context geometry; never modify scientific raster coordinates."""
    from pyproj import Transformer
    from shapely.geometry import LineString, Polygon, Point, box

    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    clip = box(extent[0], extent[2], extent[1], extent[3])
    lines = {}
    polygons = {}
    labels = []
    for feature in context.features:
        p = np.asarray(feature["coordinates"], float)
        x, y = tr.transform(p[:, 0], p[:, 1])
        v = np.column_stack((x, y))
        if not np.isfinite(v).all():
            raise ValueError("Context reprojection failed")
        k = feature["category"]
        if k == "place":
            if clip.covers(Point(*v[0])) and feature["name"]:
                labels.append({**feature, "xy": v[0].tolist()})
            continue
        if (
            k in ("water", "park")
            and len(v) >= 4
            and np.array_equal(v[0], v[-1])
        ):
            poly = Polygon(v)
            if poly.is_valid and poly.area > 0:
                a = poly.intersection(clip)
                for g in (
                    [a] if a.geom_type == "Polygon" else getattr(a, "geoms", [])
                ):
                    if g.geom_type == "Polygon" and not g.is_empty:
                        polygons.setdefault(k, []).append(g)
        a = LineString(v).intersection(clip)
        for g in (
            [a] if a.geom_type == "LineString" else getattr(a, "geoms", [])
        ):
            if g.geom_type == "LineString" and not g.is_empty:
                lines.setdefault(k, []).append(np.asarray(g.coords))
    labels.sort(
        key=lambda f: (
            {
                "city": 0,
                "town": 1,
                "island": 2,
                "suburb": 3,
                "village": 4,
                "neighbourhood": 5,
            }.get(f["place"], 6),
            f["id"],
        )
    )
    return lines, polygons, labels
