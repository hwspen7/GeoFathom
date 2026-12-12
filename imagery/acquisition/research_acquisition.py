"""Bounded public Sentinel-2 L2A asset acquisition, not arbitrary URL fetching."""

from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import time
from urllib.parse import urlsplit

import httpx
import rasterio

CATALOG = "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/"
HOSTS = {
    "sentinel-cogs.s3.us-west-2.amazonaws.com",
    "sentinel-cogs.s3.amazonaws.com",
}
ROLES = {
    "blue": ("blue", "B02"),
    "green": ("green", "B03"),
    "red": ("red", "B04"),
    "nir": ("nir", "B08"),
    "rededge": ("rededge1", "B05"),
    "swir1": ("swir16", "B11"),
    "swir2": ("swir22", "B12"),
    "scl": ("scl", "SCL"),
}
MAX_BYTES = 256 * 1024**2
MAX_METADATA = 1024**2
ITEM = re.compile(r"S2[ABC]_[0-9]{2}[A-Z]{3}_[0-9]{8}_[0-9]{1,3}_L2A")
C1_ITEM = re.compile(r"S2[ABC]_T[0-9]{2}[A-Z]{3}_[0-9]{8}T[0-9]{6}_L2A")
C1_HOSTS = {
    "e84-earth-search-sentinel-data.s3.us-west-2.amazonaws.com",
    "e84-earth-search-sentinel-data.s3.amazonaws.com",
}


def collection_for(item):
    if isinstance(item, str) and C1_ITEM.fullmatch(item):
        return "sentinel-2-c1-l2a"
    if isinstance(item, str) and ITEM.fullmatch(item):
        return "sentinel-2-l2a"
    raise ValueError("Unsupported Sentinel-2 L2A item identifier.")


def _canonical(value):
    return sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def item_url(item):
    return (
        CATALOG.replace("/sentinel-2-l2a/", "/" + collection_for(item) + "/")
        + item
    )


def manifest(item, role, document):
    collection = collection_for(item)
    if role not in ROLES:
        raise ValueError("Unsupported Sentinel-2 band role.")
    if (
        not isinstance(document, dict)
        or document.get("type") != "Feature"
        or document.get("id") != item
        or document.get("collection") != collection
    ):
        raise ValueError("Catalog item identity differs from the request.")
    props = document.get("properties")
    if not isinstance(props, dict):
        raise ValueError("Missing acquisition metadata.")
    date = props.get("datetime")
    if not isinstance(date, str) or len(date) > 64:
        raise ValueError("Missing acquisition timestamp.")
    instant = datetime.fromisoformat(date.replace("Z", "+00:00"))
    if instant.tzinfo is None:
        raise ValueError("Acquisition timestamp needs a timezone.")
    key, band = ROLES[role]
    assets = document.get("assets")
    asset = assets.get(key) if isinstance(assets, dict) else None
    if not isinstance(asset, dict):
        raise ValueError("Requested band unavailable in this item.")
    href = asset.get("href")
    if not isinstance(href, str) or len(href) > 1024 or not href.isascii():
        raise ValueError("Invalid public asset URL.")
    url = urlsplit(href)
    # Exact HTTPS origin, no credentials, queries, escapes, redirects or path traversal.
    pattern = (
        r"/sentinel-s2-l2a-cogs/[0-9]{1,2}/[A-Z]/[A-Z]{2}/[0-9]{4}/[0-9]{1,2}/"
        + re.escape(item)
        + "/"
        + band
        + r"\.tif"
    )
    hosts = HOSTS
    if collection == "sentinel-2-c1-l2a":
        hosts = C1_HOSTS
        pattern = pattern.replace(
            "/sentinel-s2-l2a-cogs/", "/sentinel-2-c1-l2a/"
        )
    if (
        url.geturl() != href
        or url.scheme != "https"
        or url.netloc not in hosts
        or url.query
        or url.fragment
        or not re.fullmatch(pattern, url.path)
    ):
        raise ValueError(
            "Asset is outside the approved Sentinel COG origin or item path."
        )
    calibration = None
    rb = asset.get("raster:bands")
    if isinstance(rb, list) and len(rb) == 1 and isinstance(rb[0], dict):
        b = rb[0]
        scale = b.get("scale")
        offset = b.get("offset")
        if (
            type(scale) in (int, float)
            and type(offset) in (int, float)
            and 0 < scale <= 1e6
            and -1e6 <= offset <= 1e6
        ):
            calibration = {"scale": scale, "offset": offset}
    if (
        role != "scl"
        and collection == "sentinel-2-l2a"
        and calibration is not None
        and props.get("earthsearch:boa_offset_applied") is True
        and calibration["offset"] != 0
    ):
        raise ValueError(
            "Legacy catalog offset conflicts with applied BOA metadata; use Collection 1 or independently verified calibration."
        )
    result = {
        "schema": "geofathom-sentinel-acquisition-1",
        "collection": collection,
        "item": item,
        "role": role,
        "acquired_at": instant.isoformat(),
        "href": href,
        "catalog_calibration": calibration,
        "qualification": "Catalog metadata and downloaded raw bytes only; no reflectance, cloud or accuracy attestation.",
    }
    return {**result, "manifest_sha256": _canonical(result)}


class PublicResponseError(ValueError):
    """Sanitized HTTP failure, with status for bounded metadata retries."""

    def __init__(self, status, url, *, retry_after=None):
        self.status = int(status)
        self.retry_after = retry_after
        u = urlsplit(url)
        # Never include signed query strings, credentials or response bodies.
        super().__init__(
            f"Public source did not return a complete successful response. HTTP {self.status} at {u.hostname}{u.path}"
        )


def _stream(client, url, limit, sink, *, deadline=None, attempt_seconds=180):
    from .provider_health import record
    import httpx

    started = time.monotonic()
    try:
        result = _stream_bytes(
            client,
            url,
            limit,
            sink,
            deadline=deadline,
            attempt_seconds=attempt_seconds,
        )
    except PublicResponseError as error:
        record(url, error.status, time.monotonic() - started)
        raise
    except httpx.TransportError:
        record(url, 0, time.monotonic() - started)
        raise
    else:
        record(url, 200, time.monotonic() - started)
        return result


def _stream_bytes(
    client, url, limit, sink, *, deadline=None, attempt_seconds=180
):
    # Larger, separately bounded native point-cloud transfers may explicitly
    # request a longer attempt. Existing raster/metadata defaults are unchanged.
    if type(attempt_seconds) is not int or not 1 <= attempt_seconds <= 600:
        raise ValueError("Invalid public transfer time budget.")
    local_deadline = time.monotonic() + attempt_seconds
    deadline = (
        min(deadline, local_deadline)
        if deadline is not None
        else local_deadline
    )
    if time.monotonic() >= deadline:
        raise ValueError("Public response exceeds transfer budget.")
    with client.stream(
        "GET", url, headers={"Accept-Encoding": "identity"}
    ) as response:
        if response.status_code != 200:
            raise PublicResponseError(
                response.status_code,
                url,
                retry_after=response.headers.get("Retry-After"),
            )
        if (
            response.headers.get("content-encoding", "identity").lower()
            != "identity"
        ):
            raise ValueError("Encoded public responses are not accepted.")
        size = response.headers.get("content-length")
        if size is not None:
            if (
                not size.isascii()
                or not size.isdecimal()
                or len(size) > 12
                or int(size) <= 0
            ):
                raise ValueError("Invalid public response Content-Length.")
            if int(size) > limit:
                raise ValueError(
                    f"Public response exceeds byte budget: declared {int(size)} bytes; limit {limit} bytes."
                )
        count = 0
        h = sha256()
        for block in response.iter_raw():
            count += len(block)
            if count > limit:
                raise ValueError(
                    f"Public response exceeds byte budget: received at least {count} bytes; limit {limit} bytes."
                )
            if time.monotonic() > deadline:
                raise ValueError(
                    "Public response exceeds transfer time budget."
                )
            sink.write(block)
            h.update(block)
        if not count or (size is not None and count != int(size)):
            raise ValueError("Incomplete public response.")
        return count, h.hexdigest()


def resolve(client, item, role):
    from io import BytesIO

    buffer = BytesIO()
    _stream(client, item_url(item), MAX_METADATA, buffer)
    return manifest(item, role, json.loads(buffer.getvalue()))


def download(client, approved, output):
    """Re-resolve the same item before download; remove incomplete output."""
    output = Path(output)
    if output.exists():
        raise ValueError("Download output already exists.")
    current = resolve(client, approved["item"], approved["role"])
    if current != approved:
        raise ValueError("Catalog manifest changed; review the new asset.")
    created = False
    try:
        with output.open("xb") as stream:
            created = True
            count, digest = _stream(client, current["href"], MAX_BYTES, stream)
        with output.open("rb") as stream:
            if stream.read(4) not in (
                b"II*\x00",
                b"MM\x00*",
                b"II+\x00",
                b"MM\x00+",
            ):
                raise ValueError("Public asset is not a TIFF.")
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
            with rasterio.open(output) as ds:
                if (
                    ds.driver != "GTiff"
                    or ds.count != 1
                    or not ds.crs
                    or not ds.crs.is_projected
                    or ds.crs.linear_units.lower()
                    not in ("metre", "meter", "metres", "meters")
                    or ds.gcps[0]
                    or ds.rpcs
                    or len(ds.files) != 1
                    or not 1 <= ds.width <= 20000
                    or not 1 <= ds.height <= 20000
                    or ds.dtypes[0] not in ("uint8", "uint16")
                    or not all(math.isfinite(x) for x in ds.transform)
                    or ds.transform.b != 0
                    or ds.transform.d != 0
                    or ds.transform.a <= 0
                    or ds.transform.e >= 0
                    or ds.transform.is_identity
                ):
                    raise ValueError(
                        "Downloaded asset is not a supported native Sentinel raster."
                    )
                resolution = (
                    10
                    if current["role"] in ("blue", "green", "red", "nir")
                    else 20
                )
                if not math.isclose(
                    ds.transform.a, resolution, rel_tol=0, abs_tol=1e-6
                ) or not math.isclose(
                    -ds.transform.e, resolution, rel_tol=0, abs_tol=1e-6
                ):
                    raise ValueError(
                        "Downloaded band does not have the registered native resolution."
                    )
                calibration = current["catalog_calibration"]
                if (
                    current["role"] != "scl"
                    and calibration is not None
                    and (ds.scales[0], ds.offsets[0]) != (1.0, 0.0)
                ):
                    if not (
                        math.isclose(
                            ds.scales[0],
                            calibration["scale"],
                            rel_tol=1e-6,
                            abs_tol=1e-12,
                        )
                        and math.isclose(
                            ds.offsets[0],
                            calibration["offset"],
                            rel_tol=1e-6,
                            abs_tol=1e-8,
                        )
                    ):
                        raise ValueError(
                            "GeoTIFF calibration conflicts with catalog calibration."
                        )
                grid = {
                    "crs": str(ds.crs),
                    "shape": [ds.height, ds.width],
                    "affine": list(ds.transform),
                    "dtype": ds.dtypes[0],
                    "scale": ds.scales[0],
                    "offset": ds.offsets[0],
                }
        return {
            **current,
            "source_sha256": digest,
            "bytes": count,
            "native_grid": grid,
            "research_approval": False,
        }
    except BaseException:
        if created:
            output.unlink(missing_ok=True)
        raise


def client():
    return httpx.Client(
        timeout=httpx.Timeout(30.0, connect=10.0),
        follow_redirects=False,
        trust_env=True,
    )
