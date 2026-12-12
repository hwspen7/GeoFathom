"""Bounded Planetary Computer DEM/RTC/COPC acquisition with byte receipts.

Catalog dates for a composite DSM are publication metadata, not survey dates.
No catalog record is treated as a calibration or independent accuracy certificate.
"""

from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.parse import urlsplit, urlencode

import httpx
import numpy as np
import rasterio
from pyproj import CRS

from .research_acquisition import _canonical, _stream, MAX_METADATA, PublicResponseError

API = 'https://planetarycomputer.microsoft.com/api/stac/v1'
SIGN = 'https://planetarycomputer.microsoft.com/api/sas/v1/sign'
SOURCES = {
    'cop-dem-glo-30': (
        'elevationeuwest.blob.core.windows.net',
        '/copernicus-dem/',
        {'data'},
        'dsm',
        'm',
    ),
    'sentinel-1-rtc': (
        'sentinel1euwestrtc.blob.core.windows.net',
        '/sentinel1-grd-rtc/',
        {'vv', 'vh'},
        'gamma0',
        'linear_power',
    ),
    '3dep-lidar-copc': (
        'usgslidareuwest.blob.core.windows.net',
        '/usgs-3dep-copc/',
        {'data'},
        'point_cloud',
        'm',
    ),
}
IDENTIFIER = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,249}')


def instant(value):
    if not isinstance(value, str) or len(value) > 64:
        raise ValueError(
            'Explicit timezone-aware observation timestamp required.'
        )
    result = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if result.tzinfo is None:
        raise ValueError('Timestamp requires a timezone.')
    return result.astimezone(timezone.utc)


def selection(collection, item, role):
    if collection not in SOURCES or role not in SOURCES[collection][2]:
        raise ValueError('Unsupported collection or physical asset role.')
    if (
        not isinstance(item, str)
        or not IDENTIFIER.fullmatch(item)
        or '..' in item
    ):
        raise ValueError('Invalid catalog item identifier.')
    return f'{API}/collections/{collection}/items/{item}'


def document(client, url):
    """Retry only transient metadata failures; each attempt starts empty."""
    import time
    from .usgs_lidar_sources import retry_delay

    for attempt in range(3):
        buffer = BytesIO()
        try:
            _stream(client, url, MAX_METADATA, buffer)
            return json.loads(buffer.getvalue())
        except PublicResponseError as error:
            if (
                error.status not in (408, 429, 500, 502, 503, 504)
                or attempt == 2
            ):
                raise
            delay = retry_delay(error, attempt)
            if delay > 30:
                raise
        except (httpx.TransportError, json.JSONDecodeError):
            if attempt == 2:
                raise
            delay = attempt + 1
        time.sleep(delay)
    raise AssertionError("Unreachable metadata retry state")


def manifest(collection, item, role, doc):
    selection(collection, item, role)
    if (
        not isinstance(doc, dict)
        or doc.get('type') != 'Feature'
        or doc.get('id') != item
        or doc.get('collection') != collection
    ):
        raise ValueError('Catalog identity differs from selected item.')
    props = doc.get('properties', {})
    if not isinstance(props, dict):
        raise ValueError('Invalid catalog properties.')
    acquired = props.get('datetime')
    start, end = props.get('start_datetime'), props.get('end_datetime')
    if acquired is not None:
        acquired = instant(acquired).isoformat()
        start = end = acquired
    elif start is None or end is None or instant(start) > instant(end):
        raise ValueError('Missing or inverted observation interval.')
    else:
        start, end = instant(start).isoformat(), instant(end).isoformat()
    asset = doc.get('assets', {}).get(role)
    if not isinstance(asset, dict):
        raise ValueError('Selected physical asset is unavailable.')
    href = asset.get('href')
    if not isinstance(href, str) or len(href) > 2048 or not href.isascii():
        raise ValueError('Invalid asset URL.')
    u = urlsplit(href)
    host, prefix, _, quantity, unit = SOURCES[collection]
    suffix = '.copc.laz' if quantity == 'point_cloud' else ('.tif', '.tiff')
    if (
        u.scheme != 'https'
        or u.netloc != host
        or u.query
        or u.fragment
        or not u.path.startswith(prefix)
        or not u.path.endswith(suffix)
        or not re.fullmatch(r'/[A-Za-z0-9_./-]+', u.path)
        or any(p in ('.', '..', '') for p in u.path.split('/')[1:])
    ):
        raise ValueError('Asset is outside the registered collection origin.')
    if quantity == 'point_cloud' and not u.path.endswith(
        '/' + item + '.copc.laz'
    ):
        raise ValueError('Point cloud item and asset differ.')
    if quantity == 'dsm' and not u.path.endswith('/' + item + '.tif'):
        raise ValueError('Elevation item and asset differ.')
    if quantity == 'gamma0':
        if not u.path.endswith('/measurement/iw-' + role + '.rtc.tiff'):
            raise ValueError('RTC polarization and asset path differ.')
        # Older STAC records omit s1:product_identifier. The registered blob
        # path still binds the complete scene ID and four-digit product CRC.
        product = u.path.split('/')[-3]
        declared_product = props.get('s1:product_identifier')
        if (
            not item.endswith('_rtc')
            or not re.fullmatch(re.escape(item[:-4]) + r'_[0-9A-F]{4}', product)
            or (declared_product is not None and declared_product != product)
        ):
            raise ValueError('RTC item and product identifier differ.')
        orbit = props.get('sat:relative_orbit')
        if (
            type(orbit) is not int
            or not 1 <= orbit <= 175
            or props.get('sat:orbit_state') not in ('ascending', 'descending')
        ):
            raise ValueError('RTC requires relative orbit and pass direction.')
    metadata = {
        k: props[k]
        for k in (
            'sat:relative_orbit',
            'sat:orbit_state',
            'sar:polarizations',
            'proj:epsg',
            'proj:code',
            'proj:projjson',
            'pc:count',
        )
        if k in props
    }
    result = dict(
        schema='geofathom-trusted-acquisition-1',
        collection=collection,
        item=item,
        role=role,
        href=href,
        quantity=quantity,
        unit=unit,
        datetime=acquired,
        start_datetime=start,
        end_datetime=end,
        metadata=metadata,
        vertical_datum='EGM2008' if quantity == 'dsm' else None,
        time_semantics='composite_publication_date_not_survey_epoch'
        if quantity == 'dsm'
        else 'catalog_observation_interval',
        qualification='Catalog semantics and byte identity; independent calibration, uncertainty and accuracy remain unverified.',
    )
    return {**result, 'manifest_sha256': _canonical(result)}


def resolve(client, collection, item, role):
    return manifest(
        collection,
        item,
        role,
        document(client, selection(collection, item, role)),
    )


def search(
    client,
    collection,
    bbox,
    start=None,
    end=None,
    limit=12,
    max_pages=1,
    *,
    require_complete_bbox=False,
):
    from intelligence.research_discovery import _bbox

    w, s, e, n = _bbox(bbox)
    if (
        collection not in SOURCES
        or e - w > 3
        or n - s > 3
        or type(limit) is not int
        or not 1 <= limit <= 12
    ):
        raise ValueError('Unsupported or unbounded source discovery.')
    if type(max_pages) is not int or not 1 <= max_pages <= 4:
        raise ValueError("Invalid catalog page budget.")
    query = {
        'collections': collection,
        'bbox': ','.join(map(str, bbox)),
        'limit': limit,
    }
    if start is not None or end is not None:
        a, b = instant(start), instant(end)
        if a > b or (b - a).total_seconds() > 366 * 86400:
            raise ValueError(
                'Observation interval must be ordered and at most 366 days.'
            )
        query['datetime'] = a.isoformat() + '/' + b.isoformat()
    url = API + '/search?' + urlencode(query)
    items = []
    visited = set()
    pages = 0
    continuation = "none"
    from urllib.parse import urljoin

    for _ in range(max_pages):
        if url in visited:
            break
        visited.add(url)
        pages += 1
        doc = document(client, url)
        page = doc.get("features") if isinstance(doc, dict) else None
        if not isinstance(page, list) or len(page) > limit:
            raise ValueError("Catalog exceeded requested page budget.")
        items.extend(page)
        links = doc.get("links", [])
        nxt = (
            next(
                (
                    row
                    for row in links
                    if isinstance(row, dict) and row.get("rel") == "next"
                ),
                None,
            )
            if isinstance(links, list)
            else None
        )
        if not nxt:
            break
        continuation = "available"
        href = nxt.get("href")
        if not isinstance(href, str) or nxt.get("method", "GET") != "GET":
            break
        target = urlsplit(urljoin(url, href))
        origin = urlsplit(API + "/search")
        if (target.scheme, target.netloc, target.path, target.fragment) != (
            origin.scheme,
            origin.netloc,
            origin.path,
            "",
        ):
            continuation = "rejected"
            break
        url = target.geturl()
    candidates, rejected, seen = [], [], set()
    coverage_tiles = []
    alternative_dates = []
    for item in items:
        try:
            key = item['id']
            if key in seen:
                raise ValueError('Duplicate catalog item.')
            seen.add(key)
            raw_bounds = item['bbox']
            # STAC permits a six-value 3D extent: west,south,zmin,east,north,zmax.
            if (
                collection == "3dep-lidar-copc"
                and isinstance(raw_bounds, list)
                and len(raw_bounds) == 6
            ):
                import math

                if (
                    any(
                        type(v) not in (int, float) or not math.isfinite(v)
                        for v in raw_bounds
                    )
                    or raw_bounds[2] > raw_bounds[5]
                ):
                    raise ValueError("Invalid 3D catalog extent.")
                raw_bounds = [raw_bounds[i] for i in (0, 1, 3, 4)]
            bounds = _bbox(raw_bounds)
            if min(e, bounds[2]) <= max(w, bounds[0]) or min(
                n, bounds[3]
            ) <= max(s, bounds[1]):
                raise ValueError('Catalog item does not overlap the request.')
            complete = (
                bounds[0] <= w
                and bounds[1] <= s
                and bounds[2] >= e
                and bounds[3] >= n
            )
            for role in sorted(SOURCES[collection][2]):
                entry = manifest(collection, key, role, item)
                if (
                    start is not None
                    and collection != 'cop-dem-glo-30'
                    and (
                        instant(entry['end_datetime']) < a
                        or instant(entry['start_datetime']) > b
                    )
                ):
                    raise ValueError(
                        'Catalog observation lies outside requested interval.'
                    )
                if collection == "3dep-lidar-copc":
                    coverage_tiles.append(
                        {
                            "manifest": {**entry, "id": entry["item"]},
                            "bbox": list(bounds),
                        }
                    )
                if require_complete_bbox and not complete:
                    raise ValueError(
                        'Catalog item does not cover the complete approved AOI bounds.'
                    )
                candidates.append(entry)
        except (ValueError, TypeError, KeyError) as error:
            rejected.append(
                {
                    'id': item.get('id') if isinstance(item, dict) else None,
                    'reason': str(error),
                }
            )
    return {
        'candidates': candidates,
        'rejected': rejected,
        'exhaustive': False,
        'pages': pages,
        'catalog_items': len(items),
        'continuation': continuation,
        **(
            {'coverage_tiles': coverage_tiles}
            if collection == "3dep-lidar-copc"
            else {}
        ),
        'research_approval': False,
        'qualification': 'Bounded catalog discovery; no valid-pixel coverage or independent accuracy attested.',
    }


def signed_href(client, href):
    signed = document(client, SIGN + '?' + urlencode({'href': href})).get(
        'href'
    )
    if not isinstance(signed, str) or len(signed) > 8192:
        raise ValueError('Invalid data access response.')
    raw, new = urlsplit(href), urlsplit(signed)
    if (new.scheme, new.netloc, new.path, new.fragment) != (
        raw.scheme,
        raw.netloc,
        raw.path,
        '',
    ):
        raise ValueError('Signing service changed asset origin or path.')
    return signed


def validate_file(path, approved):
    if approved['quantity'] == 'point_cloud':
        import laspy

        with laspy.open(path) as reader:
            h = reader.header
            crs = h.parse_crs()
            declared = approved['metadata'].get('pc:count')
            if (
                crs is None
                or not 0 < h.point_count <= 100_000_000
                or (declared is not None and h.point_count != declared)
            ):
                raise ValueError(
                    'Point cloud header lacks CRS or conflicts with catalog count.'
                )
            if not any(
                v.user_id == 'copc' and v.record_id == 1 for v in h.vlrs
            ):
                raise ValueError('Selected cloud is not COPC.')
            # Decode every record in bounded chunks, rejecting truncated compressed data.
            count = 0
            for points in reader.chunk_iterator(100_000):
                if not all(
                    np.isfinite(np.asarray(getattr(points, k))).all()
                    for k in ('x', 'y', 'z')
                ):
                    raise ValueError('Nonfinite point coordinates.')
                count += len(points)
            if count != h.point_count:
                raise ValueError('Incomplete point cloud.')
            return {
                'points': count,
                'crs': crs.to_string(),
                'compressed': h.are_points_compressed,
            }
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR'):
        with rasterio.open(path) as ds:
            if (
                ds.driver != 'GTiff'
                or ds.count != 1
                or not ds.crs
                or ds.gcps[0]
                or ds.rpcs
                or len(ds.files) != 1
                or ds.width * ds.height > 1_000_000_000
                or ds.width <= 0
                or ds.height <= 0
                or not all(np.isfinite(ds.transform))
                or ds.transform.a <= 0
                or ds.transform.e >= 0
                or ds.transform.b
                or ds.transform.d
            ):
                raise ValueError('Downloaded raster geometry is unsupported.')
            if approved['quantity'] == 'gamma0' and (
                not ds.crs.is_projected
                or ds.dtypes[0] != 'float32'
                or not np.allclose([ds.transform.a, -ds.transform.e], 10)
            ):
                raise ValueError(
                    'RTC asset must be a native ten metre float32 raster.'
                )
            if approved['quantity'] == 'dsm' and (
                ds.crs.to_epsg() != 4326 or ds.dtypes[0] != 'float32'
            ):
                raise ValueError(
                    'Copernicus DSM must be a geographic float32 raster.'
                )
            # Force block decode so valid headers alone cannot certify truncated TIFFs.
            from .remote_windowed import windows

            for win in windows(ds.width, ds.height, 512):
                ds.read(1, window=win)
            return {
                'crs': str(ds.crs),
                'shape': [ds.height, ds.width],
                'affine': list(ds.transform),
                'dtype': ds.dtypes[0],
            }


def download(
    client, approved, output, byte_budget_mb=512, *, transfer_deadline=None
):
    if type(byte_budget_mb) is not int or not 16 <= byte_budget_mb <= 2048:
        raise ValueError('Transfer byte budget must be 16–2048 MiB.')
    current = resolve(
        client, approved['collection'], approved['item'], approved['role']
    )
    if current != approved:
        raise ValueError('Catalog manifest changed; resolve again.')
    path = Path(output)
    created = False
    cloud = current['quantity'] == 'point_cloud'
    if cloud:
        from .usgs_lidar_sources import _restore_cached, _publish_cache, native_cache_root, NATIVE_LAZ_MAX_BYTES

        root = native_cache_root().with_name(".native-copc-cache")
        if path.exists():
            raise FileExistsError(str(path))
        try:
            cached = _restore_cached(
                root, current, path, validator=validate_file
            )
        except (ValueError, OSError, KeyError, TypeError):
            cached = None
        if cached is not None:
            if cached["bytes"] > min(
                byte_budget_mb * 1024**2, NATIVE_LAZ_MAX_BYTES
            ):
                path.unlink(missing_ok=True)
                raise ValueError(
                    "Native COPC cache exceeds approved byte budget."
                )
            return cached
    try:
        # The data credential is transient and never enters the receipt or logs.
        url = signed_href(client, current['href'])
        if current['quantity'] == 'point_cloud':
            from .usgs_lidar_sources import _download_bytes, NATIVE_LAZ_MAX_BYTES
            # Reuse the same native large-object transfer, including secure
            # Range resumption, without recording signed credentials.
            size, digest, retries = _download_bytes(
                client,
                url,
                path,
                max_bytes=min(byte_budget_mb * 1024**2, NATIVE_LAZ_MAX_BYTES),
                deadline=transfer_deadline,
            )
            created = True
        else:
            with path.open('xb') as stream:
                created = True
                size, digest = _stream(
                    client, url, byte_budget_mb * 1024**2, stream
                )
        grid = validate_file(path, current)
        receipt = {
            **current,
            'source_sha256': digest,
            'bytes': size,
            'native': grid,
            'research_approval': False,
            **(
                {'transfer': {'retries': retries, 'href': current['href']}}
                if cloud
                else {}
            ),
        }
        if cloud:
            try:
                status = _publish_cache(root, current, path, receipt)
            except (ValueError, OSError):
                status = "publication_failed"
            receipt = {
                **receipt,
                "cache": {
                    "status": status,
                    "manifest_sha256": current["manifest_sha256"],
                },
            }
        return receipt
    except BaseException:
        if created:
            path.unlink(missing_ok=True)
        raise
