"""Trusted source allowlists, malformed transfer cleanup and project API paths."""

import copy
from io import BytesIO
import json
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from imagery import trusted_sources as t

DEM = 'Copernicus_DSM_COG_10_N39_00_W084_00_DEM'
RADAR = 'S1A_IW_GRDH_1SDV_20250101T000000_20250101T000025_012345_ABCDEF_rtc'
CLOUD = 'USGS_LPC_OH_Test_2020_A20_tile'


def scene(collection):
    item = {
        'cop-dem-glo-30': DEM,
        'sentinel-1-rtc': RADAR,
        '3dep-lidar-copc': CLOUD,
    }[collection]
    props = {'datetime': '2025-01-01T00:00:00Z'}
    if collection == 'cop-dem-glo-30':
        assets = {
            'data': {
                'href': 'https://elevationeuwest.blob.core.windows.net/copernicus-dem/COP30_hh/'
                + DEM
                + '.tif'
            }
        }
    elif collection == 'sentinel-1-rtc':
        product = RADAR[:-4] + '_1234'
        prefix = (
            'https://sentinel1euwestrtc.blob.core.windows.net/sentinel1-grd-rtc/GRD/2025/1/1/IW/DV/'
            + product
            + '/measurement/'
        )
        assets = {
            r: {'href': prefix + 'iw-' + r + '.rtc.tiff'} for r in ['vv', 'vh']
        }
        props.update(
            {
                'sat:relative_orbit': 42,
                'sat:orbit_state': 'ascending',
                's1:product_identifier': product,
            }
        )
    else:
        assets = {
            'data': {
                'href': 'https://usgslidareuwest.blob.core.windows.net/usgs-3dep-copc/usgs-copc/OH_Test/copc/'
                + CLOUD
                + '.copc.laz'
            }
        }
        props = {
            'datetime': None,
            'start_datetime': '2020-01-01T00:00:00Z',
            'end_datetime': '2020-12-31T00:00:00Z',
            'pc:count': 8,
        }
    return {
        'id': item,
        'collection': collection,
        'type': 'Feature',
        'properties': props,
        'assets': assets,
        'bbox': [-84, 39, -83, 40],
    }


@pytest.mark.parametrize('collection', list(t.SOURCES))
def test_metadata_preserves_physics_intervals_and_identity(collection):
    doc = scene(collection)
    role = 'vv' if collection == 'sentinel-1-rtc' else 'data'
    m = t.manifest(collection, doc['id'], role, doc)
    assert len(m['manifest_sha256']) == 64
    if collection == 'cop-dem-glo-30':
        assert m['quantity'] == 'dsm' and m['vertical_datum'] == 'EGM2008'
        assert (
            m['time_semantics'] == 'composite_publication_date_not_survey_epoch'
        )
    if collection == '3dep-lidar-copc':
        assert (
            m['datetime'] is None and m['start_datetime'] != m['end_datetime']
        )


@pytest.mark.parametrize(
    'change',
    [
        'host',
        'http',
        'credentials',
        'query',
        'fragment',
        'port',
        'traversal',
        'escape',
        'item',
        'role',
        'collection',
        'naive',
        'interval',
        'orbit',
        'product',
    ],
)
def test_metadata_rejects_untrusted_or_ambiguous_assets(change):
    collection = 'sentinel-1-rtc'
    doc = scene(collection)
    url = doc['assets']['vv']['href']
    if change == 'host':
        url = url.replace('.net/', '.net.evil/')
    elif change == 'http':
        url = url.replace('https:', 'http:')
    elif change == 'credentials':
        url = url.replace('https://', 'https://user@')
    elif change == 'query':
        url += '?sig=secret'
    elif change == 'fragment':
        url += '#x'
    elif change == 'port':
        url = url.replace('.net/', '.net:443/')
    elif change == 'traversal':
        url = url.replace('/GRD/', '/../')
    elif change == 'escape':
        url = url.replace('/GRD/', '/%2e%2e/')
    elif change == 'item':
        doc['id'] = 'other'
    elif change == 'role':
        url = url.replace('iw-vv', 'iw-vh')
    elif change == 'collection':
        doc['collection'] = 'sentinel-1-grd'
    elif change == 'naive':
        doc['properties']['datetime'] = '2025-01-01'
    elif change == 'interval':
        doc['properties'].update(
            datetime=None,
            start_datetime='2025-01-02T00:00:00Z',
            end_datetime='2025-01-01T00:00:00Z',
        )
    elif change == 'orbit':
        doc['properties']['sat:relative_orbit'] = 0
    else:
        doc['properties']['s1:product_identifier'] = 'other'
    doc['assets']['vv']['href'] = url
    with pytest.raises(ValueError):
        t.manifest(collection, RADAR, 'vv', doc)


def raw_dem(tmp_path):
    p = tmp_path / 'raw.tif'
    with rasterio.open(
        p,
        'w',
        driver='GTiff',
        width=16,
        height=16,
        count=1,
        dtype='float32',
        crs='EPSG:4326',
        transform=from_origin(-84, 40, 1 / 3600, 1 / 3600),
    ) as ds:
        ds.write(np.full((16, 16), 120, np.float32), 1)
    return p.read_bytes()


def transport(doc, raw, mode=None):
    href = doc['assets']['data']['href']

    def handler(request):
        url = str(request.url)
        if url.startswith(t.SIGN):
            return httpx.Response(
                200,
                stream=httpx.ByteStream(
                    json.dumps(
                        {
                            'href': (
                                'https://localhost/x'
                                if mode == 'sign_origin'
                                else href + '?sp=r&sig=transient'
                            )
                        }
                    ).encode()
                ),
            )
        if '/items/' in url:
            changed = copy.deepcopy(doc)
            if mode == 'drift':
                changed['properties']['datetime'] = '2025-01-02T00:00:00Z'
            return httpx.Response(
                200, stream=httpx.ByteStream(json.dumps(changed).encode())
            )
        if mode == 'redirect':
            return httpx.Response(
                302, headers={'location': 'http://localhost/'}
            )
        if mode == 'short':
            return httpx.Response(
                200,
                stream=httpx.ByteStream(raw),
                headers={'content-length': str(len(raw) + 5)},
            )
        return httpx.Response(200, stream=httpx.ByteStream(raw))

    return httpx.Client(
        transport=httpx.MockTransport(handler), follow_redirects=False
    )


def test_download_verifies_bytes_and_strips_transient_access_token(tmp_path):
    doc = scene('cop-dem-glo-30')
    approved = t.manifest('cop-dem-glo-30', DEM, 'data', doc)
    raw = raw_dem(tmp_path)
    out = tmp_path / 'download.tif'
    with transport(doc, raw) as client:
        receipt = t.download(client, approved, out, 16)
    assert out.read_bytes() == raw and receipt['bytes'] == len(raw)
    assert (
        'transient' not in json.dumps(receipt)
        and receipt['research_approval'] is False
    )


@pytest.mark.parametrize(
    'mode', ['sign_origin', 'drift', 'redirect', 'short', 'invalid_tiff']
)
def test_transfer_failure_has_no_partial_or_approved_output(tmp_path, mode):
    doc = scene('cop-dem-glo-30')
    approved = t.manifest('cop-dem-glo-30', DEM, 'data', doc)
    out = tmp_path / 'new.tif'
    raw = b'bad' if mode == 'invalid_tiff' else raw_dem(tmp_path)
    with transport(doc, raw, mode) as client:
        with pytest.raises((ValueError, rasterio.errors.RasterioError)):
            t.download(client, approved, out, 16)
    assert not out.exists()


def test_discovery_is_bounded_rejects_nonoverlap_and_validates_before_io():
    doc = scene('cop-dem-glo-30')
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                stream=httpx.ByteStream(
                    json.dumps({'features': [doc]}).encode()
                ),
            )
        )
    ) as client:
        result = t.search(client, 'cop-dem-glo-30', [-83.9, 39.1, -83.8, 39.2])
        assert len(result['candidates']) == 1 and not result['exhaustive']
        assert (
            len(
                t.search(client, 'cop-dem-glo-30', [20, 20, 20.1, 20.1])[
                    'rejected'
                ]
            )
            == 1
        )
        with pytest.raises(ValueError):
            t.search(client, 'cop-dem-glo-30', [-180, -90, 180, 90])
        with pytest.raises(ValueError):
            t.search(client, 'cop-dem-glo-30', [-84, 39, -83, 40], limit=100)


def test_project_api_auth_and_durable_acquisition_receipt(
    tmp_path, monkeypatch
):
    from core.main import app
    from imagery import trusted_routes

    monkeypatch.setenv('GEOFATHOM_DATABASE_PATH', str(tmp_path / 'test.sqlite'))
    monkeypatch.setenv('GEOFATHOM_IMAGERY_DIR', str(tmp_path / 'imagery'))
    monkeypatch.setenv('GEOFATHOM_MODEL_ADMIN_TOKEN', 'trusted-test')
    doc = scene('cop-dem-glo-30')
    raw = raw_dem(tmp_path)
    monkeypatch.setattr(trusted_routes, 'client', lambda: transport(doc, raw))
    headers = {'X-GeoFathom-Admin-Token': 'trusted-test'}
    body = {'collection': 'cop-dem-glo-30', 'item': DEM, 'role': 'data'}
    with TestClient(app) as client:
        p = client.post('/projects', json={'name': 'Sources'}).json()['id']
        url = f'/projects/{p}/research/data/sources'
        assert client.post(url + '/resolve', json=body).status_code == 403
        response = client.post(url + '/resolve', json=body, headers=headers)
        assert response.status_code == 200, response.text
        payload = {
            **body,
            'manifest_sha256': response.json()['manifest_sha256'],
            'confirm_download': True,
            'byte_budget_mb': 16,
        }
        result = client.post(url + '/download', json=payload, headers=headers)
        assert result.status_code == 201, result.text
        assert (
            result.json()['asset_kind'] == 'raster'
            and result.json()['research_approval'] is False
        )
        uid = result.json()['asset']['id']
        from imagery.store import describe

        receipt = json.loads(describe(uid)['provenance'])
        assert receipt['quantity'] == 'dsm'
        assert (
            client.post(
                '/projects/does-not-exist/research/data/sources/resolve',
                json=body,
                headers=headers,
            ).status_code
            == 404
        )


def test_legacy_rtc_catalog_without_optional_product_property_is_still_bound_to_scene():
    d = scene('sentinel-1-rtc')
    del d['properties']['s1:product_identifier']
    assert t.manifest('sentinel-1-rtc', RADAR, 'vv', d)['quantity'] == 'gamma0'
    d['assets']['vv']['href'] = d['assets']['vv']['href'].replace(
        'ABCDEF_1234', 'ABCDEF_12XX'
    )
    with pytest.raises(ValueError):
        t.manifest('sentinel-1-rtc', RADAR, 'vv', d)


def test_lidar_discovery_accepts_3d_extent_and_bounded_same_origin_page():
    first = scene("3dep-lidar-copc")
    first["bbox"] = [-84, 39, 200, -83, 40, 500]
    second = copy.deepcopy(first)
    second["id"] = first["id"] + "_second"
    second["assets"]["data"]["href"] = first["assets"]["data"]["href"].replace(
        first["id"] + ".copc.laz", second["id"] + ".copc.laz"
    )
    replies = [
        {
            "features": [first],
            "links": [{"rel": "next", "href": t.API + "/search?token=next"}],
        },
        {"features": [second]},
    ]

    def handle(request):
        return httpx.Response(
            200, stream=httpx.ByteStream(json.dumps(replies.pop(0)).encode())
        )

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        result = t.search(
            client, "3dep-lidar-copc", [-83.9, 39.1, -83.8, 39.2], max_pages=2
        )
    assert result["pages"] == 2 and len(result["candidates"]) == 2


def test_usgs_vendor_observation_dates_are_not_publication_dates():
    from imagery.usgs_lidar_sources import observation_interval, trusted_url, DATA_PREFIXES
    from datetime import date

    xml = b"<metadata><idinfo><timeperd><timeinfo><rngdates><begdate>20200601</begdate><enddate>20200603</enddate></rngdates></timeinfo><current>ground condition</current></timeperd></idinfo></metadata>"
    assert observation_interval(xml) == (date(2020, 6, 1), date(2020, 6, 3))
    with pytest.raises(ValueError):
        observation_interval(
            xml.replace(b"ground condition", b"publication date")
        )
    with pytest.raises(ValueError):
        trusted_url(
            "https://rockyweb.usgs.gov.evil/vdelivery/Datasets/Staged/Elevation/LPC/tile.laz",
            DATA_PREFIXES,
            ".laz",
        )


def test_usgs_independent_catalog_requires_tile_and_verified_dates(monkeypatch):
    from imagery import usgs_lidar_sources as usgs
    from datetime import date

    base = "https://rockyweb.usgs.gov/vdelivery/Datasets/Staged/Elevation/LPC/Projects/"
    item = {
        "format": "LAZ",
        "downloadURL": base + "project/laz/tile.laz",
        "vendorMetaUrl": "https://thor-f5.er.usgs.gov/ngtoc/metadata/waf/elevation/lidar_point_cloud/laz/project/tile_meta.xml",
        "boundingBox": {"minX": -84, "minY": 39, "maxX": -83, "maxY": 40},
    }
    xml = b"<metadata><idinfo><timeperd><timeinfo><sngdate><caldate>20200601</caldate></sngdate></timeinfo><current>ground condition</current></timeperd></idinfo></metadata>"
    monkeypatch.setattr(usgs, "_bytes", lambda session, url: xml)
    row = usgs.manifest(
        None,
        item,
        [-83.9, 39.1, -83.8, 39.2],
        date(2020, 1, 1),
        date(2020, 12, 31),
    )
    assert row["item"] == "tile" and row["collection"] == "usgs-tnm-laz"
    with pytest.raises(ValueError, match="approved dates"):
        usgs.manifest(
            None,
            item,
            [-83.9, 39.1, -83.8, 39.2],
            date(2021, 1, 1),
            date(2021, 12, 31),
        )
    with pytest.raises(ValueError, match="original AOI"):
        usgs.manifest(
            None,
            item,
            [-85, 39.1, -83.8, 39.2],
            date(2020, 1, 1),
            date(2020, 12, 31),
        )

    # A malformed successful catalog response must not terminate a valid
    # subsequent lookup, nor admit a record without independent validation.
    import json

    responses = iter(
        [b'{"error":"temporary"}', json.dumps({"items": [item] * 25}).encode()]
    )
    waits = []
    monkeypatch.setattr(usgs.time, "sleep", waits.append)
    monkeypatch.setattr(
        usgs,
        "_bytes",
        lambda session, url: next(responses)
        if url.startswith(usgs.API + "?")
        else xml,
    )
    bbox = [-83.9, 39.1, -83.8, 39.2]
    result = usgs.discover(None, bbox, date(2020, 1, 1), date(2020, 12, 31))
    assert waits == [2] and len(result["candidates"]) == 1
    assert result["candidates"][0]["item"] == "tile"
    monkeypatch.setattr(
        usgs,
        "_bytes",
        lambda session, url: json.dumps({"items": [item] * 101}).encode(),
    )
    with pytest.raises(ValueError, match="hard limit 100"):
        usgs.discover(None, bbox, date(2020, 1, 1), date(2020, 12, 31))
    waits.clear()
    monkeypatch.setattr(
        usgs, "_bytes", lambda session, url: b'{"error":"temporary"}'
    )
    with pytest.raises(ValueError, match="after 3 attempts"):
        usgs.discover(None, bbox, date(2020, 1, 1), date(2020, 12, 31))
    assert waits == [2, 4]


def test_usgs_registered_download_alias_fallback_and_safe_diagnostics():
    from imagery.usgs_lidar_sources import registered_download, describe_url

    good = "https://rockyweb.usgs.gov/vdelivery/Datasets/Staged/Elevation/LPC/Projects/test/laz/tile.laz"
    assert (
        registered_download(
            {
                "downloadLazURL": "https://example.invalid/stale.laz",
                "urls": {"LAZ": good},
            }
        )
        == good
    )
    with pytest.raises(ValueError, match="Conflicting"):
        registered_download(
            {
                "downloadLazURL": good,
                "downloadURL": good.replace("tile.laz", "other.laz"),
            }
        )
    assert "secret" not in describe_url(
        "https://user:secret@example.invalid/tile.laz?token=secret"
    )


@pytest.mark.parametrize("separator", ["-", "/"])
def test_usgs_tnm_metadata_directory_uses_bound_wesm_collection_dates(
    monkeypatch, separator
):
    from datetime import date
    from imagery import usgs_lidar_sources as u

    project = "CO_Example_2020_B20"
    unit = "CO_Example_1_2020"
    base = (
        "https://rockyweb.usgs.gov/vdelivery/Datasets/Staged/Elevation/LPC/Projects/"
        + project
        + "/"
        + unit
    )
    folder = (
        "https://prd-tnm.s3.amazonaws.com/index.html?prefix=StagedProducts/Elevation/metadata/"
        + project
        + "/"
        + unit
    )
    item = {
        "format": "LAZ",
        "downloadURL": base + "/LAZ/tile.laz",
        "vendorMetaUrl": folder,
        "boundingBox": {"minX": -84, "minY": 39, "maxX": -83, "maxY": 40},
    }
    row = {
        "project": project,
        "workunit": unit,
        "collect_start": "2020-05-29".replace("-", separator),
        "collect_end": "2020-06-04".replace("-", separator),
        "lpc_link": base + "/",
        "lpc_pub_date": "2022-01-01",
        "horiz_crs": "26917",
        "vert_crs": "5703",
    }
    calls = []

    def wesm(session):
        calls.append(1)
        return [row]

    monkeypatch.setattr(u, "load_wesm", wesm)
    cache = {}
    bbox = [-83.9, 39.1, -83.8, 39.2]
    a = u.manifest(
        None, item, bbox, date(2020, 1, 1), date(2020, 12, 31), wesm_cache=cache
    )
    assert a["start_datetime"] == "2020-05-29T00:00:00Z"
    assert a["end_datetime"] == "2020-06-04T23:59:59Z"
    assert a["work_unit_evidence"]["collect_start"] == row["collect_start"]
    assert (
        a["metadata_href"] == u.WESM_URL
        and a["time_semantics"] == "usgs_wesm_work_unit_collection_interval"
    )
    assert (
        u.manifest(
            None,
            item,
            bbox,
            date(2020, 1, 1),
            date(2020, 12, 31),
            wesm_cache=cache,
        )
        == a
    )
    assert len(calls) == 1
    with pytest.raises(ValueError, match="approved dates"):
        u.manifest(
            None,
            item,
            bbox,
            date(2022, 1, 1),
            date(2022, 12, 31),
            wesm_cache=cache,
        )
    with pytest.raises(ValueError, match="work unit differ"):
        u.manifest(
            None,
            {**item, "vendorMetaUrl": folder + "x"},
            bbox,
            date(2020, 1, 1),
            date(2020, 12, 31),
            wesm_cache=cache,
        )
    with pytest.raises(ValueError, match="uniquely bind"):
        u.manifest(
            None,
            item,
            bbox,
            date(2020, 1, 1),
            date(2020, 12, 31),
            wesm_cache={"rows": [row, row]},
        )


@pytest.mark.parametrize(
    "suffix", ["&prefix=other", "/../other", "%2F..%2Fother", "&token=secret"]
)
def test_usgs_metadata_directory_rejects_scope_escape(suffix):
    from imagery.usgs_lidar_sources import metadata_directory

    base = "https://prd-tnm.s3.amazonaws.com/index.html?prefix=StagedProducts/Elevation/metadata/project/unit"
    with pytest.raises(ValueError):
        metadata_directory(base + suffix)


def test_usgs_wesm_csv_reads_documented_fields(monkeypatch):
    from imagery import usgs_lidar_sources as u

    raw = b"project,workunit,collect_start,collect_end,lpc_link\nA,B,2020-01-01,2020-02-01,https://rockyweb.usgs.gov/example\n"

    def stream(session, url, budget, out):
        assert url == u.WESM_URL and budget == u.WESM_MAX_BYTES
        out.write(raw)

    monkeypatch.setattr(u, "_stream", stream)
    assert u.load_wesm(None)[0]["collect_start"] == "2020-01-01"


@pytest.mark.parametrize(
    "value",
    [
        "2020/02/30",
        "2019/02/29",
        "2020-05/29",
        "05/29/2020",
        "2020/05",
        "2020",
        "2020/05/29T00:00:00Z",
        "",
        None,
    ],
)
def test_wesm_collection_date_rejects_ambiguous_or_invalid_calendar_dates(
    value,
):
    from imagery.usgs_lidar_sources import wesm_collection_date

    with pytest.raises(ValueError):
        wesm_collection_date(value)


def test_wesm_collection_date_accepts_leap_day():
    from datetime import date
    from imagery.usgs_lidar_sources import wesm_collection_date

    assert wesm_collection_date("2020/02/29") == date(2020, 2, 29)
    assert wesm_collection_date("2020-02-29") == date(2020, 2, 29)


def test_usgs_transfer_honors_retry_after_and_preserves_exact_url(
    tmp_path, monkeypatch
):
    from imagery import usgs_lidar_sources as u
    import hashlib

    href = "https://rockyweb.usgs.gov/vdelivery/Datasets/Staged/Elevation/LPC/Projects/p/u/LAZ/tile.laz"
    calls = []
    waits = []
    payload = b"native cloud bytes"

    def handle(request):
        calls.append(str(request.url))
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "8"})
        return httpx.Response(200, stream=httpx.ByteStream(payload))

    monkeypatch.setattr(u.time, "sleep", waits.append)
    path = tmp_path / "tile.laz"
    with httpx.Client(transport=httpx.MockTransport(handle)) as session:
        size, digest, retries = u._download_bytes(session, href, path)
    assert calls == [href, href] and waits == [8]
    assert (
        size == len(payload) and digest == hashlib.sha256(payload).hexdigest()
    )
    assert path.read_bytes() == payload
    assert retries == [
        {"attempt": 1, "failure": "http_429", "delay_seconds": 8}
    ]


@pytest.mark.parametrize(
    "status,after,expected_calls",
    [(429, "900", 1), (403, None, 1), (429, None, 3)],
)
def test_usgs_transfer_fail_closed_and_no_partial_file(
    tmp_path, monkeypatch, status, after, expected_calls
):
    from imagery import usgs_lidar_sources as u

    calls = []
    waits = []

    def handle(request):
        calls.append(str(request.url))
        return httpx.Response(
            status, headers={"Retry-After": after} if after is not None else {}
        )

    monkeypatch.setattr(u.time, "sleep", waits.append)
    path = tmp_path / "tile.laz"
    with httpx.Client(transport=httpx.MockTransport(handle)) as session:
        with pytest.raises(ValueError):
            u._download_bytes(
                session, "https://rockyweb.usgs.gov/example.laz", path
            )
    assert len(calls) == expected_calls and not path.exists()
    if expected_calls == 1:
        assert not waits


def test_usgs_transfer_never_overwrites_existing_file(tmp_path):
    from imagery import usgs_lidar_sources as u

    path = tmp_path / "tile.laz"
    path.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        u._download_bytes(None, "https://rockyweb.usgs.gov/example.laz", path)
    assert path.read_bytes() == b"existing"


def test_usgs_transfer_partial_transport_error_restarts_from_empty_file(
    tmp_path, monkeypatch
):
    from imagery import usgs_lidar_sources as u

    calls = []

    class Broken(httpx.SyncByteStream):

        def __iter__(self):
            yield b"partial"
            raise httpx.ReadError("Interrupted")

    def handle(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(200, stream=Broken())
        return httpx.Response(200, stream=httpx.ByteStream(b"complete"))

    monkeypatch.setattr(u.time, "sleep", lambda delay: None)
    path = tmp_path / "tile.laz"
    with httpx.Client(transport=httpx.MockTransport(handle)) as session:
        size, digest, retries = u._download_bytes(
            session, "https://rockyweb.usgs.gov/example.laz", path
        )
    assert path.read_bytes() == b"complete" and size == 8
    assert len(calls) == 2 and retries[0]["failure"] == "transport_error"
    assert retries[0]["received_bytes"] == len(b"partial")
    assert retries[0]["validated_resume_bytes"] == 0
    assert "Range" not in calls[1].headers


def test_native_laz_transfer_allows_large_registered_tile_budget(
    tmp_path, monkeypatch
):
    from imagery import usgs_lidar_sources as u
    import shutil
    from types import SimpleNamespace

    monkeypatch.setattr(
        shutil, "disk_usage", lambda path: SimpleNamespace(free=3 * 1024**3)
    )
    calls = []

    def attempt(session, href, output, limit, state, deadline):
        calls.append(limit)
        assert limit > 128 * 1024**2
        output.write(b"complete")
        return 8

    monkeypatch.setattr(u, "_native_attempt", attempt)
    path = tmp_path / "large.laz"
    size, digest, retries = u._download_bytes(
        None, "https://rockyweb.usgs.gov/example.laz", path
    )
    assert size == 8 and not retries
    assert calls == [1024**3] and path.read_bytes() == b"complete"


def test_native_laz_budget_accounts_for_disk_reserve(tmp_path, monkeypatch):
    from imagery import usgs_lidar_sources as u
    import shutil
    from types import SimpleNamespace

    reserve = u.NATIVE_LAZ_DISK_RESERVE
    monkeypatch.setattr(
        shutil, "disk_usage", lambda path: SimpleNamespace(free=reserve + 1024)
    )
    assert u.native_laz_budget(tmp_path / "tile.laz") == 1024
    monkeypatch.setattr(
        shutil, "disk_usage", lambda path: SimpleNamespace(free=reserve)
    )
    with pytest.raises(ValueError, match="Insufficient disk space"):
        u._download_bytes(
            None, "https://rockyweb.usgs.gov/example.laz", tmp_path / "tile.laz"
        )
    assert not (tmp_path / "tile.laz").exists()


def test_native_laz_rejects_oversize_header_before_reading(
    tmp_path, monkeypatch
):
    from imagery import usgs_lidar_sources as u
    from types import SimpleNamespace
    import shutil

    monkeypatch.setattr(
        shutil, "disk_usage", lambda path: SimpleNamespace(free=3 * 1024**3)
    )
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(
            200,
            headers={"Content-Length": str(u.NATIVE_LAZ_MAX_BYTES + 1)},
            stream=httpx.ByteStream(b"not a real tile"),
        )

    path = tmp_path / "tile.laz"
    with httpx.Client(transport=httpx.MockTransport(handle)) as session:
        with pytest.raises(
            ValueError,
            match="declared 1073741825 bytes; limit 1073741824 bytes",
        ):
            u._download_bytes(
                session, "https://rockyweb.usgs.gov/example.laz", path
            )
    assert len(calls) == 1 and not path.exists()


def test_native_laz_streaming_overrun_removes_partial_output(
    tmp_path, monkeypatch
):
    from imagery import usgs_lidar_sources as u

    monkeypatch.setattr(u, "native_laz_budget", lambda path: 8)

    class Blocks(httpx.SyncByteStream):

        def __iter__(self):
            yield b"123456"
            yield b"7890"

    path = tmp_path / "tile.laz"
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, stream=Blocks())
        )
    ) as session:
        with pytest.raises(
            ValueError, match="received at least 10 bytes; limit 8 bytes"
        ):
            u._download_bytes(
                session, "https://rockyweb.usgs.gov/example.laz", path
            )
    assert not path.exists()


def test_public_stream_keeps_existing_small_asset_limit():
    from imagery.research_acquisition import _stream
    from io import BytesIO

    output = BytesIO()
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"Content-Length": "9"},
                stream=httpx.ByteStream(b"123456789"),
            )
        )
    ) as session:
        with pytest.raises(ValueError, match="declared 9 bytes; limit 8 bytes"):
            _stream(session, "https://example.invalid/asset.tif", 8, output)
    assert output.getvalue() == b""


def test_native_laz_resumes_only_matching_strong_etag_suffix(
    tmp_path, monkeypatch
):
    from imagery import usgs_lidar_sources as u
    import hashlib

    calls = []

    class Broken(httpx.SyncByteStream):

        def __iter__(self):
            yield b"1234"
            raise httpx.ReadError("Interrupted")

    def handle(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(
                200,
                headers={"Content-Length": "10", "ETag": '"tile-v1"'},
                stream=Broken(),
            )
        assert request.headers["Range"] == "bytes=4-"
        assert request.headers["If-Range"] == '"tile-v1"'
        return httpx.Response(
            206,
            headers={
                "Content-Range": "bytes 4-9/10",
                "Content-Length": "6",
                "ETag": '"tile-v1"',
            },
            stream=httpx.ByteStream(b"567890"),
        )

    monkeypatch.setattr(u.time, "sleep", lambda delay: None)
    path = tmp_path / "tile.laz"
    with httpx.Client(transport=httpx.MockTransport(handle)) as session:
        count, digest, retries = u._download_bytes(
            session, "https://rockyweb.usgs.gov/example.laz", path
        )
    assert count == 10 and path.read_bytes() == b"1234567890"
    assert digest == hashlib.sha256(b"1234567890").hexdigest()
    assert retries[0]["resume_offset"] == 4 and len(calls) == 2
    assert (
        retries[0]["received_bytes"] == 4
        and retries[0]["validated_resume_bytes"] == 4
    )


@pytest.mark.parametrize(
    "range_value,etag",
    [
        ("bytes 3-9/10", '"tile-v1"'),
        ("bytes 4-9/11", '"tile-v1"'),
        ("bytes 4-9/10", '"tile-v2"'),
        ("bytes 4-9/10", 'W/"tile-v1"'),
    ],
)
def test_native_laz_rejects_inconsistent_resumed_response(
    tmp_path, monkeypatch, range_value, etag
):
    from imagery import usgs_lidar_sources as u

    calls = []

    class Broken(httpx.SyncByteStream):

        def __iter__(self):
            yield b"1234"
            raise httpx.ReadError("Interrupted")

    def handle(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(
                200,
                headers={"Content-Length": "10", "ETag": '"tile-v1"'},
                stream=Broken(),
            )
        return httpx.Response(
            206,
            headers={"Content-Range": range_value, "ETag": etag},
            stream=httpx.ByteStream(b"567890"),
        )

    monkeypatch.setattr(u.time, "sleep", lambda delay: None)
    path = tmp_path / "tile.laz"
    with httpx.Client(transport=httpx.MockTransport(handle)) as session:
        with pytest.raises(ValueError, match="partial response"):
            u._download_bytes(
                session, "https://rockyweb.usgs.gov/example.laz", path
            )
    assert not path.exists() and len(calls) == 2


def test_native_laz_range_ignored_restarts_without_duplicate_bytes(
    tmp_path, monkeypatch
):
    from imagery import usgs_lidar_sources as u

    calls = []

    class Broken(httpx.SyncByteStream):

        def __iter__(self):
            yield b"1234"
            raise httpx.ReadError("Interrupted")

    def handle(request):
        calls.append(request)
        headers = {"Content-Length": "10", "ETag": '"tile-v1"'}
        if len(calls) == 1:
            return httpx.Response(200, headers=headers, stream=Broken())
        assert request.headers["Range"] == "bytes=4-"
        return httpx.Response(
            200, headers=headers, stream=httpx.ByteStream(b"1234567890")
        )

    monkeypatch.setattr(u.time, "sleep", lambda delay: None)
    path = tmp_path / "tile.laz"
    with httpx.Client(transport=httpx.MockTransport(handle)) as session:
        count, _, _ = u._download_bytes(
            session, "https://rockyweb.usgs.gov/example.laz", path
        )
    assert count == 10 and path.read_bytes() == b"1234567890"


def test_native_laz_healthy_slow_transfer_can_exceed_old_480_second_limit(
    tmp_path, monkeypatch
):
    from imagery import usgs_lidar_sources as u

    clock = [0.0]
    monkeypatch.setattr(u.time, "monotonic", lambda: clock[0])

    class Slow(httpx.SyncByteStream):

        def __iter__(self):
            for block in (b"1234", b"5678", b"90"):
                clock[0] += 200
                yield block

    path = tmp_path / "tile.laz"
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200, headers={"Content-Length": "10"}, stream=Slow()
            )
        )
    ) as session:
        count, _, retries = u._download_bytes(
            session, "https://rockyweb.usgs.gov/example.laz", path
        )
    assert count == 10 and not retries and clock[0] == 600
    assert path.read_bytes() == b"1234567890"


def test_native_laz_terminal_time_budget_removes_incomplete_output(
    tmp_path, monkeypatch
):
    from imagery import usgs_lidar_sources as u

    clock = [0.0]
    monkeypatch.setattr(u.time, "monotonic", lambda: clock[0])

    class Slow(httpx.SyncByteStream):

        def __iter__(self):
            yield b"1234"
            clock[0] = u.NATIVE_LAZ_TOTAL_SECONDS + 1
            yield b"567890"

    path = tmp_path / "tile.laz"
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200, headers={"Content-Length": "10"}, stream=Slow()
            )
        )
    ) as session:
        with pytest.raises(ValueError, match="4 of 10 bytes received"):
            u._download_bytes(
                session, "https://rockyweb.usgs.gov/example.laz", path
            )
    assert not path.exists()


def test_native_laz_persistent_cache_reuses_exact_verified_bytes(
    tmp_path, monkeypatch
):
    from imagery import usgs_lidar_sources as u
    import hashlib
    from datetime import date

    payload = b"native complete tile"
    current = {
        "id": "tile",
        "href": "https://rockyweb.usgs.gov/example.laz",
        "manifest_sha256": "a" * 64,
    }
    calls = []
    monkeypatch.setattr(u, "discover", lambda *a: {"candidates": [current]})
    native = {
        "points": 100,
        "horizontal_epsg": 6342,
        "vertical_datum": "NAVD88 height",
    }
    monkeypatch.setattr(u, "_validate_native", lambda path, manifest: native)

    def transfer(session, href, path):
        calls.append(href)
        path.write_bytes(payload)
        return len(payload), hashlib.sha256(payload).hexdigest(), []

    monkeypatch.setattr(u, "_download_bytes", transfer)
    root = tmp_path / "cache"
    lo = date(2020, 1, 1)
    hi = date(2020, 12, 31)
    first = tmp_path / "first.laz"
    second = tmp_path / "second.laz"
    receipt = u.download(None, current, [], lo, hi, first, cache_root=root)
    assert receipt["cache"]["status"] == "stored"
    first.unlink()
    reused = u.download(None, current, [], lo, hi, second, cache_root=root)
    assert (
        reused["cache"]["status"] == "verified_hit"
        and second.read_bytes() == payload
    )
    assert (
        len(calls) == 1 and reused["source_sha256"] == receipt["source_sha256"]
    )
    assert reused["research_approval"] is False


def test_native_laz_corrupt_cache_is_not_accepted(tmp_path, monkeypatch):
    from imagery import usgs_lidar_sources as u
    import hashlib
    from datetime import date

    payload = b"native complete tile"
    current = {
        "id": "tile",
        "href": "https://rockyweb.usgs.gov/example.laz",
        "manifest_sha256": "b" * 64,
    }
    monkeypatch.setattr(u, "discover", lambda *a: {"candidates": [current]})
    monkeypatch.setattr(u, "_validate_native", lambda *a: {"points": 100})
    calls = []

    def transfer(session, href, path):
        calls.append(href)
        path.write_bytes(payload)
        return len(payload), hashlib.sha256(payload).hexdigest(), []

    monkeypatch.setattr(u, "_download_bytes", transfer)
    root = tmp_path / "cache"
    lo = date(2020, 1, 1)
    hi = date(2020, 12, 31)
    u.download(
        None, current, [], lo, hi, tmp_path / "first.laz", cache_root=root
    )
    (root / ("b" * 64) / "source.laz").write_bytes(b"x" * len(payload))
    out = tmp_path / "second.laz"
    receipt = u.download(None, current, [], lo, hi, out, cache_root=root)
    assert len(calls) == 2 and out.read_bytes() == payload
    assert receipt["cache"]["status"] != "verified_hit"


def test_native_laz_cache_cannot_bypass_changed_catalog(tmp_path, monkeypatch):
    from imagery import usgs_lidar_sources as u
    from datetime import date

    current = {"id": "tile", "manifest_sha256": "a" * 64}
    monkeypatch.setattr(
        u,
        "discover",
        lambda *a: {"candidates": [{**current, "manifest_sha256": "c" * 64}]},
    )
    out = tmp_path / "tile.laz"
    with pytest.raises(ValueError, match="manifest changed"):
        u.download(
            None,
            current,
            [],
            date(2020, 1, 1),
            date(2020, 12, 31),
            out,
            cache_root=tmp_path / "cache",
        )
    assert not out.exists()


def test_wesm_authoritative_directory_alias_binds_same_record(monkeypatch):
    from imagery import usgs_lidar_sources as u
    from datetime import date

    base = "https://rockyweb.usgs.gov/vdelivery/Datasets/Staged/Elevation/LPC/Projects/p/data_unit"
    folder = "https://prd-tnm.s3.amazonaws.com/index.html?prefix=StagedProducts/Elevation/metadata/p/metadata_unit"
    row = {
        "project": "p",
        "workunit": "registered_name",
        "lpc_link": base,
        "metadata_link": folder,
        "collect_start": "2020/01/01",
        "collect_end": "2020/02/01",
    }
    lo, hi, evidence = u.work_unit_evidence(
        None, folder, base + "/LAZ/tile.laz", {"rows": [row]}
    )
    assert (lo, hi) == (date(2020, 1, 1), date(2020, 2, 1))
    assert evidence["work_unit_evidence"]["metadata_link"] == folder
    with pytest.raises(ValueError):
        u.work_unit_evidence(
            None,
            folder,
            base + "/LAZ/tile.laz",
            {"rows": [{**row, "metadata_link": folder + "wrong"}]},
        )
    with pytest.raises(ValueError):
        u.work_unit_evidence(
            None, folder, base + "/LAZ/tile.laz", {"rows": [row, row]}
        )


def test_lidar_full_bbox_policy_rejects_partial_catalog_tile():
    doc = scene("3dep-lidar-copc")
    doc["bbox"] = [-84, 39, 200, -83, 40, 500]
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                stream=httpx.ByteStream(
                    json.dumps({"features": [doc]}).encode()
                ),
            )
        )
    ) as client:
        result = t.search(
            client,
            "3dep-lidar-copc",
            [-83.5, 39.1, -82.9, 39.2],
            require_complete_bbox=True,
        )
    assert (
        not result["candidates"]
        and "complete approved AOI" in result["rejected"][0]["reason"]
    )


def test_tnm_partial_catalog_tile_keeps_verified_date_and_coverage(monkeypatch):
    from imagery import usgs_lidar_sources as u
    from datetime import date

    base = "https://rockyweb.usgs.gov/vdelivery/Datasets/Staged/Elevation/LPC/Projects/"
    item = {
        "format": "LAZ",
        "sourceId": "tile",
        "downloadURL": base + "project/laz/tile.laz",
        "vendorMetaUrl": "https://thor-f5.er.usgs.gov/ngtoc/metadata/waf/elevation/lidar_point_cloud/laz/project/tile_meta.xml",
        "boundingBox": {"minX": -84, "minY": 39, "maxX": -83.5, "maxY": 40},
    }
    xml = b"<metadata><idinfo><timeperd><timeinfo><sngdate><caldate>20200601</caldate></sngdate></timeinfo><current>ground condition</current></timeperd></idinfo></metadata>"
    monkeypatch.setattr(
        u,
        "_bytes",
        lambda session, url: json.dumps({"items": [item]}).encode()
        if url.startswith(u.API)
        else xml,
    )
    result = u.discover(
        None, [-83.9, 39.1, -83.2, 39.2], date(2020, 1, 1), date(2020, 12, 31)
    )
    assert not result["candidates"] and len(result["coverage_tiles"]) == 1
    result = u.discover(
        None, [-83.9, 39.1, -83.2, 39.2], date(2021, 1, 1), date(2021, 12, 31)
    )
    assert (
        not result["coverage_tiles"]
        and result["alternative_dates"][0]["start"] == "2020-06-01"
    )


def test_usgs_empty_tiny_envelope_fallback_keeps_original_aoi_and_date(
    monkeypatch,
):
    from imagery import usgs_lidar_sources as u
    from datetime import date
    from urllib.parse import parse_qs, urlsplit

    base = "https://rockyweb.usgs.gov/vdelivery/Datasets/Staged/Elevation/LPC/Projects/"
    good = {
        "format": "LAZ",
        "sourceId": "tile",
        "downloadURL": base + "project/laz/tile.laz",
        "vendorMetaUrl": "https://thor-f5.er.usgs.gov/ngtoc/metadata/waf/elevation/lidar_point_cloud/laz/project/tile_meta.xml",
        "boundingBox": {"minX": -84, "minY": 39, "maxX": -83, "maxY": 40},
    }
    wrong = {
        **good,
        "sourceId": "outside",
        "boundingBox": {"minX": -82, "minY": 39, "maxX": -81, "maxY": 40},
    }
    xml = b"<metadata><idinfo><timeperd><timeinfo><sngdate><caldate>20200601</caldate></sngdate></timeinfo><current>ground condition</current></timeperd></idinfo></metadata>"
    calls = []

    def get(session, url):
        if url.startswith(u.API):
            calls.append(parse_qs(urlsplit(url).query)["bbox"][0])
            return json.dumps(
                {"items": [] if len(calls) == 1 else [wrong, good]}
            ).encode()
        return xml

    monkeypatch.setattr(u, "_bytes", get)
    bbox = [-83.9, 39.1, -83.8, 39.2]
    result = u.discover(None, bbox, date(2020, 1, 1), date(2020, 12, 31))
    assert len(calls) == 2 and len(result["candidates"]) == 1
    assert result["candidates"][0]["id"] == "tile"
    assert result["rejected"][0]["id"] == "outside"
    assert (
        result["attempt"]["queries"][1]["mode"] == "expanded_catalog_envelope"
    )


def test_registered_native_mirror_requires_full_object_identity():
    from imagery.usgs_lidar_sources import registered_download_aliases

    rocky = "https://rockyweb.usgs.gov/vdelivery/Datasets/Staged/Elevation/LPC/Projects/p/u/LAZ/tile.laz"
    s3 = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/LPC/Projects/p/u/LAZ/tile.laz"
    assert registered_download_aliases(
        {"downloadURL": rocky, "downloadLazURL": s3}
    ) == [rocky, s3]
    with pytest.raises(ValueError, match="Conflicting"):
        registered_download_aliases(
            {
                "downloadURL": rocky,
                "downloadLazURL": s3.replace("/p/u/", "/other/u/"),
            }
        )


def test_copc_cache_reuses_verified_native_bytes_without_new_signing(
    tmp_path, monkeypatch
):
    import hashlib
    from imagery import trusted_sources as trusted
    from imagery import usgs_lidar_sources as u

    monkeypatch.setenv("GEOFATHOM_IMAGERY_DIR", str(tmp_path / "library"))
    current = trusted.manifest(
        "3dep-lidar-copc", CLOUD, "data", scene("3dep-lidar-copc")
    )
    monkeypatch.setattr(trusted, "resolve", lambda *a: current)
    payload = b"verified native bytes"
    calls = []

    def sign(*args):
        calls.append("sign")
        return current["href"]

    monkeypatch.setattr(trusted, "signed_href", sign)
    monkeypatch.setattr(trusted, "validate_file", lambda *a: {"points": 8})

    def download(session, href, path, **kwargs):
        calls.append("download")
        path.write_bytes(payload)
        return len(payload), hashlib.sha256(payload).hexdigest(), []

    monkeypatch.setattr(u, "_download_bytes", download)
    first = trusted.download(None, current, tmp_path / "one.laz", 16)
    second = trusted.download(None, current, tmp_path / "two.laz", 16)
    assert (
        first["cache"]["status"] == "stored"
        and second["cache"]["status"] == "verified_hit"
    )
    assert calls == ["sign", "download"]
    assert (tmp_path / "two.laz").read_bytes() == payload


def test_native_transfer_terminal_read_timeout_reports_attempts_and_removes_partial(
    tmp_path, monkeypatch
):
    from imagery import usgs_lidar_sources as u
    import httpx

    requests = []

    class Interrupted(httpx.SyncByteStream):

        def __iter__(self):
            yield b"1234"
            raise httpx.ReadTimeout("private credential must not escape")

    def handle(request):
        requests.append(request)
        assert request.extensions["timeout"]["read"] <= 90
        return httpx.Response(200, stream=Interrupted())

    monkeypatch.setattr(u.time, "sleep", lambda _: None)
    target = tmp_path / "timeout.laz"
    with httpx.Client(transport=httpx.MockTransport(handle)) as session:
        with pytest.raises(
            httpx.ReadTimeout,
            match="exhausted after 3 attempts; ReadTimeout; received 4 bytes",
        ) as err:
            u._download_bytes(
                session, "https://example.invalid/tile.laz?sig=private", target
            )
    assert len(requests) == 3 and not target.exists()
    assert all("Range" not in request.headers for request in requests)
    assert "validated resume offset 0" in str(err.value)
    assert "private" not in str(err.value)


def test_catalog_metadata_respects_retry_after_over_budget(monkeypatch):
    import httpx
    from imagery import trusted_sources as trusted
    from imagery.research_acquisition import PublicResponseError

    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(429, headers={"Retry-After": "600"})

    with httpx.Client(transport=httpx.MockTransport(handle)) as session:
        with pytest.raises(PublicResponseError):
            trusted.document(session, trusted.API + "/search")
    assert len(calls) == 1


def test_native_transfer_terminal_timeout_preserves_validated_offset_in_diagnostic(
    tmp_path, monkeypatch
):
    from imagery import usgs_lidar_sources as u
    import httpx

    requests = []

    class Interrupted(httpx.SyncByteStream):

        def __iter__(self):
            yield b"1234"
            raise httpx.ReadTimeout("private query")

    class NoProgress(httpx.SyncByteStream):

        def __iter__(self):
            raise httpx.ReadTimeout("private query")
            yield b""

    def handle(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                200,
                headers={"Content-Length": "10", "ETag": '"tile-v1"'},
                stream=Interrupted(),
            )
        assert request.headers["Range"] == "bytes=4-"
        assert request.headers["If-Range"] == '"tile-v1"'
        return httpx.Response(
            206,
            headers={
                "Content-Range": "bytes 4-9/10",
                "Content-Length": "6",
                "ETag": '"tile-v1"',
            },
            stream=NoProgress(),
        )

    monkeypatch.setattr(u.time, "sleep", lambda _: None)
    target = tmp_path / "timeout-validated.laz"
    with httpx.Client(transport=httpx.MockTransport(handle)) as session:
        with pytest.raises(
            httpx.ReadTimeout,
            match="exhausted after 3 attempts; ReadTimeout; received 4 bytes; validated resume offset 4",
        ) as err:
            u._download_bytes(
                session, "https://example.invalid/tile.laz?sig=private", target
            )
    assert len(requests) == 3 and not target.exists()
    assert "private" not in str(err.value)
