"""Regional planning adversaries and actual paired GeoTIFF numerical paths."""

import copy
from datetime import datetime, timedelta, timezone
import json
import time
from uuid import uuid4
from pathlib import Path
import zipfile

import httpx
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box, mapping
from fastapi.testclient import TestClient

from imagery import fusion_region_plan as p
from imagery.fusion_region import optical_mosaic, mosaic, crop
from imagery.fusion_regional_managed import validate, archive_path
from imagery.remote_windowed import digest
from imagery.research_acquisition import _canonical
from test_fusion_cube import raster


def scenes(platform='sentinel-2a', days=(1, 10, 20)):
    rows = []
    for day in days:
        code = platform[-1].upper()
        item = f'S2{code}_17TKE_202506{day:02}_0_L2A'
        base = f'https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/17/T/KE/2025/6/{item}/'
        rows.append(
            dict(
                type='Feature',
                id=item,
                collection='sentinel-2-l2a',
                geometry=mapping(box(-83, 39, -82.9, 39.1)),
                properties={
                    'datetime': f'2025-06-{day:02}T15:00:00Z',
                    'platform': platform,
                    'eo:cloud_cover': 1,
                },
                assets={
                    role: {
                        'href': base + name,
                        'raster:bands': [{'scale': 0.0001, 'offset': -0.1}],
                    }
                    for role, name in [
                        ('red', 'B04.tif'),
                        ('nir', 'B08.tif'),
                        ('scl', 'SCL.tif'),
                    ]
                },
            )
        )
    return rows


def request():
    return dict(
        bbox=[-82.99, 39.01, -82.98, 39.02],
        start='2025-06-01T00:00:00Z',
        end='2025-06-30T00:00:00Z',
        include_dem=False,
    )


def catalog_client(rows, link=None):
    return httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200,
                stream=httpx.ByteStream(
                    json.dumps(
                        dict(
                            type='FeatureCollection',
                            features=rows,
                            links=[]
                            if link is None
                            else [dict(rel='next', href=link)],
                        )
                    ).encode()
                ),
            )
        )
    )


def test_same_platform_automatic_selection_and_frozen_plan():
    rows = scenes() + scenes('sentinel-2c', (1, 5, 10, 20))
    with catalog_client(rows) as c:
        plan = p.plan(c, request())
        assert (
            plan['selected_platform'] == 'sentinel-2c'
            and plan['asset_count'] == 9
        )
        validate({'plan': plan, 'plan_sha256': plan['plan_sha256']})
        plan['epochs'][0]['datetime'] = '2025-01-01T00:00:00Z'
        with pytest.raises(ValueError, match='changed'):
            validate({'plan': plan, 'plan_sha256': plan['plan_sha256']})
    with catalog_client(rows) as c:
        assert (
            p.plan(c, {**request(), 'platform': 'sentinel-2a'})[
                'selected_platform'
            ]
            == 'sentinel-2a'
        )


@pytest.mark.parametrize(
    'problem',
    ['too_few', 'cloud', 'geometry', 'calibration', 'unsupported_platform'],
)
def test_plan_requires_complete_calibrated_eligible_observations(problem):
    rows = scenes()
    if problem == 'too_few':
        rows.pop()
    elif problem == 'cloud':
        rows[0]['properties']['eo:cloud_cover'] = 90
    elif problem == 'geometry':
        rows[0]['geometry'] = mapping(box(-90, 40, -89, 41))
    elif problem == 'calibration':
        rows[0]['assets']['red'].pop('raster:bands')
    else:
        rows[0]['properties']['platform'] = 'unknown'
    with (
        catalog_client(rows) as c,
        pytest.raises(ValueError, match='Insufficient'),
    ):
        p.plan(c, request())


@pytest.mark.parametrize(
    'link',
    [
        'https://localhost/search',
        'http://earth-search.aws.element84.com/v1/search',
        'https://earth-search.aws.element84.com/v1/items',
        'https://earth-search.aws.element84.com/v1/search#x',
    ],
)
def test_catalog_does_not_follow_unapproved_pagination(link):
    with (
        catalog_client([], link) as c,
        pytest.raises(ValueError, match='origin'),
    ):
        p.catalog(c, 'optical', 'sentinel-2-l2a', request()['bbox'])


def test_paired_mosaic_never_combines_bands_from_different_native_pieces(
    tmp_path,
):
    target = raster(tmp_path / 'target.tif', np.zeros((32, 32)))['path']
    red = []
    nir = []
    qa = []
    for k in range(2):
        a = np.full((32, 32), 0.2 + k)
        b = np.full((32, 32), 0.4 + k)
        q = np.full((32, 32), 4.0)
        if k == 0:
            b[:16] = np.nan
            q[20:24] = 9
        red.append(
            raster(tmp_path / f'red{k}.tif', a, unit='reflectance')['path']
        )
        nir.append(
            raster(tmp_path / f'nir{k}.tif', b, unit='reflectance')['path']
        )
        qa.append(raster(tmp_path / f'qa{k}.tif', q)['path'])
    out = tmp_path / 'paired.tif'
    receipt = optical_mosaic(red, nir, qa, target, out)
    with rasterio.open(out) as ds:
        np.testing.assert_allclose(ds.read(2) - ds.read(1), 0.2, atol=1e-14)
        assert np.all(ds.read(1)[:16] == 1.2) and np.all(
            ds.read(1)[16:20] == 0.2
        )
        assert np.all(ds.read(1)[20:24] == 1.2) and np.all(ds.read(3) == 1)
    assert (
        receipt['valid_fraction'] == 1
        and sum(receipt['source_pixel_counts']) == 1024
    )
    with pytest.raises(ValueError, match='new'):
        optical_mosaic(red, nir, qa, target, out)
    with rasterio.open(qa[1], 'r+') as ds:
        ds.write(np.full((32, 32), 9.0), 1)
    failed = tmp_path / 'failed.tif'
    with pytest.raises(ValueError, match='insufficient'):
        optical_mosaic(red, nir, qa, target, failed, minimum_fraction=0.9)
    assert not failed.exists() and not list(tmp_path.glob('.paired-*'))


def test_partial_crop_decodes_actual_ranges_calibrates_and_never_requests_auxiliary_urls(
    tmp_path, monkeypatch
):
    doc = scenes()[0]
    approved = p.optical.manifest(doc['id'], 'red', doc)
    raw = tmp_path / 'original.tif'
    z = np.full((128, 128), 2500, dtype=np.uint16)
    with rasterio.open(
        raw,
        'w',
        driver='GTiff',
        height=128,
        width=128,
        count=1,
        dtype='uint16',
        crs='EPSG:4326',
        transform=from_origin(-83, 39.1, 0.001, 0.001),
        tiled=True,
        blockxsize=32,
        blockysize=32,
    ) as ds:
        ds.write(z, 1)
    data = raw.read_bytes()
    calls = []

    def handler(r):
        calls.append(str(r.url))
        assert str(r.url) == approved['href']
        start, end = map(int, r.headers['range'][6:].split('-'))
        return httpx.Response(
            206,
            headers={
                'content-range': f'bytes {start}-{end}/{len(data)}',
                'etag': '"stable"',
            },
            stream=httpx.ByteStream(data[start : end + 1]),
        )

    monkeypatch.setattr(p.optical, 'resolve', lambda *args: approved)
    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        result = crop(
            c,
            approved,
            [-82.99, 39.01, -82.98, 39.02],
            tmp_path / 'crop.tif',
            tmp_path / 'cache',
        )
    with rasterio.open(tmp_path / 'crop.tif') as ds:
        np.testing.assert_allclose(ds.read(1), 0.15)
        assert ds.units == ('reflectance',)
    assert (
        result['source_identity']['whole_object_sha256'] is None
        and len(calls) >= 3
    )


def test_regional_register_is_atomic_idempotent_and_project_scoped(
    tmp_path, monkeypatch
):
    from core.main import app
    from orchestration import queue

    monkeypatch.setenv('GEOFATHOM_DATABASE_PATH', str(tmp_path / 'db.sqlite'))
    monkeypatch.setenv('GEOFATHOM_IMAGERY_DIR', str(tmp_path / 'imagery'))
    monkeypatch.setenv('GEOFATHOM_MODEL_ADMIN_TOKEN', 'test-region')
    monkeypatch.setenv('GEOFATHOM_EXTERNAL_WORKER', '1')
    with catalog_client(scenes()) as c:
        plan = p.plan(c, request())
    h = {'X-GeoFathom-Admin-Token': 'test-region'}
    with TestClient(app) as client:
        project = client.post('/projects', json={'name': 'Region'}).json()['id']
        url = f'/projects/{project}/jobs'
        body = {
            'kind': 'regional_acquisition',
            'payload': {'plan': plan, 'plan_sha256': plan['plan_sha256']},
        }
        assert client.post(url, json=body).status_code == 403
        response = client.post(url, json=body, headers=h)
        assert response.status_code == 202, response.text
        uid = response.json()['id']
        path = archive_path(uid)
        path.parent.mkdir(parents=True, exist_ok=True)
        source = raster(
            tmp_path / 'result.tif', np.ones((32, 32)), unit='reflectance'
        )['path']
        with zipfile.ZipFile(path, 'w') as z:
            z.write(source, 'target.tif')
            z.write(source, 'optical.tif')
        result = dict(
            sha256=digest(path),
            plan=plan,
            products=[
                dict(
                    path='optical.tif',
                    kind='optical',
                    sha256=digest(source),
                    datetime=plan['epochs'][0]['datetime'],
                    band_roles={'red': 1, 'nir': 2},
                    qa_band=3,
                )
            ],
        )
        from storage.database import _connect

        with _connect() as conn:
            conn.execute(
                "UPDATE gis_jobs SET status='completed',result=? WHERE id=?",
                (json.dumps(result), uid),
            )
        route = (
            f'/projects/{project}/research/data/sources/regional/{uid}/register'
        )
        assert client.post(route).status_code == 403
        first = client.post(route, headers=h)
        assert first.status_code == 201, first.text
        assert (
            len(first.json()['assets']) == 2
            and first.json()['research_approval'] is False
        )
        second = client.post(route, headers=h)
        assert second.json() == first.json()
        other = client.post('/projects', json={'name': 'Other'}).json()['id']
        assert (
            client.post(
                f'/projects/{other}/research/data/sources/regional/{uid}/register',
                headers=h,
            ).status_code
            == 404
        )


@pytest.mark.parametrize(
    'problem', [None, 'duplicate', 'orbit', 'offset', 'platform']
)
def test_unique_sar_matching_retains_orbit_time_and_registered_platform_aliases(
    monkeypatch, problem
):
    from test_trusted_sources import scene

    radar = []
    for k, day in enumerate([2, 11, 21]):
        doc = scene('sentinel-1-rtc')
        old = doc['id']
        new = old.replace('20250101', f'202506{day:02}')
        doc['id'] = new
        doc['geometry'] = mapping(box(-83, 39, -82.9, 39.1))
        doc['bbox'] = [-83, 39, -82.9, 39.1]
        doc['properties'].update(
            datetime=f'2025-06-{day:02}T15:00:00Z',
            platform='SENTINEL-1A' if k == 0 else 'sentinel-1a',
        )
        doc['properties']['s1:product_identifier'] = doc['properties'][
            's1:product_identifier'
        ].replace('20250101', f'202506{day:02}')
        for a in doc['assets'].values():
            a['href'] = (
                a['href']
                .replace('20250101', f'202506{day:02}')
                .replace('/2025/1/1/', f'/2025/6/{day}/')
            )
        if problem == 'orbit':
            doc['properties']['sat:relative_orbit'] = 40 + k
        elif problem == 'offset':
            doc['properties']['datetime'] = f'2025-08-{day:02}T15:00:00Z'
        elif problem == 'platform':
            doc['properties']['platform'] = 'unknown-sensor'
        radar.append(doc)
    if problem == 'duplicate':
        radar.pop()
    monkeypatch.setattr(
        p,
        'catalog',
        lambda client, provider, *args: (
            scenes() if provider == 'optical' else radar,
            True,
        ),
    )
    with catalog_client([]) as client:
        if problem:
            with pytest.raises(ValueError, match='unique'):
                p.plan(client, {**request(), 'include_sar': True})
        else:
            plan = p.plan(client, {**request(), 'include_sar': True})
            assert len({e['sar']['vv']['item'] for e in plan['epochs']}) == 3
            assert all(
                e['sar']['vv']['metadata']['sat:relative_orbit'] == 42
                for e in plan['epochs']
            )


def test_joint_date_selection_finds_sparse_feasible_radar_series(monkeypatch):
    from test_trusted_sources import scene

    radar = []
    for day in [5, 10, 15]:
        doc = scene('sentinel-1-rtc')
        doc['id'] = doc['id'].replace('20250101', f'202506{day:02}')
        doc['geometry'] = mapping(box(-83, 39, -82.9, 39.1))
        doc['bbox'] = [-83, 39, -82.9, 39.1]
        doc['properties'].update(
            datetime=f'2025-06-{day:02}T15:00:00Z', platform='SENTINEL-1A'
        )
        doc['properties']['s1:product_identifier'] = doc['properties'][
            's1:product_identifier'
        ].replace('20250101', f'202506{day:02}')
        for a in doc['assets'].values():
            a['href'] = (
                a['href']
                .replace('20250101', f'202506{day:02}')
                .replace('/2025/1/1/', f'/2025/6/{day}/')
            )
        radar.append(doc)
    optical = scenes(days=(1, 5, 10, 15, 20))
    monkeypatch.setattr(
        p,
        'catalog',
        lambda client, provider, *args: (
            optical if provider == 'optical' else radar,
            True,
        ),
    )
    with catalog_client([]) as c:
        plan = p.plan(
            c,
            {
                **request(),
                'include_sar': True,
                'maximum_sar_time_offset_hours': 1,
            },
        )
    assert [e['day'] for e in plan['epochs']] == [
        '2025-06-05',
        '2025-06-10',
        '2025-06-15',
    ]
    assert len({e['sar']['vv']['item'] for e in plan['epochs']}) == 3
