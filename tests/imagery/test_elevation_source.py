import json
from pathlib import Path
import numpy as np
import pytest, rasterio
from rasterio.transform import from_origin
from imagery.research_elevation_source import extract


def source(tmp_path, monkeypatch, *, unit='m', kind='dsm'):
    from imagery.store import store_upload

    monkeypatch.setenv('GEOFATHOM_IMAGERY_DIR', str(tmp_path / 'imagery'))
    path = tmp_path / 'multi.tif'
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        width=32,
        height=32,
        count=2,
        dtype='float64',
        crs='EPSG:32617',
        transform=from_origin(500000, 4500000, 10, 10),
        nodata=np.nan,
    ) as ds:
        z = np.full((32, 32), 100.0)
        z[0] = np.nan
        ds.write(z, 1)
        ds.write(np.isfinite(z), 2)
        ds.set_band_unit(1, unit)
        ds.update_tags(1, VERTICAL_DATUM='EGM2008')
    provenance = dict(
        schema='geofathom-regional-asset-1',
        source_product=dict(kind=kind, datum='EGM2008'),
    )
    return store_upload(
        path, 'Regional DSM.tif', provenance=json.dumps(provenance)
    )


def test_regional_multiband_source_becomes_valid_terrain_without_losing_mask_or_datum(
    tmp_path, monkeypatch
):
    from imagery.store import image_file
    from imagery.remote_windowed import digest
    from terrain.engine import _check_dem

    asset = source(tmp_path, monkeypatch)
    result = extract(asset['id'], asset['sha256'], 1)
    assert (
        digest(image_file(asset['id'])) == asset['sha256']
        and result['research_approval'] is False
    )
    with rasterio.open(image_file(result['asset']['id'])) as ds:
        _check_dem(ds)
        assert (
            ds.count == 1
            and ds.units == ('m',)
            and np.isnan(ds.read(1)[0]).all()
        )
        assert (
            ds.tags()['SURFACE_TYPE'] == 'dsm'
            and ds.tags()['VERTICAL_DATUM'] == 'EGM2008'
        )


@pytest.mark.parametrize(
    'bad', ['hash', 'support_band', 'datum', 'unit', 'optical']
)
def test_semantic_or_identity_conflicts_never_create_a_new_source(
    tmp_path, monkeypatch, bad
):
    from imagery.store import imagery_dir

    asset = source(
        tmp_path,
        monkeypatch,
        unit='ft' if bad == 'unit' else 'm',
        kind='optical' if bad == 'optical' else 'dsm',
    )
    before = set(imagery_dir().glob('*.tif'))
    with pytest.raises(ValueError):
        extract(
            asset['id'],
            '0' * 64 if bad == 'hash' else asset['sha256'],
            2 if bad == 'support_band' else 1,
            'NAVD88' if bad == 'datum' else None,
        )
    assert set(imagery_dir().glob('*.tif')) == before and not list(
        imagery_dir().glob('.elevation-source-*')
    )


def test_elevation_http_permissions_and_same_grid_preparation(
    tmp_path, monkeypatch
):
    from fastapi.testclient import TestClient
    from core.main import app

    asset = source(tmp_path, monkeypatch)
    monkeypatch.setenv('GEOFATHOM_DATABASE_PATH', str(tmp_path / 'db.sqlite'))
    monkeypatch.setenv('GEOFATHOM_MODEL_ADMIN_TOKEN', 'elev-test')
    body = dict(
        image_id=asset['id'],
        image_sha256=asset['sha256'],
        band=1,
        confirm_elevation_metres=True,
    )
    with TestClient(app) as client:
        p = client.post('/projects', json={'name': 'Elevation'}).json()['id']
        url = f'/projects/{p}/research/data/sources/elevation-band'
        assert client.post(url, json=body).status_code == 403
        result = client.post(
            url, json=body, headers={'X-GeoFathom-Admin-Token': 'elev-test'}
        )
        assert result.status_code == 201, result.text
        assert (
            result.json()['elevation']['quantity'] == 'dsm'
            and result.json()['research_approval'] is False
        )
        assert (
            client.post(
                '/projects/00000000-0000-0000-0000-000000000000/research/data/sources/elevation-band',
                json=body,
                headers={'X-GeoFathom-Admin-Token': 'elev-test'},
            ).status_code
            == 404
        )
