from io import BytesIO
from pathlib import Path
import laspy
import numpy as np
import pytest
from pyproj import CRS
import rasterio
from fastapi.testclient import TestClient

from imagery.lidar_cube_grid import grid_cloud
from test_fusion_cube import raster


def cloud():
    header = laspy.LasHeader(point_format=3, version='1.2')
    header.add_crs(CRS.from_epsg(32617))
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = np.array([500000.0, 4500000.0, 0.0])
    las = laspy.LasData(header)
    # One occupied cell, three ground returns, two canopy returns, one noise return.
    las.x = np.array([500002, 500003, 500004, 500005, 500006, 500007])
    las.y = np.array([4499998] * 6)
    las.z = np.array([100, 101, 102, 110, 112, 999])
    las.classification = [2, 2, 2, 5, 5, 7]
    output = BytesIO()
    las.write(output)
    output.seek(0)
    return output


def test_classified_streaming_grid_retains_observed_support_and_noise_exclusion(
    tmp_path,
):
    template = raster(tmp_path / 'target.tif', np.ones((8, 8)))
    out = tmp_path / 'surface.tif'
    receipt = grid_cloud(
        cloud(), template['path'], out, epsg=32617, datum='NAVD88'
    )
    with rasterio.open(out) as ds:
        assert ds.read(1)[0, 0] == 101 and ds.read(2)[0, 0] == 112
        assert ds.read(3)[0, 0] == 3 and ds.read(4)[0, 0] == 5
        assert np.isnan(ds.read(1)[1:]).all()
        assert ds.tags(1)['VERTICAL_DATUM'] == 'NAVD88'
    assert receipt['source_points'] == 6 and receipt['accepted_points'] == 5
    assert receipt['ground_cells'] == receipt['surface_cells'] == 1


@pytest.mark.parametrize('case', ['crs', 'support', 'existing', 'cancel'])
def test_cloud_grid_failures_preserve_inputs_and_clean_staging(tmp_path, case):
    template = raster(tmp_path / 'target.tif', np.ones((8, 8)))
    out = tmp_path / 'surface.tif'
    options = {'epsg': 32617, 'datum': 'NAVD88'}
    if case == 'crs':
        options['epsg'] = 32618
    if case == 'support':
        options['minimum_returns'] = 10
    if case == 'existing':
        out.write_bytes(b'preserve')
    if case == 'cancel':
        options['check'] = lambda: (_ for _ in ()).throw(ValueError('cancel'))
    with pytest.raises(ValueError):
        grid_cloud(cloud(), template['path'], out, **options)
    assert not list(tmp_path.glob('.lidar-grid-*'))
    assert (
        out.read_bytes() == b'preserve'
        if case == 'existing'
        else not out.exists()
    )


def test_project_cloud_to_raster_api_has_project_and_hash_isolation(
    tmp_path, monkeypatch
):
    from core.main import app
    from imagery.store import store_upload
    from intelligence.research_cloud import upload_stream

    monkeypatch.setenv(
        'GEOFATHOM_DATABASE_PATH', str(tmp_path / 'cloud.sqlite')
    )
    monkeypatch.setenv('GEOFATHOM_IMAGERY_DIR', str(tmp_path / 'imagery'))
    monkeypatch.setenv('GEOFATHOM_MODEL_ADMIN_TOKEN', 'grid-test')
    template = raster(tmp_path / 'target.tif', np.ones((8, 8)))
    asset = store_upload(Path(template['path']), 'grid.tif')
    h = {'X-GeoFathom-Admin-Token': 'grid-test'}
    with TestClient(app) as client:
        p = client.post('/projects', json={'name': 'Cloud grid'}).json()['id']
        c = upload_stream(p, cloud(), 'classified.las', 32617, 'NAVD88')
        payload = {
            'cloud_id': c['id'],
            'cloud_sha256': c['sha256'],
            'template_id': asset['id'],
            'template_sha256': asset['sha256'],
        }
        url = f'/projects/{p}/research/data/sources/grid-cloud'
        assert client.post(url, json=payload).status_code == 403
        result = client.post(url, json=payload, headers=h)
        assert result.status_code == 201, result.text
        assert (
            result.json()['grid']['ground_cells'] == 1
            and result.json()['research_approval'] is False
        )
        other = client.post('/projects', json={'name': 'Other'}).json()['id']
        assert (
            client.post(
                f'/projects/{other}/research/data/sources/grid-cloud',
                json=payload,
                headers=h,
            ).status_code
            == 404
        )
