"""Independent covariance oracles, adversarial semantics and durable workflows."""

import copy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4
import time

from fastapi.testclient import TestClient
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from imagery.fusion_cube import CubeConfig, build, propagate, temporal_gls
from imagery.remote_windowed import digest


def raster(path, data, res=10, unit=None):
    data = np.asarray(data, float)
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        width=data.shape[1],
        height=data.shape[0],
        count=1,
        crs='EPSG:32617',
        transform=from_origin(500000, 4500000, res, res),
        dtype='float64',
        nodata=np.nan,
    ) as ds:
        ds.write(data, 1)
        if unit:
            ds.set_band_unit(1, unit)
    return {'path': str(path), 'sha256': digest(path), 'band': 1}


def fixture(root, all_products=False):
    epochs = []
    for i, day in enumerate([0, 3, 11, 23]):
        date = (
            datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=day)
        ).isoformat()
        ch = {}
        specs = [
            ('red', 'reflectance', 'reflectance', 0.2, 0.01),
            ('nir', 'reflectance', 'reflectance', 0.4 + day * 0.002, 0.02),
        ]
        if all_products:
            specs += [
                ('vv', 'gamma0', 'linear_power', 0.2, 0.01),
                ('vh', 'gamma0', 'linear_power', 0.04 + day * 0.001, 0.002),
                ('dtm', 'dtm', 'm', 100.0, 0.1),
                ('dsm', 'dsm', 'm', 112.0 + day * 0.05, 0.2),
                ('first', 'estimate', 'm', 12.0 + day * 0.05, 0.3),
                ('second', 'estimate', 'm', 12.0 + day * 0.05, 0.4),
            ]
        for name, quantity, unit, value, sd in specs:
            # Mixed native grids and QA resolutions exercise the actual sampler.
            res = 20 if name == 'nir' else 10
            shape = (32, 32) if res == 20 else (64, 64)
            ref = raster(root / f'{i}-{name}.tif', np.full(shape, value), res)
            ch[name] = {
                'source': ref,
                'sd': sd,
                'quantity': quantity,
                'unit': unit,
                'sensor': 'fixture-' + quantity,
                'datetime': date,
                'evidence': 'Analytic test fixture, standard error supplied independently.',
            }
            if quantity in ('dtm', 'dsm'):
                ch[name]['datum'] = 'NAVD88'
            if quantity == 'gamma0':
                ch[name].update(relative_orbit=42, orbit_state='ascending')
            if quantity == 'estimate':
                ch[name]['measurand'] = 'height'
        epochs.append({'id': f'epoch-{i}', 'datetime': date, 'channels': ch})
    products = (
        ['ndvi', 'radar_db_ratio', 'canopy_height', 'gls']
        if all_products
        else ['ndvi']
    )
    return {
        'target': epochs[0]['channels']['red']['source'],
        'epochs': epochs,
        'products': products,
        'pair_correlation': dict.fromkeys(products, 0.2),
        'temporal_correlation': np.eye(4).tolist(),
        'temporal_error_evidence': 'Analytic independent acquisition errors; test fixture only.',
        'tile': 32,
        'workers': 1,
    }


@pytest.mark.parametrize(
    'kind', ['ndvi', 'radar_db_ratio', 'canopy_height', 'gls']
)
def test_jacobian_covariance_matches_finite_difference_and_monte_carlo(kind):
    rng = np.random.default_rng(612)
    a, b = (0.2, 0.4) if kind in ('ndvi', 'radar_db_ratio') else (10.0, 12.0)
    sa, sb, rho = 1e-4, 2e-4, 0.35

    def run(x, y):
        return propagate(
            np.array([[x]]),
            np.array([[y]]),
            np.array([[sa]]),
            np.array([[sb]]),
            kind,
            rho,
        )

    value, sd = run(a, b)
    eps = 1e-6
    j = np.array(
        [
            (run(a + eps, b)[0] - run(a - eps, b)[0]).item(),
            (run(a, b + eps)[0] - run(a, b - eps)[0]).item(),
        ]
    ) / (2 * eps)
    cov = np.array([[sa * sa, rho * sa * sb], [rho * sa * sb, sb * sb]])
    assert sd.item() == pytest.approx(np.sqrt(j @ cov @ j), rel=1e-6)
    draws = rng.multivariate_normal([a, b], cov, size=100000)
    z, _ = propagate(
        draws[:, 0, None],
        draws[:, 1, None],
        np.full((len(draws), 1), sa),
        np.full((len(draws), 1), sb),
        kind,
        rho,
    )
    assert np.std(z) == pytest.approx(sd.item(), rel=0.015)
    assert np.mean(z) == pytest.approx(value.item(), abs=sd.item() * 0.015)


def test_temporal_gls_matches_dense_independent_matrix_oracle_with_missingness():
    t = np.array([0.0, 1.0, 4.0, 9.0, 15.0])
    r = 0.25 ** np.abs(np.subtract.outer(np.arange(5), np.arange(5)))
    values = np.array([10 + 2 * t, 10 + 3 * t]).T.reshape(5, 1, 2)
    sd = np.array(
        [[1.0, 2.0, 1.5, 1.2, 0.8], [0.8, 1.2, 1.0, 3.0, 2.0]]
    ).T.reshape(5, 1, 2)
    values[2, 0, 1] = np.nan
    result = temporal_gls(values, sd, t, r, 3)
    for col in range(2):
        ok = np.isfinite(values[:, 0, col])
        s = sd[ok, 0, col]
        c = np.diag(s) @ r[np.ix_(ok, ok)] @ np.diag(s)
        x = np.column_stack((np.ones(ok.sum()), t[ok]))
        ci = np.linalg.inv(c)
        variance = np.linalg.inv(x.T @ ci @ x)
        beta = variance @ x.T @ ci @ values[ok, 0, col]
        assert result[0, 0, col] == pytest.approx(beta[1], abs=1e-12)
        assert result[1, 0, col] == pytest.approx(
            np.sqrt(variance[1, 1]), rel=1e-12
        )
        assert result[2, 0, col] == ok.sum()


def test_multimodal_streaming_parallel_parity_and_joint_qa(tmp_path):
    cfg = fixture(tmp_path, True)
    qa = raster(
        tmp_path / 'qa.tif', np.where(np.indices((32, 32))[0] < 4, 9, 4), 20
    )
    cfg['epochs'][1]['channels']['red']['quality'] = {
        **qa,
        'scheme': 'sentinel_clear',
    }
    a = tmp_path / 'a.tif'
    receipt = build(cfg, a)
    cfg['workers'] = 2
    cfg['tile'] = 64
    b = tmp_path / 'b.tif'
    other = build(cfg, b)
    with rasterio.open(a) as x, rasterio.open(b) as y:
        np.testing.assert_allclose(
            x.read(), y.read(), equal_nan=True, rtol=0, atol=0
        )
        assert x.count == len(receipt['band_layout']) == 48
        assert x.units[0] == 'unitless'
        band = next(
            e['band']
            for e in receipt['band_layout']
            if e.get('epoch') == 'epoch-1'
            and e.get('product') == 'ndvi'
            and e['statistic'] == 'value'
        )
        assert np.isnan(x.read(band)[:8]).all()
        for p in ['canopy_height', 'gls']:
            k = next(
                e['band']
                for e in receipt['band_layout']
                if e.get('product') == p and e['statistic'] == 'slope'
            )
            np.testing.assert_allclose(x.read(k), 0.05, atol=1e-12)
    assert receipt['joint_valid_pixels'][1] == 56 * 64
    assert receipt['valid_observations'] == other['valid_observations']
    assert (
        receipt['max_inflight_tiles'] == 2 and other['max_inflight_tiles'] == 4
    )


@pytest.mark.parametrize(
    'problem',
    [
        'date',
        'naive',
        'duplicate',
        'quantity',
        'unit',
        'datum',
        'orbit',
        'sensor',
        'sd',
        'covariance',
        'correlation',
        'missing',
        'static',
        'gls',
    ],
)
def test_rejects_incompatible_semantics_before_output(tmp_path, problem):
    c = fixture(tmp_path, True)
    e = c['epochs'][1]
    ch = e['channels']
    if problem == 'date':
        ch['red']['datetime'] = '2020-01-01T00:00:00Z'
    elif problem == 'naive':
        e['datetime'] = '2025-01-04'
    elif problem == 'duplicate':
        e['id'] = c['epochs'][0]['id']
    elif problem == 'quantity':
        ch['dtm']['quantity'] = 'dsm'
    elif problem == 'unit':
        ch['vv']['unit'] = 'dB'
    elif problem == 'datum':
        ch['dsm']['datum'] = 'EGM2008'
    elif problem == 'orbit':
        ch['vv']['relative_orbit'] = 24
    elif problem == 'sensor':
        ch['nir']['sensor'] = 'unharmonized'
    elif problem == 'sd':
        ch['red']['sd'] = -1
    elif problem == 'covariance':
        c['temporal_correlation'][0][1] = 2
    elif problem == 'correlation':
        c['pair_correlation']['ndvi'] = 1
    elif problem == 'missing':
        del ch['nir']
    elif problem == 'static':
        ch['dtm'].update(
            datetime=None,
            valid_from='2020-01-01T00:00:00Z',
            valid_until='2021-01-01T00:00:00Z',
        )
    else:
        ch['first']['measurand'] = 'different quantity'
    output = tmp_path / 'invalid.tif'
    with pytest.raises(ValueError):
        build(c, output)
    assert not output.exists()


def test_hash_drift_cancellation_disk_memory_and_atomic_output(tmp_path):
    c = fixture(tmp_path)
    out = tmp_path / 'cube.tif'
    bad = copy.deepcopy(c)
    bad['target']['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='SHA-256'):
        build(bad, out)

    def cancel():
        raise RuntimeError('cancelled')

    with pytest.raises(RuntimeError, match='cancelled'):
        build(c, out, check=cancel)

    def cancel_after_work(_):
        raise RuntimeError('cancelled after tile')

    with pytest.raises(RuntimeError, match='after tile'):
        build(c, out, progress=cancel_after_work)
    assert not out.exists() and not list(tmp_path.glob('.fusion-*'))
    bad = copy.deepcopy(c)
    bad.update(tile=512, workers=8, memory_mb=32)
    with pytest.raises(ValueError, match='memory'):
        build(bad, out)
    build(c, out)
    original = out.read_bytes()
    with pytest.raises(ValueError, match='new output'):
        build(c, out)
    assert out.read_bytes() == original


@pytest.mark.parametrize('isolated', [False, True])
def test_managed_job_snapshot_download_reuse_and_permissions(
    tmp_path, monkeypatch, isolated
):
    from core.main import app
    from imagery.store import imagery_dir
    from imagery.fusion_cube_managed import validate

    monkeypatch.setenv('GEOFATHOM_DATABASE_PATH', str(tmp_path / 'db.sqlite'))
    monkeypatch.setenv('GEOFATHOM_IMAGERY_DIR', str(tmp_path / 'imagery'))
    monkeypatch.setenv('GEOFATHOM_MODEL_ADMIN_TOKEN', 'test-fusion')
    monkeypatch.setenv('GEOFATHOM_RASTER_ISOLATE', '1' if isolated else '0')
    c = fixture(tmp_path)
    root = imagery_dir()
    root.mkdir()
    with pytest.raises(ValueError, match='opaque'):
        validate(c)
    mapping = {}

    def convert(obj):
        if isinstance(obj, dict):
            if obj.get('path'):
                path = obj.pop('path')
                if path not in mapping:
                    uid = str(uuid4())
                    mapping[path] = uid
                    (root / (uid + '.tif')).write_bytes(Path(path).read_bytes())
                obj['image_id'] = mapping[path]
            for v in obj.values():
                convert(v)
        elif isinstance(obj, list):
            for v in obj:
                convert(v)

    convert(c)
    validate(c)
    h = {'X-GeoFathom-Admin-Token': 'test-fusion'}
    with TestClient(app) as client:
        p = client.post('/projects', json={'name': 'Multimodal'}).json()['id']
        url = f'/projects/{p}/jobs'
        assert (
            client.post(
                url, json={'kind': 'fusion_cube', 'payload': c}
            ).status_code
            == 403
        )
        q = client.post(
            url, json={'kind': 'fusion_cube', 'payload': c}, headers=h
        )
        assert q.status_code == 202, q.text
        uid = q.json()['id']
        until = time.monotonic() + 40
        while time.monotonic() < until:
            job = client.get(url + '/' + uid).json()
            if job['status'] in ('completed', 'failed', 'cancelled'):
                break
            time.sleep(0.03)
        assert job['status'] == 'completed', job
        assert 'fusion-input-' not in str(job['result'])
        assert job['result']['reproducibility']['kind'] == 'fusion_cube'
        assert client.get(url + '/' + uid + '/download').status_code == 200
        assert client.get(url + '/' + uid + '/recipe').status_code == 200
        assert (
            client.post(url + '/' + uid + '/imagery', headers=h).status_code
            == 201
        )
        other = client.post('/projects', json={'name': 'Other'}).json()['id']
        assert (
            client.get(f'/projects/{other}/jobs/{uid}/download').status_code
            == 404
        )


def test_large_native_rtc_window_and_joint_temporal_support(tmp_path):
    c = fixture(tmp_path, True)
    c['products'] = ['radar_db_ratio']
    c['pair_correlation'] = {'radar_db_ratio': 0.2}
    for i, e in enumerate(c['epochs']):
        for name, value in [('vv', 0.2), ('vh', 0.04 + i * 0.001)]:
            e['channels'][name]['source'] = raster(
                tmp_path / f'wide-{i}-{name}.tif', np.full((2, 25001), value)
            )
    out = tmp_path / 'wide-cube.tif'
    receipt = build(c, out)
    assert receipt['trend_pixels']['radar_db_ratio'] == 128
    assert receipt['joint_valid_pixels'] == [128] * 4


def test_spatial_uncertainty_grid_and_target_nodata_are_enforced(tmp_path):
    c = fixture(tmp_path)
    sigma = raster(tmp_path / 'sigma.tif', np.full((64, 64), 0.01))
    c['epochs'][0]['channels']['red']['sd'] = sigma
    with rasterio.open(c['target']['path'], 'r+') as ds:
        a = ds.read(1)
        a[:4] = np.nan
        ds.write(a, 1)
    c['target']['sha256'] = digest(c['target']['path'])
    c['epochs'][0]['channels']['red']['source']['sha256'] = c['target'][
        'sha256'
    ]
    out = tmp_path / 'masked-target.tif'
    result = build(c, out)
    assert result['joint_valid_pixels'] == [60 * 64] * 4
    with rasterio.open(out) as ds:
        assert np.isnan(ds.read(1)[:4]).all()
    wrong = raster(tmp_path / 'wrong-sigma.tif', np.full((32, 32), 0.01), 20)
    c['epochs'][0]['channels']['red']['sd'] = wrong
    with pytest.raises(ValueError, match='native science grid'):
        build(c, tmp_path / 'bad-grid.tif')


def test_radar_trend_uses_true_acquisition_times_instead_of_optical_pair_labels(
    tmp_path,
):
    c = fixture(tmp_path, True)
    c['products'] = ['radar_db_ratio']
    c['pair_correlation'] = {'radar_db_ratio': 0.0}
    c['max_time_offset_hours'] = 72
    days = [0, 5, 9, 24]
    origin = datetime(2025, 1, 1, tzinfo=timezone.utc)
    for i, (e, day) in enumerate(zip(c['epochs'], days)):
        instant = (origin + timedelta(days=day)).isoformat()
        for role in ['vv', 'vh']:
            e['channels'][role]['datetime'] = instant
        e['channels']['vh']['source'] = raster(
            tmp_path / f'actual-vh-{i}.tif',
            np.full((64, 64), 0.2 * 10 ** ((-10 + 0.02 * day) / 10)),
        )
    out = tmp_path / 'radar-true-time.tif'
    result = build(c, out)
    assert result['product_times_days']['radar_db_ratio'] == days
    with rasterio.open(out) as ds:
        band = next(
            x['band']
            for x in result['band_layout']
            if x.get('product') == 'radar_db_ratio'
            and x['statistic'] == 'slope'
        )
        np.testing.assert_allclose(ds.read(band), 0.02, atol=1e-12)
    c['max_time_offset_hours'] = 168
    for role in ['vv', 'vh']:
        c['epochs'][0]['channels'][role]['datetime'] = (
            origin + timedelta(days=6)
        ).isoformat()
    with pytest.raises(ValueError, match='timestamps'):
        build(c, tmp_path / 'reversed-acquisitions.tif')
