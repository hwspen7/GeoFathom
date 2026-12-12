import copy
from pathlib import Path
import numpy as np
import pytest
import rasterio

from imagery.fusion_calibration import calibrate, fit
from imagery.fusion_errors import BiasModel
from imagery.fusion_cube import build
from test_fusion_cube import raster, fixture as cube_fixture


def fixture(tmp_path):
    rng = np.random.default_rng(42)
    rr, cc = np.indices((64, 64))
    x = 0.5 + 0.25 * np.sin(cc / 5)
    y = x + 0.03 + rng.normal(0, 0.002, x.shape)
    mask = np.zeros(x.shape)
    mask[:32] = 1
    mask[48:] = 2
    return dict(
        source=raster(tmp_path / 'candidate.tif', x),
        reference=raster(tmp_path / 'reference.tif', y),
        controls=raster(tmp_path / 'controls.tif', mask),
        source_sd=0.001,
        reference_sd=0.002,
        unit='reflectance',
        reference_dataset_id='independent-field-controls',
        reference_provenance='Independent controls collected in separate spatial fit and check populations.',
        maximum_check_rmse=0.01,
        block_cells=8,
    )


def test_spatially_independent_calibration_exports_random_and_persistent_errors(
    tmp_path,
):
    c = fixture(tmp_path)
    out = tmp_path / 'calibrated.tif'
    result = calibrate(c, out)
    assert result['model']['offset'] == pytest.approx(0.03, abs=0.0002)
    assert (
        result['model']['check']['rmse'] < 0.003
        and result['model']['check']['rmse']
        < result['model']['check']['raw_rmse'] / 5
    )
    model = BiasModel(
        model=result['model'], model_sha256=result['model_sha256']
    )
    with rasterio.open(c['source']['path']) as raw, rasterio.open(out) as ds:
        np.testing.assert_allclose(
            ds.read(1), raw.read(1) + result['model']['offset']
        )
        np.testing.assert_allclose(ds.read(2), 0.001)
        assert np.max(np.abs(ds.read(3))) + np.max(np.abs(ds.read(4))) > 0
    assert model.groups == result['shared_error_groups']


def test_generalized_deming_fit_recovers_gain_without_ols_attenuation():
    rng = np.random.default_rng(311)
    truth = rng.uniform(0.1, 0.9, 4000)
    x = truth + rng.normal(0, 0.05, len(truth))
    y = 1.6 * truth + 0.04 + rng.normal(0, 0.01, len(truth))
    blocks = np.column_stack((np.arange(len(x)) // 100, np.zeros(len(x))))
    model = fit(x, y, 0.05, 0.01, blocks, 'affine')
    assert model['gain'] == pytest.approx(1.6, abs=0.025) and model[
        'offset'
    ] == pytest.approx(0.04, abs=0.02)
    covariance = np.asarray(model['coefficient_covariance'])
    root = np.asarray(model['error_factor'])
    np.testing.assert_allclose(covariance, root @ root.T, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    'problem',
    [
        'same_reference',
        'hash',
        'overlap',
        'buffer',
        'codes',
        'check_failure',
        'extrapolation',
        'datum',
    ],
)
def test_calibration_refuses_invalid_independence_and_failed_check(
    tmp_path, problem
):
    c = fixture(tmp_path)
    out = tmp_path / 'out.tif'
    if problem == 'same_reference':
        c['reference'] = c['source'].copy()
    elif problem == 'hash':
        c['reference']['sha256'] = '0' * 64
    elif problem in ['overlap', 'buffer', 'codes']:
        z = np.zeros((64, 64))
        z[:32] = 1
        if problem == 'overlap':
            z[31] = 2
        elif problem == 'buffer':
            z[32:] = 2
        else:
            z[48:] = 3
        c['controls'] = raster(tmp_path / 'bad-controls.tif', z)
    elif problem in ['check_failure', 'extrapolation']:
        if problem == 'check_failure':
            with rasterio.open(c['reference']['path']) as ds:
                y = ds.read(1)
            y[48:] += 0.1
            c['reference'] = raster(tmp_path / 'bad-reference.tif', y)
        else:
            with rasterio.open(c['source']['path']) as ds:
                x = ds.read(1)
            x[48:] += 1
            c['source'] = raster(tmp_path / 'bad-source.tif', x)
    else:
        c.update(unit='m', datum='NAVD88')
    with pytest.raises(ValueError):
        calibrate(c, out)
    assert not out.exists() and not list(tmp_path.glob('.calibration-*'))


def test_bias_model_reused_on_distinct_dates_preserves_shared_parameter_identity(
    tmp_path,
):
    controls = fixture(tmp_path)
    result = calibrate(controls, tmp_path / 'calibrated.tif')
    d = cube_fixture(tmp_path)
    # The fitted model is applied inside each date's channel after its raw
    # physical scale/offset. All dates retain the same coefficient-error IDs.
    for e in d['epochs']:
        e['channels']['nir']['bias_model'] = {
            'model': result['model'],
            'model_sha256': result['model_sha256'],
        }
    output = tmp_path / 'cube.tif'
    receipt = build(d, output)
    assert receipt['shared_error_groups'] == result['shared_error_groups']
    bad = copy.deepcopy(d)
    bad['epochs'][0]['channels']['nir']['bias_model']['model']['offset'] += 0.01
    with pytest.raises(ValueError, match='checksum'):
        build(bad, tmp_path / 'bad.tif')


def test_registration_gradient_increases_random_measurement_uncertainty(
    tmp_path,
):
    c = fixture(tmp_path)
    c['horizontal_sd_m'] = 2.0
    out = tmp_path / 'registered.tif'
    calibrate(c, out)
    with rasterio.open(out) as ds:
        assert np.nanmax(ds.read(2)) > 0.005 and np.nanmin(ds.read(2)) >= 0.001


@pytest.mark.parametrize('isolated', [False, True])
def test_managed_calibration_executes_downloads_registers_and_repeats(
    tmp_path, monkeypatch, isolated
):
    import json, time
    from fastapi.testclient import TestClient
    from core.main import app
    from imagery.store import store_upload

    monkeypatch.setenv('GEOFATHOM_DATABASE_PATH', str(tmp_path / 'db.sqlite'))
    monkeypatch.setenv('GEOFATHOM_IMAGERY_DIR', str(tmp_path / 'imagery'))
    monkeypatch.setenv('GEOFATHOM_MODEL_ADMIN_TOKEN', 'cal-test')
    monkeypatch.setenv('GEOFATHOM_RASTER_ISOLATE', '1' if isolated else '0')
    c = fixture(tmp_path)
    for key in ['source', 'reference', 'controls']:
        asset = store_upload(Path(c[key]['path']), key + '.tif')
        c[key] = {'image_id': asset['id'], 'sha256': asset['sha256'], 'band': 1}
    h = {'X-GeoFathom-Admin-Token': 'cal-test'}
    with TestClient(app) as client:
        pid = client.post(
            '/projects', json={'name': 'Independent calibration'}
        ).json()['id']
        url = f'/projects/{pid}/jobs'
        assert (
            client.post(
                url, json={'kind': 'fusion_calibrate', 'payload': c}
            ).status_code
            == 403
        )
        queued = client.post(
            url, json={'kind': 'fusion_calibrate', 'payload': c}, headers=h
        )
        assert queued.status_code == 202, queued.text
        uid = queued.json()['id']

        def completed(job):
            until = time.monotonic() + 30
            while time.monotonic() < until:
                result = client.get(url + '/' + job).json()
                if result['status'] in ('failed', 'completed', 'cancelled'):
                    break
                time.sleep(0.03)
            assert result['status'] == 'completed', result
            return result

        job = completed(uid)
        assert 'calibration-input-' not in json.dumps(job['result'])
        assert client.get(url + '/' + uid + '/download').status_code == 200
        listed = client.get(
            f'/projects/{pid}/research/data/sources/calibrations', headers=h
        )
        assert listed.status_code == 200, listed.text
        assert (
            listed.json()['models'][0]['bias_model']['model_sha256']
            == job['result']['model_sha256']
        )
        saved = client.post(url + '/' + uid + '/imagery', headers=h)
        assert saved.status_code == 201, saved.text
        assert (
            json.loads(saved.json()['provenance'])['shared_error_groups']
            == job['result']['shared_error_groups']
        )
        assert client.get(url + '/' + uid + '/download').status_code == 200
        recipe = client.get(url + '/' + uid + '/recipe').json()
        assert recipe['kind'] == 'fusion_calibrate'
        repeated = client.post(url + '/' + uid + '/repeat', json={}, headers=h)
        assert repeated.status_code == 202, repeated.text
        other = completed(repeated.json()['id'])
        assert other['result']['sha256'] == job['result']['sha256']
        foreign = client.post('/projects', json={'name': 'Foreign'}).json()[
            'id'
        ]
        assert (
            client.get(f'/projects/{foreign}/jobs/{uid}/download').status_code
            == 404
        )
        assert client.get(
            f'/projects/{foreign}/research/data/sources/calibrations', headers=h
        ).json() == {'models': []}
