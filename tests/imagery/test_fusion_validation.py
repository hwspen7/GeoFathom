import copy
import numpy as np
import rasterio
from rasterio.transform import from_origin
import pytest
from imagery.fusion_validation import assess
from imagery.remote_windowed import digest
from test_fusion_cube import raster


def fixture(tmp_path):
    sites = []
    rng = np.random.default_rng(8)
    for k in range(3):
        truth = rng.random((32, 32)) * 0.5
        pred = truth + rng.normal(0, 0.01, (32, 32))
        sd = np.full((32, 32), 0.01)
        sites.append(
            {
                'region': f'region-{k}',
                'dataset_id': f'independent-{k}',
                'reference_kind': 'independent_survey',
                'reference_provenance': 'Synthetic fixture only; tests validation logic, not real accuracy.',
                'prediction': raster(tmp_path / f'p{k}.tif', pred),
                'reference': raster(tmp_path / f'r{k}.tif', truth),
                'prediction_sd': raster(tmp_path / f's{k}.tif', sd),
                'unit': 'unitless',
            }
        )
    for k, site in enumerate(sites):
        for key in ['prediction', 'reference', 'prediction_sd']:
            ref = site[key]
            with rasterio.open(ref['path'], 'r+') as ds:
                ds.transform = from_origin(500000 + k * 2000, 4500000, 10, 10)
            ref['sha256'] = digest(ref['path'])
    return {
        'sites': sites,
        'frozen_source_sha256': 'a' * 64,
        'development_dataset_ids': ['tuning-set'],
        'confirm_real_independent_references': True,
        'block_cells': 8,
        'bootstrap_replicates': 200,
        'maximum_macro_rmse': 0.02,
        'minimum_95_coverage': 0.9,
        'maximum_95_coverage': 0.99,
    }


def test_blocked_holdout_statistics_and_strict_geographic_acceptance(tmp_path):
    c = fixture(tmp_path)
    out = assess(c)
    assert out['passed'] and len(out['regions']) == 3
    for region in out['regions']:
        assert region['blocks'] == 16 and region['cells'] == 1024
        assert region['rmse'] == pytest.approx(0.01, abs=0.001)
        assert (
            region['rmse_block_bootstrap_95'][0]
            < region['rmse_block_bootstrap_95'][1]
        )
    assert out == assess(c)
    c['maximum_macro_rmse'] = 0.001
    assert not assess(c)['passed']


@pytest.mark.parametrize(
    'problem',
    [
        'missing',
        'tuning',
        'identity',
        'region',
        'hash',
        'units',
        'support',
        'datum',
    ],
)
def test_fail_closed_on_missing_or_nonindependent_holdouts(tmp_path, problem):
    c = fixture(tmp_path)
    if problem == 'missing':
        c['sites'] = []
    elif problem == 'tuning':
        c['development_dataset_ids'].append('independent-1')
    elif problem == 'identity':
        c['sites'][0]['prediction'] = copy.deepcopy(c['sites'][1]['reference'])
    elif problem == 'region':
        c['sites'][1]['region'] = 'region-0'
    elif problem == 'hash':
        c['sites'][0]['reference']['sha256'] = '0' * 64
    elif problem == 'units':
        c['sites'][0]['unit'] = 'm'
    elif problem == 'support':
        c['block_cells'] = 512
    else:
        for s in c['sites']:
            s.update(unit='m', vertical_datum='NAVD88')
    with pytest.raises(ValueError):
        assess(c)


def test_holdout_region_names_cannot_hide_overlapping_geography(tmp_path):
    c = fixture(tmp_path)
    for key in ['prediction', 'reference', 'prediction_sd']:
        ref = c['sites'][1][key]
        with rasterio.open(ref['path'], 'r+') as ds:
            ds.transform = from_origin(500000, 4500000, 10, 10)
        ref['sha256'] = digest(ref['path'])
    with pytest.raises(ValueError, match='footprints overlap'):
        assess(c)


def test_reference_uncertainty_changes_coverage_without_changing_measured_error(
    tmp_path,
):
    c = fixture(tmp_path)
    for site in c['sites']:
        with rasterio.open(site['prediction_sd']['path'], 'r+') as ds:
            ds.write(np.full((32, 32), 0.002), 1)
        site['prediction_sd']['sha256'] = digest(site['prediction_sd']['path'])
    exact = assess(c)
    assert not exact['passed']
    for site in c['sites']:
        site['reference_sd'] = np.sqrt(0.01**2 - 0.002**2)
    uncertain = assess(c)
    assert (
        uncertain['passed'] and uncertain['macro_rmse'] == exact['macro_rmse']
    )
    c['calibration_dataset_ids'] = ['independent-0']
    with pytest.raises(ValueError, match='tuning'):
        assess(c)


def test_missing_predictions_cannot_hide_poor_regional_support(tmp_path):
    c = fixture(tmp_path)
    ref = c['sites'][0]['prediction']
    with rasterio.open(ref['path'], 'r+') as ds:
        values = ds.read(1)
        values[:, ::2] = ds.nodata if ds.nodata is not None else np.nan
        ds.write(values, 1)
    ref['sha256'] = digest(ref['path'])
    result = assess(c)
    assert not result['passed']
    assert result['regions'][0]['reference_cells'] == 1024
    assert result['regions'][0]['valid_fraction'] == 0.5
    assert result['regions'][0]['rmse'] < c['maximum_macro_rmse']
    c['minimum_valid_fraction'] = 0.5
    assert assess(c)['passed']
