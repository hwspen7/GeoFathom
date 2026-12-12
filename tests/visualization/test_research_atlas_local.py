"""Independent analytic and renderer acceptance for the cartography candidate."""

import numpy as np
import pytest
from intelligence.research_atlas import analyze, SpatialSupportError
from intelligence.research_atlas_local import local_structure, robust_local_departure
from intelligence.research_atlas_catalog import ATLAS, FIELDS, ROBUST_FIELDS


def grid(a):
    return {
        'shape': list(a.shape),
        'affine': [2.0, 0.0, 500000.0, 0.0, -3.0, 2700000.0, 0.0, 0.0, 1.0],
        'crs': 'EPSG:32650',
    }


def test_structure_plane_and_isotropic_quadratic():
    y, x = np.indices((25, 29), dtype=float)
    a = 5 + 2 * x + 3 * y
    b = local_structure(a, 2.0, 3.0)
    np.testing.assert_allclose(b[2:-2, 2:-2], 1.0, atol=1e-12)
    assert np.isnan(b[:2]).all()
    z = (x - 14) ** 2 + (y - 12) ** 2
    assert local_structure(z, 1.0, 1.0)[12, 14] == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(local_structure(np.ones((9, 9)), 1.0, 1.0)).all()


def test_local_anomaly_exact_reference_and_zero_mad():
    a = np.arange(81.0, dtype=float).reshape(9, 9)
    a[4, 4] = 120.0
    p = a[2:7, 2:7]
    med = np.median(p)
    mad = np.median(np.abs(p - med))
    assert robust_local_departure(a)[4, 4] == pytest.approx(
        (120 - med) / (1.4826 * mad)
    )
    z = np.ones((9, 9))
    z[4, 4] = 100.0
    assert np.isnan(robust_local_departure(z)[4, 4])


@pytest.mark.parametrize('op', ['local_structure', 'robust_local_departure'])
def test_mask_seams_and_scale_invariance(op):
    rng = np.random.default_rng(74)
    a = rng.normal(size=(139, 141))
    a[128, 128] = np.nan
    f = (
        lambda z, t: local_structure(z, 2.0, 3.0, tile=t)
        if op == 'local_structure'
        else robust_local_departure(z, tile=t)
    )
    expected = f(a, 19)
    np.testing.assert_allclose(f(a, 128), expected, equal_nan=True, atol=1e-12)
    np.testing.assert_allclose(
        f(a * 17 + 9, 128), expected, equal_nan=True, atol=1e-12
    )
    assert np.isnan(expected[126:131, 126:131]).all()
    assert np.isnan(expected[:2]).all()
    out, meta = analyze(a, grid(a), op)
    np.testing.assert_allclose(out, expected, equal_nan=True)
    assert (
        meta['window_cells'] == 5
        and meta['valid_pixels'] == np.isfinite(out).sum()
    )
    with pytest.raises(SpatialSupportError):
        analyze(np.ones((9, 9)), grid(np.ones((9, 9))), op)


def test_catalog_counts_and_registered_sources():
    from intelligence.research_atlas_catalog import PUBLICATION

    assert len(ATLAS) == 774 and len(PUBLICATION) == 274
    assert len(set(ATLAS) - set(PUBLICATION)) == 500
    assert {
        f for f in FIELDS if 'atlas_' + f + '_local_structure' in ATLAS
    } == set(FIELDS)
    assert {
        f for f in FIELDS if 'atlas_' + f + '_robust_local_departure' in ATLAS
    } == ROBUST_FIELDS


def test_grid_rejects_invalid_affine_bottom_row():
    a = np.arange(81.0, dtype=float).reshape(9, 9)
    g = grid(a)
    g['affine'][6] = 0.01
    with pytest.raises(ValueError):
        analyze(a, g, 'local_structure')


@pytest.mark.parametrize(
    'field,op',
    [
        ('elevation', 'local_structure'),
        ('optical_change', 'robust_local_departure'),
        ('sar_coherence', 'local_structure'),
    ],
)
def test_new_recipes_render_production_png_svg(field, op):
    import io
    import xml.etree.ElementTree as ET
    from PIL import Image
    from intelligence.research_figures import render
    from orchestration.reproducibility import canonical_hash
    from tooling.qualify_scientific_atlas import fixtures, fixture_document

    area, results = fixtures()
    tool = FIELDS[field][0]
    result, metrics = results[tool]
    kind = 'atlas_' + field + '_' + op
    before = canonical_hash(result)
    files, receipts = render(
        fixture_document(tool, area, result, metrics, [kind]), {'atlas': result}
    )
    assert canonical_hash(result) == before and len(receipts) == 1
    r = receipts[0]
    assert r['status'] == 'rendered' and r['source_output_sha256'] == before
    with Image.open(io.BytesIO(files[r['png']])) as im:
        assert im.format == 'PNG' and min(im.size) > 0
        im.load()
    assert ET.fromstring(files[r['svg']]).tag.endswith('}svg')
