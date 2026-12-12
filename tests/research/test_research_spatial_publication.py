"""Independent arithmetic and production rendering checks for new grammars."""

import json
import numpy as np
import pytest
from intelligence.research_spatial_publication import districts, scale_decomposition, pair
from intelligence.research_atlas_catalog import PUBLICATION
from intelligence.research_figure_catalog import REGISTRY
from tooling.qualify_scientific_atlas import fixtures, fixture_document
from intelligence.research_figures import render
from orchestration.reproducibility import canonical_hash


def test_district_support_and_exact_population_variance():
    a = np.arange(35.0, dtype=float).reshape(5, 7)
    a[1, 2] = np.nan
    mean, sd, median, iqr, n, m, v = districts(a, 3)
    assert n.sum() == 34
    assert np.array_equal(np.isfinite(mean), np.isfinite(a))
    block = a[:3, :3]
    good = block[np.isfinite(block)]
    assert mean[0, 0] == pytest.approx(good.mean())
    assert sd[0, 0] == pytest.approx(good.std())
    assert median[0, 0] == pytest.approx(np.median(good))
    assert iqr[0, 0] == pytest.approx(
        np.quantile(good, 0.75) - np.quantile(good, 0.25)
    )
    rows, total = scale_decomposition(a, [2, 3, 8])
    assert total == pytest.approx(np.nanvar(a))
    assert all(
        r["within_variance"] + r["between_variance"] == pytest.approx(total)
        for r in rows
    )
    assert rows[-1]["between_variance"] == pytest.approx(0.0)


def test_adjacent_pairs_match_independent_enumeration():
    a = np.array([[1.0, 2.0, np.nan], [4.0, 8.0, 16.0]])
    x, y = pair(a, 0, 1)
    assert list(zip(x, y)) == [(1.0, 2.0), (4.0, 8.0), (8.0, 16.0)]
    x, y = pair(a, -1, 0)
    assert list(zip(x, y)) == [(4.0, 1.0), (8.0, 2.0)]


@pytest.mark.parametrize(
    "kind",
    [
        "spatial_elevation_district_mean",
        "spatial_elevation_district_sd",
        "spatial_optical_change_district_robust",
        "spatial_horizon_sky_view_coordinate_envelopes",
        "spatial_sar_coherence_directional_variation",
        "spatial_fusion_estimate_neighbor_density",
        "spatial_persistence_transitions_discontinuity_edges",
        "spatial_hand_median_regions",
        "spatial_kriging_prediction_variance_scale",
        "spatial_runoff_depth_value_concentration",
        "spatial_surface_area_ratio_orthogonal_transects",
    ],
)
def test_publication_grammar_production_artifacts(kind):
    area, source = fixtures()
    tool = PUBLICATION[kind][0]
    result, metrics = source[tool]
    before = canonical_hash(result)
    files, receipts = render(
        fixture_document(tool, area, result, metrics, [kind]), {"atlas": result}
    )
    assert len(files) == 2 and receipts[0]["status"] == "rendered"
    assert (
        receipts[0]["source_output_sha256"] == before == canonical_hash(result)
    )
    json.dumps(receipts, allow_nan=False)


def test_exact_registry_target():
    assert len(PUBLICATION) == 274 and len(REGISTRY) == 968
    assert len({(v[0], v[2], v[3]) for v in PUBLICATION.values()}) == 274


def test_concentration_matches_analytic_populations():
    from intelligence.research_spatial_publication import concentration_curve

    x, y, g = concentration_curve(np.ones(4))
    np.testing.assert_allclose(x, y)
    assert g == pytest.approx(0.0)
    x, y, g = concentration_curve([0.0, 0.0, 0.0, 4.0])
    assert g == pytest.approx(0.75)
    assert concentration_curve([0.0, 0.0])[1:] == (None, None)
    assert concentration_curve([1.0, 2.0, 3.0])[2] == pytest.approx(
        concentration_curve([1e100, 2e100, 3e100])[2]
    )
