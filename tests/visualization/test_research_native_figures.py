import json
import numpy as np
import pytest
from intelligence.research_native_catalog import NATIVE, BY_TOOL
from intelligence.research_plan import TOOLS, Plan
from intelligence.research_figure_catalog import REGISTRY
from intelligence.research_figures import render
from tooling.qualify_scientific_atlas import fixtures, fixture_document


def test_every_tool_has_native_contract():
    assert set(BY_TOOL) == set(TOOLS)
    assert len(NATIVE) == 112
    assert all(REGISTRY[k][0] == t for t, ks in BY_TOOL.items() for k in ks)
    assert len({v[2] for v in NATIVE.values()}) >= 20


@pytest.mark.parametrize(
    "kind",
    [
        "native_terrain_hypsometry",
        "native_terrain_slope_support",
        "native_flow_log_map",
        "native_hand_zones",
        "native_optical_index_zones",
        "native_optical_change_sign",
        "native_fusion_estimate_uncertainty",
        "native_kriging_prediction_uncertainty",
        "native_lidar_sample_hexgrid",
        "native_lidar_sample_height_sections",
        "native_routing_pair_plate",
        "native_aoi_geometry",
        "native_building_footprint_sizes",
    ],
)
def test_native_production_render(kind):
    from orchestration.reproducibility import canonical_hash

    area, source = fixtures()
    tool = NATIVE[kind][0]
    result, metrics = source.get(tool, ({"area": area}, {}))
    before = canonical_hash(result)
    files, receipts = render(
        fixture_document(tool, area, result, metrics, [kind]), {"atlas": result}
    )
    assert len(files) == 2 and receipts[0]["status"] == "rendered"
    assert (
        receipts[0]["source_output_sha256"] == before == canonical_hash(result)
    )
    json.dumps(receipts, allow_nan=False)


def test_native_trend_fields_match_numerical_estimates():
    from intelligence.research_raster import trend
    from intelligence.research_preview import native_preview_values

    y, x = np.indices((7, 8), dtype=float)
    slopes = 2 + x * 0.1 - y * 0.05
    times = np.array([0.0, 10.0, 25.0, 40.0])
    stack = np.array([3 + slopes * t for t in times])
    common = np.ones(slopes.shape, bool)
    common[2, 3] = False
    g = {
        "shape": list(common.shape),
        "affine": [10.0, 0.0, 500000.0, 0.0, -10.0, 2700000.0, 0.0, 0.0, 1.0],
        "crs": "EPSG:32650",
    }
    r = trend(stack, common, times, 0.1, lambda: None, grid=g, unit="m")
    for key in ("trend_sen", "trend_ols"):
        a = native_preview_values(r["figure_fields"][key], int(common.sum()))
        np.testing.assert_allclose(a[common], slopes[common], atol=1e-12)
        assert np.isnan(a[~common]).all()
    d = native_preview_values(
        r["figure_fields"]["trend_difference"], int(common.sum())
    )
    np.testing.assert_allclose(d[common], 0.0, atol=1e-12)


@pytest.mark.parametrize(
    "kind,tool,selector",
    [
        ("native_forecast_uncertainty_zones", "raster_forecast", "uncertainty"),
        ("native_fusion_uncertainty_zones", "sensor_fusion", "uncertainty"),
        ("native_sar_coherence_zones", "sar_coherence", None),
    ],
)
def test_constant_native_zone_is_one_observed_class(kind, tool, selector):
    from intelligence.research_preview import make_preview

    area, source = fixtures()
    result, metrics = source[tool]
    p = result["figure_fields"][selector] if selector else result["preview"]
    grid = p["grid"]
    a = np.full(grid["shape"], 0.5)
    a[0, 0] = np.nan
    count = int(np.isfinite(a).sum())
    metrics = {**metrics, "valid_pixels": count}
    new = make_preview(a, grid, p["quantity"], p["unit"])
    if selector:
        result["figure_fields"][selector] = new
    else:
        result["preview"] = new
    files, receipts = render(
        fixture_document(tool, area, result, metrics, [kind]), {"atlas": result}
    )
    data = receipts[0]["data"]
    assert data["class_values"] == [0.5] and data["breaks"] == []
    assert (
        data["class_cells"] == [count] and data["native_boundary_segments"] == 0
    )
