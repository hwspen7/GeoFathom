import numpy as np
import pytest
from intelligence.research_atlas_collection import Layer, common_native, display_align, path_cells, profile_values, render_plate
from intelligence.research_atlas import SpatialSupportError


def grid(shape=(8, 8), cell=10.0):
    return {
        "shape": list(shape),
        "affine": [cell, 0.0, 500000.0, 0.0, -cell, 2700000.0, 0.0, 0.0, 1.0],
        "crs": "EPSG:32650",
    }


def layer(a, unit="m", g=None, label="Field"):
    return Layer(
        np.asarray(a, float),
        g or grid(a.shape),
        label,
        unit,
        {"output_sha256": "a" * 64},
    )


def test_native_comparison_rejects_shift_and_preserves_mask():
    a = np.arange(64.0).reshape(8, 8)
    b = a + 2
    b[3, 2] = np.nan
    x, y = layer(a), layer(b)
    arrays, mask = common_native([x, y])
    assert mask.sum() == 63 and np.isnan(arrays[0][3, 2])
    assert np.all((arrays[1] - arrays[0])[mask] == 2)
    g = grid()
    g["affine"][2] += 1
    with pytest.raises(SpatialSupportError):
        common_native([x, layer(b, g=g)])


def test_display_alignment_nearest_no_data():
    a = np.arange(16.0).reshape(4, 4)
    a[1, 2] = np.nan
    x = layer(a, g=grid((4, 4), 20.0))
    aligned, receipt = display_align(x, grid())
    np.testing.assert_equal(
        aligned, np.repeat(np.repeat(a, 2, axis=0), 2, axis=1)
    )
    assert receipt["method"] == "nearest_source_cell_display_only"


def test_exact_path_crosses_cells_and_outside():
    a = np.arange(64.0).reshape(8, 8)
    a[0, 2] = np.nan
    x = layer(a)
    v = [[499995, 2699995], [500085, 2699995]]
    intervals, values, meta = profile_values(x, v)
    assert len(intervals) == 10 and meta["length_m"] == 90
    assert meta["supported_length_m"] == pytest.approx(70) and meta[
        "unsupported_length_m"
    ] == pytest.approx(20)
    np.testing.assert_equal(
        values, np.r_[np.nan, 0.0, 1.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, np.nan]
    )
    d, total = path_cells([[500000, 2700000], [500080, 2699920]], grid())
    assert len(d) == 8 and np.isclose(total, 80 * np.sqrt(2))
    assert all(r == c for _, _, r, c in d)


@pytest.mark.parametrize(
    "kind",
    [
        "slope_method_plate",
        "routing_method_plate",
        "terrain_hydrology_plate",
        "terrain_optical_plate",
        "terrain_optical_drape",
        "terrain_optical_bivariate",
        "native_path_profile",
    ],
)
def test_collection_products_production_renderer(kind):
    y, x = np.indices((15, 17), dtype=float)
    a = 10 + x + 2 * y
    a[5, 6] = np.nan
    z = layer(a, label="Elevation")
    b = layer(a + 1, label="Other")
    c = layer(a + 2, label="Third")
    src = (
        [z, b, c]
        if kind == "routing_method_plate"
        else [z]
        if kind == "native_path_profile"
        else [z, b]
    )
    png, svg, receipt = render_plate(
        kind,
        src,
        None,
        vertices=[[500005, 2699995], [500165, 2699855]]
        if kind == "native_path_profile"
        else None,
    )
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and b"<svg" in svg
    assert receipt["status"] == "rendered" and len(
        receipt["data"]["source_layers"]
    ) == len(src)


def test_comparable_requires_same_dem_and_nonmethod_params():
    from tooling.research_collection_atlas import comparable

    a = np.arange(64.0).reshape(8, 8)
    x, y = layer(a), layer(a + 1)
    x.source = {
        "assets": {"dem": "a"},
        "params": {"gradient_method": "horn"},
        "software": {"x": 1},
    }
    y.source = {
        "assets": {"dem": "a"},
        "params": {"gradient_method": "zevenbergen_thorne"},
        "software": {"x": 1},
    }
    assert comparable([x, y], "gradient_method")
    y.source["assets"]["dem"] = "b"
    assert not comparable([x, y], "gradient_method")


def test_nested_aggregation_exact_and_no_partial_support():
    from intelligence.research_atlas_collection import aggregate_nested

    a = np.arange(64.0).reshape(8, 8)
    a[0, 0] = np.nan
    x = layer(a)
    target = grid((4, 4), 20.0)
    b, receipt = aggregate_nested(x, target)
    expected = a.reshape(4, 2, 4, 2).mean(axis=(1, 3))
    np.testing.assert_allclose(b, expected, equal_nan=True)
    assert receipt["fine_cells_per_target"] == 4 and np.isfinite(b).sum() == 15
    target["affine"][2] += 5
    with pytest.raises(SpatialSupportError):
        aggregate_nested(x, target)


def test_automatic_transect_spans_native_valid_region():
    from intelligence.research_atlas_collection import automatic_vertices

    a = np.full((8, 8), np.nan)
    a[2:5, 1:7] = 3.0
    x = layer(a)
    v = automatic_vertices(x)
    _, _, data = profile_values(x, v)
    assert data["length_m"] == 50 and data[
        "supported_length_m"
    ] == pytest.approx(50)


@pytest.mark.parametrize("tool", ["optical_change", "raster_forecast"])
def test_actual_temporal_animation(tool):
    import io
    from PIL import Image
    from tooling.qualify_scientific_atlas import fixtures
    from intelligence.research_atlas_animation import render_animation

    area, results = fixtures()
    r, m = results[tool]
    blob, receipt = render_animation(r, m, area, tool)
    with Image.open(io.BytesIO(blob)) as gif:
        assert gif.format == "GIF" and gif.n_frames == receipt["frame_count"]
    assert receipt["duration_per_frame_ms"] == 1200
