"""Generated high-complexity regions must not inherit public GeoJSON limits."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely import get_num_coordinates
from shapely.geometry import mapping, shape, box
from geometry.measure import measure_geometry, measure_generated_polygon, GeometryError
from geospatial_vision.tiled import spectral_index_tiled, spectral_change_tiled, _geographic_feature
from geospatial_vision.geoai import _vector_features


def write(path, mask):
    # Exact red/NIR ratios of 0 and 0.6; no threshold-edge ambiguity.
    red = np.where(mask, 50, 100).astype(np.uint16)
    nir = np.where(mask, 200, 100).astype(np.uint16)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=mask.shape[1],
        height=mask.shape[0],
        count=2,
        dtype="uint16",
        crs="EPSG:32650",
        transform=from_origin(500000, 2700000, 10, 10),
    ) as dst:
        dst.write(np.stack([nir, red]))


@pytest.fixture
def dense(tmp_path):
    mask = np.ones((320, 320), dtype=bool)
    # 6,241 one-cell holes in one connected component. More than 30,000
    # boundary coordinates, well inside the raster transition budget.
    mask[3:-2:4, 3:-2:4] = False
    path = tmp_path / "dense.tif"
    write(path, mask)
    return path, mask


def check(result, mask):
    assert len(result["features"]) == 1
    feature = result["features"][0]
    g = shape(feature["geometry"])
    props = feature["properties"]
    assert g.is_valid and g.geom_type == "Polygon"
    assert get_num_coordinates(g) > 20_000
    assert props["boundary_coordinate_count"] == get_num_coordinates(g)
    assert props["pixel_count"] == int(mask.sum())
    assert len(g.interiors) == int((~mask).sum())
    assert props["area_m2"] > 0
    with pytest.raises(GeometryError, match="20,000"):
        measure_geometry(mapping(g))
    exact = measure_generated_polygon(g, coordinate_budget=1_000_000)
    assert exact["area_m2"] == pytest.approx(props["area_m2"], rel=1e-12)
    with pytest.raises(GeometryError, match="coordinate budget"):
        measure_generated_polygon(g, coordinate_budget=20_000)


def test_complex_streamed_index_and_change_preserve_holes(tmp_path, dense):
    path, mask = dense
    result = spectral_index_tiled(
        path, "image", "ndvi", 1, 2, 0.2, tile_size=64, memory_mb=8
    )
    assert result["classified_pixels"] == int(mask.sum())
    check(result, mask)
    before = tmp_path / "before.tif"
    write(before, np.zeros_like(mask))
    result = spectral_change_tiled(
        before, path, "before", "after", 1, 2, 0.2, tile_size=64, memory_mb=8
    )
    assert result["gain_pixels"] == int(mask.sum())
    check(result, mask)


def test_direct_vectorization_uses_same_generated_measurement(dense):
    path, mask = dense
    with rasterio.open(path) as src:
        features, truncated = _vector_features(
            mask.astype(np.uint8), src.transform, src.crs, {1: "vegetation"}
        )
    assert not truncated
    check({"features": features}, mask)


def test_sub_decimal_geographic_boundary_not_rounded_to_zero():
    g = box(120.000000001, 24.000000001, 120.000000004, 24.000000004)
    geometry, measured = _geographic_feature(g, "EPSG:4326")
    assert shape(geometry).is_valid
    assert measured["area_m2"] > 0
