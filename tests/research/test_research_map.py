"""Research map display is evidence-bound, clipped and loss-aware."""

import numpy as np
import pytest
from shapely.geometry import Polygon, mapping, shape
from shapely.ops import transform
from pyproj import Transformer
from intelligence.research_preview import make_preview, map_preview


def test_map_preview_preserves_counts_and_does_not_fill_aoi_hole():
    x = np.arange(36, dtype=float).reshape(6, 6)
    x[2:4, 2:4] = np.nan
    grid = {
        "shape": [6, 6],
        "affine": [1.0, 0.0, 500000.0, 0.0, -1.0, 4500000.0, 0.0, 0.0, 1.0],
        "crs": "EPSG:32617",
    }
    inverse = Transformer.from_crs(32617, 4326, always_xy=True)
    outer = [
        (500000, 4500000),
        (500006, 4500000),
        (500006, 4499994),
        (500000, 4499994),
    ]
    hole = [
        (500002, 4499998),
        (500004, 4499998),
        (500004, 4499996),
        (500002, 4499996),
    ]
    area = mapping(transform(inverse.transform, Polygon(outer, [hole])))
    p = make_preview(x, grid, "Slope", "degrees")
    layer = map_preview(p, area)
    assert (
        layer["valid_pixels"] == 32 and len(layer["features"]["features"]) == 32
    )
    assert (
        sum(
            f["properties"]["native_count"]
            for f in layer["features"]["features"]
        )
        == 32
    )
    assert all(
        0 <= f["properties"]["normalized"] <= 1
        for f in layer["features"]["features"]
    )
    assert all(
        shape(area).buffer(1e-10).covers(shape(f["geometry"]))
        for f in layer["features"]["features"]
    )
    assert layer["minimum"] == 0 and layer["maximum"] == 35
    assert "Display-only" in layer["qualification"]


def test_map_preview_constant_field_and_bad_count():
    grid = {
        "shape": [2, 2],
        "affine": [1.0, 0.0, 500000.0, 0.0, -1.0, 4500000.0, 0.0, 0.0, 1.0],
        "crs": "EPSG:32617",
    }
    inverse = Transformer.from_crs(32617, 4326, always_xy=True)
    area = mapping(
        transform(
            inverse.transform,
            Polygon(
                [
                    (499999, 4500001),
                    (500003, 4500001),
                    (500003, 4499997),
                    (499999, 4499997),
                ]
            ),
        )
    )
    p = make_preview(np.ones((2, 2)), grid, "Depth", "m")
    layer = map_preview(p, area)
    assert all(
        f["properties"]["normalized"] == 0.5
        for f in layer["features"]["features"]
    )
    p["counts"][0] = 2
    with pytest.raises(ValueError):
        map_preview(p, area)
