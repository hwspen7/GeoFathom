"""Bounded geographic context and production map-sheet tests; no network."""

import json
from hashlib import sha256
import numpy as np
import pytest
from shapely.geometry import box, mapping
from intelligence.research_basemap import bounds_for, query_for, load, parse_response, project, SCHEMA, PROVIDER
from intelligence.research_professional_maps import render_sheet, RGBSource
from intelligence.research_atlas_collection import Layer


@pytest.fixture
def fixture(tmp_path):
    area = mapping(box(118.04, 24.41, 118.07, 24.44))
    b = bounds_for(area)
    elements = [
        {
            "type": "way",
            "id": 1,
            "tags": {"highway": "primary"},
            "geometry": [
                {"lon": 118.03, "lat": 24.42},
                {"lon": 118.08, "lat": 24.43},
            ],
        },
        {
            "type": "way",
            "id": 2,
            "tags": {"natural": "coastline"},
            "geometry": [
                {"lon": 118.045, "lat": 24.40},
                {"lon": 118.05, "lat": 24.45},
            ],
        },
        {
            "type": "node",
            "id": 3,
            "tags": {"place": "town", "name:en": "Fixture town"},
            "lon": 118.06,
            "lat": 24.43,
        },
    ]
    p = tmp_path / "context.json"
    p.write_text(
        json.dumps(
            {
                "schema": SCHEMA,
                "provider": PROVIDER,
                "bounds": b,
                "query": query_for(b),
                "retrieved_utc": "2025-01-01T00:00:00Z",
                "response": {"elements": elements},
            }
        ),
        encoding="utf-8",
    )
    return area, p


def test_snapshot_and_projection(fixture):
    area, p = fixture
    c = load(p, area)
    assert c.receipt["snapshot_sha256"] == sha256(p.read_bytes()).hexdigest()
    assert c.receipt["features"] == 3
    from pyproj import Transformer

    t = Transformer.from_crs("EPSG:4326", "EPSG:32650", always_xy=True)
    x, y = t.transform(118.055, 24.425)
    lines, polys, labels = project(
        c, "EPSG:32650", [x - 3000, x + 3000, y - 3000, y + 3000]
    )
    assert (
        set(lines) == {"major_road", "coastline"}
        and labels[0]["name"] == "Fixture town"
    )
    with pytest.raises(ValueError):
        load(p, mapping(box(1, 1, 2, 2)))
    with pytest.raises(ValueError):
        parse_response({"remark": "timeout", "elements": []})


def test_production_native_map(fixture):
    area, p = fixture
    c = load(p, area)
    from pyproj import Transformer

    t = Transformer.from_crs("EPSG:4326", "EPSG:32650", always_xy=True)
    x, y = t.transform(118.04, 24.44)
    a = np.arange(10000.0, dtype=float).reshape(100, 100)
    a[10:20, 10:20] = np.nan
    g = {
        "shape": list(a.shape),
        "affine": [30.0, 0.0, x, 0.0, -30.0, y, 0.0, 0.0, 1.0],
        "crs": "EPSG:32650",
    }
    layer = Layer(
        a,
        g,
        "Elevation",
        "m",
        {
            "output_sha256": "a" * 64,
            "tool": "terrain_morphology",
            "field": "elevation",
        },
    )
    before = layer.receipt()
    png, svg, r = render_sheet(area, c, layer=layer)
    assert png.startswith(b"\x89PNG") and b"<svg" in svg
    assert r["data"]["scientific_layer"] == before == layer.receipt()
    assert r["data"]["orientation"]["north"] == "true_north_at_arrow_position"
    assert r["data"]["symbology"]["native_value_limits"] == [0.0, 9999.0]
    assert (
        r["data"]["basemap"]["snapshot_sha256"] == c.receipt["snapshot_sha256"]
    )
    json.dumps(r, allow_nan=False)


def test_calibrated_rgb_display_and_no_data(tmp_path):
    import rasterio
    from rasterio.transform import from_origin

    p = tmp_path / "rgb.tif"
    a = np.full((10, 12), 0.15, np.float32)
    a[2:4, 2:4] = np.nan
    with rasterio.open(
        p,
        "w",
        driver="GTiff",
        width=12,
        height=10,
        count=4,
        dtype="float32",
        crs="EPSG:32650",
        transform=from_origin(500000, 2700000, 10, 10),
        nodata=np.nan,
    ) as ds:
        for i in range(1, 5):
            ds.write(a, i)
    m = tmp_path / "rgb.json"
    m.write_text(
        json.dumps(
            {
                "path": str(p),
                "sha256": sha256(p.read_bytes()).hexdigest(),
                "bands": {"red": 1, "green": 2, "blue": 3, "nir": 4},
                "date": "2025-01-01",
                "attribution": "Numerical test fixture",
                "reflectance_confirmed": True,
            }
        ),
        encoding="utf-8",
    )
    r = RGBSource.load(m)
    rgba, meta = r.display(
        "EPSG:32650",
        [500000, 500120, 2699900, 2700000],
        ("red", "green", "blue"),
    )
    assert np.any(rgba[:, :, 3] == 0) and np.any(rgba[:, :, 3] == 1)
    assert np.allclose(
        rgba[rgba[:, :, 3] == 1, :3], 0.5 ** (1 / 2.2), atol=1e-6
    )
    assert meta["resampling"] == "nearest_display_only"
    with p.open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        r.display(
            "EPSG:32650",
            [500000, 500120, 2699900, 2700000],
            ("red", "green", "blue"),
        )
