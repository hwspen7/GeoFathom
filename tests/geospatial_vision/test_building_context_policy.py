import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window
from geospatial_vision.building_context import context_window, read_context, crop_instances
from geospatial_vision.building_adaptive_policy import budgeted_router, risk_feature_selection


def test_context_has_real_neighbours_and_exact_core(tmp_path):
    p = tmp_path / "scene.tif"
    q = tmp_path / "chip.tif"
    rng = np.random.default_rng(731)
    rgb = rng.integers(0, 256, (3, 128, 128), dtype=np.uint8)
    profile = dict(
        driver="GTiff",
        width=128,
        height=128,
        count=3,
        dtype="uint8",
        crs="EPSG:32617",
        transform=from_origin(500000, 4000000, 0.1, 0.1),
    )
    with rasterio.open(p, "w", **profile) as dst:
        dst.write(rgb)
    with rasterio.open(p) as src:
        core = Window(32, 32, 64, 64)
        with rasterio.open(
            q,
            "w",
            **{
                **profile,
                "width": 64,
                "height": 64,
                "transform": src.window_transform(core),
            },
        ) as dst:
            dst.write(rgb[:, 32:96, 32:96])
        with rasterio.open(q) as local:
            image, v, w, offset = read_context(
                src, local, [32, 32, 64, 64], (0.1, 0.1)
            )
            assert w == [0, 0, 128, 128] and offset == [32, 32, 64, 64]
            assert np.array_equal(image, np.moveaxis(rgb, 0, -1))
            ids = np.ones((128, 128), np.int32)
            assert np.all(crop_instances(ids, offset, v[32:96, 32:96]) == 1)
    with rasterio.open(q, "r+") as dst:
        dst.write(np.zeros((3, 64, 64), np.uint8))
    with rasterio.open(p) as src, rasterio.open(q) as local:
        with pytest.raises(ValueError, match="differs"):
            read_context(src, local, [32, 32, 64, 64], (0.1, 0.1))


def test_budgeted_route_cannot_select_over_budget():
    rows = [
        {
            "region": str(i),
            "features": [float(j)],
            "scores": {"fast": 0.6, "expensive": 0.9},
        }
        for i in range(4)
        for j in range(3)
    ]
    r = budgeted_router(
        rows, ("fast", "expensive"), {"fast": 1.0, "expensive": 5.0}, (1.0, 5.0)
    )
    assert r["qualified"] is False
    assert r["budgets"][0]["selected_cost"] == 1
    assert r["budgets"][1]["selected_quality"] == pytest.approx(0.9)


def test_nested_risk_selection_region_fold():
    rows = [
        {"region": str(i), "features": [float(j)] * 16, "correct": j}
        for i in range(4)
        for j in (0, 1)
    ]
    r = risk_feature_selection(rows, [str(i) for i in range(16)], "correct")
    assert r["evaluated"] and not r["qualified"] and len(r["folds"]) == 4
