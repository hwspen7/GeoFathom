"""Native-grid research must preserve support across resource-driven seams."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_geom
from shapely.geometry import box, mapping
from geometry import research_grid
from intelligence.research_nature import execute
from intelligence.research_nature_experiments import multiscale as reference
from terrain.advanced import _window
from threading import Event


def test_tile_layout_exact_partition_and_halos():
    plan = research_grid.plan_tiles(231, 197, 4, 16, preferred=37)
    count = np.zeros((197, 231), np.uint8)
    for x, y, w, h, a, b, rw, rh in plan.windows():
        count[y : y + h, x : x + w] += 1
        assert a == max(0, x - 4) and b == max(0, y - 4)
        assert a + rw == min(231, x + w + 4)
        assert b + rh == min(197, y + h + 4)
        assert rw * rh <= plan.read_cells
    assert np.all(count == 1)


def test_multiscale_tile_native_reference_parity():
    rng = np.random.default_rng(981)
    z = rng.normal(50, 12, (39, 47))
    valid = rng.random(z.shape) > 0.002
    radii = [1, 2, 4]
    n, stats, _ = research_grid.reduce_multiscale(
        z, valid, (0, 0, 47, 39), radii
    )
    expected = reference(z, valid, 1.0, 1.0, {"radii": radii}, Event())
    assert n == expected["common_pixels"]
    for i, row in enumerate(expected["scales"]):
        assert stats[i, 0] == pytest.approx(row["tri_mean_m"], rel=1e-12)
        assert stats[i, 1] == pytest.approx(row["tpi_mean_m"], abs=1e-12)
        assert (max(0.0, stats[i, 2]) / n) ** 0.5 == pytest.approx(
            row["tpi_sd_m"], rel=1e-12
        )


def test_research_full_aoi_beyond_old_cap(tmp_path, monkeypatch):
    from imagery import store

    monkeypatch.setattr(store, "imagery_dir", lambda: tmp_path)
    h, w = 521, 523
    y, x = np.indices((h, w))
    z = (50 + 2 * x + 3 * y).astype(np.float32)
    z[230, 250] = -9999
    path = tmp_path / "wide.tif"
    affine = from_origin(500000, 2700000, 30, 30)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=w,
        height=h,
        count=1,
        dtype="float32",
        crs="EPSG:32650",
        transform=affine,
        nodata=-9999,
    ) as ds:
        ds.write(z, 1)
        ds.update_tags(VERTICAL_UNIT="meter")
        geometry = transform_geom(ds.crs, "EPSG:4326", mapping(box(*ds.bounds)))
    payload = {
        "operation": "terrain_multiscale",
        "geometry": geometry,
        "max_pixels": 1_000_000,
        "memory_mb": 16,
        "options": {"radii": [1, 2, 4]},
    }
    result = execute(path, payload, lambda: None)
    assert result["window_pixels"] > 250000
    assert result["streaming"]["tiles"] > 1
    assert result["streaming"]["resampling"] == "none"
    assert (
        result["streaming"]["processed_core_cells"] == result["window_pixels"]
    )
    assert result["valid_pixels"] == h * w - 1
    assert result["common_pixels"] == (h - 8) * (w - 8) - 81
    for row in result["scales"]:
        r = row["radius"]
        oracle = (
            sum(
                (2 * dx + 3 * dy) ** 2
                for dx in range(-r, r + 1)
                for dy in range(-r, r + 1)
            )
            ** 0.5
        )
        assert row["tri_mean_m"] == pytest.approx(oracle)
        assert row["tpi_mean_m"] == pytest.approx(0.0, abs=1e-12)
    # Original global-mask identity, independent of tile size.
    a, v, _, af, crs, _, _ = _window(path, geometry, 1024, max_cells=1_000_000)
    from orchestration.reproducibility import canonical_hash

    assert result["support_sha256"] == canonical_hash(
        {
            "shape": list(a.shape),
            "affine": list(af),
            "crs": str(crs),
            "mask": np.packbits(v).tobytes().hex(),
        }
    )
    payload["memory_mb"] = 64
    other = execute(path, payload, lambda: None)
    assert other["support_sha256"] == result["support_sha256"]
    assert other["common_pixels"] == result["common_pixels"]
    for a, b in zip(other["scales"], result["scales"]):
        assert a["tri_mean_m"] == pytest.approx(b["tri_mean_m"], rel=1e-12)
        assert a["tpi_sd_m"] == pytest.approx(b["tpi_sd_m"], abs=1e-12)
