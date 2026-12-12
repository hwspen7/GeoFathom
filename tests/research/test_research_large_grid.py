"""Cross-boundary exact scientific kernels and large native-grid admission."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_geom
from shapely.geometry import box, mapping
from geometry import research_grid
from intelligence.research_nature import execute
from terrain.professional import derivatives, d8_directions
from intelligence.research_optical import execute as optical_execute
from intelligence.research_optical import _execute_reference


def fixture(tmp_path, name, z):
    h, w = z.shape[-2:]
    path = tmp_path / (name + ".tif")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1 if z.ndim == 2 else z.shape[0],
        dtype="float32",
        crs="EPSG:32650",
        transform=from_origin(500000, 2700000, 30, 30),
        nodata=-9999,
    ) as ds:
        ds.write(z, 1) if z.ndim == 2 else ds.write(z)
        ds.update_tags(VERTICAL_UNIT="meter")
        geom = transform_geom(ds.crs, "EPSG:4326", mapping(box(*ds.bounds)))
    return path, geom


def test_native_global_graph_matches_sorted_reference():
    y, x = np.indices((83, 101))
    z = 200.0 - y - 0.2 * x
    mask = np.ones(z.shape, bool)
    mask[17:21, 32:39] = False
    receiver, _ = d8_directions(z, mask, 2.0, 3.0)
    got = research_grid.accumulate_d8(receiver, mask)
    if got is None:
        pytest.skip("Optional C++ DLL not available")
    from terrain.graph_kernels import accumulate_d8_chunk

    ids = np.flatnonzero(mask.ravel())
    ref = mask.ravel().astype(np.int64)
    order = ids[np.argsort(z.ravel()[ids], kind="stable")[::-1]]
    accumulate_d8_chunk(ref, receiver.ravel(), order)
    np.testing.assert_array_equal(got, ref.reshape(z.shape))
    assert got[mask & (receiver < 0)].sum() == mask.sum()


def test_large_morphology_native_evidence_and_seams(tmp_path, monkeypatch):
    from imagery import store

    monkeypatch.setattr(store, "imagery_dir", lambda: tmp_path)
    h, w = 521, 523
    y, x = np.indices((h, w))
    z = (50 + 2 * x + 3 * y).astype(np.float32)
    z[230, 250] = -9999
    path, geom = fixture(tmp_path, "dem", z)
    p = {
        "operation": "terrain_morphology",
        "geometry": geom,
        "max_pixels": 1_000_000,
        "memory_mb": 64,
        "options": {"gradient_method": "horn"},
    }
    result = execute(path, p, lambda: None)
    assert result["window_pixels"] > 250000 and result["streaming"]["tiles"] > 1
    assert result["valid_pixels"] == h * w - 1
    assert result["gradient_pixels"] == (h - 2) * (w - 2) - 9
    expected = np.degrees(np.arctan(np.hypot(2 / 30, 3 / 30)))
    assert result["mean_slope_deg"] == pytest.approx(expected)
    from intelligence.research_figures import _unpack

    slope = _unpack(result["figure_data"]["slope"], (h, w))
    ref = derivatives(z, z != -9999, 30, 30)["slope_map"]
    np.testing.assert_allclose(
        slope, ref, equal_nan=True, rtol=1e-12, atol=1e-12
    )


def test_streamed_optical_exact_native_statistics(tmp_path, monkeypatch):
    from imagery import store

    monkeypatch.setattr(store, "imagery_dir", lambda: tmp_path)
    h, w = 521, 523
    y, x = np.indices((h, w))
    red = (0.1 + x * 0.0003).astype(np.float32)
    nir = (0.6 - y * 0.0004).astype(np.float32)
    qa = np.ones((h, w), np.float32)
    qa[230:237, 249:256] = 0
    path, geom = fixture(tmp_path, "optical", np.stack([red, nir, qa]))
    p = {
        "operation": "optical_profile",
        "geometry": geom,
        "max_pixels": 1_000_000,
        "memory_mb": 64,
        "optical_config": {
            "bands": {"red": 1, "nir": 2},
            "qa_band": 3,
            "qa_scheme": "binary",
        },
        "options": {"index": "ndvi", "threshold": 0.3, "soil_l": 0.5},
    }
    result = optical_execute(path, None, p, lambda: None)
    assert result["streaming"]["processed_core_cells"] == h * w
    assert result["valid_pixels"] == h * w - 49
    data = ((nir.astype(float) - red) / (nir.astype(float) + red))[qa == 1]
    for key, value in (
        ("index_mean", data.mean()),
        ("index_sd", data.std()),
        ("index_median", np.median(data)),
    ):
        assert result[key] == pytest.approx(value, abs=1e-12)
    from intelligence.research_preview import native_preview_values

    native = native_preview_values(result["preview"], result["valid_pixels"])
    assert native.shape == (h, w) and np.isfinite(native).sum() == len(data)


@pytest.mark.parametrize("method", ["horn", "zevenbergen_thorne"])
def test_native_morphology_core_matches_independent_array(method):
    rng = np.random.default_rng(123)
    z = rng.normal(100, 4, (43, 51))
    valid = rng.random(z.shape) > 0.02
    expected = derivatives(z, valid, 2.0, 3.0, method)
    got, _ = research_grid.morphology_tile(
        z, valid, (5, 6, 27, 19), 2.0, 3.0, method
    )
    for key, values in got.items():
        np.testing.assert_allclose(
            values,
            expected[key][6:25, 5:32],
            rtol=1e-12,
            atol=1e-11,
            equal_nan=True,
        )
