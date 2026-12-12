"""Native figure arithmetic and actual production scalar color integration."""

import os
import numpy as np
import pytest
from geometry import figure_native as nf
from geometry.topology import _native
from intelligence.research_figure_acceleration import directional_semivariance


def native(backend="cpp"):
    lib = _native()
    if lib is None or not hasattr(lib, "gf_figure_abi"):
        if os.getenv("GEOFATHOM_REQUIRE_NATIVE") == "1":
            pytest.fail("Native figure ABI required")
        pytest.skip("Build the native library to exercise the C++ ABI")
    if backend == "cpp-cuda":
        if not hasattr(lib, "gf_figure_cuda_info"):
            pytest.skip("CUDA native build required")
        try:
            nf.identity(backend)
        except RuntimeError:
            pytest.skip("Physical CUDA device required")


@pytest.mark.parametrize("backend", ["cpp", "cpp-cuda"])
def test_directional_pair_reduction_matches_reference(backend):
    native(backend)
    rng = np.random.default_rng(21)
    a = rng.normal(size=(57, 71))
    a[::7, ::8] = np.nan
    shifts = [(0, 1), (-3, 0), (-2, 2), (100, 0)]
    expected, _ = directional_semivariance(a, shifts, "cpu")
    actual, engine = directional_semivariance(a, shifts, backend)
    assert engine == ("cpp_fp64" if backend == "cpp" else "cpp_cuda_fp64")
    for (n, v), (m, w) in zip(expected, actual):
        assert n == m
        if n:
            assert w == pytest.approx(v, rel=1e-12, abs=1e-12)
        else:
            assert w is None


def test_native_district_quantiles_and_support():
    native()
    rng = np.random.default_rng(2)
    a = rng.normal(size=(23, 35))
    a[::3, ::4] = np.nan
    a[:7, :7] = np.nan
    s = nf.district_stats(a, 7)
    for y in range(s.shape[0]):
        for x in range(s.shape[1]):
            b = a[y * 7 : (y + 1) * 7, x * 7 : (x + 1) * 7]
            b = b[np.isfinite(b)]
            assert s[y, x, 0] == len(b)
            if not len(b):
                assert np.isnan(s[y, x, 1:]).all()
                continue
            q = np.quantile(b, [0.25, 0.5, 0.75])
            np.testing.assert_allclose(
                s[y, x, 1:],
                [b.mean(), b.var(), q[1], q[2] - q[0]],
                rtol=1e-12,
                atol=1e-12,
            )


@pytest.mark.parametrize("backend", ["cpp", "cpp-cuda"])
def test_actual_scalar_color_pipeline(backend, monkeypatch):
    native(backend)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib import colormaps
    from matplotlib.colors import Normalize, BoundaryNorm
    from intelligence.research_figure_style import raster_image, native_color_receipt

    monkeypatch.setenv("GEOFATHOM_ATLAS_NUMERIC_BACKEND", backend)
    fig = Figure()
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    a = np.ma.masked_array(
        np.array([[-1.0, 0.0, 0.499, 0.5, 1.0, 2.0, np.nan]], np.float64),
        mask=[[False, False, False, False, False, False, True]],
    )
    cm = colormaps["viridis"].with_extremes(
        bad="#ffffff", under="#ff0000", over="#0000ff"
    )
    image = raster_image(
        ax, a, cmap=cm, norm=Normalize(0, 1), interpolation="nearest"
    )
    for as_bytes in (False, True):
        np.testing.assert_array_equal(
            image.to_rgba(a, bytes=as_bytes), cm(image.norm(a), bytes=as_bytes)
        )
    image.set_clim(-1.0, 2.0)
    np.testing.assert_array_equal(image.to_rgba(a), cm(image.norm(a)))
    fig.canvas.draw()
    stats = native_color_receipt(fig)
    assert (
        stats["native_raster_color_calls"] >= 3
        and stats["native_raster_color_backend"] == backend
    )
    b = raster_image(ax, a, cmap=cm, norm=BoundaryNorm([0, 0.5, 1], cm.N))
    np.testing.assert_array_equal(b.to_rgba(a), cm(b.norm(a)))


def test_production_native_map_png_svg_and_receipt(monkeypatch):
    native()
    from tooling.qualify_scientific_atlas import fixtures, fixture_document
    from intelligence.research_figures import render

    area, source = fixtures()
    result, metrics = source["terrain_morphology"]
    kind = "spatial_elevation_district_mean"
    doc = fixture_document("terrain_morphology", area, result, metrics, [kind])
    monkeypatch.setenv("GEOFATHOM_ATLAS_NUMERIC_BACKEND", "cpp")
    files, receipts = render(doc, {"atlas": result})
    assert len(files) == 2
    quality = receipts[0]["render_quality"]
    assert quality["native_raster_color_pixels"] > 0
    assert quality["native_raster_color_backend"] == "cpp"
    assert quality["final_artifact_renderer"] == "matplotlib_cpu"
