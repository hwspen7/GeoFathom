import math
import numpy as np
import pytest
from intelligence.research_spatial_extensions import surface, horizon, variogram, persistence
from intelligence.research_preview import native_preview_values


def grid(shape, dx=2.0, dy=3.0):
    return {
        "shape": list(shape),
        "affine": [dx, 0.0, 500000.0, 0.0, -dy, 2700000.0, 0.0, 0.0, 1.0],
        "crs": "EPSG:32650",
    }


def field(r, key, n):
    return native_preview_values(r["figure_fields"][key], n)


def test_plane_surface_and_missing_neighbor():
    y, x = np.indices((8, 9), dtype=float)
    a = 10 + 0.5 * x * 2 - 0.25 * y * 3
    r = surface(a, np.isfinite(a), 2.0, 3.0, grid(a.shape), lambda: None)
    expected = math.sqrt(1 + 0.5**2 + 0.25**2)
    assert r["patch_count"] == 56
    assert r["surface_area_m2"] == pytest.approx(56 * 6 * expected)
    assert r["mean_diagonal_difference_m2"] == pytest.approx(0.0)
    assert r["figure_fields"]["surface_patch_area"]["grid"]["affine"][2:6] == [
        500001.0,
        0.0,
        -3.0,
        2699998.5,
    ]
    a[3, 3] = np.nan
    assert (
        surface(a, np.isfinite(a), 2.0, 3.0, grid(a.shape), lambda: None)[
            "patch_count"
        ]
        == 52
    )


def test_saddle_two_triangulations():
    a = np.array([[0.0, 0.0], [0.0, 4.0]])
    r = surface(
        a, np.isfinite(a), 1.0, 1.0, grid(a.shape, 1.0, 1.0), lambda: None
    )
    first = math.sqrt(17)
    second = (1 + math.sqrt(33)) / 2
    assert r["surface_area_m2"] == pytest.approx((first + second) / 2)
    assert r["mean_diagonal_difference_m2"] == pytest.approx(
        abs(first - second)
    )


def test_horizon_plane_obstacle_missing_ray():
    a = np.zeros((9, 9))
    g = grid(a.shape, 1.0, 1.0)
    r = horizon(a, np.isfinite(a), 1.0, 1.0, g, 2, lambda: None)
    assert r["horizon_pixels"] == 25 and r[
        "mean_sky_view_fraction"
    ] == pytest.approx(1.0)
    a[4, 6] = 2.0
    r = horizon(a, np.isfinite(a), 1.0, 1.0, g, 2, lambda: None)
    assert field(r, "horizon_east", 81)[4, 4] == pytest.approx(45.0)
    assert field(r, "horizon_sky_view", 81)[4, 4] == pytest.approx(1 - 0.5 / 8)
    a[4, 5] = np.nan
    r = horizon(a, np.isfinite(a), 1.0, 1.0, g, 2, lambda: None)
    assert np.isnan(field(r, "horizon_sky_view", 81)[4, 4])


def test_directional_variogram_analytic_plane():
    y, x = np.indices((7, 8), dtype=float)
    a = 2 * x + 3 * y
    r = variogram(
        a, np.isfinite(a), 2.0, 3.0, grid(a.shape), "m", 2, lambda: None
    )
    d = {(v["direction"], v["lag_cells"]): v for v in r["variogram_rows"]}
    assert d["east", 1]["semivariance"] == 2.0
    assert d["north", 1]["semivariance"] == 4.5
    assert d["east", 2]["pairs"] == 42 and d["east", 2]["distance_m"] == 4.0
    assert d["northeast", 1]["semivariance"] == 0.5
    assert d["northwest", 1]["semivariance"] == 12.5
    assert np.nanmean(
        field(r, "variogram_local_contrast", 56)
    ) == pytest.approx(-2.5)


def test_persistence_irregular_dates():
    a = np.array([[[0.0, 2.0]], [[3.0, 2.0]], [[4.0, 0.0]], [[0.0, 2.0]]])
    g = grid((1, 2))
    r = persistence(
        a,
        np.ones((1, 2), bool),
        g,
        [0.0, 4.0, 12.0, 50.0],
        1.0,
        "at_or_above",
        lambda: None,
    )
    np.testing.assert_allclose(
        field(r, "persistence_occupancy", 2), [[0.5, 0.75]]
    )
    np.testing.assert_allclose(field(r, "persistence_longest", 2), [[2, 2]])
    np.testing.assert_allclose(field(r, "persistence_episodes", 2), [[1, 2]])
    np.testing.assert_allclose(field(r, "persistence_first", 2), [[4, 0]])
    np.testing.assert_allclose(field(r, "persistence_last", 2), [[12, 50]])
    assert (
        r["total_state_transitions"] == 4
        and sum(map(sum, r["state_transition_matrix"])) == 6
    )
