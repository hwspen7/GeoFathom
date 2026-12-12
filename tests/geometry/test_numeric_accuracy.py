"""Analytic precision oracles; these do not claim independent field accuracy."""

from fractions import Fraction
import numpy as np
import pytest


def test_terrain_stencils_preserve_stored_float32_relief():
    from terrain.professional import derivatives

    r, c = np.indices((9, 9))
    z = (8000 + 0.013 * c + 0.007 * r).astype(np.float32)
    got = derivatives(z, np.ones(z.shape, bool), 0.5, 2.0)
    # Rational arithmetic on stored samples isolates computation error from
    # source quantization; no smoother reference DEM is substituted.
    expected = []
    actual = []
    for row in range(1, 8):
        for col in range(1, 8):
            p = [
                [Fraction(float(v)) for v in line]
                for line in z[row - 1 : row + 2, col - 1 : col + 2]
            ]
            east = (
                sum((p[k][2] - p[k][0]) * w for k, w in enumerate((1, 2, 1)))
                / 4
            )
            tpi = (
                -sum(p[i][j] - p[1][1] for i in range(3) for j in range(3)) / 8
            )
            expected.extend([float(east), float(tpi)])
            actual.extend([got['east'][row, col], got['tpi'][row, col]])
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize('shared', [False, True])
def test_late_valid_dates_do_not_lose_a_resolvable_trend(shared):
    from imagery.fusion_errors import trend

    t = np.array([0.0, 10000.0, 10000.00001, 10000.00002])
    y = (5 + 0.2 * (t - t[1])).reshape(4, 1, 1)
    y[0] = np.nan
    sd = np.full_like(y, 0.001)
    factors = {'offset': np.full_like(y, 0.1)} if shared else {}
    got = trend(y, sd, t, np.eye(4), 3, factors)
    x = t[1:] - t[1:].mean()
    expected_sd = 0.001 / np.sqrt(x @ x)
    assert got[0, 0, 0] == pytest.approx(0.2, abs=1e-9)
    assert got[1, 0, 0] == pytest.approx(expected_sd, rel=1e-9)


def test_shared_datum_preserves_gls_value_and_independent_noise():
    from imagery.fusion_errors import physical_product

    a = np.array([[10.0]])
    b = np.array([[12.0]])
    sa = np.array([[0.01]])
    sb = np.array([[0.02]])
    common = np.array([[1e8]])
    value, noise, factors, total = physical_product(
        a, b, sa, sb, 'gls', 0.0, {'datum': common}, {'datum': common}
    )
    assert value.item() == pytest.approx(10.4, abs=1e-12)
    assert noise.item() == pytest.approx(np.sqrt(0.00008), rel=1e-12)
    assert factors['datum'].item() == 1e8
    assert total.item() == pytest.approx(1e8)


def test_terrain_fallback_agrees_with_stored_sample_oracle(monkeypatch):
    from terrain import engine
    from terrain.professional import derivatives

    monkeypatch.setattr(engine, '_native', lambda: None)
    r, c = np.indices((9, 9))
    z = (8000 + 0.013 * c + 0.007 * r).astype(np.float32)
    valid = np.ones(z.shape, bool)
    result = engine._native_slope(z, valid, 0.5, 2.0)
    expected = derivatives(z.astype(float), valid, 0.5, 2.0)['slope_map'][
        1:-1, 1:-1
    ]
    assert result['mean_slope_deg'] == pytest.approx(expected.mean(), abs=1e-12)
    assert result['maximum_slope_deg'] == pytest.approx(
        expected.max(), abs=1e-12
    )
