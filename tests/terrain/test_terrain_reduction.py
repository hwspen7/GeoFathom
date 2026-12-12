"""Slope reductions must respect physical range on constant-gradient planes."""

import numpy as np
import pytest
from terrain import engine


@pytest.mark.parametrize("method", ["horn", "zevenbergen_thorne"])
def test_constant_plane_numpy_mean_never_exceeds_maximum(monkeypatch, method):
    monkeypatch.setattr(engine, "_native", lambda: None)
    y, x = np.indices((57, 56))
    z = (100 + x + 2 * y).astype(np.float32)
    result = engine._native_slope(z, np.ones(z.shape, bool), 1.0, 1.0, method)
    assert result["mean_slope_deg"] <= result["maximum_slope_deg"]
    assert result["mean_slope_deg"] == pytest.approx(
        np.degrees(np.arctan(np.sqrt(5))), abs=1e-5
    )
    assert result["gradient_pixels"] == 55 * 54


def test_bounded_mean_float32_constant():
    x = np.full((57, 56), 63.434948, np.float32)
    assert engine._bounded_mean(x) == float(x[0, 0])
