"""Physical CUDA-only numerical parity; not part of CPU qualification."""

import numpy as np
import pytest
from intelligence.research_figure_acceleration import directional_semivariance


def test_cuda_directional_parity_when_available():
    from numba import cuda

    if not cuda.is_available():
        pytest.skip("Real CUDA device required")
    rng = np.random.default_rng(12)
    a = rng.normal(size=(251, 273))
    a[::9, ::7] = np.nan
    offsets = [(0, 1), (-3, 0), (5, -4), (300, 0)]
    cpu, _ = directional_semivariance(a, offsets, "cpu")
    gpu, backend = directional_semivariance(a, offsets, "cuda")
    assert backend == "cuda_fp64"
    for (n, v), (m, w) in zip(cpu, gpu):
        assert n == m
        if n:
            assert w == pytest.approx(v, rel=1e-12, abs=1e-12)
        else:
            assert w is None
