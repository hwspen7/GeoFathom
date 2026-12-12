"""Real-source assembly contract regressions; fixtures are not geographic acceptance."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from tooling.research_campaign_inputs import stack_rasters, validate_stack
from tooling.atlas_render_runtime import digest_file


def make(path, value, dtype="float32", x=500000):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=3,
        height=3,
        count=1,
        dtype=dtype,
        crs="EPSG:32617",
        transform=from_origin(x, 4500000, 10, 10),
    ) as d:
        d.write(np.full((3, 3), value, dtype=dtype), 1)
    return {
        "kind": "raster",
        "path": str(path),
        "sha256": digest_file(path),
        "provenance": "Fixture bytes",
    }


def row(source, component=None):
    return {
        "source": source,
        "band": 1,
        "meaning": "Observed band",
        **({"component": component} if component else {}),
    }


def capture(source, base, work):
    from pathlib import Path

    return Path(source["path"])


def test_exact_real_and_complex_stack(tmp_path):
    a = make(tmp_path / "a.tif", 2)
    b = make(tmp_path / "b.tif", 3 + 4j, "complex64")
    out = tmp_path / "out"
    out.mkdir()
    path, r = stack_rasters(
        [row(a), row(b, "real"), row(b, "imag")], tmp_path, out, capture
    )
    with rasterio.open(path) as d:
        np.testing.assert_array_equal(
            d.read(),
            np.broadcast_to(
                np.array([2.0, 3.0, 4.0])[:, None, None], (3, 3, 3)
            ),
        )
    assert not r["resampled"] and len(r["bands"]) == 3


def test_no_substitute_complex_or_repeated_input(tmp_path):
    a = make(tmp_path / "a.tif", 2)
    with pytest.raises(ValueError, match="Repeated"):
        validate_stack([row(a), row(a)])
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(ValueError, match="complex"):
        stack_rasters([row(a, "real")], tmp_path, out, capture)


def test_misaligned_stack_rejected(tmp_path):
    a = make(tmp_path / "a.tif", 2)
    b = make(tmp_path / "b.tif", 3, x=500010)
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(ValueError, match="grids differ"):
        stack_rasters([row(a), row(b)], tmp_path, out, capture)
