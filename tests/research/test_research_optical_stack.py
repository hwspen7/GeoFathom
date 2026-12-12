import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from imagery.harmonize import digest
from imagery.research_optical_stack import assemble


def raster(
    tmp,
    name,
    data,
    *,
    size=1,
    origin=(500000, 4500000),
    crs="EPSG:32617",
    scale=1,
    offset=0,
    nodata=None,
):
    a = np.asarray(data)
    if a.ndim == 2:
        a = a[None]
    p = tmp / (name + ".tif")
    with rasterio.open(
        p,
        "w",
        driver="GTiff",
        width=a.shape[2],
        height=a.shape[1],
        count=a.shape[0],
        dtype=a.dtype,
        crs=crs,
        transform=from_origin(*origin, size, size),
        nodata=nodata,
    ) as ds:
        ds.write(a)
        ds.scales = (scale,) * a.shape[0]
        ds.offsets = (offset,) * a.shape[0]
    return p


def fixture(tmp):
    r = raster(
        tmp, "r", np.full((4, 4), 3000, np.uint16), scale=0.0001, offset=-0.1
    )
    n = raster(
        tmp, "n", np.full((4, 4), 7000, np.uint16), scale=0.0001, offset=-0.1
    )
    q = raster(
        tmp,
        "q",
        np.array([[1, 1, 1], [1, 4, 9], [1, 6, 5]], np.uint8),
        size=2,
        origin=(499998, 4500002),
    )
    return {"red": (r, 1), "nir": (n, 1)}, (q, 1)


def test_optical_stack_calibration_and_nested_qa(tmp_path):
    bands, qa = fixture(tmp_path)
    paths = [v[0] for v in bands.values()] + [qa[0]]
    before = [digest(p) for p in paths]
    out = tmp_path / "stack.tif"
    r = assemble(
        bands,
        qa,
        out,
        scheme="sentinel_clear",
        acquisition_date="2025-06-23",
        minimum_valid_fraction=0.75,
    )
    assert r["valid_pixels"] == 12 and r["valid_fraction"] == 0.75
    assert r["band_roles"] == {"nir": 1, "red": 2} and r["qa_band"] == 3
    assert r["quality"]["nested_ratio"] == [2, 2] and r[
        "output_sha256"
    ] == digest(out)
    assert (
        r["research_approval"] is False and [digest(p) for p in paths] == before
    )
    with rasterio.open(out) as ds:
        assert (
            ds.count == 3
            and ds.scales == (1.0, 1.0, 1.0)
            and ds.offsets == (0.0, 0.0, 0.0)
        )
        q = ds.read(3)
        np.testing.assert_array_equal(
            q, [[4, 4, 9, 9], [4, 4, 9, 9], [6, 6, 5, 5], [6, 6, 5, 5]]
        )
        np.testing.assert_allclose(ds.read(1)[q != 9], 0.6)
        np.testing.assert_allclose(ds.read(2)[q != 9], 0.2)
        assert (
            np.isnan(ds.read(1)[q == 9]).all()
            and np.isnan(ds.read(2)[q == 9]).all()
        )
        assert ds.tags()["ACQUISITION_DATE_STATUS"] == "operator_declared"


def test_optical_stack_same_asset_and_common_nodata(tmp_path):
    a = np.full((3, 4, 4), 0.4, np.float32)
    a[2] = 1
    a[0, 0, 0] = -9999
    a[1, 0, 1] = 1.2
    source = raster(tmp_path, "multi", a, nodata=-9999)
    out = tmp_path / "out.tif"
    r = assemble(
        {"red": (source, 1), "nir": (source, 2)},
        (source, 3),
        out,
        scheme="binary",
        acquisition_date="2025-01-01",
        minimum_valid_fraction=0.8,
    )
    assert r["valid_pixels"] == 14
    with rasterio.open(out) as ds:
        assert (
            np.isnan(ds.read(1)[0, :2]).all()
            and np.isnan(ds.read(2)[0, :2]).all()
        )
        assert ds.read(3)[0, 0] == 1


@pytest.mark.parametrize(
    "change",
    [
        "shift",
        "fine",
        "crs",
        "extent",
        "scaled",
        "badcode",
        "fractional",
        "spectral_grid",
        "duplicate",
        "band",
        "date",
        "coverage",
        "nan",
        "unknown",
    ],
)
def test_optical_stack_rejects_invalid_inputs(tmp_path, change):
    bands, qa = fixture(tmp_path)
    options = {
        "scheme": "sentinel_clear",
        "acquisition_date": "2025-06-23",
        "minimum_valid_fraction": 0.75,
    }
    data = np.full((4, 4), 4, np.float32)
    if change == "shift":
        qa = (
            raster(tmp_path, "bad", data, size=2, origin=(500000.5, 4500000)),
            1,
        )
    elif change == "fine":
        qa = (raster(tmp_path, "bad", data, size=0.5), 1)
    elif change == "crs":
        qa = (raster(tmp_path, "bad", data, crs="EPSG:32618"), 1)
    elif change == "extent":
        qa = (raster(tmp_path, "bad", data[:1, :1], size=2), 1)
    elif change == "scaled":
        qa = (raster(tmp_path, "bad", data, scale=0.5), 1)
    elif change == "badcode":
        qa = (raster(tmp_path, "bad", data + 8), 1)
    elif change == "fractional":
        qa = (raster(tmp_path, "bad", data + 0.5), 1)
    elif change == "spectral_grid":
        bands["red"] = (
            raster(tmp_path, "bad", data * 0.1, origin=(500001, 4500000)),
            1,
        )
    elif change == "duplicate":
        bands["red"] = bands["nir"]
    elif change == "band":
        bands["red"] = (bands["red"][0], 2)
    elif change == "date":
        options["acquisition_date"] = "2025-02-30"
    elif change == "coverage":
        options["minimum_valid_fraction"] = 1.0
    elif change == "nan":
        options["minimum_valid_fraction"] = float("nan")
    else:
        options["scheme"] = "unregistered"
    out = tmp_path / "out.tif"
    with pytest.raises(ValueError):
        assemble(bands, qa, out, **options)
    assert not out.exists()


@pytest.mark.parametrize(
    "scheme,values,expected",
    [
        ("binary", [0, 1], 0.5),
        ("sentinel_clear", [4, 9], 0.5),
        ("landsat_clear", [0, 8], 0.5),
    ],
)
def test_optical_stack_quality_scheme_parity(
    tmp_path, scheme, values, expected
):
    r = raster(tmp_path, "r", np.full((2, 2), 0.2, np.float32))
    n = raster(tmp_path, "n", np.full((2, 2), 0.5, np.float32))
    q = raster(tmp_path, "q", np.array([values, values], np.uint16))
    receipt = assemble(
        {"red": (r, 1), "nir": (n, 1)},
        (q, 1),
        tmp_path / "out.tif",
        scheme=scheme,
        acquisition_date="2025-01-01",
        minimum_valid_fraction=0.5,
    )
    assert receipt["valid_fraction"] == expected
