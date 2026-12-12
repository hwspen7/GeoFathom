from hashlib import sha256
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
from imagery.research_assembly import assemble, _qa


def raster(path, data, res=10, scale=1.0, offset=0.0, nodata=None):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=data.shape[1],
        height=data.shape[0],
        count=1,
        dtype=str(data.dtype),
        crs="EPSG:32617",
        transform=from_origin(500000, 4500000, res, res),
        nodata=nodata,
    ) as ds:
        ds.write(data, 1)
        ds.scales = (scale,)
        ds.offsets = (offset,)
    return path


def inputs(tmp_path):
    red = raster(
        tmp_path / "red.tif",
        np.full((16, 16), 3000, np.uint16),
        scale=0.0001,
        offset=-0.1,
    )
    nir = raster(tmp_path / "nir.tif", np.full((8, 8), 6000, np.uint16), res=20)
    codes = np.full((8, 8), 4, np.uint8)
    codes[:, 0:3] = 9
    qa = raster(tmp_path / "qa.tif", codes, res=20)
    bounds = transform_bounds(
        "EPSG:32617", "EPSG:4326", 500021, 4499861, 500139, 4499979
    )
    bindings = {
        "red": {"path": red, "band": 1},
        "nir": {
            "path": nir,
            "band": 1,
            "encoding": "explicit",
            "scale": 0.0001,
            "offset": 0.0,
        },
    }
    return (
        red,
        bindings,
        {"path": qa, "band": 1, "scheme": "sentinel_clear"},
        bounds,
    )


def test_assembly_multiresolution_calibration_common_mask(tmp_path):
    template, bands, qa, bbox = inputs(tmp_path)
    out = tmp_path / "out.tif"
    result = assemble(
        template, bands, qa, out, bbox=bbox, minimum_valid_fraction=0.4
    )
    assert (
        result["band_roles"] == {"red": 1, "nir": 2} and result["qa_band"] == 3
    )
    with rasterio.open(out) as ds:
        red, nir, mask = ds.read()
        valid = mask == 1
        assert ds.scales == (1.0, 1.0, 1.0) and ds.offsets == (0.0, 0.0, 0.0)
        assert ds.descriptions == ("red", "nir", "common_binary_qa")
        assert np.allclose(red[valid], 0.2) and np.allclose(nir[valid], 0.6)
        assert np.isnan(red[~valid]).all() and np.isnan(nir[~valid]).all()
        assert set(np.unique(mask)) == {0.0, 1.0}
        assert result["common_valid_pixels"] == int(valid.sum())
        assert (
            result["common_mask_sha256"]
            == sha256(np.packbits(valid).tobytes()).hexdigest()
        )
    assert result["output_sha256"] == sha256(out.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    "change",
    [
        "coverage",
        "duplicate",
        "qa_scaled",
        "bad_codes",
        "bad_scale",
        "raw_dn",
        "bbox",
        "role",
        "unknown_encoding",
    ],
)
def test_assembly_rejects_invalid_policy_or_input(tmp_path, change):
    template, bands, qa, bbox = inputs(tmp_path)
    out = tmp_path / "out.tif"
    minimum = 0.4
    if change == "coverage":
        minimum = 1.0
    elif change == "duplicate":
        bands["nir"] = bands["red"]
    elif change == "qa_scaled":
        with rasterio.open(qa["path"], "r+") as ds:
            ds.scales = (0.1,)
    elif change == "bad_codes":
        with rasterio.open(qa["path"], "r+") as ds:
            ds.write(np.full((8, 8), 12, np.uint8), 1)
    elif change == "bad_scale":
        bands["nir"]["scale"] = float("nan")
    elif change == "raw_dn":
        bands["nir"]["encoding"] = "metadata"
    elif change == "bbox":
        bbox = (-80.0, 40.0, -79.0, 41.0)
    elif change == "role":
        bands["unknown"] = bands.pop("nir")
    else:
        bands["nir"]["encoding"] = "unknown"
    with pytest.raises(ValueError):
        assemble(
            template, bands, qa, out, bbox=bbox, minimum_valid_fraction=minimum
        )
    assert not out.exists()


def test_assembly_never_overwrites_input_or_output(tmp_path):
    template, bands, qa, bbox = inputs(tmp_path)
    original = template.read_bytes()
    with pytest.raises(ValueError):
        assemble(template, bands, qa, template, bbox=bbox)
    assert template.read_bytes() == original


@pytest.mark.parametrize("code", [-1, 0.5, 65536, 12])
def test_assembly_invalid_scl_code(code):
    with pytest.raises(ValueError):
        _qa(np.array([code]), "sentinel_clear")


def test_multiwindow_native_assembly_above_original_cap(tmp_path):
    from rasterio.warp import transform_bounds

    h, w = 1051, 1003
    y, x = np.indices((h, w))
    red = raster(
        tmp_path / "large-red.tif",
        (2000 + x % 300).astype(np.uint16),
        scale=0.0001,
    )
    nir = raster(
        tmp_path / "large-nir.tif",
        (6000 + y % 300).astype(np.uint16),
        scale=0.0001,
    )
    mask = np.full((h, w), 4, np.uint8)
    mask[250:260, 252:272] = 9
    qa = raster(tmp_path / "large-qa.tif", mask)
    with rasterio.open(red) as ds:
        left, bottom, right, top = ds.bounds
        bbox = transform_bounds(
            ds.crs, "EPSG:4326", left + 20, bottom + 20, right - 20, top - 20
        )
    out = tmp_path / "large-out.tif"
    receipt = assemble(
        red,
        {"red": {"path": red, "band": 1}, "nir": {"path": nir, "band": 1}},
        {"path": qa, "band": 1, "scheme": "sentinel_clear"},
        out,
        bbox=bbox,
        minimum_valid_fraction=0.95,
    )
    assert np.prod(receipt["shape"]) > 1_000_000
    with rasterio.open(out) as ds:
        r, n, q = ds.read()
        valid = q == 1
        assert receipt["common_valid_pixels"] == int(valid.sum())
        assert np.isfinite(r[valid]).all() and np.isfinite(n[valid]).all()
        assert np.isnan(r[~valid]).all() and np.isnan(n[~valid]).all()
        assert (
            receipt["common_mask_sha256"]
            == sha256(np.packbits(valid).tobytes()).hexdigest()
        )


def test_assembly_aoi_denominator_preserves_quality_threshold(tmp_path):
    from shapely.geometry import box, mapping
    from shapely.ops import transform
    from pyproj import Transformer

    template, bands, qa, bbox = inputs(tmp_path)
    # Select an entirely clear portion of the target, while cloudy cells
    # elsewhere in the envelope must remain excluded rather than lower QA.
    t = Transformer.from_crs("EPSG:32617", "EPSG:4326", always_xy=True)
    area = mapping(
        transform(t.transform, box(500085, 4499875, 500125, 4499965))
    )
    out = tmp_path / "aoi.tif"
    r = assemble(
        template,
        bands,
        qa,
        out,
        bbox=bbox,
        area=area,
        minimum_valid_fraction=0.85,
    )
    assert r["support_scope"] == "aoi_cell_centers"
    assert r["common_valid_fraction"] == 1.0
    assert r["support_population_pixels"] < np.prod(r["shape"])
    assert r["common_valid_pixels"] == r["support_population_pixels"]
    assert len(r["aoi_sha256"]) == 64
    with rasterio.open(out) as ds:
        values = ds.read()
        assert np.isfinite(values[0]).sum() == r["common_valid_pixels"]
        assert np.isnan(values[0][values[-1] == 0]).all()


def test_failed_assembly_diagnoses_each_band_without_relaxing_gate(tmp_path):
    template, bands, qa, bbox = inputs(tmp_path)
    out = tmp_path / "diagnostic.tif"
    bands["nir"]["offset"] = -0.8
    with pytest.raises(ValueError) as e:
        assemble(
            template, bands, qa, out, bbox=bbox, minimum_valid_fraction=0.85
        )
    message = str(e.value)
    assert (
        "required 0.8500" in message
        and "nir: valid=0" in message
        and "negative=" in message
        and "raw=[" in message
    )
    assert not out.exists()
