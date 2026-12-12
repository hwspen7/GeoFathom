import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from imagery.harmonize import align, digest


def raster(
    tmp,
    name,
    data,
    origin=(500000, 4500000),
    size=1,
    crs='EPSG:32617',
    nodata=None,
    scale=1,
):
    path = tmp / (name + '.tif')
    a = np.asarray(data, dtype='float64')
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        width=a.shape[1],
        height=a.shape[0],
        count=1,
        dtype='float64',
        crs=crs,
        transform=from_origin(*origin, size, size),
        nodata=nodata,
    ) as ds:
        ds.write(a, 1)
        ds.scales = (scale,)
        ds.update_tags(VERTICAL_DATUM='NAVD88')
        ds.set_band_unit(1, 'm')
    return path


def test_nearest_class_codes_and_grid(tmp_path):
    source = raster(tmp_path, 'src', [[1, 2], [3, 4]], size=2)
    template = raster(tmp_path, 'ref', np.zeros((4, 4)))
    target = tmp_path / 'out.tif'
    before = digest(source)
    receipt = align(
        source, template, target, kind='categorical', method='nearest'
    )
    with rasterio.open(target) as out, rasterio.open(template) as ref:
        assert out.transform == ref.transform and out.crs == ref.crs
        np.testing.assert_array_equal(
            out.read(1),
            np.repeat(np.repeat([[1, 2], [3, 4]], 2, axis=0), 2, axis=1),
        )
        assert out.tags()['VERTICAL_DATUM'] == 'NAVD88' and out.units[0] == 'm'
    assert receipt['valid_fraction'] == 1 and receipt[
        'output_sha256'
    ] == digest(target)
    assert receipt['source_sha256'] == before == digest(source)


def test_bilinear_plane_and_same_grid(tmp_path):
    y, x = np.indices((6, 6))
    source = raster(tmp_path, 'src', 2 * x + 3 * y + 7)
    template = raster(
        tmp_path, 'ref', np.zeros((4, 4)), origin=(500000.25, 4499999.75)
    )
    target = tmp_path / 'out.tif'
    align(source, template, target, kind='continuous', method='bilinear')
    with rasterio.open(target) as out:
        np.testing.assert_allclose(
            out.read(1), 2 * x[:4, :4] + 3 * y[:4, :4] + 8.25
        )
    same = tmp_path / 'same.tif'
    align(source, source, same, kind='continuous', method='bilinear')
    with rasterio.open(same) as out:
        np.testing.assert_array_equal(out.read(1), 2 * x + 3 * y + 7)


def test_nodata_is_not_interpolated(tmp_path):
    source = raster(
        tmp_path, 'src', [[1, 2, 3], [4, -9999, 6], [7, 8, 9]], nodata=-9999
    )
    template = raster(
        tmp_path, 'ref', np.zeros((2, 2)), origin=(500000.5, 4499999.5)
    )
    target = tmp_path / 'out.tif'
    with pytest.raises(ValueError, match='coverage'):
        align(source, template, target, kind='continuous', method='bilinear')
    assert not target.exists()
    same = tmp_path / 'same.tif'
    r = align(
        source,
        source,
        same,
        kind='continuous',
        method='nearest',
        minimum_valid_fraction=0.8,
    )
    assert r['valid_pixels'] == 8
    with rasterio.open(same) as out:
        assert np.isnan(out.read(1)[1, 1])


@pytest.mark.parametrize(
    'kwargs',
    [
        {'kind': 'categorical', 'method': 'bilinear'},
        {'kind': 'unknown'},
        {'method': 'cubic'},
        {'minimum_valid_fraction': 0},
        {'minimum_valid_fraction': float('nan')},
        {'minimum_valid_fraction': True},
        {'minimum_valid_fraction': 1.1},
    ],
)
def test_invalid_policy(tmp_path, kwargs):
    source = raster(tmp_path, 'src', [[1, 2], [3, 4]])
    opts = {'kind': 'continuous', 'method': 'nearest', **kwargs}
    with pytest.raises(ValueError):
        align(source, source, tmp_path / 'out.tif', **opts)


def test_invalid_input_and_no_overwrite(tmp_path):
    source = raster(tmp_path, 'src', [[1.1, 2], [3, 4]])
    with pytest.raises(ValueError, match='integer'):
        align(
            source,
            source,
            tmp_path / 'out.tif',
            kind='categorical',
            method='nearest',
        )
    with pytest.raises(ValueError, match='new file'):
        align(source, source, source, kind='continuous', method='nearest')
    scaled = raster(tmp_path, 'scaled', [[1, 2], [3, 4]], scale=0.1)
    with pytest.raises(ValueError, match='scale/offset'):
        align(
            scaled,
            source,
            tmp_path / 'out.tif',
            kind='continuous',
            method='nearest',
        )
    far = raster(tmp_path, 'far', [[1, 2], [3, 4]], origin=(510000, 4500000))
    with pytest.raises(ValueError, match='coverage'):
        align(
            source,
            far,
            tmp_path / 'out.tif',
            kind='continuous',
            method='nearest',
        )
    large = raster(tmp_path, 'large', np.zeros((1001, 1000)))
    with pytest.raises(ValueError, match='million'):
        align(
            source,
            large,
            tmp_path / 'out.tif',
            kind='continuous',
            method='nearest',
        )


def test_cross_crs_constant(tmp_path):
    from pyproj import Transformer

    lon, lat = Transformer.from_crs(32617, 4326, always_xy=True).transform(
        500000, 4500000
    )
    source = raster(
        tmp_path,
        'src',
        np.full((20, 20), 17),
        origin=(lon - 0.001, lat + 0.001),
        size=0.0001,
        crs='EPSG:4326',
    )
    template = raster(tmp_path, 'ref', np.zeros((4, 4)))
    result = tmp_path / 'out.tif'
    align(source, template, result, kind='continuous', method='bilinear')
    with rasterio.open(result) as out:
        np.testing.assert_allclose(out.read(1), 17)
    with pytest.raises(ValueError, match='projected'):
        align(
            template,
            source,
            tmp_path / 'bad.tif',
            kind='continuous',
            method='nearest',
        )
