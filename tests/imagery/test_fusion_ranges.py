import httpx
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from imagery.fusion_ranges import RangeReader


def client(data, mode=None):
    def handler(request):
        start, end = map(int, request.headers['range'][6:].split('-'))
        headers = {
            'content-range': f'bytes {start}-{end}/{len(data)}',
            'etag': '"stable"',
        }
        if mode == 'ignore':
            return httpx.Response(200, stream=httpx.ByteStream(data))
        if mode == 'weak':
            headers['etag'] = 'W/"weak"'
        if mode == 'entity' and end > 0:
            headers['etag'] = '"changed"'
        if mode == 'range' and end > 0:
            headers['content-range'] = 'bytes 0-1/5'
        raw = data[start : end + 1]
        if mode == 'short' and end > 0:
            raw = raw[:-1]
        return httpx.Response(
            206, headers=headers, stream=httpx.ByteStream(raw)
        )

    return httpx.Client(
        transport=httpx.MockTransport(handler), follow_redirects=False
    )


def test_seekable_ranges_verify_resume_and_corrupt_cache(tmp_path):
    data = bytes(range(256)) * 1024
    with (
        client(data) as c,
        RangeReader(
            c, 'https://example.org/asset.tif', tmp_path, byte_budget=200000
        ) as r,
    ):
        r.seek(90000)
        assert r.read(500) == data[90000:90500]
        assert r.transferred == 65537
    with (
        client(data) as c,
        RangeReader(
            c, 'https://example.org/asset.tif', tmp_path, byte_budget=1
        ) as r,
    ):
        r.seek(90000)
        assert r.read(500) == data[90000:90500]
        assert r.transferred == 1 and r.cached == 65536
        assert r.receipt()['whole_object_sha256'] is None
    path = next(tmp_path.glob('*/65536/data.bin'))
    path.write_bytes(b'corrupt')
    with (
        client(data) as c,
        RangeReader(c, 'https://example.org/asset.tif', tmp_path) as r,
    ):
        r.seek(90000)
        with pytest.raises(ValueError, match='corrupt'):
            r.read(500)


@pytest.mark.parametrize('mode', ['ignore', 'weak', 'entity', 'range', 'short'])
def test_range_failures_do_not_publish_valid_cache(tmp_path, mode):
    with client(b'1' * 100000, mode) as c:
        with pytest.raises(ValueError):
            with RangeReader(c, 'https://example.org/asset.tif', tmp_path) as r:
                r.read(500)
    assert not list(tmp_path.glob('*/0/identity.json'))


def test_actual_gdal_decoder_reads_bounded_python_ranges(tmp_path):
    path = tmp_path / 'input.tif'
    z = np.arange(256 * 256, dtype='float64').reshape(256, 256)
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        width=256,
        height=256,
        count=1,
        dtype='float64',
        crs='EPSG:32617',
        transform=from_origin(500000, 4500000, 10, 10),
        tiled=True,
        blockxsize=64,
        blockysize=64,
    ) as ds:
        ds.write(z, 1)
    raw = path.read_bytes()
    with (
        client(raw) as c,
        RangeReader(
            c, 'https://example.org/asset.tif', tmp_path / 'cache'
        ) as r,
        rasterio.open('approved-object.tif', opener=r.opener) as ds,
    ):
        a = ds.read(1, window=rasterio.windows.Window(8, 16, 32, 32))
        np.testing.assert_array_equal(a, z[16:48, 8:40])
        assert r.transferred < len(raw) // 2
