import numpy as np
import rasterio
from rasterio.transform import from_origin, Affine
from rasterio.features import rasterize
from shapely.geometry import Polygon
from geospatial_vision.building_urban_outline import orthogonal_outline
from geospatial_vision.building_urban_mosaic import fuse_mosaic


def test_orthogonal_guard_preserves_rotated_irregular_and_holes():
    for poly in (
        Polygon(
            [(2, 2), (20, 2), (20, 20), (2, 20)],
            holes=[[(8, 8), (13, 8), (13, 13), (8, 13)]],
        ),
        Polygon([(2, 2), (20, 3), (17, 12), (24, 18), (10, 22), (3, 10)]),
    ):
        t = Affine.identity()
        out, d = orthogonal_outline(poly, t)
        assert out.is_valid and len(out.interiors) == len(poly.interiors)
        assert np.array_equal(
            rasterize([(poly, 1)], out_shape=(32, 32)),
            rasterize([(out, 1)], out_shape=(32, 32)),
        )
        assert out.difference(poly).area < 1e-8


def test_urban_mosaic_preserves_large_building_across_tiles(tmp_path):
    shape = (256, 256)
    a = np.zeros(shape, np.int32)
    a[40:210, 45:210] = 1
    a[105:150, 105:150] = 0
    a[12:28, 12:28] = 2
    prob = np.where(a > 0, 0.95, 0.02).astype(np.float32)
    profile = dict(
        driver="GTiff",
        height=256,
        width=256,
        count=1,
        crs="EPSG:32617",
        transform=from_origin(500000, 4500000, 0.5, 0.5),
        nodata=-1,
    )
    files = []
    for name, data in (("p", prob), ("a", a), ("b", a)):
        path = tmp_path / (name + ".tif")
        files.append(path)
        with rasterio.open(path, "w", **profile, dtype=str(data.dtype)) as ds:
            ds.write(data, 1)
    out = np.zeros(shape, np.int32)

    def write(y, ids, valid):
        out[y : y + len(ids)] = ids

    d = fuse_mosaic(*files, (0.5, 0.5), write, tmp_path, size=128, stride=96)
    assert np.array_equal(out > 0, a > 0)
    assert len(np.unique(out[a == 1])) == 1
    assert d["instances"] == 2
