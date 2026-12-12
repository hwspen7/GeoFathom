import numpy as np
import pytest
import rasterio
from imagery.fusion_target import create


def test_bounded_metric_target_from_wgs84_envelope(tmp_path):
    out = tmp_path / 'target.tif'
    receipt = create([-83.05, 39.98, -83.02, 40.01], 10, out)
    with rasterio.open(out) as ds:
        assert (
            ds.crs.to_epsg() == 32617
            and ds.count == 1
            and ds.units[0] == 'binary'
        )
        assert ds.width * ds.height < 1_000_000 and np.all(ds.read(1) == 1)
        assert ds.transform.a == 10 and ds.transform.e == -10
    assert receipt['epsg'] == 32617
    before = out.read_bytes()
    with pytest.raises(FileExistsError):
        create([-83.05, 39.98, -83.02, 40.01], 10, out)
    assert out.read_bytes() == before


@pytest.mark.parametrize(
    'bbox,res',
    [
        ([-83, 39, -80, 42], 2),
        ([-180, -90, 180, 90], 10),
        ([-83, 39, -82.9, 39.1], float('nan')),
        ([-83, 39, -82.9, 39.1], 0),
    ],
)
def test_invalid_or_unbounded_target_fails_before_creation(tmp_path, bbox, res):
    out = tmp_path / 'target.tif'
    with pytest.raises(ValueError):
        create(bbox, res, out)
    assert not out.exists()
