from types import SimpleNamespace
import numpy as np
import rasterio
from rasterio.transform import from_origin
from imagery.store import file_sha256
from geospatial_vision.building_study_cache import read_sealed
from tooling import building_final as f


def test_final_default_preserves_historical_recipe_and_exports(
    tmp_path, monkeypatch
):
    source = tmp_path / "source.tif"
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=64,
        height=64,
        count=3,
        dtype="uint8",
        crs="EPSG:32617",
        transform=from_origin(500000, 4400000, 1, 1),
    ) as dst:
        dst.write(np.full((3, 64, 64), 100, np.uint8))
    v = np.ones((64, 64), bool)
    pix = np.zeros(v.shape, np.int32)
    pix[5:20, 5:20] = 1
    sam = pix.copy()
    sam[30:45, 30:45] = 2
    fast = sam.copy()
    prob = np.where(fast > 0, 0.95, 0.05).astype(np.float32)
    data = {"unibuild": fast, "pix2poly": pix, "sampolybuild": sam}

    def legacy(a, name):
        return (
            {"sha256": name},
            data[name],
            v,
            prob if name == "unibuild" else None,
        )

    monkeypatch.setattr(f, "legacy", legacy)

    def forbidden(*a, **k):
        raise AssertionError("Optional SAM3 must not run by default")

    monkeypatch.setattr(f, "sam3_pool", forbidden)
    a = SimpleNamespace(
        source=source,
        work=tmp_path / "work",
        output=tmp_path / "result",
        sam3=False,
        learned=None,
    )
    report = f.run(a)
    assert report == read_sealed(a.output / "manifest.json")
    assert (
        report["default_recipe"]["primary"] == "sampolybuild"
        and report["qualified"] is False
    )
    assert set(report["alternatives"]) == {"corroborated"}
    with rasterio.open(a.output / "instances.tif") as ds:
        assert np.array_equal(ds.read(1) > 0, sam > 0)
    assert all(
        file_sha256(a.output / p) == sha
        for p, sha in report["artifacts"].items()
    )


def test_optional_additions_do_not_modify_consensus():
    v = np.ones((64, 64), bool)
    base = np.zeros(v.shape, np.int32)
    base[4:16, 4:16] = 1
    other = np.zeros_like(base)
    other[8:20, 8:20] = 1
    other[30:40, 30:40] = 2
    p = np.ones(v.shape, np.float32)
    out, trace = f.addition(base, other, v, p)
    assert (out[base > 0] == 1).all() and out.max() == 2
    assert not out[17:20, 17:20].any()
    assert trace["added"] == 1
