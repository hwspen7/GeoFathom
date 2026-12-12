"""Analytic first-clear pixel oracle with exact period provenance."""

from datetime import date
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_geom
from shapely.geometry import box, mapping
from imagery.research_optical_composite import compose

START = date(2023, 6, 1)
END = date(2023, 6, 30)


def fixtures(tmp_path):
    affine = from_origin(500000, 4400040, 10, 10)
    area = transform_geom(
        "EPSG:26917",
        "EPSG:4326",
        mapping(box(500000.1, 4400000.1, 500039.9, 4400039.9)),
    )
    rows = []
    for i in (0, 1):
        path = tmp_path / f"scene{i}.tif"
        day = f"2023-06-0{i+1}"
        mask = np.zeros((4, 4))
        mask[:, i * 2 : (i + 1) * 2] = 1
        arr = np.stack(
            [
                np.where(mask, 0.1 + i * 0.2, np.nan),
                np.where(mask, 0.5 + i * 0.1, np.nan),
                mask,
            ]
        )
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=4,
            height=4,
            count=3,
            dtype="float64",
            crs="EPSG:26917",
            transform=affine,
            nodata=np.nan,
        ) as ds:
            ds.write(arr)
            ds.update_tags(ACQUISITION_DATE=day)
        rows.append(
            {
                "path": path,
                "date": day,
                "item": f"scene{i}",
                "asset_id": str(i),
                "sha256": str(i) * 64,
                "config": {
                    "bands": {"red": 1, "nir": 2},
                    "qa_band": 3,
                    "qa_scheme": "binary",
                    "reflectance_confirmed": True,
                },
            }
        )
    return area, rows


def test_complementary_cloud_masks_keep_complete_single_scene_spectra(tmp_path):
    area, rows = fixtures(tmp_path)
    out = tmp_path / "combined.tif"
    receipt = compose(rows, area, START, END, 0.95, out)
    assert (
        receipt["common_valid_fraction"] == 1
        and receipt["source_scene_index_band"] == 4
    )
    assert [r["contributed_pixels"] for r in receipt["source_scenes"]] == [8, 8]
    with rasterio.open(out) as ds:
        a = ds.read()
        assert np.all(a[3, :, :2] == 1) and np.all(a[3, :, 2:] == 2)
        assert np.allclose(a[0, :, :2], 0.1) and np.allclose(a[1, :, :2], 0.5)
        assert np.allclose(a[0, :, 2:], 0.3) and np.allclose(a[1, :, 2:], 0.6)
        assert "ACQUISITION_DATE" not in ds.tags()


def test_composite_never_waives_threshold_or_approved_dates(tmp_path):
    area, rows = fixtures(tmp_path)
    out = tmp_path / "bad.tif"
    with pytest.raises(ValueError, match="below approved"):
        compose(rows[:1], area, START, END, 0.95, out)
    assert not out.exists()
    with pytest.raises(ValueError, match="outside approved"):
        compose(rows, area, START, START, 0.95, out)
    assert not out.exists()


def test_composite_frozen_semantics_and_comparison_gate(tmp_path):
    from imagery.research_optical_composite import frozen_temporal_semantics, verify_pair_semantics

    area, rows = fixtures(tmp_path)
    out = tmp_path / "period.tif"
    compose(rows, area, START, END, 0.95, out)
    with pytest.raises(ValueError, match="Explicitly confirm"):
        frozen_temporal_semantics(out, False)
    info = frozen_temporal_semantics(out, True)
    assert (
        info["kind"] == "period_composite"
        and info["source_scene_index_band"] == 4
    )
    assert len(info["source_scenes"]) == 2
    with pytest.raises(ValueError, match="disjoint"):
        verify_pair_semantics(info, info)
    with pytest.raises(ValueError, match="single-date"):
        verify_pair_semantics(
            info,
            {
                "kind": "single_acquisition",
                "start": "2025-06-01",
                "end": "2025-06-01",
            },
        )
    verify_pair_semantics(
        info, {**info, "start": "2025-06-01", "end": "2025-06-30"}
    )
