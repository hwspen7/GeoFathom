"""Synthetic independent oracles for native RGB assembly and coverage."""

import numpy as np
import pytest
import rasterio
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin
from rasterio.warp import transform_geom
from shapely.geometry import box, mapping
from contextlib import ExitStack
from imagery.research_source_orchestration import assemble_native_rgb, coverage_fraction


def raster(path, x, value, *, resolution=1, mask=None):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=4,
        height=4,
        count=3,
        dtype="uint8",
        crs="EPSG:32616",
        transform=from_origin(x, 4400004, resolution, resolution),
    ) as ds:
        ds.write(np.full((3, 4, 4), value, dtype=np.uint8))
        ds.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
        if mask is not None:
            ds.write_mask(mask)
    return path


def aoi(left=500000, right=500008):
    # Keep away from the outer boundary by a subpixel margin; exact native
    # output is still 8 by 4 and no valid pixel is lost.
    return transform_geom(
        "EPSG:32616",
        "EPSG:4326",
        mapping(box(left + 0.01, 4400000.01, right - 0.01, 4400003.99)),
    )


def test_native_mosaic_exact_grid_and_measured_pixel_values(tmp_path):
    left = raster(tmp_path / "left.tif", 500000, 17)
    right = raster(tmp_path / "right.tif", 500004, 93)
    out = tmp_path / "out.tif"
    with rasterio.open(left) as a, rasterio.open(right) as b:
        receipt = assemble_native_rgb([a, b], aoi(), 1.0, out)
    with rasterio.open(out) as ds:
        assert ds.shape == (4, 8) and ds.crs.to_epsg() == 32616
        assert np.all(ds.read()[:, :, :4] == 17) and np.all(
            ds.read()[:, :, 4:] == 93
        )
        assert np.all(ds.dataset_mask() == 255)
    assert receipt["valid_fraction"] == 1 and receipt["resampling"] == "none"
    assert [
        row["contributing_pixels"] for row in receipt["source_windows"]
    ] == [16, 16]


def test_native_mosaic_rejects_fractional_grid(tmp_path):
    left = raster(tmp_path / "left.tif", 500000, 17)
    right = raster(tmp_path / "right.tif", 500004.5, 93)
    with rasterio.open(left) as a, rasterio.open(right) as b:
        with pytest.raises(ValueError, match="fractional pixel-grid"):
            assemble_native_rgb([a, b], aoi(), 0.95, tmp_path / "out.tif")
    assert not (tmp_path / "out.tif").exists()


def test_native_mosaic_does_not_invent_missing_pixels(tmp_path):
    left = raster(tmp_path / "left.tif", 500000, 17)
    mask = np.full((4, 4), 255, dtype=np.uint8)
    mask[:, 0] = 0
    right = raster(tmp_path / "right.tif", 500004, 93, mask=mask)
    with rasterio.open(left) as a, rasterio.open(right) as b:
        with pytest.raises(ValueError, match="valid coverage"):
            assemble_native_rgb([a, b], aoi(), 0.95, tmp_path / "out.tif")
    assert not (tmp_path / "out.tif").exists()


@pytest.mark.parametrize(
    "lon,lat", [(-122, 47), (-89, 43), (3, 43), (151, -34), (18, -33)]
)
def test_equal_area_coverage_is_location_independent(lon, lat):
    target = mapping(box(lon, lat, lon + 0.02, lat + 0.02))
    half = mapping(box(lon, lat, lon + 0.01, lat + 0.02))
    other = mapping(box(lon + 0.01, lat, lon + 0.02, lat + 0.02))
    assert 0.499 < coverage_fraction(target, [half]) < 0.501
    assert coverage_fraction(target, [half, other]) == pytest.approx(
        1.0, abs=1e-7
    )


def test_native_rgb_cache_revalidates_identity_bytes_and_minimum(
    tmp_path, monkeypatch
):
    import json
    from imagery import store
    from imagery.research_source_orchestration import cached_native_rgb
    from orchestration.reproducibility import canonical_hash

    monkeypatch.setenv("GEOFATHOM_IMAGERY_DIR", str(tmp_path / "library"))
    target = aoi()
    left = raster(tmp_path / "left.tif", 500000, 17)
    right = raster(tmp_path / "right.tif", 500004, 93)
    output = tmp_path / "out.tif"
    with rasterio.open(left) as a, rasterio.open(right) as b:
        details = assemble_native_rgb([a, b], target, 1.0, output)
    current = {
        "id": "mosaic",
        "collection": "naip",
        "area_sha256": canonical_hash(target),
        "manifest_sha256": "a" * 64,
    }
    receipt = {
        **current,
        **details,
        "assembly_schema": "geofathom-native-rgb-1",
        "output_bytes": output.stat().st_size,
        "output_sha256": store.file_sha256(output),
    }
    asset = store.store_upload(
        output, "native.tif", provenance=json.dumps(receipt)
    )
    hit = cached_native_rgb(current, target, 1.0)
    assert (
        hit[0]["id"] == asset["id"]
        and hit[1]["cache"]["status"] == "verified_hit"
    )
    assert (
        cached_native_rgb({**current, "manifest_sha256": "b" * 64}, target, 1.0)
        is None
    )
    file = store.image_file(asset["id"])
    with file.open("r+b") as stream:
        stream.seek(-1, 2)
        byte = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([byte[0] ^ 1]))
    assert cached_native_rgb(current, target, 1.0) is None


def test_range_readers_have_independent_registered_object_names(tmp_path):
    import httpx
    from imagery.fusion_ranges import RangeReader

    def handle(request):
        return httpx.Response(
            206,
            headers={"Content-Range": "bytes 0-0/1", "ETag": '"one"'},
            stream=httpx.ByteStream(b"x"),
        )

    with httpx.Client(transport=httpx.MockTransport(handle)) as session:
        name = "approved-object-" + "a" * 32 + ".tif"
        with RangeReader(
            session,
            "https://example.invalid/tile.tif",
            tmp_path,
            object_name=name,
        ) as reader:
            with reader.opener(name) as view:
                assert view.seek(0) == 0
            with pytest.raises(FileNotFoundError):
                reader.opener("approved-object.tif")


def test_source_availability_keeps_missing_data_and_execution_separate():
    from imagery.research_source_capabilities import availability, capabilities

    report = availability(
        [
            {
                "role": "image",
                "mode": "naip_rgb",
                "status": "no_verified_candidate",
                "candidates": [],
                "alternative_dates": [{"requires_new_date_approval": True}],
            },
            {
                "role": "cloud",
                "mode": "native_lidar",
                "status": "candidates_found",
                "candidates": [{}],
            },
        ]
    )
    assert not report["all_roles_ready"] and not report["execution_authorized"]
    assert report["roles"][0]["state"] == "no_verified_source"
    assert report["roles"][1]["state"] == "catalog_verified"
    assert not capabilities("public_dem", 10)[1]["matches_requested_grid"]
    assert capabilities("public_dem", 10)[1]["requires_new_physical_approval"]


@pytest.mark.parametrize("count", [25, 50, 100])
def test_global_campaign_is_balanced_deterministic_and_not_a_pass_claim(count):
    from tooling.generate_global_research_campaign import generate
    from collections import Counter
    from intelligence.research_plan import TOOLS

    a = generate(count, 4058400659)
    assert a == generate(count, 4058400659)
    assert len(a["cases"]) == count
    assert set(Counter(r["family"] for r in a["cases"]).values()) == {
        count // 5
    }
    assert len({r["place"] for r in a["cases"]}) == count
    assert all(
        set(r["expected_tools"]) <= set(TOOLS) and "passed" not in r
        for r in a["cases"]
    )
    assert all(
        r["source_options"]["aerial_start"] == "2024-01-01"
        for r in a["cases"]
        if r["family"] == "urban"
    )
