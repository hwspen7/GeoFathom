import copy
from hashlib import sha256
from io import BytesIO
import json
import httpx
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from imagery import research_acquisition as a

ITEM = "S2A_17TKE_20250623_0_L2A"
URL = (
    "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/17/T/KE/2025/6/"
    + ITEM
    + "/B04.tif"
)


def scene():
    return {
        "type": "Feature",
        "collection": "sentinel-2-l2a",
        "id": ITEM,
        "properties": {"datetime": "2025-06-23T15:00:00Z"},
        "assets": {
            "red": {
                "href": URL,
                "raster:bands": [{"scale": 0.0001, "offset": -0.1}],
            }
        },
    }


def tif(tmp_path, res=10):
    p = tmp_path / "fixture.tif"
    with rasterio.open(
        p,
        "w",
        driver="GTiff",
        width=8,
        height=8,
        count=1,
        dtype="uint16",
        crs="EPSG:32617",
        transform=from_origin(500000, 4500000, res, res),
    ) as ds:
        ds.write(np.full((8, 8), 2000, np.uint16), 1)
    return p.read_bytes()


def response(data, **kwargs):
    return httpx.Response(200, stream=httpx.ByteStream(data), **kwargs)


def transport(doc, raw):
    def handler(request):
        assert request.headers["accept-encoding"] == "identity"
        if str(request.url) == a.item_url(ITEM):
            return response(json.dumps(doc).encode())
        assert str(request.url) == URL
        return response(raw)

    return httpx.Client(
        transport=httpx.MockTransport(handler), follow_redirects=False
    )


def test_acquisition_real_tiff_bytes_and_manifest(tmp_path):
    raw = tif(tmp_path)
    out = tmp_path / "new.tif"
    with transport(scene(), raw) as client:
        approved = a.resolve(client, ITEM, "red")
        result = a.download(client, approved, out)
    assert (
        out.read_bytes() == raw
        and result["source_sha256"] == sha256(raw).hexdigest()
    )
    assert result["catalog_calibration"] == {"scale": 0.0001, "offset": -0.1}
    assert (
        result["native_grid"]["shape"] == [8, 8]
        and result["research_approval"] is False
    )


@pytest.mark.parametrize(
    "bad",
    [
        "http://",
        "https://localhost/",
        "https://user@",
        "https://sentinel-cogs.s3.us-west-2.amazonaws.com.evil/",
        URL + "?x=1",
        URL + "#x",
        URL.replace("B04", "B08"),
        URL.replace(ITEM, "other"),
        URL.replace("/17/", "/../"),
        URL.replace("https://", "https:\n//"),
        URL.replace(".com/", ".com:443/"),
    ],
)
def test_acquisition_rejects_unapproved_asset_url(bad):
    doc = scene()
    doc["assets"]["red"]["href"] = bad
    with pytest.raises(ValueError):
        a.manifest(ITEM, "red", doc)


@pytest.mark.parametrize(
    "item",
    [
        "../x",
        "S2A_17TKE_20250623_0_L2A/x",
        "https://example.org",
        "S2A_17TKE_20250623_0_L2A?x",
        "",
        None,
    ],
)
def test_acquisition_rejects_invalid_item(item):
    with pytest.raises(ValueError):
        a.item_url(item)


@pytest.mark.parametrize("change", ["id", "collection", "date", "asset"])
def test_acquisition_rejects_bad_metadata(change):
    doc = scene()
    if change == "id":
        doc["id"] = "other"
    elif change == "collection":
        doc["collection"] = "sentinel-1-grd"
    elif change == "date":
        doc["properties"]["datetime"] = "2025-06-23"
    else:
        doc["assets"] = {}
    with pytest.raises(ValueError):
        a.manifest(ITEM, "red", doc)


@pytest.mark.parametrize(
    "change",
    [
        "redirect",
        "partial",
        "oversize",
        "encoded",
        "empty",
        "short",
        "actual_oversize",
    ],
)
def test_acquisition_stream_fails_closed(change):
    def handler(_):
        if change == "redirect":
            return httpx.Response(302, headers={"location": "http://localhost"})
        if change == "partial":
            return httpx.Response(206, stream=httpx.ByteStream(b"123"))
        if change == "oversize":
            return response(b"1", headers={"content-length": "101"})
        if change == "encoded":
            return response(b"1", headers={"content-encoding": "gzip"})
        if change == "empty":
            return response(b"")
        if change == "short":
            return response(b"1", headers={"content-length": "2"})
        return response(b"1" * 101)

    with httpx.Client(
        transport=httpx.MockTransport(handler), follow_redirects=False
    ) as client:
        with pytest.raises(ValueError):
            a._stream(client, URL, 100, BytesIO())


def test_acquisition_rejects_manifest_drift_without_output(tmp_path):
    approved = a.manifest(ITEM, "red", scene())
    doc = scene()
    doc["properties"]["datetime"] = "2025-06-24T15:00:00Z"
    out = tmp_path / "out.tif"
    with transport(doc, b"bad") as client:
        with pytest.raises(ValueError, match="changed"):
            a.download(client, approved, out)
    assert not out.exists()


@pytest.mark.parametrize("wrong_resolution", [False, True])
def test_acquisition_invalid_file_cleanup(tmp_path, wrong_resolution):
    out = tmp_path / "out.tif"
    raw = tif(tmp_path, 20) if wrong_resolution else b"not a tiff"
    with transport(scene(), raw) as client:
        with pytest.raises(ValueError):
            a.download(client, a.manifest(ITEM, "red", scene()), out)
    assert not out.exists()


def test_collection_one_identity_and_strict_host():
    item = "S2B_T50RPN_20251029T025839_L2A"
    url = (
        "https://e84-earth-search-sentinel-data.s3.us-west-2.amazonaws.com/sentinel-2-c1-l2a/50/R/PN/2025/10/"
        + item
        + "/B04.tif"
    )
    d = scene()
    d.update(id=item, collection="sentinel-2-c1-l2a")
    d["assets"]["red"]["href"] = url
    assert a.item_url(item).endswith("/sentinel-2-c1-l2a/items/" + item)
    assert a.manifest(item, "red", d)["collection"] == "sentinel-2-c1-l2a"
    d["assets"]["red"]["href"] = url.replace(
        "s3.us-west-2.amazonaws.com", "example.com"
    )
    with pytest.raises(ValueError):
        a.manifest(item, "red", d)


def test_legacy_conflicting_applied_offset_rejected():
    d = scene()
    d["properties"]["earthsearch:boa_offset_applied"] = True
    with pytest.raises(ValueError, match="offset conflicts"):
        a.manifest(ITEM, "red", d)
