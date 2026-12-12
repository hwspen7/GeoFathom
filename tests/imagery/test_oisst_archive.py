"""Independent packed daily-grid oracles; no network is needed."""

from datetime import date, timedelta
from io import BytesIO
import hashlib
import time
import httpx
import numpy as np
import pytest
from imagery import oisst_archive as o


DAY = date(2021, 1, 1)
BOUNDS = [-160.125, -40.125, -159.375, -39.375]


def native(day=DAY, *, value=2100, wrong_time=False):
    import h5py

    buffer = BytesIO()
    with h5py.File(buffer, "w") as f:
        f.attrs.update(
            title="NOAA/NCEI OISST Analysis, Version 2.1 - Final",
            product_version="Version v02r01",
            id="oisst-avhrr-v02r01." + day.strftime("%Y%m%d") + ".nc",
        )
        t = f.create_dataset(
            "time", data=[(day - date(1978, 1, 1)).days + int(wrong_time)]
        )
        t.attrs["units"] = "days since 1978-01-01 12:00:00"
        f.create_dataset("zlev", data=[0.0])
        f.create_dataset("lat", data=np.arange(720) * 0.25 - 89.875).attrs[
            "units"
        ] = "degrees_north"
        f.create_dataset("lon", data=np.arange(1440) * 0.25 + 0.125).attrs[
            "units"
        ] = "degrees_east"
        for name, v, lo, hi in (
            ("sst", value, -300, 4500),
            ("err", 25, 0, 1000),
        ):
            ds = f.create_dataset(
                name,
                shape=(1, 1, 720, 1440),
                dtype="i2",
                fillvalue=v,
                compression="gzip",
            )
            ds.attrs.update(
                units="Celsius",
                scale_factor=0.01,
                add_offset=0.0,
                _FillValue=-999,
                valid_min=lo,
                valid_max=hi,
            )
        f["err"][0, 0, 200, 799] = 0
    return buffer.getvalue()


def test_daily_packing_and_western_longitude_exact_grid():
    grid, frame = o.parse_day(native(), DAY, BOUNDS)
    assert grid == (
        [-160.125, -159.875, -159.625, -159.375],
        [-39.375, -39.625, -39.875, -40.125],
    )
    assert frame.shape == (4, 4)
    assert np.all(frame[np.isfinite(frame)] == 21.0)
    with pytest.raises(ValueError, match="observation date"):
        o.parse_day(native(wrong_time=True), DAY, BOUNDS)


def test_daily_archive_fallback_and_cross_area_reuse(tmp_path):
    raw = native()
    calls = []

    def serve(request):
        calls.append(str(request.url))
        if len(calls) == 1:
            return httpx.Response(404, stream=httpx.ByteStream(b""))
        return httpx.Response(200, stream=httpx.ByteStream(raw))

    with httpx.Client(transport=httpx.MockTransport(serve)) as session:
        _, frame, receipt, errors = o.acquire_daily(
            session, DAY, BOUNDS, tmp_path, time.monotonic() + 60
        )
        assert (
            receipt["cache"] == "stored"
            and receipt["sha256"] == hashlib.sha256(raw).hexdigest()
        )
        assert len(errors) == 1 and len(calls) == 2
        _, other, reused, _ = o.acquire_daily(
            session,
            DAY,
            [10.125, 20.125, 10.875, 20.875],
            tmp_path,
            time.monotonic() + 60,
        )
        assert reused["cache"] == "verified_hit" and len(calls) == 2
        assert frame.shape == other.shape


def test_corrupt_daily_cache_is_never_accepted(tmp_path):
    raw = native()
    calls = []

    def serve(request):
        calls.append(str(request.url))
        return httpx.Response(200, stream=httpx.ByteStream(raw))

    with httpx.Client(transport=httpx.MockTransport(serve)) as session:
        o.acquire_daily(session, DAY, BOUNDS, tmp_path, time.monotonic() + 60)
        (tmp_path / str(DAY) / "day.nc").write_bytes(b"corrupt")
        _, _, receipt, _ = o.acquire_daily(
            session, DAY, BOUNDS, tmp_path, time.monotonic() + 60
        )
        assert receipt["cache"] == "repaired" and len(calls) == 2
        _, _, again, _ = o.acquire_daily(
            session, DAY, BOUNDS, tmp_path, time.monotonic() + 60
        )
        assert again["cache"] == "verified_hit" and len(calls) == 2


def test_missing_actual_day_cannot_be_substituted(tmp_path):
    raw = native()
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, stream=httpx.ByteStream(raw))
        )
    ) as session:
        with pytest.raises(ValueError, match="No verified final OISST day"):
            o.acquire_series(
                [DAY + timedelta(days=i) for i in range(4)],
                BOUNDS,
                root=tmp_path,
                session=session,
            )


def test_archive_respects_origin_cooldown_and_uses_independent_host(tmp_path):
    raw = native()
    requests = []

    def serve(req):
        requests.append(req.url.host)
        if req.url.host == "www.ncei.noaa.gov":
            return httpx.Response(429, headers={"Retry-After": "900"})
        return httpx.Response(200, stream=httpx.ByteStream(raw))

    with httpx.Client(transport=httpx.MockTransport(serve)) as session:
        _, _, receipt, errors = o.acquire_daily(
            session, DAY, BOUNDS, tmp_path, time.monotonic() + 60
        )
    assert requests == ["www.ncei.noaa.gov", "tds.gdex.ucar.edu"]
    assert receipt["url"].startswith(o.UCAR_ORIGIN)
    assert any(x.get("status") == "provider_cooldown" for x in errors)
