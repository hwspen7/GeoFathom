"""Windowed UTC multimodal cube and conditional physical uncertainty propagation.

Nearest native pixel sampling preserves supplied pointwise standard deviations.
The caller supplies calibration evidence and temporal error correlation. No unit
conversion, datum transformation, cloud imputation or learned physical model is
silently inferred.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import UUID

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pyproj import CRS
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling

from .remote_windowed import digest, windows
from .research_assembly import _open_grid, _qa
from .trusted_sources import instant
from .fusion_errors import BiasModel


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)


class RasterRef(Strict):
    path: str | None = Field(default=None, min_length=1, max_length=4096)
    image_id: UUID | None = None
    sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    band: int = Field(default=1, ge=1, le=1024, strict=True)

    @model_validator(mode='after')
    def location(self):
        if (self.path is None) == (self.image_id is None):
            raise ValueError(
                'Declare exactly one local path or managed image ID.'
            )
        return self


class Quality(RasterRef):
    scheme: Literal['binary', 'sentinel_clear'] = 'binary'


class Channel(Strict):
    source: RasterRef
    sd: float | RasterRef = Field(
        description='Standard uncertainty in the calibrated physical unit.'
    )
    quantity: Literal['reflectance', 'gamma0', 'dtm', 'dsm', 'estimate']
    unit: str = Field(min_length=1, max_length=80)
    sensor: str = Field(min_length=1, max_length=100)
    evidence: str = Field(min_length=20, max_length=2000)
    scale: float = Field(default=1, gt=0, le=1e6)
    offset: float = Field(default=0, ge=-1e6, le=1e6)
    datetime: str | None = None
    valid_from: str | None = None
    valid_until: str | None = None
    datum: str | None = Field(default=None, min_length=1, max_length=160)
    relative_orbit: int | None = Field(default=None, ge=1, le=175, strict=True)
    orbit_state: Literal['ascending', 'descending'] | None = None
    measurand: str | None = Field(default=None, min_length=1, max_length=100)
    quality: Quality | None = None
    bias_model: BiasModel | None = None
    shared_errors: dict[str, float | RasterRef] = Field(
        default_factory=dict,
        max_length=8,
        description="Signed physical-unit loadings of named persistent errors, excluded from sd.",
    )

    @model_validator(mode='after')
    def physical(self):
        if any(
            not k.strip()
            or len(k) > 120
            or (isinstance(v, float) and abs(v) > 1e6)
            for k, v in self.shared_errors.items()
        ):
            raise ValueError("Invalid shared-error group or signed loading.")
        if self.bias_model and (
            self.bias_model.model.get("unit") != self.unit
            or self.bias_model.model.get("datum") != self.datum
        ):
            raise ValueError(
                "Fitted bias model units or datum conflict with channel."
            )
        if (
            len(self.evidence.strip()) < 20
            or not self.sensor.strip()
            or (self.datum is not None and not self.datum.strip())
        ):
            raise ValueError(
                'Physical calibration evidence and meaningful sensor/datum names required.'
            )
        if self.quality and (
            self.source.path,
            self.source.image_id,
            self.source.band,
        ) == (self.quality.path, self.quality.image_id, self.quality.band):
            raise ValueError('Science and QA cannot alias the same band.')
        if isinstance(self.sd, float) and not 0 < self.sd <= 1e6:
            raise ValueError(
                'Standard uncertainty must be positive and finite.'
            )
        expected = {
            'reflectance': 'reflectance',
            'gamma0': 'linear_power',
            'dtm': 'm',
            'dsm': 'm',
        }
        if self.quantity in expected and self.unit != expected[self.quantity]:
            raise ValueError('Physical quantity and unit conflict.')
        if self.quantity in ('dtm', 'dsm') and not self.datum:
            raise ValueError('Elevation requires an explicit vertical datum.')
        if self.quantity == 'gamma0' and (
            self.relative_orbit is None or self.orbit_state is None
        ):
            raise ValueError(
                'RTC comparison requires relative orbit and pass direction.'
            )
        if self.quantity == 'estimate' and not self.measurand:
            raise ValueError('GLS requires a named common physical measurand.')
        if self.datetime is not None:
            instant(self.datetime)
            if self.valid_from is not None or self.valid_until is not None:
                raise ValueError(
                    'Observation time and static validity interval are exclusive.'
                )
        elif (
            self.quantity not in ('dtm', 'dsm')
            or self.valid_from is None
            or self.valid_until is None
            or instant(self.valid_from) > instant(self.valid_until)
        ):
            raise ValueError(
                'Only elevation may use an explicit static validity interval.'
            )
        return self


class Epoch(Strict):
    id: str = Field(pattern=r'^[A-Za-z0-9_.-]{1,100}$')
    datetime: str
    channels: dict[
        Literal['red', 'nir', 'vv', 'vh', 'dtm', 'dsm', 'first', 'second'],
        Channel,
    ] = Field(min_length=2, max_length=8)


PRODUCTS = {
    'ndvi': ('red', 'nir', 'reflectance', 'reflectance', 'unitless'),
    'radar_db_ratio': ('vv', 'vh', 'gamma0', 'gamma0', 'dB'),
    'canopy_height': ('dtm', 'dsm', 'dtm', 'dsm', 'm'),
    'gls': ('first', 'second', 'estimate', 'estimate', None),
}


class CubeConfig(Strict):
    target: RasterRef
    epochs: list[Epoch] = Field(min_length=3, max_length=64)
    products: list[
        Literal['ndvi', 'radar_db_ratio', 'canopy_height', 'gls']
    ] = Field(min_length=1, max_length=4)
    pair_correlation: dict[str, float] = Field(
        default_factory=dict, max_length=4
    )
    temporal_correlation: list[list[float]] = Field(min_length=3, max_length=64)
    temporal_error_evidence: str = Field(min_length=20, max_length=2000)
    support_mode: Literal['joint', 'per_product'] = 'joint'
    max_time_offset_hours: float = Field(default=24, ge=0, le=168)
    minimum_observations: int = Field(default=3, ge=3, le=64, strict=True)
    tile: int = Field(default=128, ge=32, le=512, strict=True)
    workers: int = Field(default=1, ge=1, le=8, strict=True)
    memory_mb: int = Field(default=256, ge=32, le=2048, strict=True)
    disk_budget_mb: int = Field(default=2048, ge=64, le=65536, strict=True)

    @model_validator(mode='after')
    def semantics(self):
        if len(self.temporal_error_evidence.strip()) < 20:
            raise ValueError('Document the temporal error covariance.')
        times = [instant(e.datetime) for e in self.epochs]
        if any(b <= a for a, b in zip(times, times[1:])) or len(
            {e.id for e in self.epochs}
        ) != len(times):
            raise ValueError(
                'Unique epochs with increasing UTC times required.'
            )
        if len(set(self.products)) != len(
            self.products
        ) or self.minimum_observations > len(times):
            raise ValueError(
                'Invalid product list or temporal support threshold.'
            )
        if set(self.pair_correlation) != set(self.products) or any(
            abs(r) >= 1 for r in self.pair_correlation.values()
        ):
            raise ValueError(
                'Supply a nonsingular pair error correlation for every product.'
            )
        groups = {
            g
            for e in self.epochs
            for c in e.channels.values()
            for g in [
                *c.shared_errors,
                *(c.bias_model.groups if c.bias_model else []),
            ]
        }
        if len(groups) > 8:
            raise ValueError('Use at most eight shared error groups per cube.')
        n = len(times)
        r = np.asarray(self.temporal_correlation, float)
        if (
            r.shape != (n, n)
            or not np.isfinite(r).all()
            or not np.allclose(r, r.T, atol=1e-12, rtol=0)
            or not np.allclose(np.diag(r), 1, atol=1e-12, rtol=0)
            or np.linalg.eigvalsh(r).min() < 1e-6
        ):
            raise ValueError(
                'Temporal error correlation must be a symmetric positive definite unit-diagonal matrix.'
            )
        for product in self.products:
            a, b, qa, qb, _ = PRODUCTS[product]
            reference = None
            for epoch, time in zip(self.epochs, times):
                if a not in epoch.channels or b not in epoch.channels:
                    raise ValueError('Missing physical channels for ' + product)
                ca, cb = epoch.channels[a], epoch.channels[b]
                if (ca.source.path, ca.source.image_id, ca.source.band) == (
                    cb.source.path,
                    cb.source.image_id,
                    cb.source.band,
                ):
                    raise ValueError(
                        'Different physical channels cannot alias the same source band.'
                    )
                if (ca.quantity, cb.quantity) != (qa, qb):
                    raise ValueError(
                        'Channel roles conflict with product quantities.'
                    )
                for c in (ca, cb):
                    if c.datetime is not None:
                        if (
                            abs((instant(c.datetime) - time).total_seconds())
                            > self.max_time_offset_hours * 3600
                        ):
                            raise ValueError(
                                'Observation exceeds approved temporal pairing tolerance.'
                            )
                    elif (
                        not instant(c.valid_from)
                        <= time
                        <= instant(c.valid_until)
                    ):
                        raise ValueError(
                            'Epoch lies outside static elevation validity interval.'
                        )
                if product == 'canopy_height' and ca.datum != cb.datum:
                    raise ValueError(
                        'Canopy subtraction requires the same vertical datum.'
                    )
                if product == 'ndvi' and (
                    ca.sensor != cb.sensor or ca.datetime != cb.datetime
                ):
                    raise ValueError(
                        'NDVI requires simultaneous red and NIR from the same sensor.'
                    )
                if product == 'radar_db_ratio':
                    pair = [
                        (c.relative_orbit, c.orbit_state, c.sensor)
                        for c in (ca, cb)
                    ]
                    if (
                        pair[0] != pair[1]
                        or ca.datetime != cb.datetime
                        or (reference is not None and pair[0] != reference)
                    ):
                        raise ValueError(
                            'Radar temporal comparison requires a common sensor, relative orbit and pass.'
                        )
                    reference = pair[0]
                if product == 'gls' and (
                    ca.unit != cb.unit
                    or ca.measurand != cb.measurand
                    or ca.datum != cb.datum
                ):
                    raise ValueError(
                        'GLS inputs require common physical quantity, unit and datum.'
                    )
            # Reject cross-date changes of spectral response, height datum or GLS quantity.
            for name in (a, b):
                signatures = {
                    (
                        e.channels[name].sensor,
                        e.channels[name].unit,
                        e.channels[name].datum,
                        e.channels[name].measurand,
                    )
                    for e in self.epochs
                }
                if len(signatures) != 1:
                    raise ValueError(
                        'Temporal channels require consistent calibrated semantics across dates.'
                    )
        for product in self.products:
            observed = product_datetimes(self, product)
            if any(b <= a for a, b in zip(observed, observed[1:])):
                raise ValueError(
                    'Product observation timestamps must increase independently of paired epoch labels.'
                )
        return self


def product_datetimes(config, product):
    result = []
    roles = PRODUCTS[product][:2]
    for epoch in config.epochs:
        dynamic = [
            instant(epoch.channels[r].datetime)
            for r in roles
            if epoch.channels[r].datetime is not None
        ]
        # Simultaneous spectral/polarimetric pairs retain their exact instant.
        # A mixed-date derived estimate is labeled by its mean dynamic time;
        # static surveys contribute validity, not a fabricated acquisition time.
        origin = dynamic[0] if dynamic else instant(epoch.datetime)
        result.append(
            origin
            + timedelta(
                seconds=sum((t - origin).total_seconds() for t in dynamic)
                / len(dynamic)
            )
            if dynamic
            else origin
        )
    return result


def refs(config):
    yield config.target
    for e in config.epochs:
        for c in e.channels.values():
            yield c.source
            if isinstance(c.sd, RasterRef):
                yield c.sd
            if c.quality:
                yield c.quality
            for factor in c.shared_errors.values():
                if isinstance(factor, RasterRef):
                    yield factor


def propagate(a, b, sa, sb, kind, rho):
    """First-order Jacobian propagation, retaining covariance and NoData."""
    valid = (
        np.isfinite(a)
        & np.isfinite(b)
        & np.isfinite(sa)
        & np.isfinite(sb)
        & (sa > 0)
        & (sb > 0)
    )
    value = np.full(a.shape, np.nan)
    da = np.zeros(a.shape)
    db = np.zeros(a.shape)
    if kind == 'ndvi':
        valid &= (a >= 0) & (a <= 1) & (b >= 0) & (b <= 1) & (a + b > 1e-10)
        d = np.where(valid, a + b, 1.0)
        value[valid] = ((b - a) / d)[valid]
        da = -2 * b / d**2
        db = 2 * a / d**2
    elif kind == 'radar_db_ratio':
        valid &= (a > 0) & (b > 0)
        av, bv = np.where(valid, a, 1.0), np.where(valid, b, 1.0)
        value[valid] = (10 / np.log(10) * (np.log(bv) - np.log(av)))[valid]
        da, db = -10 / np.log(10) / av, 10 / np.log(10) / bv
    elif kind == 'canopy_height':
        value[valid] = (b - a)[valid]
        da[:], db[:] = -1, 1
    else:
        from .remote_fusion import fusion

        v = dict(first=a, second=b, first_sd=sa, second_sd=sb)
        return (
            fusion(v, {'correlation': rho}, 'fusion_gls')[0],
            fusion(v, {'correlation': rho}, 'fusion_gls_sd')[0],
        )
    # Stable covariance expression: (x+rho*y)^2+(1-rho^2)*y^2.
    x, y = da * sa, db * sb
    sd = np.hypot(x + rho * y, np.sqrt(1 - rho * rho) * y)
    sd[~valid] = np.nan
    return value, sd


def temporal_gls(values, sd, times, correlation, minimum):
    """GLS slope and conditional known-error SE, grouped by missingness pattern."""
    n, h, w = values.shape
    flat, sig = values.reshape(n, -1), sd.reshape(n, -1)
    valid = np.isfinite(flat) & np.isfinite(sig) & (sig > 0)
    patterns, ids = np.unique(
        np.packbits(valid.T, axis=1), axis=0, return_inverse=True
    )
    if sum(int(np.unpackbits(p)[:n].sum()) ** 3 for p in patterns) > 50_000_000:
        raise ValueError(
            'Temporal covariance solve exceeds per-tile work budget.'
        )
    if len(patterns) > 4096:
        raise ValueError(
            'Too many temporal missingness patterns per tile; choose a smaller tile.'
        )
    output = np.full((3, h * w), np.nan)
    output[2] = valid.sum(axis=0)
    t = np.asarray(times, float)
    for j, pattern in enumerate(patterns):
        ok = np.unpackbits(pattern)[:n].astype(bool)
        if ok.sum() < minimum:
            continue
        # Normalize to actual observations, not dates missing at this pixel.
        local_t = t[ok] - t[ok][0]
        span = local_t[-1]
        local_t = local_t / span
        positions = np.flatnonzero(ids == j)
        r = correlation[np.ix_(ok, ok)]
        ri = np.linalg.inv(r)
        s = sig[np.ix_(ok, positions)]
        y = flat[np.ix_(ok, positions)]
        # Centering measurements prevents large physical baselines corrupting slope.
        y = y - y[:1]
        x0, x1, z = 1 / s, local_t[:, None] / s, y / s
        a00 = np.einsum('ip,ij,jp->p', x0, ri, x0)
        a01 = np.einsum('ip,ij,jp->p', x0, ri, x1)
        a11 = np.einsum('ip,ij,jp->p', x1, ri, x1)
        b0 = np.einsum('ip,ij,jp->p', x0, ri, z)
        b1 = np.einsum('ip,ij,jp->p', x1, ri, z)
        determinant = a00 * a11 - a01 * a01
        good = determinant > 1e-12 * a00 * a11
        pos = positions[good]
        output[0, pos] = (
            (a00 * b1 - a01 * b0)[good] / determinant[good]
        ) / span
        output[1, pos] = np.sqrt(a00[good] / determinant[good]) / span
    return output.reshape(3, h, w)


def build(config, output, progress=None, check=lambda: None):
    config = CubeConfig.model_validate(config)
    entries = list(refs(config))
    if any(r.path is None for r in entries):
        raise ValueError(
            'Resolve managed IDs before invoking the local engine.'
        )
    expected = {}
    for ref in entries:
        p = str(Path(ref.path).resolve())
        if p in expected and expected[p] != ref.sha256:
            raise ValueError('Conflicting input hash approvals.')
        expected[p] = ref.sha256
    out = Path(output).resolve()
    if out.exists() or str(out) in expected or not out.parent.is_dir():
        raise ValueError('Choose a new output outside the inputs.')
    for p, h in expected.items():
        check()
        if digest(p) != h:
            raise ValueError('Input bytes differ from approved SHA-256.')
    n, products = len(config.epochs), config.products
    error_groups = sorted(
        {
            g
            for e in config.epochs
            for c in e.channels.values()
            for g in [
                *c.shared_errors,
                *(c.bias_model.groups if c.bias_model else []),
            ]
        }
    )
    dates = [instant(e.datetime) for e in config.epochs]
    times = [(d - dates[0]).total_seconds() / 86400 for d in dates]
    product_dates = {p: product_datetimes(config, p) for p in products}
    product_times = {
        p: [
            (d - product_dates[p][0]).total_seconds() / 86400
            for d in product_dates[p]
        ]
        for p in products
    }
    # Conservative live-array budget includes queued tiles, kernel temporaries,
    # all temporal stacks and output buffers; GDAL cache is bounded separately.
    workspace = (
        config.tile**2
        * 8
        * (n * len(products) * (20 + 4 * len(error_groups)) + 64)
    )
    capacity = config.workers * 2
    if workspace * capacity > config.memory_mb * 1024**2:
        raise ValueError(
            'Tile, date and worker combination exceeds memory budget.'
        )
    with (
        TemporaryDirectory(
            prefix='.fusion-' + out.stem + '-', dir=out.parent
        ) as folder,
        ExitStack() as stack,
    ):
        stack.enter_context(
            rasterio.Env(GDAL_CACHEMAX=16 * 1024**2, GDAL_NUM_THREADS='1')
        )
        opened = {}

        def open_ref(ref):
            key = str(Path(ref.path).resolve())
            if key not in opened:
                ds = stack.enter_context(rasterio.open(key))
                # Native RTC scenes can be wider than optical tiles. Reads
                # remain target-windowed; no native-size array is allocated.
                if (
                    ds.driver != 'GTiff'
                    or not ds.crs
                    or CRS.from_user_input(ds.crs).is_compound
                    or ds.gcps[0]
                    or ds.rpcs
                    or len(ds.files) != 1
                    or ds.width * ds.height > 1_000_000_000
                    or min(ds.width, ds.height) < 1
                    or ds.transform.a <= 0
                    or ds.transform.e >= 0
                    or ds.transform.b
                    or ds.transform.d
                    or not np.isfinite(ds.transform).all()
                ):
                    raise ValueError('Unsupported native science source grid.')
                opened[key] = ds
            ds = opened[key]
            if ref.band > ds.count:
                raise ValueError('Band index exceeds source band count.')
            return ds

        target = open_ref(config.target)
        _open_grid(target, True)
        cells = target.width * target.height
        band_count = len(products) * (2 * n + 3) + n
        estimate = cells * 8 * band_count
        if (
            cells > 150_000_000
            or estimate > config.disk_budget_mb * 1024**2
            or estimate + 64 * 1024**2 > shutil.disk_usage(out.parent).free
        ):
            raise ValueError(
                'Cube exceeds declared disk or target cell budget.'
            )
        views, warped = {}, {}
        used = {name for p in products for name in PRODUCTS[p][:2]}
        for i, e in enumerate(config.epochs):
            for name in used:
                c = e.channels[name]
                src = open_ref(c.source)
                # Native metadata must agree with explicit calibration or be neutral.
                metadata = (
                    src.scales[c.source.band - 1],
                    src.offsets[c.source.band - 1],
                )
                if metadata != (1.0, 0.0) and not np.allclose(
                    metadata, (c.scale, c.offset), rtol=1e-10, atol=1e-12
                ):
                    raise ValueError(
                        'Explicit calibration conflicts with raster metadata.'
                    )
                tag = src.units[c.source.band - 1]
                if tag and tag not in (
                    c.unit,
                    '1' if c.unit == 'reflectance' else c.unit,
                ):
                    raise ValueError(
                        'Raster unit conflicts with channel physical quantity.'
                    )

                def view(ref, native=False):
                    ds = open_ref(ref)
                    if (
                        native
                        and not isinstance(ref, Quality)
                        and (
                            ds.crs != src.crs
                            or ds.transform != src.transform
                            or ds.shape != src.shape
                        )
                    ):
                        raise ValueError(
                            'Uncertainty and QA must match their native science grid.'
                        )
                    if (
                        native
                        and not isinstance(ref, Quality)
                        and ds.units[ref.band - 1]
                        and ds.units[ref.band - 1] != c.unit
                    ):
                        raise ValueError(
                            'Uncertainty unit differs from calibrated science quantity.'
                        )
                    if native and (
                        ds.scales[ref.band - 1] != 1
                        or ds.offsets[ref.band - 1] != 0
                    ):
                        raise ValueError(
                            'Uncertainty and QA must be unscaled physical bands.'
                        )
                    if isinstance(ref, Quality) and (
                        ds.crs != src.crs
                        or ds.transform != src.transform
                        or ds.shape != src.shape
                    ):
                        key = ('native-qa', id(ds), id(src))
                        if key not in warped:
                            warped[key] = stack.enter_context(
                                WarpedVRT(
                                    ds,
                                    crs=src.crs,
                                    transform=src.transform,
                                    width=src.width,
                                    height=src.height,
                                    resampling=Resampling.nearest,
                                    dtype='float64',
                                    nodata=np.nan,
                                    warp_mem_limit=8,
                                )
                            )
                        ds = warped[key]
                    if (
                        ds.crs == target.crs
                        and ds.transform == target.transform
                        and ds.shape == target.shape
                    ):
                        return ds
                    # All bands in a native multiband dataset share one view.
                    # Creating a separate multi-band warp per physical role
                    # multiplies native GDAL caches without adding information.
                    key = ('target', id(ds))
                    if key not in warped:
                        warped[key] = stack.enter_context(
                            WarpedVRT(
                                ds,
                                crs=target.crs,
                                transform=target.transform,
                                width=target.width,
                                height=target.height,
                                resampling=Resampling.nearest,
                                dtype='float64',
                                nodata=np.nan,
                                warp_mem_limit=8,
                            )
                        )
                    return warped[key]

                views[i, name] = (
                    view(c.source),
                    view(c.sd, True) if isinstance(c.sd, RasterRef) else c.sd,
                    view(c.quality, True) if c.quality else None,
                    {
                        g: view(v, True) if isinstance(v, RasterRef) else v
                        for g, v in c.shared_errors.items()
                    },
                )
        layout = []
        for product in products:
            unit = (
                PRODUCTS[product][4] or config.epochs[0].channels['first'].unit
            )
            for i, e in enumerate(config.epochs):
                for statistic in ('value', 'sd'):
                    layout.append(
                        dict(
                            product=product,
                            epoch=e.id,
                            datetime=e.datetime,
                            measurement_datetime=product_dates[product][
                                i
                            ].isoformat(),
                            statistic=statistic,
                            unit=unit,
                        )
                    )
            for statistic in ('slope', 'slope_sd', 'valid_count'):
                layout.append(
                    dict(
                        product=product,
                        statistic=statistic,
                        unit='count'
                        if statistic == 'valid_count'
                        else unit + '/day',
                    )
                )
        for entry in layout:
            if entry['product'] == 'canopy_height':
                entry['vertical_datum'] = config.epochs[0].channels['dtm'].datum
            elif (
                entry['product'] == 'gls'
                and config.epochs[0].channels['first'].datum
            ):
                entry['vertical_datum'] = (
                    config.epochs[0].channels['first'].datum
                )
        layout.extend(
            dict(epoch=e.id, statistic='joint_valid', unit='binary')
            for e in config.epochs
        )
        support = np.zeros((len(products), n), dtype=np.int64)
        joint_count = np.zeros(n, dtype=np.int64)
        trend_count = np.zeros(len(products), dtype=np.int64)

        def read_tile(win):
            check()
            data = {}
            footprint = (
                target.read(config.target.band, window=win, masked=True)
                .astype(float)
                .filled(np.nan)
            )
            covered = np.isfinite(footprint)
            for i, e in enumerate(config.epochs):
                for name in used:
                    c = e.channels[name]
                    src, sd, qa, shared = views[i, name]
                    a = (
                        src.read(c.source.band, window=win, masked=True).filled(
                            np.nan
                        )
                        * c.scale
                        + c.offset
                    )
                    s = (
                        sd.read(c.sd.band, window=win, masked=True).filled(
                            np.nan
                        )
                        if isinstance(c.sd, RasterRef)
                        else np.full(a.shape, sd)
                    )
                    ok = (
                        covered
                        & np.isfinite(a)
                        & np.isfinite(s)
                        & (s > 0)
                        & (np.abs(a) < 1e50)
                        & (s <= 1e6)
                    )
                    if qa:
                        ok &= _qa(
                            qa.read(
                                c.quality.band, window=win, masked=True
                            ).filled(np.nan),
                            c.quality.scheme,
                        )
                    factors = {}
                    for group, source in shared.items():
                        spec = c.shared_errors[group]
                        factor = (
                            source.read(
                                spec.band, window=win, masked=True
                            ).filled(np.nan)
                            if isinstance(spec, RasterRef)
                            else np.full(a.shape, source)
                        )
                        ok &= np.isfinite(factor) & (np.abs(factor) <= 1e6)
                        factors[group] = factor
                    if c.bias_model:
                        model = c.bias_model.model
                        gain = model['gain']
                        original = a
                        ok &= (original >= model['fit_range'][0]) & (
                            original <= model['fit_range'][1]
                        )
                        root = np.asarray(model['error_factor'])
                        factors = {g: z * gain for g, z in factors.items()}
                        for j, group in enumerate(c.bias_model.groups):
                            if group in factors:
                                raise ValueError(
                                    'Fitted calibration error group is duplicated in manual loadings.'
                                )
                            factors[group] = original * root[0, j] + root[1, j]
                        a = original * gain + model['offset']
                        s = s * gain
                    a[~ok] = np.nan
                    s[~ok] = np.nan
                    data[i, name] = (a, s, factors)
            return data

        def compute(data):
            from .fusion_errors import physical_product, trend as error_trend

            computed, joint = [], None
            for product in products:
                a, b = PRODUCTS[product][:2]
                vals, sigs, randoms = [], [], []
                loadings = {g: [] for g in error_groups}
                for i in range(n):
                    x, sx, fx = data[i, a]
                    y, sy, fy = data[i, b]
                    z, noise, factors, sd = physical_product(
                        x,
                        y,
                        sx,
                        sy,
                        product,
                        config.pair_correlation[product],
                        fx,
                        fy,
                    )
                    randoms.append(noise)
                    for group in error_groups:
                        loadings[group].append(
                            factors.get(group, np.zeros(z.shape))
                        )
                    vals.append(z)
                    sigs.append(sd)
                values, sigma = np.stack(vals), np.stack(sigs)
                valid = np.isfinite(values) & np.isfinite(sigma) & (sigma > 0)
                joint = valid if joint is None else joint & valid
                computed.append(
                    (
                        values,
                        sigma,
                        valid,
                        np.stack(randoms),
                        {g: np.stack(z) for g, z in loadings.items()},
                    )
                )
            arrays, counts, trends = [], [], []
            for product, (values, sigma, valid, randoms, loadings) in zip(
                products, computed
            ):
                if config.support_mode == 'joint':
                    values = np.where(joint, values, np.nan)
                    sigma = np.where(joint, sigma, np.nan)
                    valid = joint
                    randoms = np.where(joint, randoms, np.nan)
                    loadings = {
                        g: np.where(joint, z, np.nan)
                        for g, z in loadings.items()
                    }
                for value, sd in zip(values, sigma):
                    arrays.extend((value, sd))
                counts.append(valid.sum(axis=(1, 2)))
                trend = error_trend(
                    values,
                    randoms,
                    product_times[product],
                    np.asarray(config.temporal_correlation),
                    config.minimum_observations,
                    loadings,
                )
                arrays.extend(trend)
                trends.append(np.isfinite(trend[0]).sum())
            arrays.extend(joint.astype(float))
            return (
                arrays,
                np.asarray(counts),
                np.asarray(trends),
                joint.sum(axis=(1, 2)),
            )

        staged = Path(folder) / 'cube.tif'
        profile = dict(
            driver='GTiff',
            width=target.width,
            height=target.height,
            count=band_count,
            crs=target.crs,
            transform=target.transform,
            dtype='float64',
            nodata=np.nan,
            compress='deflate',
            tiled=True,
            blockxsize=(config.tile // 16) * 16,
            blockysize=(config.tile // 16) * 16,
            BIGTIFF='IF_SAFER',
        )
        pending = deque()
        total = ((target.width + config.tile - 1) // config.tile) * (
            (target.height + config.tile - 1) // config.tile
        )
        done = 0
        with (
            rasterio.open(staged, 'w', **profile) as dst,
            ThreadPoolExecutor(max_workers=config.workers) as pool,
        ):
            dst.update_tags(
                FUSION_SCHEMA='geofathom-fusion-cube-1',
                TIME_ORIGIN=dates[0].isoformat(),
                TIME_UNIT='day',
                RESAMPLING='nearest',
            )
            for k, entry in enumerate(layout, 1):
                dst.set_band_description(
                    k,
                    ':'.join(
                        str(entry[x])
                        for x in ('product', 'epoch', 'statistic')
                        if x in entry
                    ),
                )
                dst.set_band_unit(k, entry['unit'])
                dst.update_tags(
                    k, **{a.upper(): str(b) for a, b in entry.items()}
                )

            def commit():
                nonlocal done, support, trend_count, joint_count
                check()
                win, future = pending.popleft()
                arrays, count, trend, joint = future.result()
                for k, z in enumerate(arrays, 1):
                    dst.write(z, k, window=win)
                support += count
                trend_count += trend
                joint_count += joint
                done += 1
                if progress:
                    progress(0.95 * done / total)

            for win in windows(target.width, target.height, config.tile):
                if len(pending) >= capacity:
                    commit()
                pending.append((win, pool.submit(compute, read_tile(win))))
            while pending:
                commit()
        if (
            np.any(support.sum(axis=1) == 0)
            or np.any(trend_count == 0)
            or not joint_count.any()
        ):
            raise ValueError('Insufficient physical or joint temporal support.')
        for p, h in expected.items():
            check()
            if digest(p) != h:
                raise ValueError('Input changed during cube construction.')
        receipt = dict(
            schema='geofathom-fusion-cube-1',
            source_sha256=expected,
            band_layout=[
                dict(band=i, **entry) for i, entry in enumerate(layout, 1)
            ],
            times_days=times,
            utc_datetimes=[d.isoformat() for d in dates],
            product_times_days=product_times,
            product_utc_datetimes={
                p: [d.isoformat() for d in v] for p, v in product_dates.items()
            },
            shape=[target.height, target.width],
            crs=str(target.crs),
            affine=list(target.transform),
            valid_observations={
                p: support[i].tolist() for i, p in enumerate(products)
            },
            trend_pixels=dict(zip(products, map(int, trend_count))),
            joint_valid_pixels=joint_count.tolist(),
            resampling='nearest',
            support_mode=config.support_mode,
            workers=config.workers,
            max_inflight_tiles=capacity,
            shared_error_groups=error_groups,
            shared_warp_views=len(warped),
            estimated_workspace_bytes=workspace * capacity,
            sha256=digest(staged),
            physical_recipe=config.model_dump(mode='json'),
            qualification='Conditional first-order input-error propagation and known-covariance GLS trends. Nearest sampling adds no spatial resolution. Named signed factors propagate persistent calibration/datum errors across dates. Supplied error covariance excludes unmodeled registration and process errors; no causal, accuracy or forecasting claim.',
        )
        check()
        os.link(staged, out)
        return receipt


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            build(json.loads(a.config.read_text()), a.output),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == '__main__':
    main()
