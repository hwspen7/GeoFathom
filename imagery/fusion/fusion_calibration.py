"""Spatially held-out bias calibration and observed registration-error propagation.

Reference controls must be independent observations of the same physical
quantity and datum. A successful internal check does not certify field truth.
"""

from contextlib import ExitStack
from pathlib import Path
import json
import os
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
from pydantic import Field, model_validator
import rasterio
from scipy.optimize import least_squares

from .fusion_cube import Strict, RasterRef
from .remote_windowed import digest, windows, same_grid
from .research_acquisition import _canonical


class CalibrationInput(Strict):
    source: RasterRef
    reference: RasterRef
    controls: RasterRef
    source_sd: float = Field(gt=0, le=1e6)
    reference_sd: float = Field(gt=0, le=1e6)
    unit: Literal['reflectance', 'linear_power', 'm']
    datum: str | None = Field(default=None, min_length=1, max_length=160)
    mode: Literal['offset', 'affine'] = 'offset'
    reference_dataset_id: str = Field(min_length=1, max_length=200)
    reference_provenance: str = Field(min_length=20, max_length=2000)
    block_cells: int = Field(default=8, ge=2, le=512, strict=True)
    buffer_cells: int = Field(default=2, ge=1, le=64, strict=True)
    maximum_check_rmse: float = Field(gt=0, le=1e6)
    minimum_check_coverage: float = Field(default=0.9, ge=0, le=1)
    horizontal_sd_m: float = Field(default=0, ge=0, le=100)
    tile: int = Field(default=128, ge=32, le=512, strict=True)
    no_extrapolation: Literal[True] = True

    @model_validator(mode='after')
    def physical(self):
        if self.unit == 'm' and not self.datum:
            raise ValueError(
                'Height calibration requires the common vertical datum.'
            )
        if (self.source.path, self.source.image_id, self.source.band) == (
            self.reference.path,
            self.reference.image_id,
            self.reference.band,
        ):
            raise ValueError(
                'Calibration source and independent reference cannot alias.'
            )
        return self


def refs(c):
    return (c.source, c.reference, c.controls)


def fit(x, y, source_sd, reference_sd, blocks, mode):
    """Robust generalized Deming fit; offset mode avoids slope attenuation."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    blocks = np.asarray(blocks)
    if len(x) < 30 or len(np.unique(blocks, axis=0)) < 8:
        raise ValueError(
            'Calibration requires thirty controls in eight independent spatial blocks.'
        )
    origin = float(x.mean())
    spread = float(x.std())
    if spread <= 1e-12:
        raise ValueError('Calibration predictor lacks measurable range.')
    xn = (x - origin) / spread

    def parameters(beta):
        return (
            (1.0, beta[0])
            if mode == 'offset'
            else (beta[0] / spread, beta[1] - beta[0] * origin / spread)
        )

    def residual(beta):
        a, b = parameters(beta)
        return (y - a * x - b) / np.hypot(reference_sd, a * source_sd)

    initial = (
        np.array([np.median(y - x)])
        if mode == 'offset'
        else np.array([spread, np.median(y)])
    )
    bounds = (
        ([-1e6], [1e6])
        if mode == 'offset'
        else ([0.1 * spread, -1e9], [10 * spread, 1e9])
    )
    solved = least_squares(
        residual,
        initial,
        bounds=bounds,
        loss='huber',
        f_scale=1.345,
        max_nfev=200,
        xtol=1e-12,
        ftol=1e-12,
        gtol=1e-12,
    )
    if not solved.success:
        raise ValueError('Reference calibration did not converge.')
    a, b = parameters(solved.x)
    j = solved.jac
    if np.linalg.cond(j) > 1e8:
        raise ValueError('Reference calibration is ill-conditioned.')
    bread = np.linalg.inv(j.T @ j)
    # Add a conservative block-residual component to the working known-error
    # covariance. This explicitly retains unexplained spatial calibration error.
    _, ids = np.unique(blocks, axis=0, return_inverse=True)
    residuals = residual(solved.x)
    scores = np.zeros((ids.max() + 1, j.shape[1]))
    np.add.at(scores, ids, j * residuals[:, None])
    cluster = (
        bread @ (scores.T @ scores) @ bread * len(scores) / (len(scores) - 1)
    )
    covariance = bread + cluster
    transform = (
        np.array([[0.0], [1.0]])
        if mode == 'offset'
        else np.array([[1 / spread, 0.0], [-origin / spread, 1.0]])
    )
    cov = transform @ covariance @ transform.T
    eig, vec = np.linalg.eigh(cov)
    root = vec @ np.diag(np.sqrt(np.maximum(eig, 0)))
    return dict(
        gain=float(a),
        offset=float(b),
        coefficient_covariance=cov.tolist(),
        error_factor=root.tolist(),
        fit_range=[float(x.min()), float(x.max())],
        fit_controls=len(x),
        fit_blocks=len(scores),
        downweighted_controls=int(np.count_nonzero(np.abs(residuals) > 1.345)),
        mode=mode,
        covariance_scope='Working known-error covariance plus conservative spatial-block residual component; conditional robust Deming approximation.',
    )


def calibrate(
    config, output, progress=None, check=lambda: None, source_names=None
):
    c = CalibrationInput.model_validate(config)
    out = Path(output).resolve()
    if out.exists() or any(r.path is None for r in refs(c)):
        raise ValueError('Resolve local inputs and choose a new output.')
    paths = {str(Path(r.path).resolve()): r.sha256 for r in refs(c)}
    if len(paths) < 2 or str(out) in paths:
        raise ValueError('Calibration output or references alias inputs.')
    if c.source.sha256 == c.reference.sha256:
        raise ValueError(
            'Independent reference cannot duplicate candidate bytes.'
        )
    if any(digest(p) != h for p, h in paths.items()):
        raise ValueError('Calibration bytes differ from approved hashes.')
    with ExitStack() as stack:
        sources = [stack.enter_context(rasterio.open(r.path)) for r in refs(c)]
        src, ref, mask = sources
        for ds, spec in zip(sources, refs(c)):
            if (
                ds.driver != 'GTiff'
                or not ds.crs
                or not same_grid(src, ds)
                or spec.band > ds.count
                or ds.width * ds.height > 25_000_000
            ):
                raise ValueError(
                    'Calibration controls and measurements require exactly one bounded native grid.'
                )
        if (
            src.transform.b
            or src.transform.d
            or src.transform.a <= 0
            or src.transform.e >= 0
        ):
            raise ValueError('Use a north-up calibration grid.')
        if c.horizontal_sd_m and (
            not src.crs.is_projected
            or src.crs.linear_units not in ('metre', 'meter')
        ):
            raise ValueError(
                'Registration-error propagation requires native metric pixels.'
            )
        for ds, spec in [(src, c.source), (ref, c.reference)]:
            if ds.units[spec.band - 1] and ds.units[spec.band - 1] != c.unit:
                raise ValueError('Calibration units conflict.')
            if (
                c.unit == 'm'
                and ds.tags(spec.band).get(
                    'VERTICAL_DATUM', ds.tags().get('VERTICAL_DATUM')
                )
                != c.datum
            ):
                raise ValueError('Calibration height datums conflict.')
        if (
            mask.scales[c.controls.band - 1] != 1
            or mask.offsets[c.controls.band - 1] != 0
        ):
            raise ValueError('Control roles must be unscaled integers.')
        rows = []

        def read(ds, spec, win):
            return (
                ds.read(spec.band, window=win, masked=True)
                .astype(float)
                .filled(np.nan)
                * ds.scales[spec.band - 1]
                + ds.offsets[spec.band - 1]
            )

        for win in windows(src.width, src.height, c.tile):
            check()
            m = mask.read(c.controls.band, window=win, masked=True).filled(0)
            if not np.isin(m, [0, 1, 2]).all():
                raise ValueError(
                    'Control mask uses 1 fit, 2 independent check, 0 unused.'
                )
            if not m.any():
                continue
            a = read(src, c.source, win)
            b = read(ref, c.reference, win)
            ok = (m > 0) & np.isfinite(a) & np.isfinite(b)
            rr, cc = np.nonzero(ok)
            rows.extend(
                zip(
                    (rr + int(win.row_off)).tolist(),
                    (cc + int(win.col_off)).tolist(),
                    m[ok].tolist(),
                    a[ok].tolist(),
                    b[ok].tolist(),
                )
            )
            if len(rows) > 20000:
                raise ValueError(
                    'Calibration exceeds twenty thousand explicit controls.'
                )
        if not rows:
            raise ValueError('No finite independent controls.')
        data = np.asarray(rows)
        r, col, role = data[:, :3].astype(int).T
        x, y = data[:, 3:].T
        blocks = np.column_stack((r // c.block_cells, col // c.block_cells))
        fit_mask = role == 1
        check_mask = role == 2
        if (
            check_mask.sum() < 30
            or len(np.unique(blocks[check_mask], axis=0)) < 4
        ):
            raise ValueError(
                'Independent check requires thirty controls in four spatial blocks.'
            )
        fit_blocks = {tuple(b) for b in blocks[fit_mask]}
        if any(tuple(b) in fit_blocks for b in blocks[check_mask]):
            raise ValueError('Fit and check controls share spatial blocks.')
        from scipy.spatial import cKDTree

        tree = cKDTree(np.column_stack((r[fit_mask], col[fit_mask])))
        distances = tree.query(
            np.column_stack((r[check_mask], col[check_mask])), p=np.inf
        )[0]
        if np.any(distances <= c.buffer_cells):
            raise ValueError(
                'Independent check violates the spatial exclusion buffer.'
            )
        model = fit(
            x[fit_mask],
            y[fit_mask],
            c.source_sd,
            c.reference_sd,
            blocks[fit_mask],
            c.mode,
        )
        a, b = model['gain'], model['offset']
        cov = np.asarray(model['coefficient_covariance'])
        root = np.asarray(model['error_factor'])
        held = x[check_mask]
        truth = y[check_mask]
        supported = (held >= model['fit_range'][0]) & (
            held <= model['fit_range'][1]
        )
        if not supported.all():
            raise ValueError(
                'Independent check extrapolates beyond the calibration range.'
            )
        errors = a * held + b - truth
        design = np.column_stack((held, np.ones(len(held))))
        variance = (
            (a * c.source_sd) ** 2
            + c.reference_sd**2
            + np.einsum('ni,ij,nj->n', design, cov, design)
        )
        metrics = dict(
            check_controls=int(check_mask.sum()),
            check_blocks=len(np.unique(blocks[check_mask], axis=0)),
            rmse=float(np.sqrt(np.mean(errors**2))),
            bias=float(errors.mean()),
            raw_rmse=float(np.sqrt(np.mean((held - truth) ** 2))),
            gaussian_95_coverage=float(
                np.mean(abs(errors) <= 1.959963984540054 * np.sqrt(variance))
            ),
        )
        if (
            metrics['rmse'] > c.maximum_check_rmse
            or metrics['gaussian_95_coverage'] < c.minimum_check_coverage
        ):
            raise ValueError(
                'Independent calibration check failed: '
                + json.dumps(metrics, sort_keys=True)
            )
        model.update(
            unit=c.unit,
            datum=c.datum,
            reference_dataset_id=c.reference_dataset_id,
            reference_provenance=c.reference_provenance,
            source_sha256={
                (source_names or {}).get(p, p): h for p, h in paths.items()
            },
            check=metrics,
        )
        model_hash = _canonical(model)
        groups = ['calib:' + model_hash[:24] + ':' + str(i) for i in range(2)]
        with TemporaryDirectory(
            prefix='.calibration-' + out.stem + '-', dir=out.parent
        ) as folder:
            staged = Path(folder) / 'calibrated.tif'
            profile = src.profile.copy()
            profile.update(
                driver='GTiff',
                count=4,
                dtype='float64',
                nodata=np.nan,
                compress='deflate',
                tiled=True,
                blockxsize=128,
                blockysize=128,
            )
            with (
                rasterio.Env(GDAL_CACHEMAX=16 * 1024**2),
                rasterio.open(staged, 'w', **profile) as dst,
            ):
                for band, name in enumerate(
                    ['calibrated_value', 'random_sd', *groups], 1
                ):
                    dst.set_band_description(band, name)
                    dst.set_band_unit(band, c.unit)
                    if c.datum:
                        dst.update_tags(band, VERTICAL_DATUM=c.datum)
                dst.update_tags(
                    CALIBRATION_SCHEMA='geofathom-fusion-calibration-1',
                    MODEL_SHA256=model_hash,
                )
                total = ((src.width + c.tile - 1) // c.tile) * (
                    (src.height + c.tile - 1) // c.tile
                )
                for i, win in enumerate(windows(src.width, src.height, c.tile)):
                    check()
                    z = read(src, c.source, win)
                    valid = (
                        np.isfinite(z)
                        & (z >= model['fit_range'][0])
                        & (z <= model['fit_range'][1])
                    )
                    random = np.full(z.shape, abs(a) * c.source_sd)
                    if c.horizontal_sd_m:
                        from rasterio.windows import Window

                        left = max(0, int(win.col_off) - 1)
                        top = max(0, int(win.row_off) - 1)
                        right = min(src.width, int(win.col_off + win.width) + 1)
                        bottom = min(
                            src.height, int(win.row_off + win.height) + 1
                        )
                        local = read(
                            src,
                            c.source,
                            Window(left, top, right - left, bottom - top),
                        )
                        if min(local.shape) < 2:
                            raise ValueError(
                                'Registration propagation requires two-dimensional support.'
                            )
                        gy, gx = np.gradient(
                            local, abs(src.transform.e), src.transform.a
                        )
                        sl = np.s_[
                            int(win.row_off)
                            - top : int(win.row_off + win.height)
                            - top,
                            int(win.col_off)
                            - left : int(win.col_off + win.width)
                            - left,
                        ]
                        variance = (a * c.source_sd) ** 2 + (
                            a * c.horizontal_sd_m
                        ) ** 2 * (gx[sl] ** 2 + gy[sl] ** 2)
                        random = np.sqrt(variance)
                        valid &= np.isfinite(random)
                    arrays = [
                        a * z + b,
                        random,
                        z * root[0, 0] + root[1, 0],
                        z * root[0, 1] + root[1, 1],
                    ]
                    for band, array in enumerate(arrays, 1):
                        dst.write(
                            np.where(valid, array, np.nan), band, window=win
                        )
                    if progress:
                        progress(0.95 * (i + 1) / total)
            check()
            if any(digest(p) != h for p, h in paths.items()):
                raise ValueError('Calibration input changed during processing.')
            receipt = dict(
                schema='geofathom-fusion-calibration-1',
                sha256=digest(staged),
                source_sha256={
                    (source_names or {}).get(p, p): h for p, h in paths.items()
                },
                model=model,
                model_sha256=model_hash,
                shared_error_groups=groups,
                unit=c.unit,
                datum=c.datum,
                horizontal_sd_m=c.horizontal_sd_m,
                qualification='Independent-support conditional calibration; spatial working covariance, no extrapolation. Shared coefficient errors must remain correlated across dates; reference truth is operator-declared.',
            )
            os.link(staged, out)
            return receipt
