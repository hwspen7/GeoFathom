"""Independent regional holdout assessment with spatial block resampling.

Real-data eligibility is an operator provenance declaration, never inferred from
numerically plausible arrays. A missing independent reference cannot pass.
"""

from contextlib import ExitStack
from pathlib import Path
from typing import Literal

import numpy as np
import rasterio
from pydantic import Field

from .fusion_cube import Strict, RasterRef
from .remote_windowed import digest, windows
from .research_assembly import _open_grid


class HoldoutSite(Strict):
    region: str = Field(min_length=1, max_length=120)
    dataset_id: str = Field(min_length=1, max_length=200)
    reference_provenance: str = Field(min_length=20, max_length=2000)
    reference_kind: Literal[
        'field_measurement', 'independent_survey', 'independent_annotation'
    ]
    prediction: RasterRef
    reference: RasterRef
    prediction_sd: RasterRef
    reference_sd: float | RasterRef = Field(
        default=0,
        description="Reference standard uncertainty in physical units; zero explicitly treats the reference as exact.",
    )
    unit: str = Field(min_length=1, max_length=80)
    vertical_datum: str | None = Field(
        default=None, min_length=1, max_length=160
    )


class ValidationConfig(Strict):
    sites: list[HoldoutSite] = Field(min_length=3, max_length=32)
    frozen_source_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    development_dataset_ids: list[str] = Field(min_length=1, max_length=100)
    calibration_dataset_ids: list[str] = Field(
        default_factory=list, max_length=100
    )
    confirm_real_independent_references: Literal[True]
    block_cells: int = Field(default=32, ge=2, le=512, strict=True)
    bootstrap_replicates: int = Field(
        default=1000, ge=200, le=10000, strict=True
    )
    seed: int = Field(default=0, ge=0, le=2**32 - 1, strict=True)
    minimum_valid_fraction: float = Field(default=0.9, gt=0, le=1)
    maximum_macro_rmse: float = Field(gt=0, le=1e9)
    minimum_95_coverage: float = Field(default=0.90, ge=0, le=1)
    maximum_95_coverage: float = Field(default=0.99, ge=0, le=1)


def assess(config, check=lambda: None):
    c = ValidationConfig.model_validate(config)
    if len({s.region for s in c.sites}) != len(c.sites) or len(
        {s.dataset_id for s in c.sites}
    ) != len(c.sites):
        raise ValueError(
            'Use distinct independently acquired regional holdouts.'
        )
    if set(s.dataset_id for s in c.sites) & (
        set(c.development_dataset_ids) | set(c.calibration_dataset_ids)
    ):
        raise ValueError(
            'Reference dataset overlaps development or tuning data.'
        )
    if (
        len({s.unit for s in c.sites}) != 1
        or c.minimum_95_coverage > c.maximum_95_coverage
    ):
        raise ValueError('Validation units or coverage bounds conflict.')
    expected, results, footprints = {}, [], []
    all_reference_hashes = {s.reference.sha256 for s in c.sites}
    for site in c.sites:
        if (
            isinstance(site.reference_sd, float)
            and not 0 <= site.reference_sd <= 1e9
        ):
            raise ValueError(
                'Reference standard uncertainty must be finite and nonnegative.'
            )
        refs = (site.prediction, site.reference, site.prediction_sd) + (
            (site.reference_sd,)
            if isinstance(site.reference_sd, RasterRef)
            else ()
        )
        if any(r.path is None for r in refs):
            raise ValueError(
                'Independent holdout validator requires local reference files.'
            )
        if (
            site.prediction.sha256 in all_reference_hashes
            or site.prediction_sd.sha256 in all_reference_hashes
        ):
            raise ValueError(
                'Predictions and uncertainties must not alias any reference bytes.'
            )
        for ref in refs:
            path = str(Path(ref.path).resolve())
            if path in expected and expected[path] != ref.sha256:
                raise ValueError('Conflicting holdout source approvals.')
            if digest(path) != ref.sha256:
                raise ValueError(
                    'Holdout input differs from frozen byte identity.'
                )
            expected[path] = ref.sha256
        blocks = []
        reference_cells = 0
        with ExitStack() as stack:
            datasets = [
                stack.enter_context(rasterio.open(ref.path)) for ref in refs
            ]
            p, r, u = datasets[:3]
            for ds, ref in zip(datasets, refs):
                _open_grid(ds, True)
                if (
                    ref.band > ds.count
                    or ds.crs != p.crs
                    or ds.transform != p.transform
                    or ds.shape != p.shape
                ):
                    raise ValueError(
                        'Holdout values and uncertainty require an exactly common metric grid.'
                    )
                if (
                    ds.scales[ref.band - 1] != 1
                    or ds.offsets[ref.band - 1] != 0
                ):
                    raise ValueError(
                        'Holdout bands must contain calibrated physical values.'
                    )
                tag = ds.units[ref.band - 1]
                if tag and tag != site.unit:
                    raise ValueError('Holdout physical units conflict.')
                if site.unit == 'm' and (
                    not site.vertical_datum
                    or ds.tags(ref.band).get(
                        'VERTICAL_DATUM', ds.tags().get('VERTICAL_DATUM')
                    )
                    != site.vertical_datum
                ):
                    raise ValueError(
                        'Metric height validation requires matching embedded vertical datums.'
                    )
            from rasterio.warp import transform_bounds

            footprint = transform_bounds(
                p.crs, 'EPSG:4326', *p.bounds, densify_pts=21
            )
            if any(
                min(footprint[2], q[2]) > max(footprint[0], q[0])
                and min(footprint[3], q[3]) > max(footprint[1], q[1])
                for q in footprints
            ):
                raise ValueError(
                    'Independent geographic holdout footprints overlap.'
                )
            footprints.append(footprint)
            if p.width * p.height > 150_000_000:
                raise ValueError('Holdout exceeds bounded cell budget.')
            for win in windows(p.width, p.height, c.block_cells):
                check()
                a = p.read(
                    site.prediction.band, window=win, masked=True
                ).filled(np.nan)
                b = r.read(site.reference.band, window=win, masked=True).filled(
                    np.nan
                )
                sd = u.read(
                    site.prediction_sd.band, window=win, masked=True
                ).filled(np.nan)
                rsd = (
                    datasets[3]
                    .read(site.reference_sd.band, window=win, masked=True)
                    .filled(np.nan)
                    if len(datasets) == 4
                    else np.full(sd.shape, site.reference_sd)
                )
                reference_cells += int(
                    np.count_nonzero(np.isfinite(b) & (np.abs(b) < 1e50))
                )
                ok = (
                    np.isfinite(rsd)
                    & (rsd >= 0)
                    & np.isfinite(a)
                    & np.isfinite(b)
                    & np.isfinite(sd)
                    & (sd > 0)
                    & (np.abs(a) < 1e50)
                    & (np.abs(b) < 1e50)
                )
                if not ok.any():
                    continue
                error = a[ok] - b[ok]
                blocks.append(
                    [
                        len(error),
                        error.sum(),
                        np.abs(error).sum(),
                        np.square(error).sum(),
                        np.count_nonzero(
                            np.abs(error)
                            <= 1.959963984540054 * np.hypot(sd[ok], rsd[ok])
                        ),
                    ]
                )
                if len(blocks) > 100_000:
                    raise ValueError('Holdout occupied-block budget exceeded.')
        if len(blocks) * c.bootstrap_replicates > 50_000_000:
            raise ValueError('Spatial bootstrap exceeds declared work budget.')
        if len(blocks) < 8 or sum(b[0] for b in blocks) < 30:
            raise ValueError(
                'Each region requires at least eight occupied blocks and thirty validation cells.'
            )
        array = np.asarray(blocks, float)
        n, bias, absolute, sse, covered = array.sum(axis=0)
        # Resample whole spatial blocks, retaining pixel counts within each draw.
        rng = np.random.default_rng(c.seed)
        boot = []
        for _ in range(c.bootstrap_replicates):
            check()
            draw = array[rng.integers(0, len(array), size=len(array))].sum(
                axis=0
            )
            boot.append(np.sqrt(draw[3] / draw[0]))
        results.append(
            dict(
                region=site.region,
                dataset_id=site.dataset_id,
                cells=int(n),
                reference_cells=reference_cells,
                valid_fraction=float(n / reference_cells),
                blocks=len(blocks),
                bias=float(bias / n),
                mae=float(absolute / n),
                rmse=float(np.sqrt(sse / n)),
                gaussian_95_coverage=float(covered / n),
                reference_error_model='Supplied standard uncertainty, independent of prediction error.'
                if isinstance(site.reference_sd, RasterRef)
                or site.reference_sd > 0
                else 'Reference explicitly treated as exact.',
                rmse_block_bootstrap_95=np.quantile(
                    boot, [0.025, 0.975]
                ).tolist(),
            )
        )
    for path, h in expected.items():
        check()
        if digest(path) != h:
            raise ValueError(
                'Reference or prediction changed during holdout assessment.'
            )
    macro_rmse = float(np.mean([r['rmse'] for r in results]))
    # A good pooled score cannot conceal a failing geographic holdout.
    passed = all(
        r['valid_fraction'] >= c.minimum_valid_fraction
        and r['rmse'] <= c.maximum_macro_rmse
        and c.minimum_95_coverage
        <= r['gaussian_95_coverage']
        <= c.maximum_95_coverage
        for r in results
    )
    return dict(
        schema='geofathom-independent-fusion-validation-1',
        passed=passed,
        regions=results,
        macro_rmse=macro_rmse,
        source_sha256=expected,
        configuration=c.model_dump(mode='json'),
        qualification='Operator-declared independent real references, frozen predictions, per-region accuracy and whole-spatial-block bootstrap. Reference error is combined under declared independence; calibration/development dataset IDs are excluded. Unreported lineage or covariance cannot be inferred.',
    )
