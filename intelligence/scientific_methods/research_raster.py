"""Native raster ecology, categorical change, temporal and spatial science."""

import math
import numpy as np
from orchestration.reproducibility import canonical_hash

MODES = {
    "landscape_metrics": "categorical",
    "landcover_transition": "categorical",
    "landcover_agreement": "categorical",
    "raster_spatial_stat": "continuous",
    "raster_association": "continuous",
    "raster_trend": "timeseries",
    "raster_seasonal_break": "timeseries",
}
from .research_raster_advanced import MODES as ADVANCED

MODES.update(ADVANCED)
MODES.update(
    raster_variogram="continuous", raster_temporal_persistence="timeseries"
)
PAIRED = {"landcover_transition", "landcover_agreement"}


def read(path, area, config, cap, check):
    import rasterio
    from rasterio.features import geometry_window, geometry_mask
    from rasterio.warp import transform_geom
    from terrain.projection import grid_scale_error_percent

    with rasterio.open(path) as src:
        if (
            not src.crs
            or not src.crs.is_projected
            or src.crs.linear_units.lower()
            not in ("metre", "meter", "metres", "meters")
        ):
            raise ValueError("Raster science requires a projected metre grid.")
        f = src.transform
        if abs(f.b) > 1e-9 or abs(f.d) > 1e-9 or f.a <= 0 or f.e >= 0:
            raise ValueError("Raster science requires north-up native grids.")
        grid_scale_error_percent(src)
        geom = transform_geom("EPSG:4326", src.crs, area)
        window = geometry_window(src, [geom])
        if window.width * window.height > cap:
            raise ValueError("Native raster AOI exceeds work budget.")
        affine = src.window_transform(window)
        covered = geometry_mask(
            [geom],
            out_shape=(int(window.height), int(window.width)),
            transform=affine,
            invert=True,
        )
        if not covered.any():
            raise ValueError("No native raster centers within AOI.")
        arrays = []
        for band in config["bands"]:
            check()
            raw = (
                src.read(band, window=window, masked=True)
                .astype(np.float64)
                .filled(np.nan)
            )
            scale = float(src.scales[band - 1])
            offset = float(src.offsets[band - 1])
            if (
                not math.isfinite(scale)
                or not math.isfinite(offset)
                or scale <= 0
            ):
                raise ValueError("Invalid raster calibration.")
            if config["mode"] == "categorical":
                if scale != 1 or offset != 0:
                    raise ValueError(
                        "Categorical class codes must be unscaled."
                    )
                vals = raw[covered & np.isfinite(raw)]
                if np.any(
                    (vals < 0) | (vals > 65535) | (vals != np.floor(vals))
                ):
                    raise ValueError(
                        "Categorical input requires integer class codes 0–65535."
                    )
            with np.errstate(over="ignore", invalid="ignore"):
                raw = raw * scale + offset
            if np.any(np.isinf(raw[covered])):
                raise ValueError("Raster calibration overflow.")
            raw[~covered] = np.nan
            arrays.append(raw)
        return (
            np.stack(arrays),
            covered,
            {
                "shape": list(covered.shape),
                "affine": list(affine),
                "crs": str(src.crs),
            },
            abs(affine.a),
            abs(affine.e),
        )


def landscape(z, valid, dx, dy, connectivity, check):
    from scipy.ndimage import label, generate_binary_structure

    classes, counts = np.unique(z[valid], return_counts=True)
    if not 1 <= len(classes) <= 64 or len(classes) * z.size > 12_000_000:
        raise ValueError("Landscape class or work budget exceeded.")
    n = int(valid.sum())
    rows = []
    for c, count in zip(classes, counts):
        check()
        ids, patches = label(
            valid & (z == c),
            structure=generate_binary_structure(
                2, 1 if connectivity == 4 else 2
            ),
        )
        sizes = np.bincount(ids.ravel())[1:]
        rows.append(
            {
                "class": int(c),
                "cells": int(count),
                "patches": int(patches),
                "largest_patch_cells": int(sizes.max()),
            }
        )
    # Only known different-class shared boundaries, not AOI edge or NoData.
    vertical = valid[:, :-1] & valid[:, 1:] & (z[:, :-1] != z[:, 1:])
    horizontal = valid[:-1, :] & valid[1:, :] & (z[:-1, :] != z[1:, :])
    edge = float(vertical.sum() * dy + horizontal.sum() * dx)
    p = counts / n
    patches = sum(row["patches"] for row in rows)
    return {
        "classes": rows,
        "class_count": len(rows),
        "patch_count": patches,
        "largest_patch_fraction": max(
            row["largest_patch_cells"] for row in rows
        )
        / n,
        "shannon_diversity": float(-np.sum(p * np.log(p))),
        "internal_edge_length_m": edge,
        "patch_density_per_km2": patches / (n * dx * dy / 1e6),
        "warning": "Observed class-code landscape only; 4/8 neighbor patch connectivity as approved. Unknown NoData and AOI boundaries are excluded from internal edges. Not habitat quality, functional connectivity or classification accuracy.",
    }


def trend(stack, common, t, threshold, check, *, grid=None, unit=None):
    n = len(t)
    values = stack[:, common]
    tt = t - t.mean()
    den = float(tt @ tt)
    if not den > 0 or n * n * values.shape[1] > 20_000_000:
        raise ValueError("Temporal trend work budget exceeded.")
    slopes = (tt @ values) / den
    pairs = []
    for j in range(n):
        check()
        for k in range(j + 1, n):
            pairs.append((values[k] - values[j]) / (t[k] - t[j]))
    sen = np.median(np.stack(pairs), axis=0)
    if not np.isfinite(slopes).all() or not np.isfinite(sen).all():
        raise ValueError("Nonfinite temporal trend.")
    gain = int((sen > threshold).sum())
    loss = int((sen < -threshold).sum())
    result = {
        "observations": n,
        "ols_mean_per_day": float(slopes.mean()),
        "sen_mean_per_day": float(sen.mean()),
        "mean_method_difference_per_day": float(np.abs(slopes - sen).mean()),
        "increasing_pixels": gain,
        "decreasing_pixels": loss,
        "stable_pixels": len(sen) - gain - loss,
        "warning": "OLS and Theil–Sen slopes on complete native cells with operator-approved dates in days. No serial-correlation inference or causal attribution; thresholds are descriptive.",
    }
    if grid is not None:
        from .research_preview import make_preview

        fields = {}
        for key, values, title in (
            ("trend_sen", sen, "Theil–Sen slope"),
            ("trend_ols", slopes, "OLS slope"),
            ("trend_difference", slopes - sen, "OLS minus Theil–Sen slope"),
        ):
            a = np.full(common.shape, np.nan)
            a[common] = values
            fields[key] = make_preview(
                a, grid, title, (unit or "source units") + "/day"
            )
        result["figure_fields"] = fields
    return result


def execute(path, after, payload, check):
    from imagery.remote_kernels import transition, agreement
    from analysis.science_raster import permutation_stat

    op = payload["operation"]
    cfg = payload["raster_config"]
    options = payload["options"]
    bands = len(cfg["bands"])
    cap = min(
        250000,
        payload["max_pixels"],
        payload["memory_mb"] * 1024**2 // max(256, bands * 64),
    )
    stack, covered, grid, dx, dy = read(
        path, payload["geometry"], cfg, cap, check
    )
    common = (
        np.isfinite(stack[0])
        if op == "raster_kriging"
        else np.isfinite(stack).all(axis=0)
    )
    cell = dx * dy
    if after is not None:
        other, c2, g2, dx2, dy2 = read(
            after, payload["geometry"], cfg, cap, check
        )
        if grid != g2 or not np.array_equal(covered, c2):
            raise ValueError(
                "Paired raster science requires exactly aligned native grids."
            )
        common &= np.isfinite(other).all(axis=0)
    if not common.any():
        raise ValueError("No common valid raster support.")
    n = int(common.sum())
    result = {
        "valid_pixels": n,
        "covered_pixels": int(covered.sum()),
        "window_pixels": int(covered.size),
        "cell_area_m2": cell,
        "valid_fraction": n / int(covered.sum()),
        "support_sha256": canonical_hash(
            {**grid, "mask": np.packbits(common).tobytes().hex()}
        ),
    }
    if op == "raster_variogram":
        from .research_spatial_extensions import variogram

        if bands != 1:
            raise ValueError("Variogram requires one continuous band")
        result.update(
            variogram(
                stack[0],
                common,
                dx,
                dy,
                grid,
                cfg["unit"],
                options["max_lag"],
                check,
            )
        )
    elif op == "raster_temporal_persistence":
        from .research_spatial_extensions import persistence

        result.update(
            persistence(
                stack,
                common,
                grid,
                cfg["times_days"],
                options["threshold"],
                options["direction"],
                check,
            )
        )
    elif op in ADVANCED:
        from .research_raster_advanced import execute as advanced

        result.update(advanced(op, stack, common, grid, cfg, options, check))
    elif op == "landscape_metrics":
        result.update(
            landscape(stack[0], common, dx, dy, options["connectivity"], check)
        )
        from .research_preview import make_preview

        result["figure_fields"] = {
            "landscape_class": make_preview(
                np.where(common, stack[0], np.nan),
                grid,
                "Landscape class",
                "code",
            )
        }
    elif op in PAIRED:
        aa = stack[0, common]
        bb = other[0, common]
        if len(np.union1d(aa, bb)) > 64:
            raise ValueError(
                "Categorical comparison supports up to 64 classes."
            )
        from .research_preview import make_preview

        changed = np.where(common, (stack[0] != other[0]).astype(float), np.nan)
        result["figure_fields"] = {
            "landcover_changed": make_preview(
                changed, grid, "Class disagreement", "class"
            )
        }
        if op == "landcover_transition":
            result["figure_fields"].update(
                landcover_before=make_preview(
                    np.where(common, stack[0], np.nan),
                    grid,
                    "Before class",
                    "code",
                ),
                landcover_after=make_preview(
                    np.where(common, other[0], np.nan),
                    grid,
                    "After class",
                    "code",
                ),
            )
        if op == "landcover_transition":
            _, rows, meta = transition(aa, bb, cell)
            result.update(
                meta,
                transitions=rows,
                changed_pixels=int((aa != bb).sum()),
                warning="Exact native class-code transitions on shared valid cells; no attribution of cause or independent verification of class maps.",
            )
        else:
            _, rows, meta = agreement(aa, bb)
            result.update(
                meta,
                class_agreement=rows,
                warning="Pixel agreement with the operator-designated comparison map, not sampling-design-adjusted accuracy or independent certification.",
            )
    elif op == "raster_spatial_stat":
        kind = options["statistic"]
        meta, null = permutation_stat(
            np.where(common, stack[0], np.nan),
            kind,
            options["permutations"],
            options["seed"],
            options["neighborhood"],
            return_null=True,
            check=check,
        )
        result.update(
            meta,
            permutation_null=null.tolist(),
            warning="Global spatial association under a random-label permutation null. Spatial correlation is not causal evidence.",
        )
    elif op == "raster_association":
        x, y = stack[:, common]
        x = x - x.mean()
        y = y - y.mean()
        xx = float(x @ x)
        yy = float(y @ y)
        if n < 3 or min(xx, yy) <= 0:
            raise ValueError(
                "Association requires three or more nonconstant paired cells."
            )
        corr = float(np.clip((x @ y) / math.sqrt(xx * yy), -1, 1))
        result.update(
            pearson_r=corr,
            r_squared=corr * corr,
            warning="Descriptive paired-cell Pearson association; spatial dependence prevents interpreting ordinary independent-cell significance. Not causal.",
        )
        from .research_preview import make_preview

        result["figure_fields"] = {
            "association_x": make_preview(
                np.where(common, stack[0], np.nan),
                grid,
                "First variable",
                cfg["unit"],
            ),
            "association_y": make_preview(
                np.where(common, stack[1], np.nan),
                grid,
                "Second variable",
                cfg["unit"],
            ),
        }
    elif op == "raster_trend":
        result.update(
            trend(
                stack,
                common,
                np.asarray(cfg["times_days"]),
                options["slope_threshold"],
                check,
                grid=grid,
                unit=cfg["unit"],
            )
        )
    elif op == "raster_seasonal_break":
        from analysis.spacetime_change import harmonic_break

        tt = np.asarray(cfg["times_days"])
        stack[:, ~common] = np.nan
        flags, meta = harmonic_break(stack, tt, options, "harmonic_break_flag")
        eligible = int(np.isfinite(flags).sum())
        selected = int(np.nansum(flags))
        if not eligible:
            raise ValueError("No identifiable harmonic break models.")
        result.update(
            eligible_pixels=eligible,
            break_pixels=selected,
            break_fraction=selected / eligible,
            observations=len(tt),
            warning=meta["interpretation"],
        )
        from .research_preview import make_preview

        result["figure_fields"] = {
            "seasonal_break": make_preview(
                flags, grid, "Harmonic break flag", "class"
            )
        }
    else:
        raise ValueError("Unsupported native raster research.")
    check()
    return result
