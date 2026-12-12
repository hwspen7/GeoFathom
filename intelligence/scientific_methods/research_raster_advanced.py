"""Advanced native-grid science adapters with explicitly approved input semantics."""

import math
import numpy as np

MODES = {
    "distributed_runoff": "multiband",
    "sar_coherence": "multiband",
    "hyperspectral_absorption": "multiband",
    "sensor_fusion": "multiband",
    "raster_kriging": "multiband",
    "spatial_error_model": "multiband",
    "raster_local_hotspots": "continuous",
    "raster_forecast": "timeseries",
    "raster_temporal_inference": "timeseries",
}


def summarize(data):
    x = data[np.isfinite(data)]
    if not len(x):
        raise ValueError("No eligible outputs from advanced raster method.")
    lo = float(x.min())
    hi = float(x.max())
    mean = min(hi, max(lo, lo + float(np.mean(x - lo))))
    return {
        "minimum": lo,
        "maximum": hi,
        "mean": mean,
        "output_pixels": int(len(x)),
    }


def execute(op, stack, common, grid, cfg, opt, check):
    from .research_preview import make_preview
    from terrain.studio_data import Grid
    from affine import Affine
    from rasterio.crs import CRS

    def g(j):
        return Grid(
            str(j),
            stack[j],
            Affine(*grid["affine"][:6]),
            CRS.from_string(grid["crs"]),
            cfg["unit"],
            "",
        )

    check()
    if op == "distributed_runoff":
        from .research_hydrodynamics import distributed_depth

        rainfall, cn = stack[:, common]
        depth = distributed_depth(rainfall, cn)
        cell = abs(grid["affine"][0] * grid["affine"][4])
        rain = float(rainfall.sum() * cell / 1000)
        runoff = float(depth.sum() * cell / 1000)
        result = {
            "rainfall_volume_m3": rain,
            "runoff_volume_m3": runoff,
            "runoff_fraction": runoff / rain if rain else 0.0,
            "runoff_mean_mm": float(depth.mean()),
            "warning": "Cellwise NRCS effective runoff from operator-provided rainfall mm and curve number fields. Not routed discharge or observed flooding.",
        }
        a = np.full(common.shape, np.nan)
        a[common] = depth
        result["figure_fields"] = {
            "depth": make_preview(a, grid, "Effective runoff depth", "mm")
        }
    elif op == "sar_coherence":
        from imagery.remote_sar_complex import complex_products

        names = ("master_real", "master_imag", "slave_real", "slave_imag")
        values = dict(zip(names, stack))
        out, meta = complex_products(values, opt, "insar_coherence")
        result = {"coherence_" + k: v for k, v in summarize(out).items()}
        result["preview"] = make_preview(out, grid, "SAR coherence", "unitless")
        result["warning"] = (
            meta["model"]
            + " Operator attests complex band ordering and co-registration; no raw focusing or displacement inversion."
        )
    elif op == "hyperspectral_absorption":
        from imagery.remote_hyperspectral import continuum_features

        out, _, _, meta = continuum_features(
            stack, cfg["wavelengths_nm"], "spectral_absorption_depth", {}
        )
        result = {"absorption_" + k: v for k, v in summarize(out).items()}
        result["preview"] = make_preview(
            out, grid, "Absorption depth", "unitless"
        )
        result["warning"] = (
            meta["interpretation"]
            + " Supplied wavelengths and calibrated reflectance, no material identification."
        )
    elif op == "sensor_fusion":
        from imagery.remote_fusion import fusion

        values = dict(zip(("first", "second", "first_sd", "second_sd"), stack))
        out, meta = fusion(values, opt, "fusion_gls")
        sd, _ = fusion(values, opt, "fusion_gls_sd")
        result = {
            **{"fused_" + k: v for k, v in summarize(out).items()},
            **{"uncertainty_" + k: v for k, v in summarize(sd).items()},
            "negative_weight_cells": meta["negative_weight_cells"],
            "warning": meta["model"],
            "preview": make_preview(
                out, grid, "GLS fused estimate", cfg["unit"]
            ),
        }
        result["figure_fields"] = {
            "uncertainty": make_preview(
                sd, grid, "Fusion standard uncertainty", cfg["unit"]
            )
        }
    elif op == "raster_kriging":
        from analysis.science_geostatistics import ordinary_kriging
        # Band one is a target-validity template, band two sparse observations.
        pred, _, _, meta, _ = ordinary_kriging(
            [g(0), g(1)], opt, "ordinary_kriging"
        )
        sd, _, _, _, _ = ordinary_kriging([g(0), g(1)], opt, "kriging_sd")
        result = {
            **{"prediction_" + k: v for k, v in summarize(pred).items()},
            **{"uncertainty_" + k: v for k, v in summarize(sd).items()},
            **{
                k: meta[k]
                for k in (
                    "observations",
                    "loo_rmse",
                    "loo_mae",
                    "loo_gaussian_95_coverage",
                )
            },
            "warning": meta["interpretation"],
            "preview": make_preview(
                pred, grid, "Kriging prediction", cfg["unit"]
            ),
        }
        result["figure_fields"] = {
            "uncertainty": make_preview(
                sd, grid, "Kriging standard uncertainty", cfg["unit"]
            )
        }
    elif op == "spatial_error_model":
        from analysis.science_geostatistics import spatial_error_regression

        residual, _, _, meta = spatial_error_regression(
            [g(j) for j in range(len(stack))], opt, "residual"
        )
        result = {
            k: meta[k]
            for k in (
                "lambda",
                "log_likelihood",
                "aic",
                "innovation_variance",
                "rmse",
            )
        }
        for k in ("residual_moran_i", "innovation_moran_i"):
            if meta[k] is not None:
                result[k] = meta[k]
        result["coefficients"] = meta["coefficients"]
        result["conditional_coefficient_se"] = meta[
            "conditional_coefficient_se"
        ]
        result["warning"] = meta["interpretation"]
        result["figure_fields"] = {
            "residual": make_preview(
                residual, grid, "Spatial regression residual", cfg["unit"]
            )
        }
    elif op == "raster_local_hotspots":
        from analysis.science_raster import local_stat

        out, meta, _ = local_stat(
            stack[0],
            opt["statistic"],
            "cluster",
            opt["permutations"],
            opt["seed"],
            opt["alpha"],
        )
        result = {
            "tested_pixels": meta["tested_cells"],
            "significant_pixels": meta["significant_cells"],
            "hot_pixels": int((out == 1).sum()),
            "cold_pixels": int((out == 2).sum()),
            "minimum_q_bound": meta["best_case_minimum_q_bound"],
            "cluster_codes": meta["cluster_codes"],
            "figure_fields": {
                "hotspot_cluster": make_preview(
                    out, grid, "Spatial cluster code", "class"
                )
            },
            "warning": "Local rook-neighbor permutation tests with Benjamini–Yekutieli correction. Conditional random-label null; no causal interpretation.",
        }
    elif op == "raster_forecast":
        from analysis.spacetime_models import forecast

        times = np.asarray(cfg["times_days"])
        stack[:, ~common] = np.nan
        out, _, _, meta = forecast(stack, times, "forecast_mean", opt)
        sd, _, _, _ = forecast(stack, times, "forecast_sd", opt)
        _, _, rows, _ = forecast(stack, times, "hindcast_rmse", opt)
        if not rows:
            raise ValueError("No strictly future hindcast support.")
        pairs = sum(row[1] for row in rows)
        sse = sum(row[1] * row[2] ** 2 for row in rows)
        base = sum(row[1] * row[3] ** 2 for row in rows)
        result = {
            **{"forecast_" + k: v for k, v in summarize(out).items()},
            **{"prediction_sd_" + k: v for k, v in summarize(sd).items()},
            "forecast_day": meta["forecast_time"],
            "hindcast_pairs": pairs,
            "hindcast_rmse": math.sqrt(sse / pairs),
            "persistence_rmse": math.sqrt(base / pairs),
            "hindcast_rows": rows,
            "warning": meta["validation"],
            "preview": make_preview(out, grid, "Forecast", cfg["unit"]),
        }
        result["figure_fields"] = {
            "uncertainty": make_preview(
                sd, grid, "Forecast standard deviation", cfg["unit"]
            )
        }
        from .research_atlas_evidence import capture_frames

        ids = sorted({0, len(times) // 2, len(times) - 1})
        selected_times = [float(times[j]) for j in ids] + [
            float(meta["forecast_time"])
        ]
        frames = capture_frames(
            [*[stack[j] for j in ids], out],
            grid,
            ["Observed day " + format(times[j], "g") for j in ids]
            + ["Forecast day " + format(meta["forecast_time"], "g")],
            times=selected_times,
            unit=cfg["unit"],
            existing_bytes=len(result["preview"].get("native_values", ""))
            + len(
                result["figure_fields"]["uncertainty"].get("native_values", "")
            ),
        )
        if frames is not None:
            result["atlas_frames"] = frames
        if base > 0:
            result["hindcast_skill"] = 1 - sse / base
    elif op == "raster_temporal_inference":
        from analysis.spacetime_modes import block_trend

        stack[:, ~common] = np.nan
        out, meta = block_trend(
            stack, np.asarray(cfg["times_days"]), opt, "block_trend_by"
        )
        result = {
            "tested_pixels": int(np.isfinite(out).sum()),
            "significant_pixels": int((out <= opt["alpha"]).sum()),
            "warning": meta["interpretation"],
            "figure_fields": {
                "temporal_q": make_preview(
                    out, grid, "Adjusted q-value", "probability"
                ),
                "temporal_significant": make_preview(
                    np.where(
                        np.isfinite(out),
                        (out <= opt["alpha"]).astype(float),
                        np.nan,
                    ),
                    grid,
                    "Adjusted trend significance",
                    "class",
                ),
            },
        }
    else:
        raise ValueError("Unknown advanced raster method.")
    check()
    return result


def verify(op, params, cfg, result, number, n, metrics):
    def compare(k, expected, lo=None, hi=None):
        value = number(k, lo, hi)
        if abs(value - expected) > max(1e-10, abs(expected) * 1e-12):
            raise ValueError("Advanced raster arithmetic mismatch: " + k)
        metrics[k] = value

    def summary(prefix, lower=None, upper=None):
        lo = number(prefix + "_minimum", lower, upper)
        hi = number(prefix + "_maximum", lo, upper)
        count = number(prefix + "_output_pixels", 1, n)
        if type(count) is not int:
            raise ValueError("Invalid output count.")
        metrics.update(
            {
                prefix + "_minimum": lo,
                prefix + "_maximum": hi,
                prefix + "_mean": number(prefix + "_mean", lo, hi),
                prefix + "_output_pixels": count,
            }
        )
        return count

    if op == "distributed_runoff":
        rain = number("rainfall_volume_m3", 0)
        runoff = number("runoff_volume_m3", 0, rain + 1e-8)
        metrics.update(rainfall_volume_m3=rain, runoff_volume_m3=runoff)
        compare("runoff_fraction", runoff / rain if rain else 0.0, 0, 1 + 1e-12)
        compare(
            "runoff_mean_mm",
            runoff * 1000 / (n * metrics["cell_area_m2"]),
            0,
            2000,
        )
    elif op == "sar_coherence":
        summary("coherence", 0, 1)
    elif op == "hyperspectral_absorption":
        summary("absorption", 0, 1)
    elif op == "sensor_fusion":
        c = summary("fused")
        d = summary("uncertainty", 0)
        if c != d:
            raise ValueError("Fusion uncertainty support mismatch.")
        metrics["negative_weight_cells"] = number("negative_weight_cells", 0, c)
    elif op == "raster_kriging":
        if summary("prediction") != n or summary("uncertainty", 0) != n:
            raise ValueError("Kriging target support mismatch.")
        metrics.update(
            observations=number("observations", 3, min(500, n)),
            loo_rmse=number("loo_rmse", 0),
            loo_mae=number("loo_mae", 0),
            loo_gaussian_95_coverage=number("loo_gaussian_95_coverage", 0, 1),
        )
        if metrics["loo_mae"] > metrics["loo_rmse"] + 1e-9:
            raise ValueError("Kriging LOO loss arithmetic.")
    elif op == "spatial_error_model":
        for k, lo, hi in (
            ("lambda", -params["lambda_bound"], params["lambda_bound"]),
            ("log_likelihood", None, None),
            ("aic", None, None),
            ("innovation_variance", 0, None),
            ("rmse", 0, None),
        ):
            metrics[k] = number(k, lo, hi)
        compare(
            "aic", 2 * (len(cfg["bands"]) + 2) - 2 * metrics["log_likelihood"]
        )
        for k in ("residual_moran_i", "innovation_moran_i"):
            if k in result:
                metrics[k] = number(k)
        for key in ("coefficients", "conditional_coefficient_se"):
            vals = result[key]
            if len(vals) != len(cfg["bands"]) - 1 or any(
                not isinstance(x, (int, float))
                or isinstance(x, bool)
                or not math.isfinite(x)
                or (key.endswith("_se") and x < 0)
                for x in vals
            ):
                raise ValueError("Invalid spatial model coefficients.")
            for j, x in enumerate(vals):
                metrics[f"{key}_{j+1}"] = x
    elif op in ("raster_local_hotspots", "raster_temporal_inference"):
        tested = number("tested_pixels", 1, n)
        significant = number("significant_pixels", 0, tested)
        if type(tested) is not int or type(significant) is not int:
            raise ValueError("Invalid inference count.")
        metrics.update(
            tested_pixels=tested,
            significant_pixels=significant,
            significant_fraction=significant / tested,
        )
        if op == "raster_local_hotspots":
            hot = number("hot_pixels", 0, significant)
            cold = number("cold_pixels", 0, significant)
            if hot + cold > significant:
                raise ValueError("Hotspot count exceeds significant cells.")
            metrics.update(
                hot_pixels=hot,
                cold_pixels=cold,
                minimum_q_bound=number("minimum_q_bound", 0, 1),
            )
    elif op == "raster_forecast":
        if summary("forecast") != n or summary("prediction_sd", 0) != n:
            raise ValueError("Forecast support mismatch.")
        rows = result["hindcast_rows"]
        dates = cfg["times_days"][params["minimum_observations"] :]
        if [r[0] for r in rows] != dates:
            raise ValueError("Hindcast dates differ from approval.")
        for date, count, error, baseline in rows:
            if (
                type(count) is not int
                or count != n
                or any(not math.isfinite(v) or v < 0 for v in (error, baseline))
            ):
                raise ValueError("Invalid hindcast evidence.")
        pairs = sum(row[1] for row in rows)
        sse = sum(row[1] * row[2] ** 2 for row in rows)
        base = sum(row[1] * row[3] ** 2 for row in rows)
        compare("hindcast_pairs", pairs, 1)
        compare("hindcast_rmse", math.sqrt(sse / pairs), 0)
        compare("persistence_rmse", math.sqrt(base / pairs), 0)
        compare("forecast_day", cfg["times_days"][-1] + params["horizon"])
        if base > 0:
            compare("hindcast_skill", 1 - sse / base, None, 1)
    else:
        raise ValueError("Unknown advanced raster evidence.")
    return metrics
