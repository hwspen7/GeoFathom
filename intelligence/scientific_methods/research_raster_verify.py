"""Numerical contract checks for native raster research evidence."""

import math
import numpy as np


def verify(tool, params, context, result, number):
    cfg = context["raster_config"]
    n = number("valid_pixels", 1)
    covered = number("covered_pixels", n)
    cap = min(
        250000,
        context["max_pixels"],
        context["memory_mb"] * 1024**2 // max(256, len(cfg["bands"]) * 64),
    )
    window = number("window_pixels", covered, cap)
    cell = number("cell_area_m2", 1e-12)
    fraction = number("valid_fraction", 0, 1)
    if (
        any(type(x) is not int for x in (n, covered, window))
        or abs(fraction - n / covered) > 1e-12
    ):
        raise ValueError("Raster support counts or fraction inconsistent.")
    digest = result.get("support_sha256")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ValueError("Missing native raster support hash.")
    metrics = {
        "valid_pixels": n,
        "covered_pixels": covered,
        "window_pixels": window,
        "valid_fraction": fraction,
        "cell_area_m2": cell,
    }

    def compare(key, expected, low=None, high=None):
        value = number(key, low, high)
        if abs(value - expected) > max(1e-10, abs(expected) * 1e-12):
            raise ValueError("Raster arithmetic mismatch: " + key)
        metrics[key] = value

    def integer(value, lo, hi):
        if type(value) is not int or not lo <= value <= hi:
            raise ValueError("Invalid categorical or count evidence.")
        return value

    from .research_raster_advanced import MODES, verify as advanced

    if tool in MODES:
        return advanced(tool, params, cfg, result, number, n, metrics)
    if tool in ("raster_variogram", "raster_temporal_persistence"):
        from .research_spatial_extensions import verify as extensions

        return extensions(tool, params, result, number, metrics, n, cell, cfg)
    if tool == "landscape_metrics":
        rows = result["classes"]
        codes = set()
        total = patches = largest = 0
        entropy = 0.0
        if not 1 <= len(rows) <= 64:
            raise ValueError("Invalid landscape classes.")
        for row in rows:
            code = integer(row["class"], 0, 65535)
            count = integer(row["cells"], 1, n)
            if code in codes:
                raise ValueError("Duplicate class.")
            codes.add(code)
            total += count
            patches += integer(row["patches"], 1, count)
            largest = max(
                largest, integer(row["largest_patch_cells"], 1, count)
            )
            entropy -= count / n * math.log(count / n)
            metrics[f"class_{code}_fraction"] = count / n
        if total != n:
            raise ValueError("Landscape counts do not partition support.")
        compare("class_count", len(rows), 1, 64)
        compare("patch_count", patches, 1, n)
        compare("largest_patch_fraction", largest / n, 0, 1)
        compare("shannon_diversity", entropy, 0)
        compare("patch_density_per_km2", patches / (n * cell / 1e6), 0)
        metrics["internal_edge_length_m"] = number("internal_edge_length_m", 0)
    elif tool == "landcover_transition":
        rows = result["transitions"]
        pairs = set()
        total = changed = 0
        for a, b, count, area, share in rows:
            a = integer(a, 0, 65535)
            b = integer(b, 0, 65535)
            count = integer(count, 1, n)
            if (
                (a, b) in pairs
                or not math.isfinite(area)
                or not math.isfinite(share)
                or abs(area - count * cell) > max(1e-8, area * 1e-12)
                or abs(share - count / n) > 1e-12
            ):
                raise ValueError("Invalid categorical transition.")
            pairs.add((a, b))
            total += count
            changed += count * (a != b)
        if total != n or len(pairs) > 4096:
            raise ValueError("Transition counts do not partition support.")
        compare("changed_pixels", changed, 0, n)
        compare("changed_fraction", changed / n, 0, 1)
        compare("valid_area_m2", n * cell, 0)
        compare("paired_cells", n, 1, n)
    elif tool == "landcover_agreement":
        labels = result["classes"]
        matrix = result["confusion_matrix_reference_rows"]
        k = len(labels)
        if (
            not 2 <= k <= 64
            or len(set(labels)) != k
            or len(matrix) != k
            or any(len(row) != k for row in matrix)
        ):
            raise ValueError("Invalid confusion matrix.")
        for row in matrix:
            for count in row:
                integer(count, 0, n)
        a = np.asarray(matrix, dtype=np.int64)
        if int(a.sum()) != n:
            raise ValueError("Confusion matrix count mismatch.")
        observed = float(np.trace(a) / n)
        expected = float((a.sum(axis=0) / n) @ (a.sum(axis=1) / n))
        compare("overall_accuracy", observed, 0, 1)
        compare("paired_cells", n, 1, n)
        if expected < 1:
            compare("kappa", (observed - expected) / (1 - expected), -1, 1)
        elif result.get("kappa") is not None:
            raise ValueError("Undefined kappa.")
    elif tool == "raster_spatial_stat":
        if (
            result["permutations"] != params["permutations"]
            or result["neighborhood"] != params["neighborhood"]
        ):
            raise ValueError("Spatial experiment settings mismatch.")
        compare("valid_cells", n, 3, n)
        metrics["observed"] = number("observed")
        metrics["expected"] = number("expected")
        p = number("p_two_sided", 1 / (params["permutations"] + 1), 1)
        if (
            abs(
                p * (params["permutations"] + 1)
                - round(p * (params["permutations"] + 1))
            )
            > 1e-9
        ):
            raise ValueError("Invalid permutation p-value.")
        metrics.update(
            p_two_sided=p, undirected_edges=number("undirected_edges", 1, 4 * n)
        )
    elif tool == "raster_association":
        r = number("pearson_r", -1, 1)
        metrics["pearson_r"] = r
        compare("r_squared", r * r, 0, 1)
    elif tool == "raster_trend":
        compare("observations", len(cfg["bands"]), 4, 24)
        for k in (
            "ols_mean_per_day",
            "sen_mean_per_day",
            "mean_method_difference_per_day",
        ):
            metrics[k] = number(k, 0 if k.startswith("mean_method") else None)
        counts = {
            k: integer(result[k], 0, n)
            for k in ("increasing_pixels", "decreasing_pixels", "stable_pixels")
        }
        if sum(counts.values()) != n:
            raise ValueError("Trend classes do not partition support.")
        metrics.update(counts)
    elif tool == "raster_seasonal_break":
        eligible = integer(result["eligible_pixels"], 1, n)
        selected = integer(result["break_pixels"], 0, eligible)
        metrics.update(eligible_pixels=eligible, break_pixels=selected)
        compare("break_fraction", selected / eligible, 0, 1)
        compare("observations", len(cfg["bands"]), 12, 24)
    else:
        raise ValueError("Unknown raster verification.")
    return metrics
