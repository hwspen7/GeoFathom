"""Bounded adaptive recommendations; never optimize on the evaluation labels."""

import math
import numpy as np
from .research_fusion import splits

SPATIAL_TASKS = {"terrain_ecology", "natural_site_diagnosis", "landcover_model"}


def advice(task, plan, grids):
    """Geometry-only feasibility, independent of response values and labels."""
    rows = []
    if task in SPATIAL_TASKS:
        step = next(
            s
            for s in plan.steps
            if s.tool
            in ("terrain_optical_association", "landcover_classification")
        )
        grid = next(g for g in grids if g["step"] == step.id)
        h, w = grid["shape"]
        dx, dy = grid["resolution_m"]
        valid = np.ones((h, w), bool)
        current = step.params["block_cells"]
        buffer = step.params["buffer_cells"]
        folds = step.params["folds"]
        candidates = sorted(
            {
                current,
                max(2, current // 2),
                min(256, current * 2),
                max(2, min(256, min(h, w) // 3)),
            }
        )
        feasible = []
        for block in candidates:
            # Do not reduce the operator's validation buffer or number of folds.
            try:
                counts = [
                    (int(train.sum()), int(test.sum()))
                    for _, train, test in splits(valid, block, folds, buffer)
                ]
            except ValueError:
                continue
            if min(a for a, b in counts) < max(12, math.ceil(h * w * 0.1)):
                continue
            feasible.append(
                {
                    "options": {"block_cells": block, "buffer_cells": buffer},
                    "block_size_m": [block * dx, block * dy],
                    "buffer_size_m": [buffer * dx, buffer * dy],
                    "minimum_training_cells": min(a for a, b in counts),
                    "minimum_validation_cells": min(b for a, b in counts),
                }
            )
        if not feasible:
            rows.append(
                {
                    "kind": "insufficient_geometry",
                    "message": "No tested spatial block width is geometrically viable with the approved buffer and folds. Enlarge the AOI or use an independently justified validation design; do not weaken the buffer to force a result.",
                    "candidates": [],
                }
            )
        else:
            rows.append(
                {
                    "kind": "spatial_design",
                    "message": "Candidate block widths satisfy a rectangular-window feasibility check without reducing the validation buffer. Actual AOI, NoData, cloud and label masks may still prevent valid folds. Choose scale from physical spatial dependence, not the best observed validation score.",
                    "candidates": feasible,
                }
            )
    elif task in ("hydrology_research", "drainage_screening"):
        step = next(
            s
            for s in plan.steps
            if s.tool in ("hydrology_network", "hydrology_hand")
        )
        grid = next(g for g in grids if g["step"] == step.id)
        dx, dy = grid["resolution_m"]
        current = step.params["stream_cells"]
        cells = grid["window_pixels"]
        candidates = [
            {
                "options": {"stream_cells": k},
                "contributing_area_m2": k * dx * dy,
            }
            for k in sorted(
                {max(1, current // 2), current, min(250000, current * 2)}
            )
            if k <= cells
        ]
        rows.append(
            {
                "kind": "drainage_scale"
                if candidates
                else "insufficient_geometry",
                "message": "Channel thresholds expressed as physical contributing area, using the native pixel area. These are sensitivity scenarios, not calibrated stream locations. A threshold above the window cell count cannot be supported; actual contributing area may be smaller.",
                "candidates": candidates,
            }
        )
    elif task == "natural_uncertainty":
        step = next(s for s in plan.steps if s.tool == "terrain_uncertainty")
        grid = next(g for g in grids if g["step"] == step.id)
        cells = grid["window_pixels"]
        dx, dy = grid["resolution_m"]
        from terrain.studio_geostatistics import gaussian_kernel

        corr = next(
            s
            for s in plan.steps
            if s.tool == "terrain_uncertainty"
            and s.params["error_model"] == "gaussian_spatial"
        )
        ky = gaussian_kernel(corr.params["correlation_length_m"], dy)
        kx = gaussian_kernel(corr.params["correlation_length_m"], dx)
        h, w = grid["shape"]
        cap = min(
            128,
            8_000_000 // cells,
            24_000_000 // ((h + 2 * len(ky) - 2) * (w + 2 * len(kx) - 2)),
        )
        candidates = [
            {"options": {"samples": k}, "ensemble_cell_steps": k * cells}
            for k in (20, 32, 64, 128)
            if k <= cap
        ]
        rows.append(
            {
                "kind": "ensemble_budget"
                if candidates
                else "insufficient_geometry",
                "message": "Sample counts fit the native and padded FFT work limits. DEM error standard deviation and correlation length require external justification; they are not estimated from this grid.",
                "candidates": candidates,
            }
        )
    return rows


def compare_predictors(items):
    """Strict common-support descriptive comparisons, not model selection."""
    if len(items) < 2:
        return None
    rows = [
        {
            "step": x["step"],
            "predictor": x["params"]["predictor"],
            "cv_skill": x["metrics"]["cv_skill"],
            "cv_rmse": x["metrics"]["cv_rmse"],
            "output_sha256": x["output_sha256"],
        }
        for x in items
    ]
    result = {
        "status": "not_comparable",
        "candidates": rows,
        "preferred_step": None,
        "qualification": "Exploratory comparison on the same within-scene spatial folds; no independent accuracy, significance or deployment claim.",
    }
    first = items[0]

    def design(x):
        return {k: v for k, v in x["params"].items() if k != "predictor"}

    for x in items:
        if (
            x["result"]["support_sha256"] != first["result"]["support_sha256"]
            or design(x) != design(first)
            or x["result"].get("provenance", {}).get("source_sha256")
            != first["result"].get("provenance", {}).get("source_sha256")
        ):
            return {
                **result,
                "reason": "Different source, valid-cell support or validation design; scores must not be ranked.",
            }
        a = x["result"]["fold_results"]
        b = first["result"]["fold_results"]
        if len(a) != len(b) or any(
            (u["fold"], u["train"], u["test"])
            != (v["fold"], v["train"], v["test"])
            or not math.isclose(
                u["baseline_sse"],
                v["baseline_sse"],
                rel_tol=1e-10,
                abs_tol=1e-12,
            )
            for u, v in zip(a, b)
        ):
            return {
                **result,
                "reason": "Spatial fold counts or baseline loss differ; scores must not be ranked.",
            }
    best = min(items, key=lambda x: x["metrics"]["cv_rmse"])
    if best["metrics"]["cv_skill"] <= 0:
        return {
            **result,
            "status": "stop_no_baseline_gain",
            "reason": "No candidate improves on the training-mean baseline. Do not promote a predictor.",
        }
    # Require a strictly lower error than the baseline and every competing
    # predictor in every held-out fold; this is a conservative descriptive
    # preference, not a statistical significance test.
    folds = best["result"]["fold_results"]

    def smaller(a, b):
        return a < b - max(1e-12, abs(b) * 1e-10)

    if not all(smaller(f["sse"], f["baseline_sse"]) for f in folds) or any(
        not all(
            smaller(f["sse"], g["sse"])
            for f, g in zip(folds, x["result"]["fold_results"])
        )
        for x in items
        if x is not best
    ):
        return {
            **result,
            "status": "inconclusive",
            "reason": "The lowest overall error is not consistently lower across every fold and candidate. Keep alternatives; obtain independent validation.",
        }
    return {
        **result,
        "status": "exploratory_preference",
        "preferred_step": best["step"],
        "reason": "This predictor has lower held-out squared error than the baseline and all compared candidates in every fold. Confirm on a separate region before choosing a deployed method.",
    }
