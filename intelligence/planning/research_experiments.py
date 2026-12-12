"""Controlled one-factor experiments over verified native-grid research jobs."""

import math
import json

# Tool, varied parameter, preregistered levels, reported metric, units.
FAMILIES = {
    "routing": (
        "hydrology_flow",
        "routing",
        ("d8", "dinf", "mfd"),
        "maximum_contributing_area_m2",
        "m2",
    ),
    "connectivity": (
        "landscape_metrics",
        "connectivity",
        (4, 8),
        "patch_count",
        "count",
    ),
    "vegetation_threshold": (
        "optical_profile",
        "threshold",
        (0.2, 0.3, 0.4),
        "selected_fraction",
        "fraction",
    ),
    "spatial_neighborhood": (
        "raster_spatial_stat",
        "neighborhood",
        ("rook", "queen"),
        "observed",
        "statistic",
    ),
}
QUALIFICATION = (
    "Controlled descriptive sensitivity on identical verified native support; "
    "not significance, causality, independent accuracy or a method recommendation."
)


def _hash(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _params(family, level):
    if family == "routing":
        return {"routing": level, "conditioning": "fill", "mfd_exponent": 1.1}
    if family == "vegetation_threshold":
        return {"index": "ndvi", "threshold": level, "soil_l": 0.5}
    if family == "spatial_neighborhood":
        return {
            "statistic": "global_moran",
            "neighborhood": level,
            "permutations": 99,
            "seed": 42,
        }
    return {"connectivity": level}


def specification(family):
    """Fixed protocol; the first level is the explicit reference, not a winner."""
    tool, factor, levels, metric, unit = FAMILIES[family]
    return {
        "title": "Controlled experiment: " + family.replace("_", " "),
        "steps": [
            {
                "id": "experiment_" + str(i),
                "tool": tool,
                "params": _params(family, level),
            }
            for i, level in enumerate(levels)
        ],
    }


def recognize(plan):
    """Only exact protocol graphs qualify; do not infer preregistration post hoc."""
    if any(
        plan.get(k)
        for k in ("holdout", "optimization", "model_selection", "hypotheses")
    ):
        return None
    for family in FAMILIES:
        expected = specification(family)["steps"]
        actual = plan.get("steps", [])
        if len(actual) != len(expected):
            continue
        if all(
            a.get("id") == b["id"]
            and a.get("tool") == b["tool"]
            and a.get("params") == b["params"]
            and not a.get("depends_on")
            and not a.get("when")
            for a, b in zip(actual, expected)
        ):
            return family
    return None


def evaluate(family, evidence):
    """Evidence keyed by step ID, supplied only after existing job verification."""
    tool, factor, levels, metric, unit = FAMILIES[family]
    result = {
        "family": family,
        "tool": tool,
        "factor": factor,
        "metric": metric,
        "unit": unit,
        "reference_level": levels[0],
        "qualification": QUALIFICATION,
        "status": "inconclusive",
        "candidates": [],
    }
    rows = []
    reference = None
    for step, level in zip(specification(family)["steps"], levels):
        row = evidence.get(step["id"])
        if not row or row.get("status") != "completed":
            return {
                **result,
                "reason": "Every registered experiment arm must complete verification.",
            }
        raw, metrics = row.get("result", {}), row.get("metrics", {})
        sources = raw.get("provenance", {}).get("source_sha256")
        support = raw.get("support_sha256")
        count = metrics.get("valid_pixels")
        cell = metrics.get("cell_area_m2")
        value = metrics.get(metric)
        if (
            not isinstance(sources, dict)
            or not sources
            or not all(_hash(v) for v in sources.values())
            or not _hash(support)
            or not _hash(row.get("output_sha256"))
            or type(count) is not int
            or count <= 0
            or not _number(cell)
            or cell <= 0
            or not _number(value)
        ):
            return {
                **result,
                "reason": "Missing or invalid source, support, or numerical evidence.",
            }
        if (
            (family == "vegetation_threshold" and not 0 <= value <= 1)
            or (
                family == "connectivity"
                and (type(value) is not int or not 1 <= value <= count)
            )
            or (
                family == "routing"
                and not 0 < value <= count * cell * (1 + 1e-10)
            )
        ):
            return {
                **result,
                "reason": "Metric outside physical or categorical bounds.",
            }
        identity = (json.dumps(sources, sort_keys=True), support, count, cell)
        if reference is None:
            reference = identity
        elif identity != reference:
            return {
                **result,
                "reason": "Source bytes, valid-cell support or physical cell area differ.",
            }
        rows.append(
            {
                "step": step["id"],
                "level": level,
                "value": value,
                "output_sha256": row["output_sha256"],
            }
        )
    baseline = rows[0]["value"]
    if family in ("vegetation_threshold", "connectivity") and any(
        b["value"] > a["value"] for a, b in zip(rows, rows[1:])
    ):
        return {
            **result,
            "reason": "Monotonicity invariant violated on identical support.",
        }
    for row in rows:
        delta = row["value"] - baseline
        if not _number(delta):
            return {**result, "reason": "Nonfinite experiment difference."}
        row["difference_from_reference"] = delta
    return {
        **result,
        "status": "descriptive_comparison",
        "candidates": rows,
        "valid_pixels": reference[2],
        "support_sha256": reference[1],
        "reason": "All registered arms share verified inputs and native support. Differences quantify sensitivity only.",
    }
