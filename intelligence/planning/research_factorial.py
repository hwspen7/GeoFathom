"""Bounded full 2x2 factorial sensitivity designs on verified common support."""

from itertools import product
from math import fsum, isfinite
import json

# Protocols are fixed in source; a factor level is a scenario, not a probability.
PROTOCOLS = {
    "runoff_factorial": (
        "hydrology_runoff_scenario",
        "rainfall_mm",
        (50.0, 100.0),
        "curve_number",
        (60.0, 80.0),
        {"conditioning": "fill"},
        "runoff_depth_mm",
        "mm",
    ),
    "routing_factorial": (
        "hydrology_flow",
        "routing",
        ("d8", "mfd"),
        "conditioning",
        ("none", "fill"),
        {"mfd_exponent": 1.1},
        "maximum_contributing_area_m2",
        "m2",
    ),
    "savi_factorial": (
        "optical_profile",
        "soil_l",
        (0.25, 0.75),
        "threshold",
        (0.2, 0.4),
        {"index": "savi"},
        "selected_fraction",
        "fraction",
    ),
}
QUALIFICATION = (
    "Full 2x2 descriptive factorial contrasts on verified common native support. "
    "No replication-based standard errors, significance, causation, calibration, "
    "independent accuracy or automatic method promotion."
)


def specification(family, max_jobs=4):
    if type(max_jobs) is not int or not 4 <= max_jobs <= 24:
        raise ValueError(
            "A complete factorial experiment requires a budget of 4 to 24 jobs."
        )
    tool, a, aa, b, bb, fixed, _, _ = PROTOCOLS[family]
    return {
        "title": "Factorial experiment: " + family.replace("_", " "),
        "steps": [
            {
                "id": "factorial_" + str(i),
                "tool": tool,
                "params": {**fixed, a: x, b: y},
            }
            for i, (x, y) in enumerate(product(aa, bb))
        ],
    }


def recognize(plan):
    if any(
        plan.get(k)
        for k in ("holdout", "optimization", "model_selection", "hypotheses")
    ):
        return None
    for family in PROTOCOLS:
        expected = specification(family)["steps"]
        actual = plan.get("steps", [])
        if len(actual) == 4 and all(
            a.get("id") == b["id"]
            and a.get("tool") == b["tool"]
            and a.get("params") == b["params"]
            and not a.get("depends_on")
            and not a.get("when")
            for a, b in zip(actual, expected)
        ):
            return family
    return None


def _hash(v):
    return (
        isinstance(v, str)
        and len(v) == 64
        and all(c in "0123456789abcdef" for c in v)
    )


def _number(v):
    try:
        return type(v) in (int, float) and isfinite(v)
    except OverflowError:
        return False


def evaluate(family, evidence):
    tool, a, aa, b, bb, _, metric, unit = PROTOCOLS[family]
    result = {
        "family": family,
        "tool": tool,
        "factors": [a, b],
        "metric": metric,
        "unit": unit,
        "status": "inconclusive",
        "arms": [],
        "contrasts": None,
        "qualification": QUALIFICATION,
    }

    def reject(reason):
        return {**result, "reason": reason}

    rows = []
    reference = None
    for step, (x, y) in zip(specification(family)["steps"], product(aa, bb)):
        row = evidence.get(step["id"])
        if not row or row.get("status") != "completed":
            return reject(
                "All four registered factorial arms must complete verification."
            )
        raw = row.get("result", {})
        m = row.get("metrics", {})
        source = raw.get("provenance", {}).get("source_sha256")
        support = raw.get("support_sha256")
        count = m.get("valid_pixels")
        cell = m.get("cell_area_m2")
        value = m.get(metric)
        if (
            not isinstance(source, dict)
            or not source
            or not all(_hash(v) for v in source.values())
            or not _hash(support)
            or not _hash(row.get("output_sha256"))
            or type(count) is not int
            or not 1 <= count <= 250000
            or not _number(cell)
            or cell <= 0
            or not _number(value)
        ):
            return reject(
                "Missing or invalid source, support or numerical evidence."
            )
        if (
            family == "runoff_factorial"
            and not 0 <= value <= x
            or family == "savi_factorial"
            and not 0 <= value <= 1
            or family == "routing_factorial"
            and not 0 < value <= count * cell * (1 + 1e-10)
        ):
            return reject("Observed metric violates physical bounds.")
        identity = (json.dumps(source, sort_keys=True), support, count, cell)
        if reference is None:
            reference = identity
        elif identity != reference:
            return reject(
                "Source bytes, native support, count or cell area differ."
            )
        rows.append(
            {
                "step": step["id"],
                "levels": {a: x, b: y},
                "value": value,
                "output_sha256": row["output_sha256"],
            }
        )
    v00, v01, v10, v11 = [r["value"] for r in rows]
    if family == "runoff_factorial" and (
        v10 < v00 or v11 < v01 or v01 < v00 or v11 < v10
    ):
        return reject(
            "Runoff must be nondecreasing with rainfall and curve number."
        )
    if family == "savi_factorial" and (v01 > v00 or v11 > v10):
        return reject(
            "SAVI selection must be nonincreasing with threshold at fixed soil L."
        )
    try:
        simple_a = [fsum([v10, -v00]), fsum([v11, -v01])]
        simple_b = [fsum([v01, -v00]), fsum([v11, -v10])]
        main_a = fsum([d / 2 for d in simple_a])
        main_b = fsum([d / 2 for d in simple_b])
        interaction = fsum([v11, -v10, -v01, v00])
    except (OverflowError, ValueError):
        return reject("Nonfinite factorial contrast.")
    if not all(
        _number(v) for v in [*simple_a, *simple_b, main_a, main_b, interaction]
    ):
        return reject("Nonfinite factorial contrast.")
    return {
        **result,
        "status": "descriptive_comparison",
        "arms": rows,
        "valid_pixels": reference[2],
        "support_sha256": reference[1],
        "contrasts": {
            "main_effects": {a: main_a, b: main_b},
            "simple_effects": {
                a: [
                    {"at": {b: level}, "difference": d}
                    for level, d in zip(bb, simple_a)
                ],
                b: [
                    {"at": {a: level}, "difference": d}
                    for level, d in zip(aa, simple_b)
                ],
            },
            "interaction_difference_of_differences": interaction,
        },
        "reason": "All four arms share source and native support; effects are high-minus-low contrasts.",
        "next_action": "Use the conditional effects to plan a separately approved experiment with additional levels or independent geographic replication. Do not extrapolate or tune on validation data.",
    }
