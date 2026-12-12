"""Constrained user parameters for guided workflows; structure remains fixed."""

from math import isfinite
from .research_plan import Plan, preset

# (parameter, steps, target field, integer, lower, upper)
RULES = {
    "drainage_screening": [
        (
            "stream_cells",
            ("height", "routing"),
            "stream_cells",
            True,
            1,
            250000,
        ),
        (
            "height_threshold_m",
            ("height",),
            "height_threshold_m",
            False,
            0,
            1000,
        ),
    ],
    "hydrology_research": [
        ("stream_cells", ("network",), "stream_cells", True, 1, 250000),
        ("mfd_exponent", ("mfd",), "mfd_exponent", False, 0.5, 8),
    ],
    "natural_uncertainty": [
        (
            "sigma_m",
            ("offset", "independent", "correlated"),
            "sigma_m",
            False,
            0.001,
            100,
        ),
        (
            "samples",
            ("offset", "independent", "correlated"),
            "samples",
            True,
            20,
            128,
        ),
    ],
    "optical_ecology": [
        ("ndvi_threshold", ("vegetation",), "threshold", False, -1, 1)
    ],
    "natural_site_diagnosis": [
        (
            "block_cells",
            ("elevation_association", "drainage_association"),
            "block_cells",
            True,
            2,
            256,
        ),
        (
            "buffer_cells",
            ("elevation_association", "drainage_association"),
            "buffer_cells",
            True,
            0,
            16,
        ),
    ],
    "terrain_ecology": [
        (
            "block_cells",
            ("elevation", "slope", "drainage"),
            "block_cells",
            True,
            2,
            256,
        ),
        (
            "buffer_cells",
            ("elevation", "slope", "drainage"),
            "buffer_cells",
            True,
            0,
            16,
        ),
    ],
    "landcover_model": [
        ("block_cells", ("classifier",), "block_cells", True, 2, 256),
        ("buffer_cells", ("classifier",), "buffer_cells", True, 0, 16),
        ("trees", ("classifier",), "trees", True, 16, 128),
        ("min_leaf", ("classifier",), "min_leaf", True, 1, 100),
        (
            "max_training_cells",
            ("classifier",),
            "max_training_cells",
            True,
            200,
            50000,
        ),
    ],
    "raster_spatial": [
        ("permutations", ("moran", "geary"), "permutations", True, 19, 999)
    ],
    "raster_temporal": [
        ("slope_threshold", ("trend",), "slope_threshold", False, 0, 1e9)
    ],
    "lidar_research": [("neighbors", ("geometry",), "neighbors", True, 3, 64)],
}


def configured_preset(task, options=None):
    options = options or {}
    rules = {r[0]: r for r in RULES.get(task, [])}
    if set(options) - set(rules):
        raise ValueError("Unsupported parameter for selected guided workflow.")
    plan = preset(task)
    if not options:
        return plan
    data = plan.model_dump(mode="json")
    steps = {s["id"]: s for s in data["steps"]}
    for key, value in options.items():
        _, targets, field, integer, low, high = rules[key]
        if (
            type(value) not in (int, float)
            or not isfinite(value)
            or not low <= value <= high
            or (integer and int(value) != value)
        ):
            raise ValueError("Invalid guided parameter: " + key)
        for target in targets:
            steps[target]["params"][field] = (
                int(value) if integer else float(value)
            )
    return Plan.model_validate(data)
