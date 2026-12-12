"""Guided, bounded task selection for the day-to-day geospatial copilot.

The language model selects a known task or abstains. It cannot configure
source identity, physical semantics, a numerical result or an execution.
The operator explicitly chooses whether to use the recommended preset.
"""

from typing import Literal
from pydantic import Field, model_validator
from .research_plan import Strict, preset, freeze_context
from .research_intelligence import capabilities, input_requirements, validate_capability
from storage.database import StorageError

TASKS = {
    "vector_review": (
        "Vector data quality",
        "Measure selected area, inspect existing vector features and topology; not a legal cadastral survey.",
    ),
    "site_assessment": (
        "Site terrain and features",
        "Measure area, summarize local features and DEM slope; not a suitability decision.",
    ),
    "terrain_research": (
        "Terrain method comparison",
        "Compare DEM slope methods and spatial structure.",
    ),
    "hydrology_research": (
        "Drainage and watersheds",
        "Native DEM morphology, conditioning, three routing methods and D8 drainage network; not event flooding.",
    ),
    "natural_uncertainty": (
        "Terrain uncertainty",
        "Compare scales, assumed DEM error models and routing sensitivity.",
    ),
    "drainage_screening": (
        "Relative drainage height",
        "HAND-style low relative height and routing sensitivity; not inundation prediction.",
    ),
    "optical_ecology": (
        "Vegetation and optical indices",
        "Calibrated single-date optical proxies using red, NIR, blue, green and SWIR bands; no biomass or species inference.",
    ),
    "landscape_research": (
        "Land cover and landscape change",
        "Compare native aligned class maps, patch structure and class transitions.",
    ),
    "terrain_ecology": (
        "Terrain–vegetation association",
        "Spatially buffered within-scene predictive association, not causality or a time trend.",
    ),
    "natural_site_diagnosis": (
        "Integrated landscape diagnostic",
        "Joint DEM, drainage and NDVI assessment with held-out predictive comparisons; single date.",
    ),
    "landcover_model": (
        "Land-cover model baseline",
        "Spatially buffered random-forest classification with class-specific out-of-fold and probability diagnostics; no independent regional accuracy claim.",
    ),
    "raster_spatial": (
        "Spatial autocorrelation",
        "Moran and Geary statistics of a continuous native raster.",
    ),
    "raster_temporal": (
        "Multi-date raster trend",
        "Descriptive OLS and Theil–Sen trends of the same variable on dated bands; not a future forecast.",
    ),
    "lidar_research": (
        "Point cloud geometry",
        "Quality and local geometry of a bounded XYZ or LAS cloud; not survey accuracy.",
    ),
    "network_review": (
        "Network topology",
        "Connectivity of a supplied, pre-noded vector network; not routing or traffic prediction.",
    ),
    "building_inventory": (
        "Building candidate inventory",
        "Operator-approved building model and candidate statistics; not validated building completeness.",
    ),
}
Task = Literal[
    "vector_review",
    "site_assessment",
    "terrain_research",
    "hydrology_research",
    "natural_uncertainty",
    "drainage_screening",
    "optical_ecology",
    "landscape_research",
    "terrain_ecology",
    "natural_site_diagnosis",
    "landcover_model",
    "raster_spatial",
    "raster_temporal",
    "lidar_research",
    "network_review",
    "building_inventory",
]


class Intent(Strict):
    status: Literal["recommended", "clarification", "unsupported"]
    task: Task | None = None
    clarification: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def coherent(self):
        if (self.status == "recommended") != (self.task is not None):
            raise ValueError("Only a recommendation has a workflow ID.")
        if self.status == "clarification":
            if (
                not self.clarification
                or not self.clarification.strip().endswith(("?", "？"))
            ):
                raise ValueError("A clarification must be a question.")
        elif self.clarification is not None:
            raise ValueError(
                "Clarification text is permitted only when asking a question."
            )
        return self


def task_catalog():
    return [
        {
            "id": key,
            "title": title,
            "scope": scope,
            "steps": [s.tool for s in preset(key).steps],
        }
        for key, (title, scope) in TASKS.items()
    ]


LABELS = {
    "dem": "Choose DEM and confirm metre elevations.",
    "image": "Choose source image.",
    "after_image": "Choose aligned after/reference image.",
    "optical_config": "Confirm reflectance, band roles and QA policy.",
    "raster_categorical": "Confirm categorical class raster and code meanings.",
    "raster_continuous": "Confirm continuous raster and units.",
    "raster_timeseries": "Confirm dated bands, units and acquisition days.",
    "building_models": "Choose an approved building model.",
    "network_layer": "Choose and confirm a pre-noded network layer.",
    "cloud": "Choose a project point cloud.",
}


def readiness(project, context, task, options=None):
    from .research_copilot_parameters import configured_preset

    candidate = configured_preset(task, options)
    available = capabilities(context)
    missing = input_requirements(available)
    requirements = sorted(
        {key for step in candidate.steps for key in missing[step.tool]}
    )
    from .research_optical import ROLES

    if available["optical_config"]:
        needed = {
            role
            for step in candidate.steps
            if step.tool
            in (
                "optical_profile",
                "optical_change",
                "terrain_optical_association",
            )
            for role in ROLES[step.params["index"]]
        }
        requirements.extend(
            "optical_role:" + role
            for role in sorted(needed - set(available["optical_roles"]))
        )
    title, scope = TASKS[task]
    base = {
        "task": task,
        "title": title,
        "scope": scope,
        "step_count": len(candidate.steps),
        "tools": [s.tool for s in candidate.steps],
        "missing": [
            {
                "key": key,
                "instruction": LABELS.get(
                    key,
                    "Confirm "
                    + key.replace("_", " ").replace(
                        "optical role:", "optical band role: "
                    )
                    + ".",
                ),
            }
            for key in requirements
        ],
        "qualification": "Readiness checks inputs and plan compatibility, not scientific accuracy or predicted success. Approval and runtime validation remain mandatory.",
    }
    if requirements:
        return {**base, "status": "needs_inputs"}
    try:
        validate_capability(candidate, available)
        # Freeze checks actual selected asset bytes, geometry, coverage, band
        # counts and metadata; no analysis jobs are submitted.
        frozen = freeze_context(project, context, candidate)
        from .research_preflight import check

        grids = check(candidate, frozen)
    except (ValueError, StorageError, OSError, TypeError, KeyError) as error:
        # Diagnostics remain local to the authenticated operator.
        return {
            **base,
            "status": "incompatible_inputs",
            "diagnostic": str(error)[:300],
        }
    from .research_adaptive import advice

    return {
        **base,
        "status": "ready_for_review",
        "sources": sorted(
            set(frozen.get("assets", {})) | set(frozen.get("cloud_assets", {}))
        ),
        "native_grids": grids,
        "adaptive_advice": advice(task, candidate, grids),
    }
