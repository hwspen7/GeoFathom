"""Reviewed real-data protocol catalog; no synthetic or substitute input generation."""

from .research_plan import Plan, ResearchContext, TOOLS
from .research_intelligence import capabilities, input_requirements, validate_capability

# Profiles partition the entire registry. A profile describes input semantics,
# not just the number of bands. Each target gets its own sealed execution plan.
PROFILES = {
    "area": ("measure",),
    "dem": (
        "terrain_summary",
        "terrain_surface_geometry",
        "terrain_horizon",
        "terrain_morphology",
        "terrain_multiscale",
        "terrain_uncertainty",
        "terrain_sensitivity",
        "terrain_autocorrelation",
        "hydrology_conditioning",
        "hydrology_flow",
        "hydrology_network",
        "hydrology_hand",
        "hydrology_runoff_scenario",
        "hydrology_sensitivity",
        "hydrology_diffusive_wave",
    ),
    "optical": ("optical_profile",),
    "optical_pair": ("optical_change",),
    "spectral": ("spectral_index",),
    "spectral_pair": ("spectral_change",),
    "terrain_optical": ("terrain_optical_association",),
    "building": (
        "building_extraction",
        "building_statistics",
        "building_sensitivity",
    ),
    "building_dem": ("building_terrain",),
    "building_reference": ("building_reference_validation",),
    "vector": ("spatial_select", "spatial_statistics", "topology_qa"),
    "network": ("network_topology",),
    "cloud": ("lidar_quality", "lidar_geometry"),
    "cloud_stream": ("lidar_stream_radius",),
    "cloud_ground": ("lidar_canopy",),
    "cloud_pair": (
        "lidar_surface_change",
        "lidar_registration",
        "lidar_covariance_change",
    ),
    "categorical": ("landscape_metrics",),
    "categorical_pair": ("landcover_transition",),
    "categorical_reference": ("landcover_agreement",),
    "landcover_training": ("landcover_classification",),
    "continuous": (
        "raster_spatial_stat",
        "raster_local_hotspots",
        "raster_variogram",
    ),
    "continuous_pair": ("raster_association",),
    "temporal": (
        "raster_trend",
        "raster_forecast",
        "raster_temporal_persistence",
    ),
    "seasonal": ("raster_seasonal_break", "raster_temporal_inference"),
    "rainfall_cn": ("distributed_runoff",),
    "sar_complex": ("sar_coherence",),
    "hyperspectral": ("hyperspectral_absorption",),
    "fusion_uncertainty": ("sensor_fusion",),
    "kriging_observations": ("raster_kriging",),
    "spatial_regression": ("spatial_error_model",),
}
REQUIREMENTS = {
    "area": "Surveyed or mapped polygon AOI",
    "dem": "Meter-valued projected DEM or DSM, with documented elevation semantics",
    "optical": "Calibrated optical reflectance and documented quality mask",
    "optical_pair": "Two different acquisitions of aligned calibrated reflectance and quality masks",
    "spectral": "Calibrated, pre-screened full-image red/NIR or green/NIR bands",
    "spectral_pair": "Aligned pre-screened full-image red/NIR reflectance from different dates",
    "terrain_optical": "DEM explicitly aligned to calibrated optical native analysis grid",
    "building": "Georeferenced high-resolution imagery and installed compatible model",
    "building_dem": "High-resolution imagery, compatible model and meter DEM",
    "building_reference": "High-resolution imagery, model and independently reviewed complete reference footprints",
    "vector": "Nonempty georeferenced project features",
    "network": "Reviewed pre-noded directed or bidirectional network line layer",
    "cloud": "Georeferenced real XYZ/LAS/LAZ with metric coordinates and known vertical datum",
    "cloud_stream": "Georeferenced LAS/LAZ with documented metric datum",
    "cloud_ground": "Canopy returns and separately identified classified ground returns on the same datum",
    "cloud_pair": "Overlapping surveys on the same metric CRS and vertical datum, with documented uncertainty",
    "categorical": "Real positive integer land-cover class raster",
    "categorical_pair": "Two aligned dated class maps with the same class legend",
    "categorical_reference": "Aligned class map and independent comparison map with common class legend",
    "landcover_training": "Calibrated reflectance and aligned reviewed positive class labels",
    "continuous": "One continuous physical raster band",
    "continuous_pair": "Two aligned physically defined continuous bands in one raster",
    "temporal": "4-24 real dated aligned observations; forecast requires future holdout support",
    "seasonal": "Regular dated observations (at least 12 for seasonal breaks), with documented period",
    "rainfall_cn": "Two ordered bands: rainfall depth in mm and documented curve number",
    "sar_complex": "Four co-registered complex SLC bands: master real/imaginary, slave real/imaginary",
    "hyperspectral": "6-24 calibrated reflectance bands with ordered wavelengths in nm",
    "fusion_uncertainty": "Two estimates of the same physical quantity and two documented standard deviation bands",
    "kriging_observations": "Finite target template and sparse real observations; distinguish withheld samples from independent survey evidence",
    "spatial_regression": "Response and 1-4 aligned predictor bands with documented semantics",
}
# Assumed scenario parameters are explicitly labeled; they are not observations.
DEFAULT_PARAMS = {
    "hydrology_flow": {"conditioning": "fill"},
    "hydrology_network": {"conditioning": "fill"},
    "hydrology_hand": {"conditioning": "fill"},
    "hydrology_sensitivity": {"conditioning": "fill"},
    "hydrology_runoff_scenario": {"rainfall_mm": 50.0, "curve_number": 75.0},
    "hydrology_diffusive_wave": {
        "rainfall_mm": 50.0,
        "curve_number": 75.0,
        "steps": 10,
    },
    "terrain_horizon": {"radius_cells": 4},
    "raster_variogram": {"max_lag": 4},
}
EXPLICIT = {
    "lidar_covariance_change": (
        "horizontal_sigma_m",
        "vertical_sigma_m",
        "registration_sigma_m",
    ),
    "raster_kriging": ("range_m", "sill"),
    "sensor_fusion": ("correlation",),
    "raster_seasonal_break": ("period",),
    "raster_temporal_persistence": ("threshold",),
}
POSITIVE_METRICS = {
    "spatial_select": "matching_features",
    "topology_qa": "checked_features",
    "building_extraction": "candidate_count",
    "building_statistics": "retained_candidates",
    "network_topology": "edges",
    "lidar_quality": "input_points",
}


def catalog():
    tools = [t for ts in PROFILES.values() for t in ts]
    if (
        len(tools) != len(set(tools))
        or set(tools) != set(TOOLS)
        or set(PROFILES) != set(REQUIREMENTS)
    ):
        raise ValueError(
            "Real protocol catalog does not match the scientific registry"
        )
    return [
        {
            "profile": p,
            "tools": list(ts),
            "source_requirements": REQUIREMENTS[p],
            "explicit_parameters": {
                t: list(EXPLICIT[t]) for t in ts if t in EXPLICIT
            },
        }
        for p, ts in PROFILES.items()
    ]


def step(id, tool, params=None, depends=None):
    return {
        "id": id,
        "tool": tool,
        "params": params or {},
        "depends_on": depends or [],
    }


def plan_for(tool, context, parameters=None):
    """Construct one target-specific DAG; dependencies are real executions."""
    if tool not in TOOLS:
        raise ValueError("Unknown real protocol tool")
    supplied = parameters or {}
    if not isinstance(supplied, dict):
        raise ValueError("Expected scientific parameter object")
    if set(EXPLICIT.get(tool, ())) - set(supplied):
        raise ValueError(
            "Missing reviewed parameters for "
            + tool
            + ": "
            + ", ".join(sorted(set(EXPLICIT[tool]) - set(supplied)))
        )
    params = {**DEFAULT_PARAMS.get(tool, {}), **supplied}
    if set(params) & {"source_step", "comparison_step"}:
        raise ValueError("Protocol dependency identities cannot be replaced")
    if tool in (
        "building_statistics",
        "building_terrain",
        "building_reference_validation",
        "building_sensitivity",
    ):
        steps = [
            step(
                "extract",
                "building_extraction",
                {"strategy": "single", "model_index": 0},
            )
        ]
        depends = ["extract"]
        params["source_step"] = "extract"
        if tool == "building_sensitivity":
            steps.append(
                step(
                    "alternate",
                    "building_extraction",
                    {
                        "strategy": "single",
                        "model_index": 0,
                        "probability_threshold": 0.6,
                    },
                )
            )
            depends.append("alternate")
            params["comparison_step"] = "alternate"
        steps.append(step("result", tool, params, depends))
    elif tool == "spatial_statistics":
        steps = [
            step("select", "spatial_select"),
            step(
                "result", tool, {**params, "source_step": "select"}, ["select"]
            ),
        ]
    else:
        steps = [step("result", tool, params)]
    plan = Plan.model_validate(
        {
            "title": tool.replace("_", " ").capitalize(),
            "steps": steps,
            "figure_policy": "professional",
        }
    )
    ctx = ResearchContext.model_validate(context)
    validate_capability(plan, capabilities(ctx))
    return plan


def positive_metrics(plan):
    return {
        s.id: POSITIVE_METRICS[s.tool]
        for s in plan.steps
        if s.tool in POSITIVE_METRICS
    }
