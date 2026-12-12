"""Scientific atlas catalog: physical source fields × distinct spatial analyses.

A recipe is a scientific variable and a defined analysis, not a color or
layout variant. Existing default report contracts remain immutable.
"""

# field key: (source tool, quantity, evidence selector, unit)
FIELDS = {
    "elevation": ("terrain_morphology", "Elevation", "terrain:elevation", "m"),
    "slope": ("terrain_morphology", "Slope", "terrain:slope", "degrees"),
    "tri": (
        "terrain_morphology",
        "Terrain ruggedness index",
        "terrain:tri",
        "m",
    ),
    "tpi": ("terrain_morphology", "Terrain position index", "terrain:tpi", "m"),
    "laplacian": (
        "terrain_morphology",
        "Elevation Laplacian",
        "terrain:curvature",
        "1/m",
    ),
    "plan_curvature": (
        "terrain_morphology",
        "Plan curvature",
        "terrain:plan_curvature",
        "1/m",
    ),
    "profile_curvature": (
        "terrain_morphology",
        "Profile curvature",
        "terrain:profile_curvature",
        "1/m",
    ),
    "east_grade": (
        "terrain_morphology",
        "Eastward elevation gradient",
        "terrain:east",
        "m/m",
    ),
    "north_grade": (
        "terrain_morphology",
        "Northward elevation gradient",
        "terrain:north",
        "m/m",
    ),
    "contributing_area": (
        "hydrology_flow",
        "Contributing area",
        "preview",
        None,
    ),
    "hand": ("hydrology_hand", "Height above drainage", "preview", None),
    "water_depth": (
        "hydrology_diffusive_wave",
        "Scenario water depth",
        "preview",
        None,
    ),
    "optical_index": (
        "optical_profile",
        "Calibrated optical index",
        "preview",
        None,
    ),
    "optical_change": (
        "optical_change",
        "Calibrated optical index change",
        "preview",
        None,
    ),
    "sar_coherence": ("sar_coherence", "SAR coherence", "preview", None),
    "absorption": (
        "hyperspectral_absorption",
        "Hyperspectral absorption depth",
        "preview",
        None,
    ),
    "fusion_estimate": ("sensor_fusion", "Fused estimate", "preview", None),
    "fusion_uncertainty": (
        "sensor_fusion",
        "Fusion standard uncertainty",
        "field:uncertainty",
        None,
    ),
    "kriging_prediction": (
        "raster_kriging",
        "Kriging prediction",
        "preview",
        None,
    ),
    "kriging_uncertainty": (
        "raster_kriging",
        "Kriging standard uncertainty",
        "field:uncertainty",
        None,
    ),
    "regression_residual": (
        "spatial_error_model",
        "Spatial regression residual",
        "field:residual",
        None,
    ),
    "forecast": ("raster_forecast", "Forecast estimate", "preview", None),
    "forecast_uncertainty": (
        "raster_forecast",
        "Forecast standard deviation",
        "field:uncertainty",
        None,
    ),
    "runoff_depth": (
        "distributed_runoff",
        "Effective runoff depth",
        "field:depth",
        None,
    ),
}
# No palette choices are counted. All neighborhood calculations require
# complete valid support and use explicit odd square windows.
OPERATORS = {
    "contours": (
        "Isolines and native field",
        "Native field with isolines on supported cell centers",
    ),
    "percentile": (
        "Spatial percentile rank",
        "Empirical midrank percentile on all finite source cells",
    ),
    "median_departure": (
        "Departure from AOI median",
        "Source value minus global finite-cell median",
    ),
    "local_mean": ("5 × 5 local mean", "Mean of 25 complete native cells"),
    "local_sd": (
        "5 × 5 local variability",
        "Population standard deviation of 25 complete cells",
    ),
    "local_iqr": (
        "5 × 5 interquartile range",
        "75th minus 25th percentile of 25 complete cells",
    ),
    "local_mad": (
        "5 × 5 median absolute deviation",
        "Median absolute deviation about the local median",
    ),
    "local_range": (
        "5 × 5 local range",
        "Maximum minus minimum over 25 complete cells",
    ),
    "mean_residual": ("Local mean residual", "Center minus 5 × 5 mean"),
    "median_residual": ("Local median residual", "Center minus 5 × 5 median"),
    "gradient": (
        "Spatial gradient magnitude",
        "Magnitude of centered finite-difference gradient",
    ),
    "east_derivative": (
        "Eastward spatial derivative",
        "Centered eastward difference divided by grid distance",
    ),
    "north_derivative": (
        "Northward spatial derivative",
        "Centered northward difference divided by grid distance",
    ),
    "laplace": (
        "Spatial Laplacian",
        "Sum of second centered spatial derivatives",
    ),
    "local_moran": (
        "Descriptive local spatial association",
        "Global standardized center times mean eight-neighbor standardized value; no significance",
    ),
    "tail_patches": (
        "Connected extreme-value patches",
        "Signed projected area of connected low/high empirical decile patches",
    ),
    "multiscale": (
        "Multi-scale spatial decomposition",
        "Complete 3 × 3 and 9 × 9 means and their common-support difference",
    ),
    "profiles": (
        "Map and directional marginal profiles",
        "Native map plus exact row and column finite-cell means",
    ),
    "local_structure": (
        "Local gradient tensor anisotropy",
        "Dimensionless 5 × 5 complete-support gradient tensor eigenvalue contrast; zero-gradient windows undefined",
    ),
    "robust_local_departure": (
        "Robust local departure",
        "Center minus 5 × 5 median divided by 1.4826 MAD; zero MAD undefined; descriptive, not significance",
    ),
}

# kind -> (tool,title,field,operation)
ROBUST_FIELDS = {
    "elevation",
    "optical_change",
    "regression_residual",
    "fusion_estimate",
    "forecast",
}
ATLAS = {}
for field, (tool, quantity, selector, unit) in FIELDS.items():
    for op, (title, _) in OPERATORS.items():
        if op == "robust_local_departure" and field not in ROBUST_FIELDS:
            continue
        ATLAS["atlas_" + field + "_" + op] = (
            tool,
            quantity + " — " + title,
            field,
            op,
        )
    if selector.startswith("terrain:") and field not in ("elevation", "slope"):
        ATLAS["atlas_" + field + "_map"] = (
            tool,
            quantity + " map",
            field,
            "native",
        )
SPECIAL = {
    "atlas_slope_error_mean": (
        "terrain_uncertainty",
        "Ensemble mean slope departure from baseline",
        "evidence",
        "slope_error_mean",
    ),
    "atlas_slope_error_sd": (
        "terrain_uncertainty",
        "Pixelwise ensemble slope standard deviation",
        "evidence",
        "slope_error_sd",
    ),
    "atlas_routing_d8_dinf_difference": (
        "hydrology_sensitivity",
        "D8 versus D-infinity spatial routing difference",
        "evidence",
        "routing_d8_dinf",
    ),
    "atlas_routing_d8_mfd_difference": (
        "hydrology_sensitivity",
        "D8 versus MFD spatial routing difference",
        "evidence",
        "routing_d8_mfd",
    ),
    "atlas_routing_dinf_mfd_difference": (
        "hydrology_sensitivity",
        "D-infinity versus MFD spatial routing difference",
        "evidence",
        "routing_dinf_mfd",
    ),
    "atlas_stream_order_map": (
        "hydrology_network",
        "Native thresholded stream order",
        "evidence",
        "stream_order",
    ),
    "atlas_runoff_contributing_volume": (
        "hydrology_runoff_scenario",
        "Assumed event contributing runoff volume",
        "evidence",
        "contributing_volume",
    ),
    "atlas_terrain_aspect_sectors": (
        "terrain_morphology",
        "Compass aspect sectors and flats",
        "elevation",
        "aspect",
    ),
    "atlas_terrain_relief_contours": (
        "terrain_morphology",
        "Multi-direction shaded relief and elevation contours",
        "elevation",
        "relief",
    ),
    "atlas_terrain_multidirectional_shading": (
        "terrain_morphology",
        "Four illumination directions and composite relief",
        "elevation",
        "shading",
    ),
    "atlas_terrain_geomorphology_plate": (
        "terrain_morphology",
        "Geomorphology atlas plate",
        "elevation",
        "geomorphology",
    ),
    "atlas_terrain_3d": (
        "terrain_morphology",
        "Three-dimensional native elevation sample",
        "elevation",
        "terrain3d",
    ),
    "atlas_terrain_elevation_slope_joint": (
        "terrain_morphology",
        "Joint elevation and slope distribution",
        "elevation",
        "joint",
    ),
    "atlas_basin_boundary": (
        "hydrology_network",
        "Dominant basin boundary and native membership",
        "basin",
        "basin",
    ),
    "atlas_building_centroid_density": (
        "building_extraction",
        "Candidate representative-point counts per projected grid cell",
        "vector",
        "centroids",
    ),
    "atlas_building_footprint_area": (
        "building_extraction",
        "Candidate footprint area by geometry",
        "vector",
        "footprint_area",
    ),
    "atlas_selected_feature_density": (
        "spatial_select",
        "Selected feature representative-point counts",
        "vector",
        "centroids",
    ),
    "atlas_lidar_3d": (
        "lidar_quality",
        "Three-dimensional LiDAR return sample",
        "cloud",
        "cloud3d",
    ),
    "atlas_lidar_east_section": (
        "lidar_quality",
        "LiDAR sample east–elevation projection",
        "cloud",
        "cloud_east",
    ),
    "atlas_lidar_north_section": (
        "lidar_quality",
        "LiDAR sample north–elevation projection",
        "cloud",
        "cloud_north",
    ),
}
ATLAS.update(SPECIAL)
COMPOSITE = {
    "atlas_terrain_bivariate_elevation_slope": (
        "terrain_morphology",
        "Bivariate elevation and slope",
        "composition",
        "terrain_bivariate",
    ),
    "atlas_terrain_surface_mesh": (
        "terrain_morphology",
        "Physical-scale three-dimensional terrain mesh",
        "composition",
        "terrain_mesh",
    ),
    "atlas_terrain_native_sections": (
        "terrain_morphology",
        "Native elevation transect plate",
        "composition",
        "terrain_sections",
    ),
    "atlas_terrain_gradient_vectors": (
        "terrain_morphology",
        "Down-gradient vector field over slope",
        "composition",
        "terrain_vectors",
    ),
    "atlas_terrain_detail_inset": (
        "terrain_morphology",
        "Elevation and steepest-neighborhood inset",
        "composition",
        "terrain_inset",
    ),
    "atlas_basin_stream_overlay": (
        "hydrology_network",
        "Dominant basin and native stream-order overlay",
        "composition",
        "basin_streams",
    ),
    "atlas_fusion_bivariate_uncertainty": (
        "sensor_fusion",
        "Fused estimate and uncertainty bivariate map",
        "composition",
        "estimate_uncertainty",
    ),
    "atlas_kriging_bivariate_uncertainty": (
        "raster_kriging",
        "Kriging estimate and uncertainty bivariate map",
        "composition",
        "estimate_uncertainty",
    ),
    "atlas_forecast_bivariate_uncertainty": (
        "raster_forecast",
        "Forecast and uncertainty bivariate map",
        "composition",
        "estimate_uncertainty",
    ),
    "atlas_optical_before_after_plate": (
        "optical_change",
        "Co-registered optical before, after and difference plate",
        "composition",
        "optical_before_after",
    ),
    "atlas_forecast_observation_plate": (
        "raster_forecast",
        "Dated observation and forecast map plate",
        "composition",
        "forecast_plate",
    ),
    "atlas_forecast_time_cube": (
        "raster_forecast",
        "Discrete observation and forecast space-time cube",
        "composition",
        "forecast_cube",
    ),
}
ATLAS.update(COMPOSITE)
from .research_spatial_publication_catalog import build as publication_recipes, GRAMMARS

PUBLICATION = publication_recipes(FIELDS)
if set(PUBLICATION) & set(ATLAS):
    raise RuntimeError("Duplicate spatial publication figure kind")
ATLAS.update(PUBLICATION)

# Explicit curated selections. The full registry is selectable, not blindly
# appended to all_steps (which would break historical sealed reports).
CURATED = {
    "terrain_morphology": (
        "atlas_terrain_geomorphology_plate",
        "atlas_terrain_relief_contours",
        "atlas_terrain_aspect_sectors",
        "atlas_terrain_3d",
        "atlas_terrain_elevation_slope_joint",
        "atlas_elevation_profiles",
        "atlas_slope_local_sd",
        "atlas_tpi_map",
        "atlas_tri_map",
        "atlas_laplacian_map",
        "atlas_elevation_multiscale",
    ),
    "hydrology_flow": (
        "atlas_contributing_area_contours",
        "atlas_contributing_area_percentile",
        "atlas_contributing_area_tail_patches",
    ),
    "hydrology_network": ("atlas_basin_boundary", "atlas_stream_order_map"),
    "terrain_uncertainty": ("atlas_slope_error_mean", "atlas_slope_error_sd"),
    "hydrology_sensitivity": (
        "atlas_routing_d8_dinf_difference",
        "atlas_routing_d8_mfd_difference",
        "atlas_routing_dinf_mfd_difference",
    ),
    "hydrology_runoff_scenario": ("atlas_runoff_contributing_volume",),
    "hydrology_hand": ("atlas_hand_percentile", "atlas_hand_profiles"),
    "hydrology_diffusive_wave": (
        "atlas_water_depth_percentile",
        "atlas_water_depth_tail_patches",
    ),
    "optical_profile": (
        "atlas_optical_index_contours",
        "atlas_optical_index_percentile",
        "atlas_optical_index_local_sd",
        "atlas_optical_index_tail_patches",
    ),
    "optical_change": (
        "atlas_optical_change_median_departure",
        "atlas_optical_change_tail_patches",
        "atlas_optical_change_profiles",
    ),
    "building_extraction": (
        "atlas_building_centroid_density",
        "atlas_building_footprint_area",
    ),
    "spatial_select": ("atlas_selected_feature_density",),
    "lidar_quality": (
        "atlas_lidar_3d",
        "atlas_lidar_east_section",
        "atlas_lidar_north_section",
    ),
}
for field, (tool, quantity, selector, unit) in FIELDS.items():
    if tool not in CURATED:
        CURATED[tool] = ()
    if tool in (
        "sensor_fusion",
        "raster_kriging",
        "spatial_error_model",
        "raster_forecast",
        "distributed_runoff",
        "sar_coherence",
        "hyperspectral_absorption",
    ):
        CURATED[tool] += tuple(
            "atlas_" + field + "_" + op
            for op in ("percentile", "profiles", "tail_patches")
        )

# New studies favor spatially composed products. Keep existing sealed
# report defaults unchanged, and make every composite explicitly selectable.
for kind, (tool, _, _, _) in COMPOSITE.items():
    CURATED[tool] = (*CURATED.get(tool, ()), kind)

for field in ("elevation", "optical_change", "sar_coherence"):
    tool = FIELDS[field][0]
    CURATED[tool] = (
        *CURATED.get(tool, ()),
        "atlas_" + field + "_local_structure",
    )


def curated_specs(tool, step):
    return [
        {"kind": kind, "source_step": step} for kind in CURATED.get(tool, ())
    ]


def description(kind):
    tool, title, field, op = ATLAS[kind]
    if op.startswith("publication:"):
        grammar = op.split(":", 1)[1]
        return {
            "source_tool": tool,
            "title": title,
            "family": "spatial_publication",
            "field": field,
            "operation": grammar,
            "definition": GRAMMARS[grammar][1],
            "default_in_full_report": False,
            "requires_native_spatial_evidence": True,
        }
    return {
        "source_tool": tool,
        "title": title,
        "family": "scientific_cartography",
        "field": field,
        "operation": op,
        "definition": OPERATORS[op][1] if op in OPERATORS else title,
        "default_in_full_report": False,
        "requires_native_spatial_evidence": True,
    }
