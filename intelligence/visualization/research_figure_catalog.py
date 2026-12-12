"""Typed figure contracts for the complete Research Agent scientific tool catalog."""

BASE = {
    "elevation_map": ("terrain_morphology", "Elevation map"),
    "slope_map": ("terrain_morphology", "Slope map"),
    "elevation_distribution": ("terrain_morphology", "Elevation distribution"),
    "slope_distribution": ("terrain_morphology", "Slope distribution"),
    "aspect_rose": ("terrain_morphology", "Aspect rose diagram"),
    "multiscale_comparison": (
        "terrain_multiscale",
        "Multi-scale terrain comparison",
    ),
}
# kind: source tool, title, renderer family, exact evidence contract.
RECIPES = {
    "study_area_map": ("measure", "Study area boundary", "vector", "area"),
    "selected_features_map": (
        "spatial_select",
        "Selected spatial features",
        "vector",
        "results",
    ),
    "topology_issue_types": (
        "topology_qa",
        "Topology issues by type",
        "counts",
        "counts",
    ),
    "terrain_elevation_summary": (
        "terrain_summary",
        "Elevation statistics",
        "metric",
        ("m", ("elevation_min_m", "elevation_mean_m", "elevation_max_m")),
    ),
    "terrain_slope_summary": (
        "terrain_summary",
        "Slope statistics",
        "metric",
        ("degrees", ("mean_slope_deg", "maximum_slope_deg")),
    ),
    "slope_method_comparison": (
        "terrain_sensitivity",
        "Slope method comparison",
        "metric",
        ("degrees", ("horn_mean_slope_deg", "zt_mean_slope_deg")),
    ),
    "terrain_spatial_autocorrelation": (
        "terrain_autocorrelation",
        "Terrain spatial autocorrelation",
        "metric",
        ("Moran I", ("moran_i",)),
    ),
    "terrain_slope_uncertainty": (
        "terrain_uncertainty",
        "Mean slope uncertainty distribution",
        "histogram",
        ("realizations", "degrees"),
    ),
    "conditioning_terminal_cells": (
        "hydrology_conditioning",
        "DEM conditioning comparison",
        "metric",
        ("cells", ("before_terminal_cells", "after_terminal_cells")),
    ),
    "contributing_area_map": (
        "hydrology_flow",
        "Contributing area spatial distribution",
        "preview",
        None,
    ),
    "dominant_basin_map": (
        "hydrology_network",
        "Dominant basin membership",
        "preview",
        None,
    ),
    "drainage_network_counts": (
        "hydrology_network",
        "Drainage network counts",
        "metric",
        ("count", ("channel_cells", "channel_edges")),
    ),
    "routing_sensitivity": (
        "hydrology_sensitivity",
        "Routing method pair differences",
        "prefix",
        ("log1p difference", "log1p_difference_"),
    ),
    "runoff_water_balance": (
        "hydrology_runoff_scenario",
        "Event runoff water balance",
        "metric",
        (
            "m³",
            (
                "rainfall_volume_m3",
                "generated_runoff_volume_m3",
                "terminal_runoff_volume_m3",
            ),
        ),
    ),
    "relative_drainage_height_map": (
        "hydrology_hand",
        "Height above drainage",
        "preview",
        None,
    ),
    "scenario_water_depth_map": (
        "hydrology_diffusive_wave",
        "Scenario final water depth",
        "preview",
        None,
    ),
    "diffusive_wave_water_balance": (
        "hydrology_diffusive_wave",
        "Scenario volume conservation",
        "metric",
        ("m³", ("generated_volume_m3", "stored_volume_m3")),
    ),
    "distributed_runoff_volume": (
        "distributed_runoff",
        "Distributed rainfall and runoff volume",
        "metric",
        ("m³", ("rainfall_volume_m3", "runoff_volume_m3")),
    ),
    "spectral_classification_counts": (
        "spectral_index",
        "Spectral threshold cell counts",
        "metric",
        ("cells", ("valid_pixels", "classified_pixels")),
    ),
    "spectral_change_counts": (
        "spectral_change",
        "Spectral change cell counts",
        "metric",
        ("cells", ("gain_pixels", "loss_pixels")),
    ),
    "optical_index_map": (
        "optical_profile",
        "Calibrated optical index",
        "preview",
        None,
    ),
    "optical_index_quantiles": (
        "optical_profile",
        "Optical index quantiles",
        "metric",
        (
            "index",
            (
                "index_min",
                "index_p05",
                "index_median",
                "index_p95",
                "index_max",
            ),
        ),
    ),
    "optical_change_map": (
        "optical_change",
        "Optical index change",
        "preview",
        None,
    ),
    "optical_change_counts": (
        "optical_change",
        "Optical change partition",
        "metric",
        ("cells", ("gain_pixels", "stable_pixels", "loss_pixels")),
    ),
    "building_footprint_map": (
        "building_extraction",
        "Extracted candidate footprints",
        "vector",
        "features",
    ),
    "building_coverage": (
        "building_statistics",
        "Candidate footprint coverage",
        "coverage",
        ("retained_candidate_coverage_fraction",),
    ),
    "building_terrain_support": (
        "building_terrain",
        "Building terrain sampling support",
        "metric",
        ("candidates", ("valid_zones", "unavailable_zones")),
    ),
    "building_reference_counts": (
        "building_reference_validation",
        "Reference matching outcomes",
        "metric",
        ("objects", ("matched", "false_positives", "false_negatives")),
    ),
    "building_reference_scores": (
        "building_reference_validation",
        "Reference comparison scores",
        "optional_metric",
        ("fraction", ("precision", "recall", "f1")),
    ),
    "building_variant_counts": (
        "building_sensitivity",
        "Extraction variant candidate counts",
        "metric",
        ("candidates", ("first_candidates", "second_candidates")),
    ),
    "spatial_feature_types": (
        "spatial_statistics",
        "Selected feature geometry types",
        "counts",
        "sample_geometry_types",
    ),
    "network_topology_counts": (
        "network_topology",
        "Network topology counts",
        "metric",
        (
            "count",
            (
                "nodes",
                "edges",
                "directed_arcs",
                "weak_components",
                "isolated_nodes",
            ),
        ),
    ),
    "landscape_composition": (
        "landscape_metrics",
        "Landscape class composition",
        "class_rows",
        "cells",
    ),
    "landscape_patch_counts": (
        "landscape_metrics",
        "Landscape patches per class",
        "class_rows",
        "patches",
    ),
    "landcover_transition_matrix": (
        "landcover_transition",
        "Land-cover transition matrix",
        "transition",
        None,
    ),
    "landcover_agreement_matrix": (
        "landcover_agreement",
        "Map agreement matrix",
        "matrix",
        "confusion_matrix_reference_rows",
    ),
    "landcover_validation_matrix": (
        "landcover_classification",
        "Spatial out-of-fold confusion matrix",
        "matrix",
        "confusion_matrix",
    ),
    "landcover_validation_scores": (
        "landcover_classification",
        "Spatial out-of-fold classification scores",
        "metric",
        (
            "fraction",
            (
                "overall_accuracy",
                "majority_baseline_accuracy",
                "macro_recall",
                "macro_f1",
                "mean_iou",
            ),
        ),
    ),
    "spatial_statistic_comparison": (
        "raster_spatial_stat",
        "Observed and expected spatial statistic",
        "metric",
        ("statistic", ("observed", "expected")),
    ),
    "raster_correlation": (
        "raster_association",
        "Paired raster Pearson correlation",
        "metric",
        ("Pearson r", ("pearson_r",)),
    ),
    "temporal_trend_methods": (
        "raster_trend",
        "Temporal trend estimator comparison",
        "metric",
        ("source units/day", ("ols_mean_per_day", "sen_mean_per_day")),
    ),
    "temporal_trend_classes": (
        "raster_trend",
        "Temporal trend classes",
        "metric",
        ("cells", ("increasing_pixels", "stable_pixels", "decreasing_pixels")),
    ),
    "seasonal_break_support": (
        "raster_seasonal_break",
        "Seasonal break screening support",
        "metric",
        ("cells", ("eligible_pixels", "break_pixels")),
    ),
    "sar_coherence_map": (
        "sar_coherence",
        "SAR coherence spatial distribution",
        "preview",
        None,
    ),
    "hyperspectral_absorption_map": (
        "hyperspectral_absorption",
        "Hyperspectral absorption depth",
        "preview",
        None,
    ),
    "fused_estimate_map": (
        "sensor_fusion",
        "GLS fused estimate",
        "preview",
        None,
    ),
    "fused_uncertainty_summary": (
        "sensor_fusion",
        "Fusion uncertainty summary",
        "metric",
        (
            "source units",
            ("uncertainty_minimum", "uncertainty_mean", "uncertainty_maximum"),
        ),
    ),
    "kriging_prediction_map": (
        "raster_kriging",
        "Kriging prediction",
        "preview",
        None,
    ),
    "kriging_validation_error": (
        "raster_kriging",
        "Kriging leave-one-out errors",
        "metric",
        ("source units", ("loo_rmse", "loo_mae")),
    ),
    "spatial_regression_coefficients": (
        "spatial_error_model",
        "Spatial error regression coefficients",
        "coefficients",
        None,
    ),
    "local_hotspot_counts": (
        "raster_local_hotspots",
        "Local hotspot inference counts",
        "metric",
        (
            "cells",
            (
                "tested_pixels",
                "significant_pixels",
                "hot_pixels",
                "cold_pixels",
            ),
        ),
    ),
    "forecast_map": (
        "raster_forecast",
        "Forecast spatial estimate",
        "preview",
        None,
    ),
    "forecast_hindcast_series": (
        "raster_forecast",
        "Strictly future hindcast errors",
        "hindcast",
        None,
    ),
    "temporal_inference_support": (
        "raster_temporal_inference",
        "Temporal inference support",
        "metric",
        ("cells", ("tested_pixels", "significant_pixels")),
    ),
    "terrain_optical_validation": (
        "terrain_optical_association",
        "Spatially buffered predictive validation",
        "fold_rmse",
        None,
    ),
    "lidar_elevation_distribution": (
        "lidar_quality",
        "LiDAR return elevation distribution",
        "cloud_hist",
        "elevation",
    ),
    "lidar_point_map": (
        "lidar_quality",
        "LiDAR return elevation map",
        "cloud_map",
        None,
    ),
    "lidar_neighborhood_support": (
        "lidar_geometry",
        "LiDAR neighborhood support",
        "metric",
        ("returns", ("input_points", "valid_neighborhoods")),
    ),
    "lidar_roughness_distribution": (
        "lidar_geometry",
        "LiDAR local roughness distribution",
        "cloud_hist",
        "roughness",
    ),
    "lidar_canopy_support": (
        "lidar_canopy",
        "Ground-normalized canopy support",
        "metric",
        (
            "returns",
            (
                "supported_returns",
                "unsupported_returns",
                "negative_height_returns",
            ),
        ),
    ),
    "lidar_surface_volumes": (
        "lidar_surface_change",
        "Shared-cell surface volume changes",
        "metric",
        ("m³", ("gain_volume_m3", "loss_volume_m3", "net_volume_m3")),
    ),
    "lidar_registration_errors": (
        "lidar_registration",
        "Registration residual comparison",
        "metric",
        ("m", ("before_rmse_m", "after_rmse_m", "inlier_rmse_m")),
    ),
    "lidar_covariance_support": (
        "lidar_covariance_change",
        "Covariance change test support",
        "metric",
        (
            "cores",
            (
                "core_count",
                "tested_cores",
                "unsupported_cores",
                "fdr_significant_cores",
            ),
        ),
    ),
    "lidar_stream_support": (
        "lidar_stream_radius",
        "Streaming neighborhood support",
        "metric",
        ("point visits", ("input_points", "halo_point_visits")),
    ),
    "fusion_uncertainty_map": (
        "sensor_fusion",
        "Fusion standard uncertainty",
        "field",
        "uncertainty",
    ),
    "kriging_uncertainty_map": (
        "raster_kriging",
        "Kriging standard uncertainty",
        "field",
        "uncertainty",
    ),
    "spatial_regression_residual_map": (
        "spatial_error_model",
        "Spatial regression residual",
        "field",
        "residual",
    ),
    "forecast_uncertainty_map": (
        "raster_forecast",
        "Forecast standard deviation",
        "field",
        "uncertainty",
    ),
    "distributed_runoff_depth_map": (
        "distributed_runoff",
        "Effective runoff depth",
        "field",
        "depth",
    ),
    "optical_index_distribution": (
        "optical_profile",
        "Optical index distribution",
        "preview_hist",
        None,
    ),
    "optical_change_distribution": (
        "optical_change",
        "Optical index change distribution",
        "preview_hist",
        None,
    ),
    "sar_coherence_distribution": (
        "sar_coherence",
        "SAR coherence distribution",
        "preview_hist",
        None,
    ),
    "hyperspectral_absorption_distribution": (
        "hyperspectral_absorption",
        "Absorption depth distribution",
        "preview_hist",
        None,
    ),
    "fusion_estimate_distribution": (
        "sensor_fusion",
        "Fused estimate distribution",
        "preview_hist",
        None,
    ),
    "kriging_prediction_distribution": (
        "raster_kriging",
        "Kriging prediction distribution",
        "preview_hist",
        None,
    ),
    "forecast_distribution": (
        "raster_forecast",
        "Forecast estimate distribution",
        "preview_hist",
        None,
    ),
}
from .research_atlas_catalog import ATLAS, description, CURATED
from .research_native_catalog import NATIVE, BY_TOOL, NEW_DEFAULTS, description as native_description

LEGACY_REGISTRY = {**BASE, **{k: (v[0], v[1]) for k, v in RECIPES.items()}}
if set(LEGACY_REGISTRY) & set(ATLAS):
    raise RuntimeError("Duplicate scientific figure kind")
if set(NATIVE) & (set(LEGACY_REGISTRY) | set(ATLAS)):
    raise RuntimeError('Duplicate module-native figure kind')
REGISTRY = {
    **LEGACY_REGISTRY,
    **{k: (v[0], v[1]) for k, v in ATLAS.items()},
    **{k: (v[0], v[1]) for k, v in NATIVE.items()},
}
DEFAULTS = {}
for kind, (tool, _) in LEGACY_REGISTRY.items():
    DEFAULTS.setdefault(tool, []).append(kind)
for tool, kind in NEW_DEFAULTS.items():
    DEFAULTS[tool] = [kind]

# Stable spatial-first report policy. Do not change historical all_steps.
PROFESSIONAL_DEFAULTS = {
    "measure": ("native_aoi_geometry",),
    "terrain_summary": ("native_terrain_elevation_range",),
    "terrain_morphology": (
        "atlas_terrain_geomorphology_plate",
        "atlas_terrain_surface_mesh",
        "atlas_terrain_relief_contours",
    ),
    "terrain_multiscale": ("native_terrain_scale_spread",),
    "terrain_sensitivity": ("native_terrain_method_delta",),
    "terrain_uncertainty": (
        "atlas_slope_error_sd",
        "native_terrain_slope_ecdf",
    ),
    "terrain_autocorrelation": ("native_terrain_moran_null",),
    "terrain_surface_geometry": (
        "native_surface_ratio",
        "native_surface_twist",
    ),
    "terrain_horizon": (
        "native_horizon_sky_view",
        "native_horizon_direction_profile",
    ),
    "hydrology_conditioning": (
        "native_conditioning_signed_surface",
        "native_terrain_conditioning_terminals",
    ),
    "hydrology_flow": ("native_flow_log_map", "native_flow_concentration"),
    "hydrology_network": (
        "native_channel_directed_map",
        "atlas_basin_stream_overlay",
    ),
    "hydrology_sensitivity": ("native_routing_pair_plate",),
    "hydrology_hand": (
        "relative_drainage_height_map",
        "native_hand_exceedance",
    ),
    "hydrology_runoff_scenario": (
        "atlas_runoff_contributing_volume",
        "native_runoff_partition",
    ),
    "hydrology_diffusive_wave": (
        "scenario_water_depth_map",
        "native_inundation_footprint",
    ),
    "distributed_runoff": (
        "distributed_runoff_depth_map",
        "native_distributed_runoff_exceedance",
    ),
    "optical_profile": ("optical_index_map", "native_optical_index_zones"),
    "optical_change": (
        "atlas_optical_before_after_plate",
        "native_optical_change_sign",
    ),
    "spectral_index": ("native_spectral_threshold_partition",),
    "spectral_change": ("native_spectral_change_partition",),
    "building_extraction": (
        "building_footprint_map",
        "atlas_building_footprint_area",
    ),
    "building_statistics": ("native_building_union_partition",),
    "building_terrain": ("native_building_terrain_partition",),
    "building_reference_validation": ("native_building_match_outcomes",),
    "building_sensitivity": ("native_building_variant_delta",),
    "spatial_select": ("selected_features_map",),
    "spatial_statistics": ("native_spatial_inspection_partition",),
    "topology_qa": ("topology_issue_types",),
    "network_topology": (
        "native_network_geometry",
        "native_network_edge_length",
    ),
    "landscape_metrics": (
        "native_landscape_class_map",
        "native_landscape_composition_rank",
    ),
    "landcover_transition": (
        "native_landcover_before_after",
        "native_landcover_change_footprint",
        "native_landcover_transition_flows",
    ),
    "landcover_agreement": (
        "native_landcover_agreement_footprint",
        "native_landcover_agreement_recall",
    ),
    "landcover_classification": ("native_landcover_validation_recall",),
    "raster_spatial_stat": ("native_raster_stat_permutation",),
    "raster_association": ("native_raster_paired_density",),
    "raster_variogram": (
        "native_variogram_local_mean",
        "native_variogram_direction_curves",
    ),
    "raster_local_hotspots": ("native_hotspot_cluster_map",),
    "raster_trend": ("native_trend_sen_map", "native_trend_disagreement"),
    "raster_forecast": (
        "forecast_map",
        "forecast_uncertainty_map",
        "forecast_hindcast_series",
    ),
    "raster_seasonal_break": ("native_seasonal_break_map",),
    "raster_temporal_inference": (
        "native_temporal_adjusted_q_map",
        "native_temporal_significance_map",
    ),
    "raster_temporal_persistence": (
        "native_persistence_occupancy",
        "native_persistence_transitions",
        "native_persistence_timeline",
    ),
    "sar_coherence": ("sar_coherence_map", "native_sar_coherence_zones"),
    "hyperspectral_absorption": (
        "hyperspectral_absorption_map",
        "native_absorption_exceedance",
    ),
    "sensor_fusion": (
        "fused_estimate_map",
        "fusion_uncertainty_map",
        "atlas_fusion_bivariate_uncertainty",
    ),
    "raster_kriging": (
        "kriging_prediction_map",
        "kriging_uncertainty_map",
        "atlas_kriging_bivariate_uncertainty",
    ),
    "spatial_error_model": (
        "spatial_regression_residual_map",
        "native_regression_residual_sign",
    ),
    "terrain_optical_association": ("native_terrain_optical_fold_skill",),
    "lidar_quality": ("atlas_lidar_3d", "native_lidar_sample_height_sections"),
    "lidar_geometry": ("native_lidar_roughness_cumulative",),
    "lidar_canopy": ("native_lidar_canopy_partition",),
    "lidar_surface_change": ("native_lidar_surface_balance",),
    "lidar_registration": ("native_lidar_registration_delta",),
    "lidar_covariance_change": ("native_lidar_covariance_partition",),
    "lidar_stream_radius": ("native_lidar_stream_amplification",),
}
if set(PROFESSIONAL_DEFAULTS) != set(DEFAULTS):
    raise RuntimeError(
        "Professional figure policy must cover the complete tool registry"
    )
if any(
    not kinds
    or len(kinds) > 3
    or len(set(kinds)) != len(kinds)
    or any(REGISTRY.get(kind, (None,))[0] != tool for kind in kinds)
    for tool, kinds in PROFESSIONAL_DEFAULTS.items()
):
    raise RuntimeError("Invalid professional figure policy")

_NATIVE_MAP = {
    "geometry",
    "edge_length",
    "signed_map",
    "channels",
    "wet_map",
    "zones",
    "sign_map",
    "log_map",
    "support_map",
    "cloud_hex",
    "class_map",
    "fixed_map",
    "field_map",
}


def figure_category(kind):
    if kind in ATLAS:
        op = ATLAS[kind][3]
        if op.startswith("publication:"):
            grammar = op.split(":", 1)[1]
            if grammar in (
                "directional_variation",
                "neighbor_density",
                "variance_scale",
                "value_concentration",
                "coordinate_envelopes",
            ):
                return "scientific_statistic"
            if grammar in (
                "district_robust",
                "median_regions",
                "orthogonal_transects",
            ):
                return "spatial_composite"
            return "thematic_map"
        if op == "joint":
            return "scientific_statistic"
        if op in (
            "cloud_east",
            "cloud_north",
            "cloud3d",
            "terrain3d",
            "terrain_mesh",
            "forecast_cube",
            "terrain_sections",
            "geomorphology",
            "shading",
            "terrain_bivariate",
            "terrain_vectors",
            "terrain_inset",
            "basin_streams",
            "estimate_uncertainty",
            "optical_before_after",
            "forecast_plate",
            "profiles",
            "multiscale",
        ):
            return "spatial_composite"
        return "thematic_map"
    if kind in NATIVE:
        grammar = NATIVE[kind][2]
        if grammar in (
            "cloud_sections",
            "routing_plate",
            "terminal_map",
            "support_pair",
            "class_pair",
        ):
            return "spatial_composite"
        if grammar in _NATIVE_MAP:
            return "thematic_map"
        return "scientific_statistic"
    if kind in ("elevation_map", "slope_map") or (
        kind in RECIPES
        and RECIPES[kind][2] in ("vector", "preview", "field", "cloud_map")
    ):
        return "thematic_map"
    return "scientific_statistic"


def figure_inventory(receipts):
    from collections import Counter

    rendered = [r for r in receipts if r.get("status") == "rendered"]
    counts = Counter(figure_category(r["kind"]) for r in rendered)
    return {
        "rendered": len(rendered),
        "thematic_map": counts["thematic_map"],
        "spatial_composite": counts["spatial_composite"],
        "scientific_statistic": counts["scientific_statistic"],
        "not_applicable": sum(
            r.get("status") == "not_applicable" for r in receipts
        ),
    }


def public_registry(allowed_tools=None, *, kinds=None):
    return {
        kind: {
            **(
                description(kind)
                if kind in ATLAS
                else native_description(kind)
                if kind in NATIVE
                else {
                    "source_tool": tool,
                    "title": title,
                    "family": RECIPES[kind][2]
                    if kind in RECIPES
                    else "native_terrain",
                }
            ),
            "default_in_full_report": kind in DEFAULTS[tool],
            "default_in_professional_report": kind
            in PROFESSIONAL_DEFAULTS[tool],
            "eligible_in_professional_selection": True,
            "category": figure_category(kind),
        }
        for kind, (tool, title) in REGISTRY.items()
        if (allowed_tools is None or tool in allowed_tools)
        and (kinds is None or kind in kinds)
    }


def planning_registry(question, allowed_tools=None, required=()):
    """Search the entire eligible registry before constructing a bounded prompt.

    The fixed core is a fallback, not the candidate universe. An exact ID
    always survives retrieval, and semantic matches are ranked across all
    registered grammars (including the publication families).
    """
    from .research_figure_selection import ranked, explicit_kinds

    selected = set(required) | set(explicit_kinds(question))
    for tool, kinds in PROFESSIONAL_DEFAULTS.items():
        if allowed_tools is None or tool in allowed_tools:
            selected.update(kinds)
    # Preserve original explicit legacy choices and common tool examples.
    selected.update(
        k
        for k, (tool, _) in LEGACY_REGISTRY.items()
        if allowed_tools is None or tool in allowed_tools
    )
    candidates = ranked(question, allowed_tools)
    selected.update(k for k, score in candidates[:48] if score > 0)
    return public_registry(allowed_tools, kinds=selected)


def resolved_specs(plan):
    specs = [dict(x) for x in plan.get("figures", [])]
    policy = plan.get("figure_policy")
    if policy in ("all_steps", "professional"):
        defaults = (
            PROFESSIONAL_DEFAULTS if policy == "professional" else DEFAULTS
        )
        seen = {(x["kind"], x["source_step"]) for x in specs}
        for step in plan["steps"]:
            for kind in defaults[step["tool"]]:
                key = (kind, step["id"])
                if key not in seen:
                    specs.append({"kind": kind, "source_step": step["id"]})
                    seen.add(key)
    if len(specs) > 144:
        raise ValueError(
            "Scientific figure count exceeds bounded export budget."
        )
    return specs
