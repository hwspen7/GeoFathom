"""Curated spatial publication products with distinct numerical semantics.

A recipe binds one scientific quantity to a defined spatial question.
These are separate from overlapping moving-window atlas operators.
"""

EXTRA_FIELDS = {
    "surface_area_ratio": (
        "terrain_surface_geometry",
        "Surface to projected area ratio",
        "field:surface_area_ratio",
        "ratio",
    ),
    "surface_diagonal_difference": (
        "terrain_surface_geometry",
        "Triangulation diagonal disagreement",
        "field:surface_diagonal_difference",
        "m²",
    ),
    "surface_twist": (
        "terrain_surface_geometry",
        "Four-center nonplanarity",
        "field:surface_twist",
        "m",
    ),
    "horizon_sky_view": (
        "terrain_horizon",
        "Finite-radius horizontal sky-view fraction",
        "field:horizon_sky_view",
        "fraction",
    ),
    "horizon_maximum": (
        "terrain_horizon",
        "Maximum sampled horizon elevation",
        "field:horizon_maximum",
        "degrees",
    ),
    "horizon_range": (
        "terrain_horizon",
        "Directional horizon elevation range",
        "field:horizon_range",
        "degrees",
    ),
    "variogram_local_mean": (
        "raster_variogram",
        "Local four-neighbor semivariance",
        "field:variogram_local_mean",
        None,
    ),
    "variogram_local_contrast": (
        "raster_variogram",
        "Local directional semivariance contrast",
        "field:variogram_local_contrast",
        None,
    ),
    "persistence_occupancy": (
        "raster_temporal_persistence",
        "Selected acquisition occupancy",
        "field:persistence_occupancy",
        "fraction",
    ),
    "persistence_transitions": (
        "raster_temporal_persistence",
        "Adjacent acquisition transitions",
        "field:persistence_transitions",
        "count",
    ),
    "persistence_longest": (
        "raster_temporal_persistence",
        "Longest consecutive selected acquisitions",
        "field:persistence_longest",
        "count",
    ),
    "persistence_episodes": (
        "raster_temporal_persistence",
        "Observed selected-state episodes",
        "field:persistence_episodes",
        "count",
    ),
}
GRAMMARS = {
    "district_mean": (
        "Disjoint native district means",
        "Finite-cell means on nonoverlapping, explicitly sized native grid districts; not an interpolated field.",
    ),
    "district_sd": (
        "Within-district population variability",
        "Finite-cell population standard deviation within disjoint districts; no uncertainty inference.",
    ),
    "district_robust": (
        "District median and interquartile range plate",
        "Paired nonoverlapping district median and IQR, with original support retained.",
    ),
    "coordinate_envelopes": (
        "Orthogonal spatial quantile envelopes",
        "Exact native row and column 10th, 50th and 90th percentiles, no imputation of empty rows.",
    ),
    "directional_variation": (
        "Directional semivariance versus physical separation",
        "Empirical pair semivariance in four grid directions, up to eight physical offsets; not a fitted variogram.",
    ),
    "neighbor_density": (
        "Adjacent-cell joint distribution",
        "Every finite eastward and northward adjacent pair contributes to separate joint-density panels.",
    ),
    "discontinuity_edges": (
        "Native discontinuity edge network",
        "Exact shared edges of adjacent cells with nonzero contrast at or above the empirical 90th percentile; descriptive.",
    ),
    "median_regions": (
        "Median-defined connected regions and area spectrum",
        "Four-connected regions below versus at-or-above the native median, with projected area and region-size distribution.",
    ),
    "variance_scale": (
        "Spatial variance decomposition by district scale",
        "Population variance split into within- and between-district components on identical finite support.",
    ),
    "value_concentration": (
        "Nonnegative value concentration by occupied area",
        "Sorted nonnegative cell values versus equal-area cell fraction; descriptive concentration, not mass conservation or total physical load.",
    ),
    "orthogonal_transects": (
        "Native cross-section location and profiles",
        "Actual row and column with greatest finite-cell support; native center distances and NoData gaps retained.",
    ),
}


def build(base):
    all_fields = tuple(base) + tuple(EXTRA_FIELDS)
    base_fields = tuple(base)
    # Directional dependence and median regions are applied to primary
    # continuous fields rather than already-derived persistence counters.
    concentration = (
        "slope",
        "tri",
        "hand",
        "water_depth",
        "sar_coherence",
        "absorption",
        "fusion_uncertainty",
        "kriging_uncertainty",
        "forecast_uncertainty",
        "runoff_depth",
    )
    transects = tuple(
        k
        for k in all_fields
        if k
        not in (
            "east_grade",
            "north_grade",
            "persistence_episodes",
            "variogram_local_contrast",
        )
    )
    # Retain representative primary quantities for the two overlapping summaries.
    primary = (
        "elevation",
        "slope",
        "contributing_area",
        "hand",
        "water_depth",
        "optical_index",
        "optical_change",
        "runoff_depth",
    )
    focused = primary + tuple(EXTRA_FIELDS)
    selections = {
        "district_mean": all_fields,
        "district_sd": focused,
        "district_robust": base_fields,
        "coordinate_envelopes": focused,
        "directional_variation": base_fields,
        "neighbor_density": base_fields,
        "discontinuity_edges": all_fields,
        "median_regions": base_fields,
        "variance_scale": base_fields,
        "value_concentration": concentration,
        "orthogonal_transects": transects,
    }
    source = {**base, **EXTRA_FIELDS}
    products = {}
    for grammar, keys in selections.items():
        for key in keys:
            tool, quantity, _, _ = source[key]
            kind = "spatial_" + key + "_" + grammar
            products[kind] = (
                tool,
                quantity + " — " + GRAMMARS[grammar][0],
                key,
                "publication:" + grammar,
            )
    if len(products) != 274:
        raise RuntimeError("Unexpected spatial publication registry size")
    return products
