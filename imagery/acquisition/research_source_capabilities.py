"""Registered physical source capabilities and honest availability evidence.

Geographic extents are indicative, never authorization or a coverage test.
No metadata-only provider is treated as an operational download adapter.
"""

from copy import deepcopy

CAPABILITIES = {
    "public_dem": [
        {
            "provider": "usgs_3dep",
            "quantity": "bare_earth_elevation",
            "coverage": "United States regional coverage",
            "grid_spacing_m": [1, 3, 10],
            "access": "automatic",
            "native_resolution_verified": False,
        },
        {
            "provider": "copernicus_dem",
            "quantity": "surface_elevation_dsm",
            "coverage": "near-global land",
            "grid_spacing_m": [30, 90],
            "access": "automatic",
            "native_resolution_verified": False,
        },
    ],
    "single_optical_scene": [
        {
            "provider": "earth_search",
            "collection": "sentinel-2-c1-l2a",
            "quantity": "calibrated_boa_reflectance",
            "coverage": "global land observations",
            "native_resolution_m": [10, 20],
            "access": "automatic",
            "qa": "SCL",
        },
        {
            "provider": "earth_search",
            "collection": "sentinel-2-l2a",
            "quantity": "calibrated_boa_reflectance",
            "coverage": "global land observations",
            "native_resolution_m": [10, 20],
            "access": "automatic",
            "qa": "SCL",
        },
    ],
    "naip_rgb": [
        {
            "provider": "planetary_computer",
            "collection": "naip",
            "quantity": "native_aerial_rgb",
            "coverage": "United States NAIP coverage, varying survey years",
            "access": "automatic",
            "assembly": "single or complete native-grid mosaic",
        },
        {
            "provider": "earth_search",
            "collection": "naip",
            "quantity": "native_aerial_rgb",
            "coverage": "United States NAIP historical coverage",
            "access": "metadata_only_requester_pays",
            "assembly": "not authorized",
        },
    ],
    "native_lidar": [
        {
            "provider": "planetary_computer",
            "collection": "3dep-lidar-copc",
            "quantity": "native_classified_point_returns",
            "coverage": "United States regional survey coverage",
            "access": "automatic",
            "format": "COPC",
        },
        {
            "provider": "usgs_tnm",
            "collection": "usgs-tnm-laz",
            "quantity": "native_classified_point_returns",
            "coverage": "United States regional survey coverage",
            "access": "automatic",
            "format": "LAZ",
            "temporal_evidence": "tile metadata or authoritative work-unit acquisition interval",
        },
        {
            "provider": "washington_dnr",
            "collection": "washington-dnr-native",
            "quantity": "native_classified_point_returns",
            "coverage": "Washington regional surveys; project/AOI lookup",
            "access": "automatic_for_date_verified_fgdc_after_download_approval",
            "format": "ZIP/LAS/LAZ",
            "assembly": "native coverage, embedded horizontal/vertical CRS and exact crop required",
            "automatic_execution_eligible": False,
            "automatic_acquisition_supported": True,
            "unresolved_crs_policy": "operator_file_level_review_required",
        },
        {
            "provider": "regional_native_archive",
            "collection": "regional-native-lidar",
            "quantity": "native_classified_point_returns",
            "coverage": "Explicitly registered regional original survey files",
            "access": "operator_registered",
            "format": "LAS/LAZ",
            "temporal_evidence": "Vendor ground-observation metadata and operator-attested association",
        },
        {
            "provider": "noaa_digital_coast",
            "collection": "noaa-digital-coast-copc",
            "quantity": "native_classified_point_returns",
            "coverage": "Published NOAA regional point-cloud collections with STAC item catalogs",
            "access": "automatic",
            "format": "COPC",
            "assembly": "complete singleton footprint; independent native crop",
        },
        {
            "provider": "usgs_3dep_work_units",
            "quantity": "topographic_survey_metadata",
            "coverage": "United States work-unit polygons",
            "access": "metadata_only",
            "assembly": "native tile verification required",
        },
        {
            "provider": "noaa_interagency_elevation_inventory",
            "quantity": "topographic_survey_metadata",
            "coverage": "United States regional survey inventory",
            "access": "metadata_only",
            "assembly": "native tile verification required",
        },
    ],
    "oisst_timeseries": [
        {
            "provider": "noaa_ncei_final_daily_archive",
            "quantity": "analysed_sea_surface_temperature",
            "coverage": "global native daily grid; approved local ocean window",
            "native_resolution_degrees": 0.25,
            "access": "automatic",
            "temporal_evidence": "final daily NetCDF with original time and error field",
            "cache": "verified original global daily objects",
        },
        {
            "provider": "noaa_oisst",
            "quantity": "analysed_sea_surface_temperature",
            "coverage": "global ocean; adapter excludes polar/dateline and oversized windows",
            "native_resolution_degrees": 0.25,
            "access": "automatic",
            "temporal_evidence": "actual historical observations",
        },
    ],
}
CAPABILITIES["paired_optical_scenes"] = deepcopy(
    CAPABILITIES["single_optical_scene"]
)


def capabilities(mode, resolution=None):
    rows = deepcopy(CAPABILITIES.get(mode, []))
    if mode == "public_dem" and resolution is not None:
        # A requested grid spacing selects the registered physical source.
        # A DSM is never a silent replacement for a bare-earth DTM.
        for row in rows:
            row["matches_requested_grid"] = resolution in row["grid_spacing_m"]
            row["requires_new_physical_approval"] = not row[
                "matches_requested_grid"
            ]
    return rows


def availability(actions):
    """Separate source readiness from execution and independent accuracy."""
    rows = []
    for action in actions:
        status = action.get("status", "not_assessed")
        attempts = action.get("attempts") or []
        if status == "candidates_found":
            state = "catalog_verified"
        elif status == "ready_for_download_approval":
            state = "requires_download_and_physical_validation"
        elif status in (
            "dates_required",
            "resolution_required",
            "operator_input_required",
        ):
            state = "requires_operator_input"
        elif status == "catalog_timeout":
            state = "provider_unavailable"
        elif status in ("no_verified_candidate", "no_verified_pair"):
            state = (
                "provider_unavailable"
                if attempts
                and all(
                    a.get("status")
                    in (
                        "unavailable",
                        "provider_access_denied",
                        "provider_rate_limited",
                        "provider_service_error",
                        "provider_timeout",
                        "provider_transport_error",
                        "provider_http_error",
                    )
                    for a in attempts
                )
                else "no_verified_source"
            )
        else:
            state = "not_assessed"
        rows.append(
            {
                "role": action["role"],
                "mode": action["mode"],
                "state": state,
                "candidate_count": len(action.get("candidates", [])),
                "providers": capabilities(
                    action["mode"], action.get("resolution_m")
                ),
                "alternative_dates": deepcopy(
                    action.get("alternative_dates", [])
                ),
                "coverage": deepcopy(action.get("coverage", [])),
                "provider_diagnostics": deepcopy(
                    action.get("provider_diagnostics", [])
                ),
                "execution_authorized": False,
            }
        )
    return {
        "schema": "geofathom-source-availability-1",
        "roles": rows,
        "all_roles_ready": all(
            r["state"]
            in ("catalog_verified", "requires_download_and_physical_validation")
            for r in rows
        ),
        "execution_authorized": False,
        "qualification": "Catalog discovery and request readiness only; actual data and independent scientific accuracy are not certified.",
    }
