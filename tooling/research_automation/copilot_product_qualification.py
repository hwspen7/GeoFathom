"""Audit required product acceptance cases from actual JUnit reports.

Reports describe controlled engineering fixtures, not live LLM quality or
independent geospatial accuracy. Times are observed testcase wall times,
not interactive latency or GPU benchmarks.
"""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

REQUIRED = {
    "numerical_precision": [
        "test_terrain_stencils_preserve_stored_float32_relief",
        "test_late_valid_dates_do_not_lose_a_resolvable_trend",
        "test_shared_datum_preserves_gls_value_and_independent_noise",
        "test_terrain_fallback_agrees_with_stored_sample_oracle",
    ],
    "terrain_and_hydrology": [
        "test_natural_research_real_dem_hydrology_and_geomorphology",
        "test_drainage_height_and_runoff_real_research",
        "test_diffusive_wave_closed_domain_mass_and_flat_oracle",
    ],
    "uncertainty": ["test_natural_uncertainty_and_multiscale_real_workflow"],
    "optical_and_landscape": [
        "test_optical_ecology_real_calibrated_native_grid_and_common_change",
        "test_native_landscape_and_transition_actual_geotiffs",
    ],
    "spatial_and_temporal": [
        "test_native_spatial_and_temporal_actual_geotiffs",
        "test_advanced_raster_sar_fusion_and_forecast",
    ],
    "point_cloud": [
        "test_lidar_research_project_clouds_and_surface_change",
        "test_research_lidar_streaming_las_uses_native_aoi_and_exact_pairs",
    ],
    "cross_domain": [
        "test_cross_domain_optical_terrain_and_spatial_classification",
        "test_adaptive_natural_diagnosis_common_support_and_verified_comparison",
    ],
    "building_regression": [
        "test_real_multidomain_dag_with_reference_and_model_ensemble"
    ],
    "guided_intent_contract": [
        "test_guided_copilot_missing_inputs_and_real_execution",
        "test_guided_copilot_abstains_without_running_jobs",
    ],
    "recovery_and_security": [
        "test_production_approval_idempotent_concurrent_replay_and_project_isolation",
        "test_production_recovery_after_enqueue_before_publication",
        "test_production_retry_refuses_corrupted_successful_checkpoint",
        "test_vector_input_drift_fails_and_retries_keep_successful_checkpoint",
    ],
    "data_discovery": [
        "test_rejects_invalid_metadata",
        "test_request_bounds",
        "test_ranking_determinism_and_boundary",
        "test_duplicate_and_malformed_items",
        "test_sar_does_not_use_optical_cloud_gate",
        "test_empty_page_is_not_successful_data_acquisition",
        "test_research_discovery_api_metadata_only",
        "test_research_discovery_api_provider_failure",
    ],
    "raster_harmonization": [
        "test_nearest_class_codes_and_grid",
        "test_bilinear_plane_and_same_grid",
        "test_nodata_is_not_interpolated",
        "test_invalid_policy",
        "test_invalid_input_and_no_overwrite",
        "test_cross_crs_constant",
        "test_research_alignment_api_creates_unapproved_asset",
    ],
    "scientific_design": [
        "test_scientific_design_missing_data_then_prepare_same_graph",
        "test_scientific_design_abstention_and_clarification",
        "test_scientific_design_rejects_invalid_provider_after_one_repair",
        "test_scientific_design_parameter_requirements_and_conflicts",
    ],
    "controlled_experiment": [
        "test_controlled_protocol_and_deltas",
        "test_controlled_experiment_fails_closed",
        "test_controlled_experiment_invariants",
        "test_controlled_protocol_rejects_changed_design",
        "test_controlled_experiment_real_raster_workflow[routing]",
        "test_controlled_experiment_real_raster_workflow[connectivity]",
        "test_controlled_experiment_real_raster_workflow[vegetation_threshold]",
        "test_controlled_experiment_real_raster_workflow[spatial_neighborhood]",
    ],
    "factorial_experiments": [
        "test_factorial_exact_contrasts",
        "test_factorial_rejects_unverified_arm",
        "test_factorial_budget_never_truncates",
        "test_factorial_graph_identity",
        "test_factorial_physical_invariants",
        "test_factorial_real_raster_workflow[runoff_factorial]",
        "test_factorial_real_raster_workflow[routing_factorial]",
        "test_factorial_real_raster_workflow[savi_factorial]",
    ],
    "adaptive_campaign": [
        "test_campaign_linear_sampled_stop",
        "test_campaign_refines_nonlinear_axis_and_stops_at_budget",
        "test_campaign_savi_threshold_axis_and_tie_break",
        "test_campaign_rejects_incomplete_or_invalid_midpoint",
        "test_campaign_rejects_changed_graph",
        "test_campaign_rejects_unnecessary_quarter_round",
        "test_campaign_root_without_complete_evidence_is_inconclusive",
        "test_adaptive_campaign_real_dem_reuses_jobs_and_stops",
        "test_adaptive_campaign_real_savi_rejects_drift_and_concurrent_approval",
    ],
    "native_optical_stack": [
        "test_optical_stack_calibration_and_nested_qa",
        "test_optical_stack_same_asset_and_common_nodata",
        "test_optical_stack_rejects_invalid_inputs",
        "test_optical_stack_quality_scheme_parity",
        "test_research_native_optical_stack_api_and_ndvi",
    ],
    "public_acquisition_and_assembly": [
        "test_acquisition_rejects_unapproved_asset_url",
        "test_acquisition_stream_fails_closed",
        "test_acquisition_rejects_invalid_item",
        "test_acquisition_rejects_bad_metadata",
        "test_acquisition_invalid_file_cleanup",
        "test_acquisition_real_tiff_bytes_and_manifest",
        "test_acquisition_rejects_manifest_drift_without_output",
        "test_assembly_rejects_invalid_policy_or_input",
        "test_assembly_invalid_scl_code",
        "test_assembly_multiresolution_calibration_common_mask",
        "test_assembly_never_overwrites_input_or_output",
    ],
    "public_acquisition_and_assembly": [
        "test_acquisition_real_tiff_bytes_and_manifest",
        "test_acquisition_rejects_unapproved_asset_url",
        "test_acquisition_rejects_invalid_item",
        "test_acquisition_rejects_bad_metadata",
        "test_acquisition_stream_fails_closed",
        "test_acquisition_rejects_manifest_drift_without_output",
        "test_acquisition_invalid_file_cleanup",
        "test_assembly_multiresolution_calibration_common_mask",
        "test_assembly_rejects_invalid_policy_or_input",
        "test_assembly_never_overwrites_input_or_output",
        "test_assembly_invalid_scl_code",
        "test_research_public_acquisition_assembly_and_ndvi",
    ],
    "fusion_engine": [
        "test_radar_trend_uses_true_acquisition_times_instead_of_optical_pair_labels",
        "test_jacobian_covariance_matches_finite_difference_and_monte_carlo",
        "test_temporal_gls_matches_dense_independent_matrix_oracle_with_missingness",
        "test_multimodal_streaming_parallel_parity_and_joint_qa",
        "test_rejects_incompatible_semantics_before_output",
        "test_hash_drift_cancellation_disk_memory_and_atomic_output",
        "test_managed_job_snapshot_download_reuse_and_permissions",
    ],
    "trusted_multisource": [
        "test_metadata_preserves_physics_intervals_and_identity",
        "test_metadata_rejects_untrusted_or_ambiguous_assets",
        "test_download_verifies_bytes_and_strips_transient_access_token",
        "test_transfer_failure_has_no_partial_or_approved_output",
        "test_discovery_is_bounded_rejects_nonoverlap_and_validates_before_io",
        "test_project_api_auth_and_durable_acquisition_receipt",
        "test_legacy_rtc_catalog_without_optional_product_property_is_still_bound_to_scene",
        "test_classified_streaming_grid_retains_observed_support_and_noise_exclusion",
        "test_cloud_grid_failures_preserve_inputs_and_clean_staging",
        "test_project_cloud_to_raster_api_has_project_and_hash_isolation",
        "test_bounded_metric_target_from_wgs84_envelope",
        "test_invalid_or_unbounded_target_fails_before_creation",
    ],
    "independent_holdout_protocol": [
        "test_blocked_holdout_statistics_and_strict_geographic_acceptance",
        "test_fail_closed_on_missing_or_nonindependent_holdouts",
    ],
    "regional_preparation_and_calibration": [
        "test_joint_date_selection_finds_sparse_feasible_radar_series",
        "test_unique_sar_matching_retains_orbit_time_and_registered_platform_aliases",
        "test_same_platform_automatic_selection_and_frozen_plan",
        "test_plan_requires_complete_calibrated_eligible_observations",
        "test_catalog_does_not_follow_unapproved_pagination",
        "test_paired_mosaic_never_combines_bands_from_different_native_pieces",
        "test_partial_crop_decodes_actual_ranges_calibrates_and_never_requests_auxiliary_urls",
        "test_regional_register_is_atomic_idempotent_and_project_scoped",
        "test_managed_calibration_executes_downloads_registers_and_repeats",
        "test_spatially_independent_calibration_exports_random_and_persistent_errors",
        "test_reference_uncertainty_changes_coverage_without_changing_measured_error",
        "test_huge_common_datum_bias_cannot_destroy_small_trend_precision",
    ],
    "offline_maturity": [
        "test_bilingual_catalog_scopes",
        "test_offline_api_never_contacts_provider_or_launches_jobs",
        "test_nonlinear_forest_beats_linear_centroid_without_training_on_test",
        "test_verified_classification_checks_each_fold_and_reports_macro_metrics",
        "test_delayed_storm_preserves_event_mass_at_every_recorded_time",
        "test_bad_model_and_unresolved_solver_are_not_hidden_by_completion",
        "test_portable_model_and_halo_prediction_match_whole_native_image",
        "test_regional_multiband_source_becomes_valid_terrain_without_losing_mask_or_datum",
    ],
    "verified_delivery": [
        "test_native_preview_support_and_verified_evidence_endpoint",
        "test_copilot_assessment_distinguishes_execution_from_accuracy",
    ],
}
# Exact collected cardinalities for bounded adversarial protocol suites.
# A single passing parameterization must not satisfy an entire required family.
REQUIRED_CASE_COUNTS = {
    "test_late_valid_dates_do_not_lose_a_resolvable_trend": 2,
    "test_bilingual_catalog_scopes": 16,
    "test_unique_sar_matching_retains_orbit_time_and_registered_platform_aliases": 5,
    "test_plan_requires_complete_calibrated_eligible_observations": 5,
    "test_catalog_does_not_follow_unapproved_pagination": 4,
    "test_managed_calibration_executes_downloads_registers_and_repeats": 2,
    "test_jacobian_covariance_matches_finite_difference_and_monte_carlo": 4,
    "test_rejects_incompatible_semantics_before_output": 14,
    "test_managed_job_snapshot_download_reuse_and_permissions": 2,
    "test_metadata_preserves_physics_intervals_and_identity": 3,
    "test_metadata_rejects_untrusted_or_ambiguous_assets": 15,
    "test_transfer_failure_has_no_partial_or_approved_output": 5,
    "test_cloud_grid_failures_preserve_inputs_and_clean_staging": 4,
    "test_invalid_or_unbounded_target_fails_before_creation": 4,
    "test_fail_closed_on_missing_or_nonindependent_holdouts": 8,
    "test_acquisition_rejects_unapproved_asset_url": 11,
    "test_acquisition_rejects_invalid_item": 6,
    "test_acquisition_rejects_bad_metadata": 4,
    "test_acquisition_stream_fails_closed": 7,
    "test_acquisition_invalid_file_cleanup": 2,
    "test_assembly_rejects_invalid_policy_or_input": 9,
    "test_assembly_invalid_scl_code": 4,
    "test_acquisition_rejects_unapproved_asset_url": 11,
    "test_acquisition_stream_fails_closed": 7,
    "test_acquisition_rejects_invalid_item": 6,
    "test_acquisition_rejects_bad_metadata": 4,
    "test_acquisition_invalid_file_cleanup": 2,
    "test_assembly_rejects_invalid_policy_or_input": 9,
    "test_assembly_invalid_scl_code": 4,
    "test_optical_stack_rejects_invalid_inputs": 14,
    "test_optical_stack_quality_scheme_parity": 3,
    "test_rejects_invalid_metadata": 21,
    "test_request_bounds": 15,
    "test_invalid_policy": 7,
    "test_controlled_protocol_and_deltas": 4,
    "test_controlled_experiment_fails_closed": 36,
    "test_controlled_experiment_invariants": 4,
    "test_controlled_protocol_rejects_changed_design": 4,
    "test_factorial_exact_contrasts": 3,
    "test_factorial_rejects_unverified_arm": 36,
    "test_factorial_budget_never_truncates": 6,
    "test_factorial_graph_identity": 3,
    "test_factorial_physical_invariants": 7,
    "test_campaign_refines_nonlinear_axis_and_stops_at_budget": 2,
    "test_campaign_rejects_incomplete_or_invalid_midpoint": 11,
    "test_campaign_rejects_changed_graph": 6,
}

BROWSER = [
    "Offline workflow matching prepares an explicit plan without a language model or automatic jobs",
    "Offline storm scenario executes its approved rainfall timeline and verifies every recorded water budget",
    "Independent calibration uses spatial controls, preserves shared errors and downloads a repeatable raster",
    "Temporal fusion cube uses real dated rasters, uncertainty, durable job and downloaded output",
    "Research Agent approves a real DAG and downloads verified project evidence",
    "Point cloud research uploads real XYZ data, executes local geometry and exports verified evidence",
    "Adaptive drainage workflow checks native scale, seals selected parameters and maps verified HAND evidence",
    "Research raster alignment creates a derived asset without approving a run",
    "Controlled landscape experiment compares verified common support without model promotion",
    "Full factorial runoff experiment displays all arms and verified interaction",
]


def read_cases(path):
    if not path.is_file():
        return [], "Missing report: " + path.name
    try:
        root = ET.parse(path).getroot()
        rows = []
        for case in root.iter("testcase"):
            state = (
                "failed"
                if case.find("failure") is not None
                or case.find("error") is not None
                else "skipped"
                if case.find("skipped") is not None
                else "passed"
            )
            duration = float(case.get("time", "0"))
            if not math.isfinite(duration) or duration < 0:
                raise ValueError("Invalid case time.")
            rows.append(
                {
                    "name": case.get("name", ""),
                    "class": case.get("classname", ""),
                    "status": state,
                    "seconds": duration,
                }
            )
        case_errors = {
            id(node)
            for case in root.iter("testcase")
            for node in case.iter()
            if node.tag in ("failure", "error")
        }
        if any(
            id(node) not in case_errors
            for node in root.iter()
            if node.tag in ("failure", "error")
        ):
            raise ValueError("Suite-level failure or collection error.")
        if not rows:
            raise ValueError("No testcase records.")
        if len({(x["class"], x["name"]) for x in rows}) != len(rows):
            raise ValueError("Duplicate testcase identity.")
        return rows, None
    except (ET.ParseError, ValueError, OSError) as error:
        return [], str(error)


def evaluate(python, browser):
    domains = {}
    errors = []

    def group(rows, names, parameterized=False):
        results = []
        for name in names:
            found = [
                r
                for r in rows
                if (
                    r["name"].split("[", 1)[0]
                    if parameterized and "[" not in name
                    else r["name"]
                )
                == name
            ]
            expected = REQUIRED_CASE_COUNTS.get(name) if parameterized else None
            unique = len({r["name"] for r in found}) == len(found)
            complete = (
                bool(found)
                and unique
                and (expected is None or len(found) == expected)
            )
            results.append(
                {
                    "required": name,
                    "status": "passed"
                    if complete and all(r["status"] == "passed" for r in found)
                    else "failed"
                    if found
                    else "missing",
                    "cases": len(found),
                    "expected_cases": expected,
                    "seconds": sum(r["seconds"] for r in found),
                }
            )
        return {
            "passed": all(r["status"] == "passed" for r in results),
            "requirements": results,
        }

    for domain, names in REQUIRED.items():
        domains[domain] = group(python, names, True)
    domains["browser_workflows"] = group(browser, BROWSER)
    totals = {}
    for name, rows in (("python", python), ("browser", browser)):
        totals[name] = {
            k: sum(r["status"] == k for r in rows)
            for k in ("passed", "failed", "skipped")
        }
        totals[name]["case_seconds"] = sum(r["seconds"] for r in rows)
        if not rows or totals[name]["failed"] or totals[name]["skipped"]:
            errors.append(
                name + " report missing or contains failures or skipped cases"
            )
    return {
        "scope": "Controlled engineering acceptance. Live LLM and independent regional accuracy not established.",
        "passed": not errors and all(d["passed"] for d in domains.values()),
        "errors": errors,
        "domains": domains,
        "totals": totals,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python", required=True, type=Path)
    p.add_argument("--browser", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    py, pe = read_cases(args.python)
    br, be = read_cases(args.browser)
    result = evaluate(py, br)
    result["errors"].extend(e for e in (pe, be) if e)
    if pe or be:
        result["passed"] = False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "passed": result["passed"],
                "totals": result["totals"],
                "errors": result["errors"],
                "failed_domains": [
                    k for k, v in result["domains"].items() if not v["passed"]
                ],
            },
            indent=2,
        )
    )
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
