"""Deterministic user-facing findings from verified scientific outputs.

Completion, predictive skill, numerical sensitivity and independent accuracy
are deliberately different concepts. No LLM writes the observed values.
"""

from math import isfinite
from .research_plan import Step
from .research_tools import verify_result
from orchestration.reproducibility import canonical_hash

# Primary quantities chosen for interpretability, not cherry-picked by magnitude.
PRIMARY = {
    "measure": ("area_m2", "perimeter_m"),
    "terrain_summary": ("mean_slope_deg", "maximum_slope_deg"),
    "terrain_morphology": ("mean_slope_deg", "mean_tri_m", "mean_tpi_m"),
    "terrain_sensitivity": ("absolute_mean_slope_difference_deg",),
    "terrain_uncertainty": ("slope_low_deg", "slope_high_deg", "slope_sd_deg"),
    "hydrology_flow": (
        "maximum_contributing_area_m2",
        "conservation_error_cells",
    ),
    "hydrology_network": ("channel_length_m", "dominant_basin_fraction"),
    "hydrology_sensitivity": (
        "minimum_threshold_iou",
        "maximum_log1p_difference",
    ),
    "hydrology_hand": ("low_relative_height_fraction", "supported_pixels"),
    "hydrology_diffusive_wave": (
        "maximum_final_depth_m",
        "wet_area_m2",
        "refinement_mean_absolute_depth_m",
    ),
    "hydrology_runoff_scenario": (
        "runoff_depth_mm",
        "generated_runoff_volume_m3",
    ),
    "distributed_runoff": ("runoff_mean_mm", "runoff_volume_m3"),
    "optical_profile": ("index_mean", "selected_fraction", "valid_fraction"),
    "optical_change": (
        "mean_change",
        "gain_pixels",
        "loss_pixels",
        "valid_fraction",
    ),
    "landscape_metrics": ("class_count", "patch_count", "shannon_diversity"),
    "landcover_transition": ("changed_fraction", "changed_pixels"),
    "landcover_agreement": ("overall_accuracy", "kappa"),
    "landcover_classification": (
        "macro_f1",
        "mean_iou",
        "macro_recall",
        "majority_baseline_accuracy",
    ),
    "terrain_optical_association": (
        "pearson_r",
        "cv_skill",
        "cv_rmse",
        "baseline_rmse",
    ),
    "raster_trend": (
        "sen_mean_per_day",
        "increasing_pixels",
        "decreasing_pixels",
    ),
    "raster_forecast": (
        "forecast_mean",
        "hindcast_rmse",
        "persistence_rmse",
        "hindcast_skill",
    ),
    "raster_kriging": ("prediction_mean", "uncertainty_mean", "loo_rmse"),
    "raster_spatial_stat": ("observed", "p_two_sided"),
    "raster_seasonal_break": ("break_fraction", "eligible_pixels"),
    "lidar_quality": ("unique_points", "median_z_m"),
    "lidar_registration": ("before_rmse_m", "after_rmse_m", "inlier_fraction"),
    "lidar_surface_change": ("net_volume_m3", "common_area_m2"),
    "building_statistics": (
        "retained_candidates",
        "retained_candidate_coverage_fraction",
    ),
    "building_reference_validation": ("precision", "recall", "f1"),
    "topology_qa": ("issue_count", "checked_features"),
}


def finding(tool, m):
    """Select a bounded interpretation; never invent confidence thresholds."""
    if tool == "terrain_optical_association" and "cv_skill" in m:
        return (
            "predictive_comparison",
            "The predictor improves on the training-mean baseline in held-out spatial folds."
            if m["cv_skill"] > 0
            else "The predictor does not improve on the training-mean baseline in held-out spatial folds.",
            "Validate on a separate geographic region before generalizing; predictive association is not causation.",
        )
    if tool == "landcover_classification" and all(
        k in m for k in ("overall_accuracy", "majority_baseline_accuracy")
    ):
        return (
            "predictive_comparison",
            "The classification exceeds the majority-class baseline."
            if m["overall_accuracy"] > m["majority_baseline_accuracy"]
            else "The classification does not exceed the majority-class baseline.",
            "Use geographically independent labels before reporting deployment accuracy.",
        )
    if tool == "raster_forecast" and "hindcast_skill" in m:
        return (
            "predictive_comparison",
            "The trend model improves on persistence in historical future-date validation."
            if m["hindcast_skill"] > 0
            else "The trend model does not improve on persistence in historical future-date validation.",
            "Use new acquisition dates to validate future prediction.",
        )
    if tool == "hydrology_diffusive_wave" and "refinement_target_met" in m:
        return (
            "numerical_sensitivity",
            "The approved coarse/fine depth tolerance was met."
            if m["refinement_target_met"]
            else "The approved coarse/fine depth tolerance was not met.",
            "Use calibrated rainfall, boundary conditions and observed inundation for real-event evaluation.",
        )
    if tool == "hydrology_sensitivity":
        return (
            "numerical_sensitivity",
            "Routing-method differences quantify sensitivity on the same native support.",
            "Use mapped channels or reference catchments to evaluate real drainage accuracy.",
        )
    if tool == "terrain_sensitivity":
        return (
            "numerical_sensitivity",
            "The reported difference describes sensitivity to two slope algorithms.",
            "Use independent survey elevations or slopes to evaluate accuracy.",
        )
    if tool == "building_reference_validation":
        return (
            "reference_comparison",
            "The metrics compare predictions with the operator-designated reference.",
            "Use a geographically separate, independently checked reference for generalization.",
        )
    if tool == "topology_qa" and "issue_count" in m:
        return (
            "data_quality",
            "No issue was detected by the executed checks."
            if m["issue_count"] == 0
            else "The executed checks detected topology issues.",
            "Review the checked features and any reported issues; untested conditions remain unknown.",
        )
    return (
        "descriptive",
        "The displayed quantities describe the selected inputs, method and spatial or temporal support.",
        "Inspect the method limitations and use an appropriate external reference if an accuracy claim is required.",
    )


def assess(project, run):
    from .research_executor import report, TERMINAL
    from orchestration.queue import get_job

    document = report(project, run)
    if document["status"] not in TERMINAL:
        raise ValueError("Finish the analysis before assessing its findings.")
    from .research_experiments import recognize, evaluate
    from .research_factorial import recognize as recognize_factorial, evaluate as evaluate_factorial

    family = recognize(document["plan"])
    factorial = recognize_factorial(document["plan"])
    experiment_evidence = {}
    plans = {s["id"]: s for s in document["plan"]["steps"]}
    findings = []
    unresolved = []
    predictors = []
    for section in document["sections"]:
        sid = section["step"]
        tool = section["tool"]
        if section["status"] != "completed":
            unresolved.append(
                {"step": sid, "tool": tool, "status": section["status"]}
            )
            continue
        job = get_job(project, section["evidence"]["job_id"])
        evidence = verify_result(
            Step.model_validate(plans[sid]), document["context"], job
        )
        if (
            evidence["output_sha256"] != section["output_sha256"]
            or evidence["metrics"] != section["metrics"]
            or evidence["limitations"] != section["limitations"]
        ):
            raise ValueError(
                "Analysis assessment evidence differs from verified results."
            )
        if family or factorial:
            from .research_tools import payload_for

            step = Step.model_validate(plans[sid])
            expected_kind, expected_payload = payload_for(
                step, document["context"], {}
            )
            submitted = job["payload"].get("_research_receipt", {})
            clean = {
                k: v
                for k, v in job["payload"].items()
                if k != "_research_receipt"
            }
            if (
                job["kind"] != expected_kind
                or canonical_hash(clean) != canonical_hash(expected_payload)
                or submitted.get("run_id") != run
                or submitted.get("plan_sha256") != document["plan_sha256"]
            ):
                raise ValueError(
                    "Experiment execution identity differs from the approved protocol."
                )
            experiment_evidence[sid] = {
                "status": "completed",
                "result": job["result"],
                "metrics": evidence["metrics"],
                "output_sha256": evidence["output_sha256"],
            }
        metrics = evidence["metrics"]
        kind, statement, next_action = finding(tool, metrics)
        from .research_diagnostics import diagnose

        diagnostics = diagnose(
            tool, metrics, job["result"], plans[sid]["params"]
        )
        if tool == "terrain_optical_association":
            predictors.append(
                {
                    "step": sid,
                    "params": plans[sid]["params"],
                    "metrics": metrics,
                    "result": job["result"],
                    "output_sha256": evidence["output_sha256"],
                }
            )
        keys = [
            k
            for k in PRIMARY.get(tool, tuple(sorted(metrics))[:3])
            if k in metrics
        ]
        facts = [
            {"metric": k, "value": metrics[k]}
            for k in keys
            if not isinstance(metrics[k], bool)
            and isinstance(metrics[k], (int, float))
            and isfinite(metrics[k])
        ]
        findings.append(
            {
                "step": sid,
                "tool": tool,
                "kind": kind,
                "diagnostics": diagnostics,
                "statement": statement,
                "facts": facts,
                "limitations": evidence["limitations"],
                "next_action": next_action,
                "output_sha256": evidence["output_sha256"],
            }
        )
    decisions = (document.get("decisions") or {}).get("hypotheses", [])
    result = {
        "schema": "geofathom-copilot-assessment-1",
        "run_id": run,
        "report_sha256": document["report_sha256"],
        "question": document["context"].get("question"),
        "execution_status": document["status"],
        "completed_steps": len(findings),
        "planned_steps": len(document["sections"]),
        "findings": findings,
        "unresolved": unresolved,
        "criteria": decisions,
        "accuracy_status": "not_independently_established",
        "qualification": "Completed calculations and satisfied operational criteria do not establish scientific truth, causality or independent geographic accuracy.",
    }
    from .research_adaptive import compare_predictors

    if len(predictors) >= 2:
        if any(x["tool"] == "terrain_optical_association" for x in unresolved):
            result["adaptive_comparison"] = {
                "status": "incomplete",
                "preferred_step": None,
                "candidates": [],
                "reason": "A planned predictor did not complete verification; no preference issued.",
                "qualification": "No independent accuracy claim.",
            }
        else:
            result["adaptive_comparison"] = compare_predictors(predictors)
    if family:
        result["controlled_experiment"] = evaluate(family, experiment_evidence)
    if factorial:
        result["factorial_experiment"] = evaluate_factorial(
            factorial, experiment_evidence
        )
    result["assessment_sha256"] = canonical_hash(result)
    return result
