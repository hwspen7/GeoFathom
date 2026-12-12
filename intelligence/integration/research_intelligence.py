"""Evidence-grounded language-model research review and follow-up context.

Models select existing facts and suggest questions; the server materializes
numeric claims from verified job outputs. Proposed questions are not findings.
"""

from pydantic import Field, model_validator
from .research_plan import Strict
from orchestration.reproducibility import canonical_hash


class FactRef(Strict):
    step: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    metric: str = Field(min_length=1, max_length=80)


class ComparisonRef(Strict):
    a: FactRef
    b: FactRef


class ReviewSelection(Strict):
    focus: list[FactRef] = Field(min_length=1, max_length=12)
    next_questions: list[str] = Field(default_factory=list, max_length=5)
    comparisons: list[ComparisonRef] = Field(default_factory=list, max_length=6)

    @model_validator(mode="after")
    def unique(self):
        keys = [(f.step, f.metric) for f in self.focus]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate evidence reference.")
        for c in self.comparisons:
            a = (c.a.step, c.a.metric)
            b = (c.b.step, c.b.metric)
            if (
                a not in keys
                or b not in keys
                or a == b
                or c.a.metric != c.b.metric
            ):
                raise ValueError(
                    "Comparisons require two selected distinct observations of the same metric."
                )
        if any(
            not 2 <= len(q.strip()) <= 300
            or not q.strip().endswith(("?", "？"))
            for q in self.next_questions
        ):
            raise ValueError(
                "Follow-up suggestions must be research questions up to 300 characters."
            )
        return self


def prior_evidence(project, run):
    from .research_executor import report, TERMINAL

    document = report(project, run)
    if document["status"] not in TERMINAL:
        raise ValueError(
            "Finish or cancel the parent research run before reviewing its evidence."
        )
    return document


def safe_evidence(document):
    """Only tool names, step labels, status and bounded verified metrics leave the server.
    No geometry, file paths, IDs, credentials, raw errors or previous questions.
    """
    return [
        {
            "step": s["step"],
            "tool": s["tool"],
            "status": s["status"],
            "metrics": s.get("metrics", {}),
            "accuracy_validation": s.get(
                "accuracy_validation", "not established"
            ),
        }
        for s in document["sections"]
    ]


def parent_receipt(document):
    return {
        "run_id": document["run_id"],
        "report_sha256": document["report_sha256"],
        "area_sha256": document["context"]["area_sha256"],
    }


def materialize_review(document, selection):
    by_step = {s["step"]: s for s in document["sections"]}
    facts = []
    for ref in selection.focus:
        s = by_step.get(ref.step)
        if (
            s is None
            or s["status"] != "completed"
            or ref.metric not in s["metrics"]
        ):
            raise ValueError(
                "Review references an unavailable or unverified metric."
            )
        facts.append(
            {
                "step": ref.step,
                "tool": s["tool"],
                "metric": ref.metric,
                "value": s["metrics"][ref.metric],
                "output_sha256": s["output_sha256"],
                "job_id": s["evidence"]["job_id"],
                "limitations": s["limitations"],
                "accuracy_validation": s["accuracy_validation"],
            }
        )
    limitations = [
        {
            "step": s["step"],
            "status": s["status"],
            "limitations": s.get("limitations", []),
        }
        for s in document["sections"]
        if s.get("limitations") or s["status"] != "completed"
    ]
    result = {
        "schema": "geofathom-research-review-1",
        "parent": parent_receipt(document),
        "facts": facts,
        "limitations": limitations,
        "suggested_questions": selection.next_questions,
        "qualification": "Selected facts are verified calculations, not causal or independently certified conclusions. Suggested questions are untested hypotheses.",
    }
    # Materialize only comparisons of the same physical quantity. The model
    # never supplies the difference, sign, units or numerical conclusion.
    import math

    by_fact = {(f["step"], f["metric"]): f for f in facts}
    planned = {s["id"]: s for s in document.get("plan", {}).get("steps", [])}
    comparisons = []
    seen = set()
    for c in selection.comparisons:
        a = by_fact[(c.a.step, c.a.metric)]
        b = by_fact[(c.b.step, c.b.metric)]
        key = tuple(sorted(((c.a.step, c.a.metric), (c.b.step, c.b.metric))))
        if key in seen:
            raise ValueError("Duplicate review comparison.")
        seen.add(key)
        if a["tool"] != b["tool"]:
            raise ValueError(
                "Review comparison requires identical scientific methods."
            )
        pa = planned[a["step"]]["params"]
        pb = planned[b["step"]]["params"]
        if any(
            pa.get(k) != pb.get(k)
            for k in ("index", "statistic", "predictor", "unit", "mode")
        ):
            raise ValueError(
                "Review comparison involves different physical quantities."
            )
        x, y = a["value"], b["value"]
        if (
            type(x) not in (int, float)
            or type(y) not in (int, float)
            or not math.isfinite(x)
            or not math.isfinite(y)
        ):
            raise ValueError("Review comparison needs finite verified values.")
        delta = y - x
        if not math.isfinite(delta):
            raise ValueError("Review comparison exceeds finite numeric scope.")
        comparisons.append(
            {
                "a": a["step"],
                "b": b["step"],
                "tool": a["tool"],
                "metric": a["metric"],
                "value_a": x,
                "value_b": y,
                "difference_b_minus_a": delta,
                "source_output_sha256": [
                    a["output_sha256"],
                    b["output_sha256"],
                ],
                "qualification": "Descriptive same-metric comparison; no causal or independent accuracy inference.",
            }
        )
    if comparisons:
        result["comparisons"] = comparisons
    lines = ["# Verified scientific interpretation", "", "## Observations"]
    for fact in facts:
        lines.append(
            f"- {fact['step']} / {fact['metric']}: {fact['value']} (source SHA-256: {fact['output_sha256']})."
        )
    if comparisons:
        lines.extend(["", "## Descriptive comparisons"])
        for row in comparisons:
            lines.append(
                f"- {row['metric']}: {row['b']} minus {row['a']} = {row['difference_b_minus_a']}."
            )
    lines.extend(["", "## Limitations"])
    for row in limitations:
        lines.append(
            "- "
            + row["step"]
            + ": "
            + ("; ".join(row["limitations"]) or row["status"])
        )
    lines.extend(
        [
            "",
            "## Untested follow-up questions",
            *["- " + q for q in selection.next_questions],
            "",
            result["qualification"],
        ]
    )
    result["markdown"] = "\n".join(lines) + "\n"
    result["review_sha256"] = canonical_hash(result)
    return result


async def select_verified_review(provider, system, data, document, deadline):
    """Bounded live-model repair of invalid references, never fabricate facts.

    Validate both schema and scientific comparison semantics before accepting
    the selection. Original evidence and schema remain unchanged on retry.
    Fixture/operator selections keep the strict single-attempt behavior.
    """
    import json
    from . import research_requirements as requirements
    from .research_runtime import is_live_provider

    attempts = 2 if is_live_provider(provider) else 1
    prompt = json.dumps(data, ensure_ascii=False)
    for attempt in range(attempts):
        raw = await requirements.complete(
            provider,
            system,
            prompt,
            deadline,
            stage="review",
            output_limit=4096,
        )
        try:
            selection = ReviewSelection.model_validate(raw)
            materialize_review(document, selection)
            return selection
        except ValueError:
            if attempt + 1 >= attempts:
                raise
            # Do not echo malformed provider fields, arbitrary text or
            # invented metrics. An invalid comparison is never materialized.
            prompt = json.dumps(
                {
                    **data,
                    "validation_feedback": {
                        "reason": "The preceding selection failed evidence-reference or comparison validation.",
                        "instruction": "Return a complete corrected selection. Select only existing completed step/metric references. A comparison must link distinct selected facts of the same metric, same tool and physical quantity, with finite numeric values. If no valid comparison exists, use an empty comparisons list. Do not invent or change any observation; follow-up questions must end in a question mark.",
                    },
                },
                ensure_ascii=False,
            )
    raise AssertionError("Unreachable review repair state")


def input_requirements(available):
    """Expose capability constraints explicitly, including gate metric names."""
    from .research_plan import catalog

    required = {
        "terrain_summary": ["dem"],
        "terrain_sensitivity": ["dem"],
        "terrain_autocorrelation": ["dem"],
        "terrain_morphology": ["dem"],
        "hydrology_conditioning": ["dem"],
        "hydrology_flow": ["dem"],
        "hydrology_network": ["dem"],
        "hydrology_diffusive_wave": ["dem"],
        "distributed_runoff": ["image", "raster_multiband"],
        "hydrology_runoff_scenario": ["dem"],
        "hydrology_hand": ["dem"],
        "terrain_multiscale": ["dem"],
        "terrain_uncertainty": ["dem"],
        "hydrology_sensitivity": ["dem"],
        "building_extraction": ["image", "building_models"],
        "building_terrain": ["dem", "image", "building_models"],
        "building_statistics": ["image", "building_models"],
        "building_sensitivity": ["image", "building_models"],
        "building_reference_validation": [
            "image",
            "building_models",
            "reference_layer",
        ],
        "lidar_registration": ["cloud", "reference_cloud"],
        "lidar_covariance_change": ["cloud", "reference_cloud"],
        "lidar_stream_radius": ["cloud"],
        "lidar_quality": ["cloud"],
        "lidar_geometry": ["cloud"],
        "lidar_canopy": ["cloud", "reference_cloud"],
        "lidar_surface_change": ["cloud", "reference_cloud"],
        "sar_coherence": ["image", "raster_multiband"],
        "hyperspectral_absorption": ["image", "raster_multiband"],
        "sensor_fusion": ["image", "raster_multiband"],
        "raster_kriging": ["image", "raster_multiband"],
        "spatial_error_model": ["image", "raster_multiband"],
        "raster_local_hotspots": ["image", "raster_continuous"],
        "raster_forecast": ["image", "raster_timeseries"],
        "raster_temporal_inference": ["image", "raster_timeseries"],
        "landscape_metrics": ["image", "raster_categorical"],
        "landcover_transition": ["image", "after_image", "raster_categorical"],
        "landcover_agreement": ["image", "after_image", "raster_categorical"],
        "raster_spatial_stat": ["image", "raster_continuous"],
        "raster_association": ["image", "raster_continuous"],
        "raster_trend": ["image", "raster_timeseries"],
        "raster_seasonal_break": ["image", "raster_timeseries"],
        "raster_variogram": ["image", "raster_continuous"],
        "raster_temporal_persistence": ["image", "raster_timeseries"],
        "terrain_optical_association": ["image", "dem", "optical_config"],
        "landcover_classification": [
            "image",
            "after_image",
            "optical_config",
            "raster_categorical",
        ],
        "optical_profile": ["image", "optical_config"],
        "optical_change": ["image", "after_image", "optical_config"],
        "spectral_index": ["image", "spectral_full_image_confirmed"],
        "spectral_change": [
            "image",
            "after_image",
            "spectral_full_image_confirmed",
            "ndvi",
        ],
        "network_topology": ["network_layer"],
    }
    if available.get("separate_building_image"):
        for tool in (
            "building_extraction",
            "building_terrain",
            "building_statistics",
            "building_sensitivity",
            "building_reference_validation",
        ):
            required[tool] = [
                "building_image" if role == "image" else role
                for role in required[tool]
            ]
    return {
        t["name"]: [
            x for x in required.get(t["name"], []) if not available.get(x)
        ]
        for t in catalog()
    }


def capabilities(context):
    return {
        "aoi": True,
        "image": bool(context.image_id),
        "dem": bool(context.dem_id and context.dem_meters_confirmed),
        "separate_building_image": context.separate_building_image,
        "building_image": bool(context.building_image_id),
        "cloud": bool(context.cloud_id),
        "reference_cloud": bool(context.reference_cloud_id),
        "after_image": bool(context.after_image_id),
        "building_models": len(context.model_ids),
        "reference_layer": bool(
            context.reference_layer_id and context.reference_complete_confirmed
        ),
        "network_layer": bool(
            context.network_layer_id and context.network_topology_confirmed
        ),
        "spectral_full_image_confirmed": bool(
            context.spectral_bands and context.full_image_spectral_confirmed
        ),
        "ndvi": bool(
            context.spectral_bands and context.spectral_bands.index == "ndvi"
        ),
        **{
            "raster_"
            + mode: bool(
                context.raster_config and context.raster_config.mode == mode
            )
            for mode in ("categorical", "continuous", "timeseries", "multiband")
        },
        "raster_band_count": len(context.raster_config.bands)
        if context.raster_config
        else 0,
        "optical_config": bool(context.optical_config),
        "optical_roles": sorted(context.optical_config.bands)
        if context.optical_config
        else [],
        "memory_mb": context.memory_mb,
    }


def validate_capability(plan, available):
    missing = input_requirements(available)
    for step in plan.steps:
        if missing[step.tool]:
            raise ValueError(
                "Unavailable tool inputs: "
                + step.tool
                + ": "
                + ", ".join(missing[step.tool])
            )
        if step.tool in (
            "optical_profile",
            "optical_change",
            "terrain_optical_association",
        ):
            from .research_optical import ROLES

            if set(ROLES[step.params["index"]]) - set(
                available["optical_roles"]
            ):
                raise ValueError("Missing approved optical band roles.")
        if step.tool == "building_extraction":
            if (
                step.params["strategy"] == "ensemble"
                and available["building_models"] < 2
            ):
                raise ValueError(
                    "Ensemble requires at least two approved models."
                )
            if (
                step.params.get("model_index") is not None
                and step.params["model_index"] >= available["building_models"]
            ):
                raise ValueError("Model index exceeds approved model choices.")


def safe_decisions(document):
    """Expose evaluated criteria only, without raw statements or file identities."""
    decisions = document.get("decisions")
    if not decisions:
        return None
    return {
        "hypotheses": [
            {
                "id": h["id"],
                "status": h["status"],
                "criteria": [
                    {k: v for k, v in c.items() if k != "output_sha256"}
                    for c in h["criteria"]
                ],
            }
            for h in decisions["hypotheses"]
        ],
        "model_selection": (
            {
                "status": decisions["model_selection"]["status"],
                "preferred_steps": decisions["model_selection"][
                    "preferred_steps"
                ],
                "candidates": [
                    {
                        k: v
                        for k, v in c.items()
                        if k not in ("output_sha256", "reason")
                    }
                    for c in decisions["model_selection"]["candidates"]
                ],
                "paired_recall": decisions["model_selection"].get(
                    "paired_recall", []
                ),
                "spatial_block_recall": decisions["model_selection"].get(
                    "spatial_block_recall"
                ),
                "scope": decisions["model_selection"]["scope"],
            }
            if decisions.get("model_selection")
            else None
        ),
        "qualification": decisions["qualification"],
    }


def safe_optimization(document):
    """Expose only bounded derived observations and stop reasons to the LLM."""
    opt = document.get("optimization")
    if not opt:
        return None
    comparison = opt.get("comparison") or {}
    return {
        "stop_reason": opt["stop_reason"],
        "incumbent": opt["incumbent"],
        "reserved_trials": opt["reserved_trials"],
        "trial_budget": opt["trial_budget"],
        "reserved_model_passes": opt["reserved_model_passes"],
        "model_pass_budget": opt["model_pass_budget"],
        "pareto_steps": opt["pareto_steps"],
        "objective_history": opt["objective_history"],
        "spatial_block_recall": comparison.get("spatial_block_recall"),
        "candidates": [
            {k: v for k, v in c.items() if k not in ("output_sha256", "reason")}
            for c in comparison.get("candidates", [])
        ],
        "qualification": opt["qualification"],
    }
