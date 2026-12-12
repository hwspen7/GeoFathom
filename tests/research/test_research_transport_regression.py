"""Regressions for geographic acquisition and research transport budgets."""

import asyncio
import json
import time
from datetime import date
import httpx
import pytest


def test_research_transport_inherits_deadline_and_restores_interactive_timeout(
    monkeypatch,
):
    from core.config import Settings
    from intelligence import llm, research_requirements

    seen = []
    original = httpx.AsyncClient

    def respond(request):
        return httpx.Response(200, json={"message": {"content": "{}"}})

    def client(**kw):
        seen.append(kw["timeout"])
        return original(transport=httpx.MockTransport(respond), **kw)

    monkeypatch.setattr(llm.httpx, "AsyncClient", client)
    provider = llm.OllamaProvider(Settings(llm_model="fixture"))

    async def run():
        await research_requirements.complete(
            provider, "system", "question", time.monotonic() + 600
        )
        await provider.complete_json("system", "question")

    asyncio.run(run())
    assert 590 < seen[0].read <= 600
    assert seen[0].connect == 30
    assert seen[1] == 40


def test_stac_rfc3339_range_and_transient_retry(monkeypatch):
    from imagery import stac

    seen = []
    original = httpx.AsyncClient

    def respond(request):
        seen.append(json.loads(request.content))
        if len(seen) == 1:
            return httpx.Response(503)
        return httpx.Response(
            200, json={"type": "FeatureCollection", "features": []}
        )

    monkeypatch.setattr(
        stac.httpx,
        "AsyncClient",
        lambda **kw: original(transport=httpx.MockTransport(respond), **kw),
    )
    result = asyncio.run(
        stac.search_stac(
            (-74, 40, -73.9, 40.1),
            start_date=date(2025, 5, 1),
            end_date=date(2025, 10, 31),
        )
    )
    assert result["items"] == []
    assert len(seen) == 2
    assert seen[0] == seen[1]
    assert (
        seen[0]["datetime"]
        == "2025-05-01T00:00:00Z/2025-10-31T23:59:59.999999Z"
    )


def test_native_window_geographic_bbox():
    from types import SimpleNamespace
    from rasterio.transform import from_origin
    from rasterio.crs import CRS
    from tooling.geofathom_five_region_qualification import native_window

    src = SimpleNamespace(
        crs=CRS.from_epsg(4326),
        transform=from_origin(-75, 42, 0.001, 0.001),
        width=2000,
        height=2000,
    )
    win = native_window(src, [-74.8, 41.2, -74.7, 41.3])
    assert 99 <= win.width <= 102 and 99 <= win.height <= 102
    with pytest.raises(ValueError, match="cover"):
        native_window(src, [-76, 41.2, -74.7, 41.3])


def test_model_transport_drops_only_inapplicable_building_optimization():
    from intelligence.research_contract_completion import normalize_candidate_document
    from intelligence.research_plan import ResearchRequirements

    raw = {
        "status": "designed",
        "plan": {
            "title": "SST",
            "steps": [{"id": "trend", "tool": "raster_trend"}],
            "optimization": {
                "validation_steps": ["trend", "trend"],
                "max_trials": 4,
            },
        },
    }
    contract = ResearchRequirements.model_validate(
        {"steps": [{"tool": "raster_trend", "unconditional": True}]}
    )
    result, changes = normalize_candidate_document(
        raw, contract, "Analyze SST with historical holdout testing."
    )
    assert result["plan"]["optimization"] is None
    assert changes[0]["type"] == "inapplicable_building_policy"
    assert raw["plan"]["optimization"] is not None
    raw["plan"]["steps"].append(
        {"id": "validate", "tool": "building_reference_validation"}
    )
    result, _ = normalize_candidate_document(
        raw, contract, "Optimize building extraction."
    )
    assert result["plan"]["optimization"] is not None


def test_optional_incompatible_image_role_does_not_obstruct_required_building_plan():
    from intelligence.research_contract_completion import prune_incompatible_optional_steps
    from intelligence.research_plan import Plan, ResearchRequirements, ResearchContext

    plan = Plan.model_validate(
        {
            "title": "Buildings",
            "steps": [
                {"id": "extract", "tool": "building_extraction"},
                {"id": "extra", "tool": "optical_profile"},
            ],
        }
    )
    contract = ResearchRequirements.model_validate(
        {"steps": [{"tool": "building_extraction", "unconditional": True}]}
    )
    from shapely.geometry import box, mapping

    context = ResearchContext(
        area=mapping(box(-83.001, 39.961, -83.000, 39.962))
    )
    repaired = prune_incompatible_optional_steps(plan, contract, context)
    assert [s.id for s in repaired.steps] == ["extract"]
    both = ResearchRequirements.model_validate(
        {
            "steps": [
                {"tool": "building_extraction"},
                {"tool": "optical_profile"},
            ]
        }
    )
    assert prune_incompatible_optional_steps(plan, both, context) == plan
    # Missing AOI must still be rejected by the production context schema.
    with pytest.raises(
        ValueError,
        match="Provide exactly one drawn AOI or saved project feature",
    ):
        ResearchContext()


def test_identical_intent_transport_rows_only_are_deduplicated():
    from intelligence.research_plan import ResearchRequirements
    from intelligence.research_requirements import deduplicate_extracted_transport

    row = {
        "tool": "optical_profile",
        "quote": "NDVI distribution",
        "params": {"index": "ndvi"},
        "unconditional": True,
    }
    contract = ResearchRequirements.model_validate(
        {
            "steps": [
                row,
                row,
                {
                    "tool": "optical_change",
                    "quote": "NDVI change",
                    "params": {"index": "ndvi"},
                    "unconditional": True,
                },
            ]
        }
    )
    repaired = deduplicate_extracted_transport(
        contract, "Compute NDVI distribution and NDVI change."
    )
    assert len(repaired.steps) == 2
    assert (
        len(
            deduplicate_extracted_transport(
                contract,
                "Repeat NDVI distribution twice and compute NDVI change.",
            ).steps
        )
        == 3
    )
    distinct = ResearchRequirements.model_validate(
        {"steps": [row, {**row, "quote": "spatial NDVI distribution"}]}
    )
    assert (
        deduplicate_extracted_transport(
            distinct, "Compare NDVI distribution and spatial NDVI distribution."
        )
        == distinct
    )


def test_reporting_coverage_clause_is_not_an_extra_computation():
    from intelligence.research_plan import ResearchRequirements
    from intelligence.research_requirements import deduplicate_extracted_transport

    question = "Compute NDVI distribution and NDVI change. Report changes with valid-observation coverage."
    rows = [
        {
            "tool": "optical_profile",
            "quote": "NDVI distribution",
            "params": {"index": "ndvi"},
            "unconditional": True,
        },
        {
            "tool": "optical_change",
            "quote": "NDVI change",
            "params": {"index": "ndvi"},
            "unconditional": True,
        },
    ]
    report = [
        {
            "tool": r["tool"],
            "quote": "Report changes with valid-observation coverage",
            "unconditional": True,
        }
        for r in rows
    ]
    contract = ResearchRequirements.model_validate({"steps": rows + report})
    assert len(deduplicate_extracted_transport(contract, question).steps) == 2
    explicit = ResearchRequirements.model_validate(
        {"steps": rows + [{**report[0], "params": {"index": "ndwi"}}]}
    )
    assert deduplicate_extracted_transport(explicit, question) == explicit


def test_forecast_proposal_reserves_actual_holdout_and_uses_cadence():
    from intelligence.research_contract_completion import normalize_candidate_document
    from intelligence.research_plan import ResearchRequirements, Plan

    question = "Use 16 actual observations starting 2021-01-01 at sixteen-day intervals. Forecast the next observation with historical holdout testing."
    raw = {
        "title": "Forecast",
        "steps": [
            {
                "id": "forecast",
                "tool": "raster_forecast",
                "params": {"minimum_observations": 16, "horizon": 30.0},
            }
        ],
    }
    contract = ResearchRequirements.model_validate(
        {"steps": [{"tool": "raster_forecast"}]}
    )
    normalized, changes = normalize_candidate_document(raw, contract, question)
    assert Plan.model_validate(normalized).steps[0].params == {
        "minimum_observations": 4,
        "horizon": 16.0,
    }
    assert len(changes) == 2
    assert raw["steps"][0]["params"]["minimum_observations"] == 16
    explicit = ResearchRequirements.model_validate(
        {
            "steps": [
                {
                    "tool": "raster_forecast",
                    "params": {"minimum_observations": 16},
                }
            ]
        }
    )
    normalized, _ = normalize_candidate_document(raw, explicit, question)
    assert normalized["steps"][0]["params"]["minimum_observations"] == 16


def test_revision_reuses_exact_completed_node_only_with_novel_step():
    from intelligence.research_revision import reuse_identical_completed_steps
    from intelligence.research_plan import Step

    prior = Step(id="old", tool="terrain_summary").model_dump(mode="json")
    data = {
        "previous_steps": [{"step": prior, "status": "completed"}],
        "historical_step_ids": ["old"],
    }
    raw = {
        "title": "Revision",
        "reason": "Compare evidence",
        "evidence_steps": ["old"],
        "steps": [
            {"id": "duplicate", "tool": "terrain_summary"},
            {
                "id": "new",
                "tool": "terrain_morphology",
                "depends_on": ["duplicate"],
            },
        ],
    }
    normalized, aliases = reuse_identical_completed_steps(raw, data)
    assert normalized["reuse"] == ["old"] and normalized["steps"][0][
        "depends_on"
    ] == ["old"]
    assert aliases == [{"proposed_id": "duplicate", "checkpoint_id": "old"}]
    raw["steps"].pop()
    assert reuse_identical_completed_steps(raw, data) == (raw, [])


def test_revision_sensitivity_options_require_completed_source_and_novel_buffer():
    from intelligence.research_revision import reviewable_sensitivity_options, _signature
    from intelligence.research_plan import Step

    extract = Step(id="extract", tool="building_extraction")
    terrain = Step(
        id="terrain",
        tool="building_terrain",
        depends_on=["extract"],
        params={"source_step": "extract", "buffer_m": 15.0},
    )
    rows = [
        {"step": s.model_dump(mode="json"), "status": "completed"}
        for s in (extract, terrain)
    ]
    options = reviewable_sensitivity_options(
        rows, ["building_terrain"], {_signature(terrain)}
    )
    assert {o["params"]["buffer_m"] for o in options} == {7.5, 30.0}
    assert all(
        o["params"]["source_step"] == "extract"
        and o["depends_on"] == ["extract"]
        for o in options
    )
    assert reviewable_sensitivity_options(rows, [], set()) == []
    rows[0]["status"] = "failed"
    assert (
        reviewable_sensitivity_options(rows, ["building_terrain"], set()) == []
    )


def test_building_terrain_quote_does_not_imply_optical_index():
    from intelligence.research_requirements import review_building_optical_intent
    from intelligence.research_plan import ResearchRequirements, Plan, ResearchContext
    from intelligence.research_contract_completion import compile_frozen_obligations
    from intelligence.research_source_preparation import schedule
    from shapely.geometry import box, mapping

    question = "Identify building footprints from aerial photographs and calculate building counts and footprint areas. Assess their relationship to ground elevation and slope using the same area."
    rows = [
        {
            "tool": "building_extraction",
            "quote": "Identify building footprints from aerial photographs",
            "unconditional": True,
        },
        {
            "tool": "building_statistics",
            "quote": "calculate building counts and footprint areas",
            "unconditional": True,
        },
        {
            "tool": "building_terrain",
            "quote": "Assess their relationship to ground elevation and slope using the same area",
            "unconditional": True,
        },
        {
            "tool": "terrain_optical_association",
            "quote": "Assess their relationship to ground elevation and slope using the same area",
            "params": {"index": "ndvi"},
            "unconditional": True,
        },
    ]
    contract = ResearchRequirements.model_validate({"steps": rows})
    corrected, removed, issues = review_building_optical_intent(
        contract, question
    )
    assert [r.tool for r in corrected.steps] == [
        "building_extraction",
        "building_statistics",
        "building_terrain",
    ]
    assert [r["tool"] for r in removed] == [
        "terrain_optical_association"
    ] and not issues
    assert len(contract.steps) == 4
    candidate = Plan.model_validate(
        {
            "title": "Building study",
            "steps": [{"id": "extract", "tool": "building_extraction"}],
        }
    )
    compiled = compile_frozen_obligations(candidate, corrected)
    ctx = ResearchContext(area=mapping(box(-83.001, 39.961, -83.000, 39.962)))
    result = schedule(compiled, ctx)
    assert {a["mode"] for a in result["actions"]} == {"public_dem", "naip_rgb"}
    assert not result["conflicts"]
    assert set(a["role"] for a in result["actions"]) == {"dem", "image"}


def test_building_optical_review_preserves_explicit_and_ambiguous_science():
    from intelligence.research_requirements import review_building_optical_intent
    from intelligence.research_plan import ResearchRequirements

    base = "Identify building footprints and assess their relationship to ground elevation and slope."
    rows = [
        {
            "tool": "building_extraction",
            "quote": "Identify building footprints",
        },
        {"tool": "building_terrain", "quote": "ground elevation and slope"},
        {"tool": "optical_profile", "quote": "ground elevation and slope"},
    ]
    contract = ResearchRequirements.model_validate({"steps": rows})
    assert (
        review_building_optical_intent(contract, base + " Also compute NDVI.")[
            0
        ]
        == contract
    )
    assert (
        review_building_optical_intent(
            contract, base + " Also analyze vegetation health."
        )[0]
        == contract
    )
    assert (
        review_building_optical_intent(
            contract, base + "\nRequired tools: optical_profile."
        )[0]
        == contract
    )
    protected = ResearchRequirements.model_validate(
        {
            "steps": [
                rows[0],
                {**rows[1], "depends_on_tools": ["optical_profile"]},
                rows[2],
            ]
        }
    )
    result, removed, issues = review_building_optical_intent(protected, base)
    assert result == protected and not removed and issues
    ambiguous = ResearchRequirements.model_validate(
        {
            "steps": [
                *rows[:2],
                {
                    **rows[2],
                    "quote": "assess their relationship",
                    "params": {"threshold": 0.2},
                },
            ]
        }
    )
    result, removed, issues = review_building_optical_intent(ambiguous, base)
    assert result == ambiguous and not removed and issues


def test_explicit_professional_report_and_local_cloud_geometry_are_preserved():
    from intelligence.research_requirements import reconcile_explicit_objectives, verify_quotes, require_coverage
    from intelligence.research_plan import ResearchRequirements, Plan
    from intelligence.research_contract_completion import complete_candidate

    question = "Assess LiDAR point return quality, estimate local three-dimensional surface geometry and characterize canopy heights. Produce a professional illustrated scientific report with verified evidence."
    raw = ResearchRequirements.model_validate(
        {
            "steps": [
                {
                    "tool": "lidar_quality",
                    "quote": "point return quality",
                    "unconditional": True,
                },
                {
                    "tool": "lidar_canopy",
                    "quote": "characterize canopy heights",
                    "unconditional": True,
                },
            ]
        }
    )
    fixed, changes, issues = reconcile_explicit_objectives(raw, question)
    assert not issues and len(changes) == 2
    assert fixed.figure_policy == "professional"
    assert {r.tool for r in fixed.steps} == {
        "lidar_quality",
        "lidar_canopy",
        "lidar_geometry",
    }
    verify_quotes(fixed, question, required=True)
    assert len(raw.steps) == 2 and raw.figure_policy is None
    candidate = Plan.model_validate(
        {
            "title": "Cloud",
            "steps": [
                {"id": "quality", "tool": "lidar_quality"},
                {"id": "canopy", "tool": "lidar_canopy"},
            ],
        }
    )
    result = complete_candidate(candidate, fixed)
    require_coverage(result, fixed)
    assert result.figure_policy == "professional"
    assert any(
        s.tool == "lidar_geometry" and s.when is None for s in result.steps
    )


def test_explicit_objective_reconciliation_does_not_override_negation_or_closed_scope():
    from intelligence.research_requirements import reconcile_explicit_objectives
    from intelligence.research_plan import ResearchRequirements

    raw = ResearchRequirements.model_validate(
        {"steps": [{"tool": "lidar_quality", "quote": "LiDAR quality"}]}
    )
    question = "Assess LiDAR quality. Do not estimate local 3D surface geometry. Do not produce a professional illustrated report."
    assert reconcile_explicit_objectives(raw, question) == (raw, [], [])
    optional = (
        "Assess LiDAR quality. Optionally estimate local surface geometry."
    )
    assert reconcile_explicit_objectives(raw, optional) == (raw, [], [])
    closed = ResearchRequirements.model_validate(
        {**raw.model_dump(mode="json"), "allow_additional_tools": False}
    )
    result, changes, issues = reconcile_explicit_objectives(
        closed, "Assess LiDAR quality and estimate local surface geometry."
    )
    assert result == closed and not changes and issues


def test_live_review_repairs_invalid_comparisons_without_changing_evidence(
    monkeypatch,
):
    from intelligence import research_intelligence as i, research_requirements as r, research_runtime

    monkeypatch.setattr(research_runtime, "is_live_provider", lambda _: True)
    doc = {
        "run_id": "r",
        "report_sha256": "a" * 64,
        "context": {"area_sha256": "b" * 64},
        "sections": [
            {
                "step": "flow",
                "tool": "hydrology_flow",
                "status": "completed",
                "metrics": {"terminal_cells": 202},
                "output_sha256": "c" * 64,
                "evidence": {"job_id": "j"},
                "limitations": [],
                "accuracy_validation": "not established",
            }
        ],
        "plan": {"steps": [{"id": "flow", "params": {}}]},
    }
    focus = {"step": "flow", "metric": "terminal_cells"}
    calls = []

    async def complete(provider, system, prompt, deadline, **kw):
        calls.append(json.loads(prompt))
        if len(calls) == 1:
            return {"focus": [focus], "comparisons": [{"a": focus, "b": focus}]}
        return {"focus": [focus], "comparisons": []}

    monkeypatch.setattr(r, "complete", complete)
    data = {
        "question": "Review water routing.",
        "evidence": i.safe_evidence(doc),
        "schema": i.ReviewSelection.model_json_schema(),
    }
    selected = asyncio.run(
        i.select_verified_review(
            None, "system", data, doc, time.monotonic() + 180
        )
    )
    result = i.materialize_review(doc, selected)
    assert len(calls) == 2 and calls[1]["evidence"] == calls[0]["evidence"]
    assert (
        calls[1]["schema"] == calls[0]["schema"]
        and "validation_feedback" in calls[1]
    )
    assert result["facts"][0]["value"] == 202 and "comparisons" not in result


def test_live_review_invalid_after_repair_still_fails(monkeypatch):
    from intelligence import research_intelligence as i, research_requirements as r, research_runtime

    monkeypatch.setattr(research_runtime, "is_live_provider", lambda _: True)
    calls = []

    async def complete(*args, **kwargs):
        calls.append(1)
        return {"focus": [{"step": "invented", "metric": "accuracy"}]}

    monkeypatch.setattr(r, "complete", complete)
    with pytest.raises(ValueError, match="unavailable or unverified"):
        asyncio.run(
            i.select_verified_review(
                None, "system", {}, {"sections": []}, time.monotonic() + 180
            )
        )
    assert len(calls) == 2


@pytest.mark.parametrize("policy", [None, "selected", "all_steps"])
def test_affirmative_report_overrides_unrequested_model_policy(policy):
    from intelligence.research_requirements import reconcile_explicit_objectives
    from intelligence.research_plan import ResearchRequirements

    raw = ResearchRequirements.model_validate(
        {
            "steps": [{"tool": "optical_profile", "quote": "NDVI"}],
            "figure_policy": policy,
        }
    )
    question = (
        "Analyze NDVI. Generate a professional illustrated research report."
    )
    fixed, changes, issues = reconcile_explicit_objectives(raw, question)
    assert (
        fixed.figure_policy == "professional"
        and len(changes) == 1
        and not issues
    )
    _, changes, issues = reconcile_explicit_objectives(
        raw, question + " Include only the specified figures."
    )
    assert not changes and issues


def test_explicit_cloud_neighborhood_is_not_replaced_by_default():
    from intelligence.research_requirements import reconcile_explicit_objectives
    from intelligence.research_plan import ResearchRequirements

    raw = ResearchRequirements.model_validate(
        {"steps": [{"tool": "lidar_quality", "quote": "LiDAR quality"}]}
    )
    fixed, changes, issues = reconcile_explicit_objectives(
        raw,
        "Assess LiDAR quality and estimate local surface geometry with 32 neighbors.",
    )
    assert (
        fixed == raw
        and not changes
        and issues[0]["type"] == "explicit_geometry_parameter_missing"
    )


def test_evidence_derived_revision_fallback_is_novel_and_bounded():
    from intelligence.research_revision import reviewed_novel_variants, reviewable_sensitivity_options, _signature
    from intelligence.research_plan import Step

    b = Step.model_validate({"id": "build", "tool": "building_extraction"})
    s = Step.model_validate(
        {
            "id": "terrain",
            "tool": "building_terrain",
            "params": {"source_step": "build", "buffer_m": 10},
            "depends_on": ["build"],
        }
    )
    rows = [
        {"step": v.model_dump(mode="json"), "status": "completed"}
        for v in (b, s)
    ]
    data = {
        "previous_steps": rows,
        "seen_computations": [_signature(s)],
        "historical_step_ids": ["build", "terrain"],
        "envelope": {"allowed_tools": ["building_terrain"]},
        "effective_new_job_limit": 1,
        "reviewable_sensitivity_options": reviewable_sensitivity_options(
            rows, ["building_terrain"], {_signature(s)}
        ),
    }
    patches = reviewed_novel_variants(data)
    assert {p.steps[0].params["buffer_m"] for p in patches} == {5, 20}
    assert all(
        p.reuse == ["build"] and p.evidence_steps == ["terrain"]
        for p in patches
    )
    assert all(p.steps[0].id.startswith("sensitivity_") for p in patches)
    data["seen_computations"] += [_signature(p.steps[0]) for p in patches]
    assert reviewed_novel_variants(data) == []
    data["effective_new_job_limit"] = 0
    assert reviewed_novel_variants(data) == []


@pytest.mark.parametrize("seconds", [120, 180, 300, 360, 600, 900])
def test_absolute_research_deadline_never_rounds_above_budget(seconds):
    from intelligence.research_requirements import bounded_deadline
    import math
    # Windows can return the same monotonic clock reading for both calls.
    # This value reproduces the exact observed 300.00000000000045 overflow.
    for start in (4095.1, math.nextafter(4096.0, -math.inf), 8191.1, 1e9):
        deadline = bounded_deadline(seconds, started=start)
        assert 0 < deadline - start <= seconds
        assert abs(deadline - start - seconds) <= 2 * math.ulp(start + seconds)


def test_transport_uses_same_conservative_deadline_across_retry(monkeypatch):
    from intelligence import research_requirements as r, llm
    from types import SimpleNamespace

    start = 4095.1
    assert (start + 300) - start > 300
    clock = [start]
    seen = []
    monkeypatch.setattr(r, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    class Provider:

        async def complete_json(self, system, prompt):
            seen.append(llm.research_request_timeout.get())
            if len(seen) == 1:
                clock[0] += 1.0
                raise llm.ModelOutputError("Malformed fixture")
            return {"ok": True}

    deadline = r.bounded_deadline(300)
    assert asyncio.run(
        r.complete(
            Provider(), "system", "question", deadline, stage="requirements"
        )
    ) == {"ok": True}
    assert 0 < seen[1] < seen[0] <= 300
    assert seen[0] - seen[1] == pytest.approx(1.0)
    assert llm.research_request_timeout.get() is None
