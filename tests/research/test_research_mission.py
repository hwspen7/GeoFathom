"""Mission admission, public-source scope and bounded follow-up regressions."""

import asyncio
import pytest
from shapely.geometry import box, mapping, shape
from intelligence.research_mission import area_candidate, locate_candidates, MissionFollowup, coverage_matrix, synthesis
from intelligence.research_plan import Plan, ResearchContext
from intelligence.research_source_preparation import schedule, SourceRequest
from intelligence.research_public_adapters import sst_request

AREA = mapping(box(-83.1, 40, -83, 40.1))


def test_location_radius_and_boundary_identity():
    place = {
        "id": "osm:node:1",
        "display_name": "Test",
        "source": "fixture",
        "longitude": -83.05,
        "latitude": 40.05,
        "geometry": None,
    }
    with pytest.raises(ValueError, match="polygon"):
        area_candidate(place)
    a = area_candidate(place, 100)
    b = area_candidate(place, 200)
    assert shape(a["area"]).is_valid and shape(b["area"]).covers(
        shape(a["area"])
    )
    assert a["place_sha256"] != b["place_sha256"]
    with pytest.raises(ValueError, match="grounded"):
        asyncio.run(locate_candidates("Paris", "Measure Columbus", 100))


def test_mission_envelope_must_be_explicit():
    with pytest.raises(ValueError):
        MissionFollowup(allowed_tools=["measure"], confirm_revision=False)
    with pytest.raises(ValueError):
        MissionFollowup(
            allowed_tools=["measure"], round_limit=4, confirm_revision=True
        )


def test_sst_observations_are_specific_to_reviewed_area():
    p = Plan.model_validate(
        {"title": "SST trend", "steps": [{"id": "t", "tool": "raster_trend"}]}
    )
    a = sst_request([-146, 14, -143, 17], "2021-01-01", 16, 16, p)
    b = sst_request([-36, -16, -33, -13], "2021-01-01", 16, 16, p)
    assert a["query"] != b["query"] and len(a["dates"]) == 16
    with pytest.raises(ValueError):
        sst_request([-146, 14, -143, 17], "2021-01-01", 3, 16, p)


def test_generic_time_series_is_not_silently_substituted():
    p = Plan.model_validate(
        {"title": "Trend", "steps": [{"id": "t", "tool": "raster_trend"}]}
    )
    c = ResearchContext(area=AREA)
    assert not any(
        x["mode"] == "oisst_timeseries" for x in schedule(p, c)["actions"]
    )
    req = SourceRequest(
        question="Sea temperature", plan=p, context=c, sst_start="2021-01-01"
    )
    assert any(
        x["mode"] == "oisst_timeseries" for x in schedule(p, c, req)["actions"]
    )


def test_audit_distinguishes_missing_results():
    p = Plan.model_validate(
        {"title": "Measure", "steps": [{"id": "a", "tool": "measure"}]}
    )
    rows = coverage_matrix(p, {"sections": []})
    assert rows[0]["verified"] is False


def test_place_intent_compaction_preserves_root_fields():
    import json
    from intelligence.research_mission import PlaceIntent
    from intelligence.research_runtime import compact_native_prompt

    raw = json.loads(
        compact_native_prompt(
            json.dumps(
                {
                    "schema": PlaceIntent.model_json_schema(),
                    "question": "Study Lyon, France.",
                }
            )
        )
    )
    assert set(raw["response_fields"]["PlaceIntent"]) == {
        "place_quote",
        "status",
        "clarification",
    }
    assert set(raw["status_values"]) == {"located", "clarification"}


def test_unique_qualified_place_recovery_is_grounded_and_not_model_success(
    monkeypatch,
):
    from intelligence.research_mission import locate, MissionRequest, qualified_place_mentions
    import geocoding.geocoding

    q = "Analyze elevation at Lyon, France, and report results."
    calls = []

    class Provider:

        async def complete_json(self, system, prompt):
            return {"status": "clarification", "clarification": "Which area?"}

    async def search(query, settings, limit=5):
        calls.append(query)
        return [
            {
                "id": "osm:node:123",
                "display_name": "Lyon, France",
                "source": "fixture",
                "longitude": 4.83,
                "latitude": 45.75,
            }
        ]

    monkeypatch.setattr(geocoding.geocoding, "search_places", search)
    result = asyncio.run(
        locate(MissionRequest(question=q, radius_m=100), Provider())
    )
    assert result["stage"] == "area_review"
    assert result["location_resolution"] == "explicit_qualified_text_recovery"
    assert calls == ["Lyon, France"]
    assert len(result["location_attempts"]) == 3
    assert qualified_place_mentions(
        "Compare Lyon, France, with Porto, Portugal."
    ) == ["Lyon, France", "Porto, Portugal"]
    calls.clear()
    result = asyncio.run(
        locate(
            MissionRequest(
                question="Compare Lyon, France, with Porto, Portugal.",
                radius_m=100,
            ),
            Provider(),
        )
    )
    assert result["stage"] == "clarification" and not calls


def test_model_place_quote_expands_only_existing_qualifiers(monkeypatch):
    from intelligence.research_mission import locate, MissionRequest
    import geocoding.geocoding

    class Provider:

        async def complete_json(self, system, prompt):
            return {"status": "located", "place_quote": "Lyon"}

    async def search(query, settings, limit=5):
        assert query == "Lyon, France"
        return []

    monkeypatch.setattr(geocoding.geocoding, "search_places", search)
    result = asyncio.run(
        locate(
            MissionRequest(
                question="At Lyon, France, map slopes.", radius_m=100
            ),
            Provider(),
        )
    )
    assert result["stage"] == "area_unavailable"
    assert result["location_resolution"] == "model_extracted_place"
    assert result["location_attempts"][-1]["candidate_count"] == 0


def test_design_accepts_real_chinese_question_but_not_declaration():
    from intelligence.research_design import Design

    assert (
        Design(
            status="clarification",
            clarification="\u9700\u8981\u54ea\u4e2a\u7814\u7a76\u65f6\u671f\uff1f",
        ).status
        == "clarification"
    )
    with pytest.raises(ValueError, match="Clarification must be a question"):
        Design(
            status="clarification", clarification="Estimate the temperature."
        )


def test_frozen_contract_completion_preserves_unique_edges_and_figure_policy():
    from intelligence.research_plan import ResearchRequirements
    from intelligence.research_contract_completion import complete_candidate
    from intelligence.research_requirements import require_coverage
    from intelligence.research_figure_catalog import resolved_specs

    contract = ResearchRequirements.model_validate(
        {
            "steps": [
                {"tool": "building_extraction", "unconditional": True},
                {
                    "tool": "building_statistics",
                    "depends_on_tools": ["building_extraction"],
                    "unconditional": True,
                },
                {
                    "tool": "building_terrain",
                    "depends_on_tools": ["building_extraction"],
                    "unconditional": True,
                },
            ],
            "figure_policy": "professional",
            "required_figures": ["atlas_building_centroid_density"],
        }
    )
    plan = Plan.model_validate(
        {
            "title": "Building survey",
            "steps": [{"id": "extraction", "tool": "building_extraction"}],
        }
    )
    completed = complete_candidate(plan, contract)
    require_coverage(completed, contract)
    assert completed.figure_policy == "professional"
    assert all(
        s.depends_on == ["extraction"]
        and s.params["source_step"] == "extraction"
        for s in completed.steps[1:]
    )
    assert "atlas_building_centroid_density" in {
        f["kind"] for f in resolved_specs(completed.model_dump(mode="json"))
    }
    assert len(plan.steps) == 1 and plan.figure_policy == "selected"


def test_frozen_contract_completion_never_guesses_variant_binding():
    from intelligence.research_plan import ResearchRequirements
    from intelligence.research_contract_completion import complete_candidate
    from intelligence.research_requirements import coverage_issues

    plan = Plan.model_validate(
        {
            "title": "Variants",
            "steps": [
                {
                    "id": "a",
                    "tool": "building_extraction",
                    "params": {"probability_threshold": 0.3},
                },
                {
                    "id": "b",
                    "tool": "building_extraction",
                    "params": {"probability_threshold": 0.6},
                },
            ],
        }
    )
    contract = ResearchRequirements.model_validate(
        {
            "steps": [
                {
                    "tool": "building_statistics",
                    "depends_on_tools": ["building_extraction"],
                }
            ],
            "required_figures": ["atlas_building_centroid_density"],
        }
    )
    result = complete_candidate(plan, contract)
    assert len(result.steps) == 2 and not result.figures
    assert {i["type"] for i in coverage_issues(result, contract)} == {
        "missing_requirement",
        "missing_figures",
    }


def test_reviewed_open_water_geometry_evidence_is_not_a_geocoder_guess():
    from intelligence.research_contract_completion import reviewed_area
    from orchestration.reproducibility import canonical_hash

    context = ResearchContext(area=mapping(box(-146.5, 13.5, -143.5, 16.5)))
    result = reviewed_area(context)
    assert result["bounds"] == [-146.5, 13.5, -143.5, 16.5]
    assert result["area_sha256"] == canonical_hash(context.area)
    assert reviewed_area(ResearchContext(feature_id="stored-feature")) is None


def test_geographic_clarification_does_not_replace_scientific_clarification():
    from intelligence.research_contract_completion import geographic_clarification

    assert geographic_clarification(
        "Which specific open-water area should be analyzed?"
    )
    assert geographic_clarification("What coordinates define the study region?")
    assert not geographic_clarification("Which dates should be compared?")
    assert not geographic_clarification(
        "Which method should be used in the area?"
    )


def test_empty_named_figure_scope_is_valid_schema():
    from intelligence.research_protocol import typed_schema
    from intelligence.research_requirements import IntentAssessment

    schema = typed_schema(IntentAssessment, proposal=False, figure_kinds={})
    spec = schema["$defs"]["ResearchRequirements"]["properties"][
        "required_figures"
    ]
    assert spec["maxItems"] == 0 and "enum" not in spec["items"]


def test_model_transport_repairs_optical_and_figure_source_without_changing_method():
    from intelligence.research_contract_completion import normalize_candidate_document
    from intelligence.research_plan import ResearchRequirements

    contract = ResearchRequirements.model_validate(
        {
            "steps": [
                {"tool": "optical_profile", "params": {"index": "ndvi"}},
                {"tool": "optical_change", "params": {"index": "ndvi"}},
            ],
            "required_figures": ["optical_change_map"],
        }
    )
    raw = {
        "title": "Optical study",
        "steps": [
            {
                "id": "profile",
                "tool": "optical_profile",
                "params": {"index": "ndvi", "soil_l": 0.0},
            },
            {
                "id": "change",
                "tool": "optical_change",
                "params": {"index": "ndvi", "soil_l": 0.0},
            },
        ],
        "figures": [{"kind": "optical_change_map", "source_step": "profile"}],
    }
    fixed, changes = normalize_candidate_document(raw, contract, "NDVI change")
    plan = Plan.model_validate(fixed)
    assert len(changes) == 3 and plan.figures[0].source_step == "change"
    assert all(
        s.params["index"] == "ndvi" and s.params["soil_l"] == 0.5
        for s in plan.steps
    )
    assert raw["steps"][0]["params"]["soil_l"] == 0.0
    explicit, _ = normalize_candidate_document(
        raw, contract, "NDVI with soil L 0"
    )
    with pytest.raises(ValueError, match="Soil L"):
        Plan.model_validate(explicit)


def test_revision_reuse_binds_only_verified_completed_dependencies():
    from intelligence.research_revision import bind_referenced_checkpoints, safe_repair_reason

    raw = {
        "steps": [{"id": "new", "depends_on": ["old", "failed", "unknown"]}],
        "reuse": [],
    }
    data = {
        "previous_steps": [
            {"step": {"id": "old"}, "status": "completed"},
            {"step": {"id": "failed"}, "status": "failed"},
        ]
    }
    assert bind_referenced_checkpoints(raw, data)["reuse"] == ["old"]
    assert raw["reuse"] == []
    assert "repeats" in safe_repair_reason(
        "Revision repeats a previously planned computation; reuse completed evidence or change parameters."
    )
    assert "private malformed provider content" not in safe_repair_reason(
        "private malformed provider content"
    )


def test_frozen_unique_requirement_overrides_unapproved_default_and_invented_gate():
    from intelligence.research_contract_completion import complete_candidate
    from intelligence.research_plan import ResearchRequirements, GATE_METRICS
    from intelligence.research_requirements import require_coverage

    metric = sorted(GATE_METRICS["building_extraction"])[0]
    plan = Plan.model_validate(
        {
            "title": "Candidate",
            "steps": [
                {"id": "extract", "tool": "building_extraction"},
                {
                    "id": "stats",
                    "tool": "building_statistics",
                    "params": {"source_step": "extract"},
                    "depends_on": ["extract"],
                    "when": {
                        "source_step": "extract",
                        "metric": metric,
                        "operator": "gt",
                        "threshold": 0.0,
                    },
                },
                {
                    "id": "terrain",
                    "tool": "building_terrain",
                    "params": {"source_step": "extract", "buffer_m": 10.0},
                    "depends_on": ["extract"],
                },
            ],
        }
    )
    contract = ResearchRequirements.model_validate(
        {
            "steps": [
                {"tool": "building_extraction", "unconditional": True},
                {
                    "tool": "building_statistics",
                    "unconditional": True,
                    "depends_on_tools": ["building_extraction"],
                },
                {
                    "tool": "building_terrain",
                    "unconditional": True,
                    "params": {"buffer_m": 20.0},
                    "depends_on_tools": [
                        "building_extraction",
                        "building_statistics",
                    ],
                },
            ]
        }
    )
    result = complete_candidate(plan, contract)
    require_coverage(result, contract)
    assert result.steps[1].when is None and plan.steps[1].when is not None
    assert (
        result.steps[2].params["buffer_m"] == 20.0
        and "stats" in result.steps[2].depends_on
    )


def test_contract_compiler_rebuilds_required_only_graph_without_optional_dependency_conflict():
    from intelligence.research_contract_completion import compile_frozen_obligations
    from intelligence.research_plan import ResearchRequirements
    from intelligence.research_requirements import require_coverage

    plan = Plan.model_validate(
        {
            "title": "Candidate",
            "steps": [
                {"id": "extract", "tool": "building_extraction"},
                {"id": "optional", "tool": "terrain_summary"},
            ],
        }
    )
    contract = ResearchRequirements.model_validate(
        {
            "steps": [
                {"tool": "building_extraction", "unconditional": True},
                {"tool": "building_statistics", "unconditional": True},
                {"tool": "building_terrain", "unconditional": True},
            ],
            "allow_additional_tools": False,
        }
    )
    result = compile_frozen_obligations(plan, contract)
    require_coverage(result, contract)
    assert {s.tool for s in result.steps} == {
        "building_extraction",
        "building_statistics",
        "building_terrain",
    }
    extract = next(s for s in result.steps if s.tool == "building_extraction")
    assert all(
        s.params["source_step"] == extract.id
        for s in result.steps
        if s.tool != "building_extraction"
    )


def test_contract_compiler_does_not_collapse_ambiguous_variants():
    from intelligence.research_contract_completion import compile_frozen_obligations
    from intelligence.research_plan import ResearchRequirements

    plan = Plan.model_validate(
        {
            "title": "Candidate",
            "steps": [
                {
                    "id": "a",
                    "tool": "building_extraction",
                    "params": {"probability_threshold": 0.3},
                },
                {
                    "id": "b",
                    "tool": "building_extraction",
                    "params": {"probability_threshold": 0.7},
                },
            ],
        }
    )
    contract = ResearchRequirements.model_validate(
        {
            "steps": [
                {"tool": "building_extraction"},
                {"tool": "building_statistics"},
            ]
        }
    )
    assert compile_frozen_obligations(plan, contract) == plan


def test_contract_compiler_supplies_schema_required_prerequisite_in_open_scope():
    from intelligence.research_contract_completion import compile_frozen_obligations
    from intelligence.research_plan import ResearchRequirements
    from intelligence.research_requirements import require_coverage

    candidate = Plan.model_validate(
        {"title": "Incomplete", "steps": [{"id": "aoi", "tool": "measure"}]}
    )
    contract = ResearchRequirements.model_validate(
        {
            "steps": [
                {"tool": "building_statistics", "unconditional": True},
                {"tool": "building_terrain", "unconditional": True},
            ]
        }
    )
    result = compile_frozen_obligations(candidate, contract)
    require_coverage(result, contract)
    assert {s.tool for s in result.steps} == {
        "building_extraction",
        "building_statistics",
        "building_terrain",
    }
    closed = contract.model_copy(update={"allow_additional_tools": False})
    assert compile_frozen_obligations(candidate, closed) == candidate
