"""Research protocol must follow the registered source contracts."""

import json
import pytest
from pydantic import ValidationError
from intelligence.research_plan import Plan, ResearchRequirements, TOOLS
from intelligence.research_protocol import manifest, typed_schema, instructions, VERSION
from intelligence.research_requirements import coverage_issues
from orchestration.reproducibility import canonical_hash


def test_protocol_manifest_is_deterministic_and_complete():
    doc = manifest()
    assert doc == manifest()
    assert doc["version"] == VERSION
    assert doc["protocol_sha256"] == canonical_hash(
        {k: v for k, v in doc.items() if k != "protocol_sha256"}
    )
    assert {t["name"] for t in doc["tools"]} == set(TOOLS)
    assert len(doc["schemas"]) == 7
    json.dumps(doc, allow_nan=False)
    for stage in ("requirements", "design", "plan", "revision"):
        assert doc["skill"] in instructions("System", stage)


def test_each_registered_tool_has_exact_schema():
    schema = typed_schema(Plan)
    defs = schema["$defs"]
    assert "intent_requirements" not in schema["properties"]
    for tool, (model, _) in TOOLS.items():
        assert defs["step_params_" + tool] == model.model_json_schema()
    assert len(defs["Step"]["allOf"]) == len(TOOLS)
    partial = typed_schema(ResearchRequirements, proposal=False)["$defs"]
    assert (
        "required"
        not in partial["requirement_params_hydrology_runoff_scenario"]
    )
    assert (
        "source_step"
        not in partial["requirement_params_building_statistics"]["properties"]
    )


def test_explicit_requirements_validate_fields_without_inserting_defaults():
    doc = ResearchRequirements.model_validate(
        {
            "steps": [
                {
                    "tool": "hydrology_runoff_scenario",
                    "params": {"rainfall_mm": 50},
                }
            ]
        }
    )
    assert doc.steps[0].params == {"rainfall_mm": 50}
    for value in ("50", -1, 2001, True):
        with pytest.raises(ValidationError):
            ResearchRequirements.model_validate(
                {
                    "steps": [
                        {
                            "tool": "hydrology_runoff_scenario",
                            "params": {"rainfall_mm": value},
                        }
                    ]
                }
            )
    with pytest.raises(ValidationError):
        ResearchRequirements.model_validate(
            {
                "steps": [
                    {
                        "tool": "terrain_summary",
                        "params": {"gradient_method": "Horn"},
                    }
                ]
            }
        )


def test_exact_scope_rejects_extra_variants():
    plan = Plan.model_validate(
        {
            "title": "Area",
            "steps": [
                {"id": "one", "tool": "measure"},
                {"id": "two", "tool": "measure"},
            ],
        }
    )
    req = ResearchRequirements.model_validate(
        {"steps": [{"tool": "measure"}], "allow_additional_tools": False}
    )
    assert any(
        x["type"] == "unrequested_variants" for x in coverage_issues(plan, req)
    )


def test_intent_schema_keeps_explicit_fields_partial():
    from intelligence.research_requirements import IntentAssessment
    from intelligence.research_protocol import tool_descriptions

    schema = typed_schema(IntentAssessment, proposal=False)
    defs = schema["$defs"]
    assert len(defs["ScientificRequirement"]["allOf"]) == len(TOOLS)
    assert (
        "required" not in defs["requirement_params_hydrology_runoff_scenario"]
    )
    assert (
        defs["requirement_params_hydrology_runoff_scenario"]["properties"][
            "rainfall_mm"
        ]["minimum"]
        == 0
    )
    assert {t["name"] for t in tool_descriptions()} == set(TOOLS)
    assert all("parameters" not in t for t in tool_descriptions())
