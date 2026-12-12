"""Schema-derived normalization for model-generated scientific parameters."""

from copy import deepcopy
import pytest
from pydantic import ValidationError
from intelligence.research_plan import Plan, TOOLS
from intelligence.research_requirements import normalize_model_parameters, parameter_literals


@pytest.mark.parametrize(
    "tool,field,canonical",
    [
        (tool, field, value)
        for tool in TOOLS
        for field, values in parameter_literals(tool).items()
        for value in values
    ],
)
def test_each_registered_string_literal(tool, field, canonical):
    raw = {
        "steps": [
            {
                "tool": tool,
                "params": {field: canonical.upper().replace("_", "-")},
            }
        ]
    }
    previous = deepcopy(raw)
    assert (
        normalize_model_parameters(raw)["steps"][0]["params"][field]
        == canonical
    )
    assert raw == previous


def test_intent_design_and_plan_share_canonical_values():
    raw = {
        "steps": [
            {
                "id": "slope",
                "tool": "terrain_summary",
                "params": {"gradient_method": " Horn "},
            }
        ]
    }
    assert (
        normalize_model_parameters({"requirements": raw})["requirements"][
            "steps"
        ][0]["params"]["gradient_method"]
        == "horn"
    )
    assert (
        normalize_model_parameters({"plan": raw})["plan"]["steps"][0]["params"][
            "gradient_method"
        ]
        == "horn"
    )
    proposal = {"title": "Slope", **raw}
    assert (
        Plan.model_validate(normalize_model_parameters(proposal))
        .steps[0]
        .params["gradient_method"]
        == "horn"
    )
    # Direct operator payloads remain strict.
    with pytest.raises(ValidationError):
        Plan.model_validate(proposal)


def test_no_unknown_method_numeric_or_dependency_coercion():
    raw = {
        "steps": [
            {
                "id": "slope",
                "tool": "terrain_summary",
                "params": {"gradient_method": "unknown_method"},
            },
            {"tool": "lidar_geometry", "params": {"neighbors": "16"}},
            {
                "tool": "building_statistics",
                "params": {"source_step": "Building_A"},
            },
        ]
    }
    assert normalize_model_parameters(raw) == raw
    with pytest.raises(ValidationError):
        Plan.model_validate(
            {"title": "Unknown method", "steps": [raw["steps"][0]]}
        )


def test_normalization_idempotent_and_partial():
    raw = {
        "steps": [
            {
                "tool": "optical_profile",
                "params": {"index": "NDWI", "threshold": 0.0, "unknown": "X"},
            },
            {
                "tool": "hydrology_network",
                "params": {
                    "order_scheme": "STRAHLER",
                    "conditioning": " Fill ",
                },
            },
        ]
    }
    normalized = normalize_model_parameters(raw)
    assert normalized["steps"][0]["params"] == {
        "index": "ndwi",
        "threshold": 0.0,
        "unknown": "X",
    }
    assert normalized["steps"][1]["params"] == {
        "order_scheme": "strahler",
        "conditioning": "fill",
    }
    assert normalize_model_parameters(normalized) == normalized
