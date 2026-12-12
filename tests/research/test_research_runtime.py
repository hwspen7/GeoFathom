"""Native model context, bounded recovery and full-registry retrieval."""

import asyncio
import json
import time

import httpx
import pytest
from core.config import Settings
from intelligence.llm import OllamaProvider, research_response_schema, research_stage
from intelligence.research_plan import Plan, ResearchRequirements, TOOLS
from intelligence.research_protocol import typed_schema, response_schema
from intelligence.research_requirements import complete, PlanningOutputExhausted
from intelligence.research_runtime import compact_native_prompt, scoped_tools, model_figures
from intelligence.research_figure_catalog import REGISTRY


def test_native_prompt_removes_duplicate_schema_preserves_science():
    data = {
        "question": "Measure and map the area.",
        "requirements": {"steps": [{"tool": "measure"}]},
        "available": {"aoi": True},
        "plan_schema": typed_schema(Plan),
    }
    raw = json.dumps(data)
    compact = json.loads(compact_native_prompt(raw))
    assert "plan_schema" not in compact
    assert compact["requirements"] == data["requirements"]
    assert compact["available"] == data["available"]
    assert "steps" in compact["response_fields"]["Plan"]
    assert response_schema(raw)["$defs"]["Step"]["anyOf"]
    assert len(compact_native_prompt(raw)) < len(raw) / 4


def test_all_tools_and_figures_are_retrievable_in_bounded_live_scope():
    provider = OllamaProvider(
        Settings(llm_provider="ollama", llm_model="fixture")
    )
    for tool in TOOLS:
        contract = ResearchRequirements(steps=[{"tool": tool}])
        assert tool in scoped_tools(provider, contract, tool)
    for kind, (tool, _) in REGISTRY.items():
        assert kind in model_figures(provider, kind, {tool})
    contract = ResearchRequirements(steps=[{"tool": "building_statistics"}])
    assert "building_extraction" in scoped_tools(
        provider, contract, "Count buildings."
    )
    assert scoped_tools(
        provider, contract, "Count buildings.", {"building_statistics"}
    ) == {"building_statistics"}


@pytest.mark.parametrize("always_truncated", [False, True])
def test_real_ollama_transport_bounds_and_recovers_length(
    monkeypatch, always_truncated
):
    calls = []

    def respond(request):
        payload = json.loads(request.content)
        if request.url.path.endswith("/api/show"):
            return httpx.Response(
                200,
                json={
                    "model_info": {
                        "general.architecture": "fixture",
                        "fixture.context_length": 32768,
                    },
                    "capabilities": [],
                },
            )
        calls.append(payload)
        assert payload["stream"] is True
        assert payload["format"]["$defs"]["Step"]["anyOf"]
        assert "plan_schema" not in json.loads(
            payload["messages"][1]["content"]
        )
        assert payload["options"]["num_predict"] == 4096
        truncated = always_truncated or len(calls) == 1
        obj = {
            "message": {
                "content": ""
                if truncated
                else json.dumps(
                    {
                        "title": "Measure",
                        "steps": [{"id": "a", "tool": "measure"}],
                    }
                )
            },
            "done": True,
            "done_reason": "length" if truncated else "stop",
        }
        return httpx.Response(200, content=(json.dumps(obj) + "\n").encode())

    original = httpx.AsyncClient
    monkeypatch.setattr(
        "intelligence.llm.httpx.AsyncClient",
        lambda **kw: original(transport=httpx.MockTransport(respond), **kw),
    )
    monkeypatch.setenv("GEOFATHOM_RESEARCH_OLLAMA_CONTEXT", "32768")
    monkeypatch.setenv("GEOFATHOM_RESEARCH_OLLAMA_OUTPUT", "max")
    provider = OllamaProvider(
        Settings(llm_provider="ollama", llm_model="fixture")
    )
    prompt = json.dumps(
        {
            "question": "Measure",
            "plan_schema": typed_schema(Plan, allowed_tools={"measure"}),
        }
    )

    def run():
        return asyncio.run(
            complete(
                provider,
                "Return a plan.",
                prompt,
                time.monotonic() + 30,
                stage="plan generation",
                output_limit=4096,
            )
        )

    if always_truncated:
        with pytest.raises(PlanningOutputExhausted, match="length limit"):
            run()
    else:
        assert Plan.model_validate(run()).steps[0].tool == "measure"
    assert len(calls) == 2
    assert (
        research_response_schema.get() is None and research_stage.get() is None
    )


def test_partitioned_compiler_preserves_variants_edges_and_required_figures():
    from intelligence.research_partitioned import partitions, merge

    question = "Required exact tool multiset: measure, building_extraction, building_statistics, terrain_summary."
    contract = ResearchRequirements(
        steps=[
            {"tool": "measure"},
            {"tool": "building_extraction"},
            {
                "tool": "building_statistics",
                "depends_on_tools": ["building_extraction"],
            },
            {"tool": "terrain_summary"},
        ],
        allow_additional_tools=False,
        figure_policy="professional",
        required_figures=["building_footprint_map"],
    )
    groups = partitions(
        contract,
        question,
        [
            "measure",
            "building_extraction",
            "building_statistics",
            "terrain_summary",
        ],
    )
    assert groups
    assert any(
        {"building_extraction", "building_statistics"}
        <= {s.tool for s in group}
        for group in groups
    )
    a = Plan.model_validate(
        {
            "title": "Measure",
            "steps": [
                {"id": "a", "tool": "measure"},
                {"id": "z", "tool": "terrain_summary"},
            ],
            "figure_policy": "professional",
        }
    )
    b = Plan.model_validate(
        {
            "title": "Buildings",
            "steps": [
                {"id": "a", "tool": "building_extraction"},
                {
                    "id": "b",
                    "tool": "building_statistics",
                    "depends_on": ["a"],
                    "params": {"source_step": "a"},
                },
            ],
            "figure_policy": "professional",
            "figures": [{"source_step": "a", "kind": "building_footprint_map"}],
        }
    )
    candidate = merge([a, b], contract)
    assert len({s.id for s in candidate.steps}) == 4
    step = next(s for s in candidate.steps if s.tool == "building_statistics")
    assert (
        step.params["source_step"]
        == step.depends_on[0]
        == next(
            s.id for s in candidate.steps if s.tool == "building_extraction"
        )
    )
    assert candidate.figures[0].source_step == step.depends_on[0]
    assert (
        partitions(
            contract,
            question + " Test a hypothesis.",
            [
                "measure",
                "building_extraction",
                "building_statistics",
                "terrain_summary",
            ],
        )
        == []
    )
    with pytest.raises(ValueError):
        merge([a], contract)
