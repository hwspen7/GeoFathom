"""Regression tests for exact science, typed compiler and model provenance."""
import asyncio
import json
import time

import pytest
from intelligence.research_declared_protocol import parse,compile_declared,contract_for,require_exact_graph,constrain_plan_schema
from intelligence.research_plan import Plan,ResearchRequirements
from intelligence.research_protocol import typed_schema
from scripts.research_live_replay import question_for


def declared(plan):
    return question_for({"request":{"plan":plan.model_dump(mode="json"),"question":"Scientific study."}},0)


def sample():
    return Plan.model_validate({"title":"Study","steps":[
        {"id":"extract","tool":"building_extraction"},
        {"id":"statistics","tool":"building_statistics","params":{"source_step":"extract"},"depends_on":["extract"]}],
        "figure_policy":"professional","figures":[{"kind":"building_footprint_map","source_step":"extract"}]})


def test_explicit_graph_preserves_exact_parameters_and_source():
    p=sample();q=declared(p);compiled=parse(q)
    require_exact_graph(compiled,p)
    assert compiled.steps[1].params["source_step"]=="extract"
    assert compiled.steps[1].depends_on==["extract"]
    assert contract_for(compiled,q).allow_additional_tools is False
    assert all(r.unconditional for r in contract_for(compiled,q).steps)
    assert parse("Required exact tool multiset: measure.") is None


@pytest.mark.parametrize("mutation",[
    lambda q:q.replace("building_extraction, building_statistics.","building_statistics.",1),
    lambda q:q.replace('"id":"statistics"','"id":"extract"'),
    lambda q:q.replace('"source_step":"extract"','"source_step":"statistics"'),
    lambda q:q.replace('"id":"extract"','"id":"extract","id":"extract"'),
    lambda q:q+" Unexpected instructions.",
])
def test_malformed_explicit_declarations_fail_closed(mutation):
    with pytest.raises(ValueError):parse(mutation(declared(sample())))


def test_model_cannot_mutate_explicit_scientific_graph():
    p=sample();q=declared(p);calls=[]
    class Model:
        async def complete_json(self,system,prompt):
            calls.append(json.loads(prompt))
            if len(calls)==1:return {"title":"Invented","steps":[]}
            return {"title":"Building inventory and statistics"}
    compiled,contract,receipt=asyncio.run(compile_declared(Model(),parse(q),q,time.monotonic()+30))
    assert len(calls)==2
    assert receipt["compilation_mode"]=="explicit_protocol"
    assert receipt["autonomous_planning"] is False
    assert receipt["model_role"]=="presentation_title"
    require_exact_graph(compiled,p)
    assert compiled.intent_requirements==contract


def test_model_generated_scope_preserves_parameters_and_gate_policy():
    p=sample();q=declared(p);contract=contract_for(p,q)
    schema=constrain_plan_schema(typed_schema(Plan,allowed_tools={"building_extraction","building_statistics"}),
                                 contract,["building_extraction","building_statistics"],p)
    assert schema["properties"]["steps"]["minItems"]==schema["properties"]["steps"]["maxItems"]==2
    assert schema["$defs"]["Step"]["properties"]["when"]["type"]=="null"
    value=p.model_dump(mode="json")
    value["steps"][0]["params"]["probability_threshold"]=.7
    with pytest.raises(ValueError,match="parameters"):require_exact_graph(Plan.model_validate(value),p)


def test_requirement_retry_preserves_counts_and_deduplicates_sets():
    from intelligence.research_requirements import extract
    q="Required exact tool multiset: measure, measure."
    calls=[]
    class Model:
        async def complete_json(self,system,prompt):
            calls.append(json.loads(prompt))
            rows=[{"tool":"measure","quote":"measure"}]*(1 if len(calls)==1 else 2)
            return {"status":"supported","requirements":{"steps":rows,
                     "required_figures":["native_aoi_geometry","native_aoi_geometry"]}}
    result,source=asyncio.run(extract(Model(),q,time.monotonic()+30))
    assert source=="independent_model_extraction"
    assert len(calls)==2 and len(result.requirements.steps)==2
    assert result.requirements.required_figures==["native_aoi_geometry"]
    assert "counts" in calls[1]["validation_error"]


@pytest.mark.parametrize("question,steps,expected",[
    ("Required exact tool multiset: measure, measure.",
     [{"tool":"measure","quote":"Invented request"}],"not grounded"),
    ("Required tools: measure, spatial_select.",
     [{"tool":"measure","quote":"measure"}],"spatial_select"),
    ("Measure area.",
     [{"tool":"measure","quote":"Invented request"}],"not grounded"),
])
def test_semantic_extraction_rejection_does_not_retry(question,steps,expected):
    from intelligence.research_requirements import extract
    calls=[]
    class Model:
        async def complete_json(self,system,prompt):
            calls.append(json.loads(prompt))
            return {"status":"supported","requirements":{"steps":steps}}
    with pytest.raises(ValueError,match=expected):
        asyncio.run(extract(Model(),question,time.monotonic()+30))
    assert len(calls)==1


def test_structural_extraction_error_still_has_bounded_recovery():
    from intelligence.research_requirements import extract
    calls=[]
    class Model:
        async def complete_json(self,system,prompt):
            calls.append(json.loads(prompt))
            if len(calls)==1:return {"status":"supported","requirements":{"steps":[]}}
            return {"status":"supported","requirements":{"steps":[{"tool":"measure","quote":"Measure"}]}}
    result,source=asyncio.run(extract(Model(),"Measure the area.",time.monotonic()+30))
    assert len(calls)==2 and source=="independent_model_extraction"
    assert result.requirements.steps[0].tool=="measure"
    assert calls[1]["original_request"]==calls[0]
