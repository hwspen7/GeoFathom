"""Mission admission, public-source scope and bounded follow-up regressions."""
import asyncio
import pytest
from shapely.geometry import box,mapping,shape
from intelligence.research_mission import area_candidate,locate_candidates,MissionFollowup,coverage_matrix,synthesis
from intelligence.research_plan import Plan,ResearchContext
from intelligence.research_source_preparation import schedule,SourceRequest
from intelligence.research_public_adapters import sst_request

AREA=mapping(box(-83.1,40,-83,40.1))

def test_location_radius_and_boundary_identity():
    place={"id":"osm:node:1","display_name":"Test","source":"fixture","longitude":-83.05,"latitude":40.05,"geometry":None}
    with pytest.raises(ValueError,match="polygon"):area_candidate(place)
    a=area_candidate(place,100);b=area_candidate(place,200)
    assert shape(a["area"]).is_valid and shape(b["area"]).covers(shape(a["area"]))
    assert a["place_sha256"]!=b["place_sha256"]
    with pytest.raises(ValueError,match="grounded"):
        asyncio.run(locate_candidates("Paris","Measure Columbus",100))

def test_mission_envelope_must_be_explicit():
    with pytest.raises(ValueError):MissionFollowup(allowed_tools=["measure"],confirm_revision=False)
    with pytest.raises(ValueError):MissionFollowup(allowed_tools=["measure"],round_limit=4,confirm_revision=True)

def test_sst_observations_are_specific_to_reviewed_area():
    p=Plan.model_validate({"title":"SST trend","steps":[{"id":"t","tool":"raster_trend"}]})
    a=sst_request([-146,14,-143,17],"2021-01-01",16,16,p)
    b=sst_request([-36,-16,-33,-13],"2021-01-01",16,16,p)
    assert a["query"]!=b["query"] and len(a["dates"])==16
    with pytest.raises(ValueError):sst_request([-146,14,-143,17],"2021-01-01",3,16,p)

def test_generic_time_series_is_not_silently_substituted():
    p=Plan.model_validate({"title":"Trend","steps":[{"id":"t","tool":"raster_trend"}]})
    c=ResearchContext(area=AREA)
    assert not any(x["mode"]=="oisst_timeseries" for x in schedule(p,c)["actions"])
    req=SourceRequest(question="Sea temperature",plan=p,context=c,sst_start="2021-01-01")
    assert any(x["mode"]=="oisst_timeseries" for x in schedule(p,c,req)["actions"])

def test_audit_distinguishes_missing_results():
    p=Plan.model_validate({"title":"Measure","steps":[{"id":"a","tool":"measure"}]})
    rows=coverage_matrix(p,{"sections":[]})
    assert rows[0]["verified"] is False


def test_place_intent_compaction_preserves_root_fields():
    import json
    from intelligence.research_mission import PlaceIntent
    from intelligence.research_runtime import compact_native_prompt
    raw=json.loads(compact_native_prompt(json.dumps({"schema":PlaceIntent.model_json_schema(),"question":"Study Lyon, France."})))
    assert set(raw["response_fields"]["PlaceIntent"])=={"place_quote","status","clarification"}
    assert set(raw["status_values"])=={"located","clarification"}


def test_unique_qualified_place_recovery_is_grounded_and_not_model_success(monkeypatch):
    from intelligence.research_mission import locate,MissionRequest,qualified_place_mentions
    import places.geocoding
    q="Analyze elevation at Lyon, France, and report results."
    calls=[]
    class Provider:
        async def complete_json(self,system,prompt):
            return {"status":"clarification","clarification":"Which area?"}
    async def search(query,settings,limit=5):
        calls.append(query)
        return [{"id":"osm:node:123","display_name":"Lyon, France","source":"fixture","longitude":4.83,"latitude":45.75}]
    monkeypatch.setattr(places.geocoding,"search_places",search)
    result=asyncio.run(locate(MissionRequest(question=q,radius_m=100),Provider()))
    assert result["stage"]=="area_review"
    assert result["location_resolution"]=="explicit_qualified_text_recovery"
    assert calls==["Lyon, France"]
    assert len(result["location_attempts"])==3
    assert qualified_place_mentions("Compare Lyon, France, with Porto, Portugal.")==["Lyon, France","Porto, Portugal"]
    calls.clear()
    result=asyncio.run(locate(MissionRequest(question="Compare Lyon, France, with Porto, Portugal.",radius_m=100),Provider()))
    assert result["stage"]=="clarification" and not calls


def test_model_place_quote_expands_only_existing_qualifiers(monkeypatch):
    from intelligence.research_mission import locate,MissionRequest
    import places.geocoding
    class Provider:
        async def complete_json(self,system,prompt):
            return {"status":"located","place_quote":"Lyon"}
    async def search(query,settings,limit=5):
        assert query=="Lyon, France"
        return []
    monkeypatch.setattr(places.geocoding,"search_places",search)
    result=asyncio.run(locate(MissionRequest(question="At Lyon, France, map slopes.",radius_m=100),Provider()))
    assert result["stage"]=="area_unavailable"
    assert result["location_resolution"]=="model_extracted_place"
    assert result["location_attempts"][-1]["candidate_count"]==0


def test_design_accepts_real_chinese_question_but_not_declaration():
    from intelligence.research_design import Design
    assert Design(status="clarification",clarification="需要哪个研究时期？").status=="clarification"
    with pytest.raises(ValueError,match="Clarification must be a question"):
        Design(status="clarification",clarification="Estimate the temperature.")
