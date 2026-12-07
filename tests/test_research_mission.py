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
