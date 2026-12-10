import copy
import pytest
from intelligence.research_campaign import decision
from intelligence.research_factorial import PROTOCOLS,specification


def root(family="runoff_factorial",values=(2.,10.,20.,50.)):
    plan=specification(family)
    evidence={}
    add_evidence(evidence,plan["steps"],values,family)
    return plan,evidence


def add_evidence(evidence,steps,values,family):
    metric=PROTOCOLS[family][-2]
    for step,value in zip(steps,values):
        evidence[step["id"]]={"status":"completed","output_sha256":"a"*64,
            "result":{"support_sha256":"b"*64,"provenance":{"source_sha256":{"asset":"c"*64}}},
            "metrics":{"valid_pixels":100,"cell_area_m2":1.,metric:value}}


def extend(plan,evidence,values,family="runoff_factorial"):
    d=decision(plan,evidence)
    assert d["status"]=="next_round"
    plan["steps"]+=d["next_steps"]
    add_evidence(evidence,d["next_steps"],values,family)
    return d


def test_campaign_linear_sampled_stop():
    p,e=root()
    d=extend(p,e,[11.,30.])
    assert d["axis"]=="rainfall_mm"
    assert [s["params"]["rainfall_mm"] for s in d["next_steps"]]==[75.,75.]
    final=decision(p,e)
    assert final["status"]=="sampled_tolerance_met"
    assert final["midpoint_residuals"]==[0.,0.]
    assert final["remaining_jobs"]==4 and final["next_steps"]==[]


@pytest.mark.parametrize("values,status",[
    ([2.5,11.,11.5,31.],"sampled_tolerance_met"),
    ([2.5,11.,4.,13.],"budget_exhausted")])
def test_campaign_refines_nonlinear_axis_and_stops_at_budget(values,status):
    p,e=root();extend(p,e,[3.,12.])
    d=extend(p,e,values)
    assert [s["params"]["rainfall_mm"] for s in d["next_steps"]]==[62.5,62.5,87.5,87.5]
    final=decision(p,e)
    assert final["status"]==status and final["total_planned_jobs"]==10
    assert final["remaining_jobs"]==0 and final["next_steps"]==[]
    assert len(final["local_residuals"])==4


def test_campaign_savi_threshold_axis_and_tie_break():
    p,e=root("savi_factorial",(.8,.2,.7,.1))
    d=extend(p,e,[.5,.4],"savi_factorial")
    assert d["axis"]=="threshold"
    assert decision(p,e)["status"]=="sampled_tolerance_met"
    p,e=root("savi_factorial",(.8,.6,.6,.4))
    assert decision(p,e)["axis"]=="soil_l"


@pytest.mark.parametrize("mutation",["missing","failed","support","source","count","cell","hash","nan","bool","huge","nonmonotone"])
def test_campaign_rejects_incomplete_or_invalid_midpoint(mutation):
    p,e=root();extend(p,e,[3.,12.]);r=e["refine_0"]
    if mutation=="missing":del e["refine_0"]
    elif mutation=="failed":r["status"]="failed"
    elif mutation=="support":r["result"]["support_sha256"]="d"*64
    elif mutation=="source":r["result"]["provenance"]["source_sha256"]["asset"]="d"*64
    elif mutation=="count":r["metrics"]["valid_pixels"]=99
    elif mutation=="cell":r["metrics"]["cell_area_m2"]=2.
    elif mutation=="hash":r["output_sha256"]="bad"
    else:r["metrics"]["runoff_depth_mm"]={"nan":float("nan"),"bool":True,"huge":10**1000,"nonmonotone":1.}[mutation]
    d=decision(p,e)
    assert d["status"]=="inconclusive" and d["next_steps"]==[]


@pytest.mark.parametrize("change",["parameter","identity","dependency","order","extra","unsupported"])
def test_campaign_rejects_changed_graph(change):
    p,e=root();extend(p,e,[3.,12.])
    if change=="parameter":p["steps"][4]["params"]["rainfall_mm"]=74.
    elif change=="identity":p["steps"][4]["id"]="invented"
    elif change=="dependency":p["steps"][4]["depends_on"]=["factorial_0"]
    elif change=="order":p["steps"][4:]=reversed(p["steps"][4:])
    elif change=="extra":p["steps"].append(copy.deepcopy(p["steps"][-1]))
    else:p=specification("routing_factorial")
    with pytest.raises(ValueError):decision(p,e)


def test_campaign_rejects_unnecessary_quarter_round():
    p,e=root();extend(p,e,[3.,12.]);extend(p,e,[2.5,11.,11.5,31.])
    e["refine_0"]["metrics"]["runoff_depth_mm"]=11.
    e["refine_1"]["metrics"]["runoff_depth_mm"]=30.
    # Make quarter points compatible with the changed midpoint so the
    # unnecessary-round check, rather than monotonicity, determines rejection.
    with pytest.raises(ValueError,match="unnecessary"):decision(p,e)


def test_campaign_root_without_complete_evidence_is_inconclusive():
    p,e=root();del e["factorial_3"]
    assert decision(p,e)["status"]=="inconclusive"
