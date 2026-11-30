"""Adaptive, preregistered building calibration on a common reference cohort.

Only choose among sealed trial pairs. A trial reserves one extraction and one
validation; no implicit retries, new models, changed data or relaxed criteria.
The same reference is used for optimization, so this is calibration, not a
held-out performance estimate.
"""
from .research_statistics import evaluate_reference_protocol

def pairs(plan):
    by_id={s.id:s for s in plan.steps}
    return {v:by_id[by_id[v].params["source_step"]] for v in plan.optimization.validation_steps}

def trials(plan,state):
    return sorted(({"validation":v,"extraction":s.id,**state[s.id]["optimization_trial"]}
                   for v,s in pairs(plan).items() if "optimization_trial" in state[s.id]),
                  key=lambda r:r["round"])

def decision(plan,state,sections):
    """Pure control decision; sections must be rebuilt from verified job outputs."""
    policy=plan.optimization.model_dump(mode="json")
    records=trials(plan,state)
    if len(records)>policy["max_trials"] or [r["round"] for r in records]!=list(range(1,len(records)+1)):
        raise ValueError("Optimization reservation trace exceeds its budget or has invalid round order.")
    if records and records[0]["validation"]!=policy["validation_steps"][0]:
        raise ValueError("Optimization did not start from the preregistered baseline.")
    reserved={sid for r in records for sid in (r["extraction"],r["validation"])}
    if any(node["status"] in ("queued","running","completed","failed") and sid not in reserved for sid,node in state.items()):
        raise ValueError("Unreserved optimization job detected.")
    if any(state[r["validation"]]["status"]!="completed" for r in records[:-1]):
        raise ValueError("Optimization advanced before prior validation completed.")
    completed=[r["validation"] for r in records if state[r["validation"]]["status"]=="completed"]
    result={"status":"running","stop_reason":None,"trials":records,"trial_budget":policy["max_trials"],
            "reserved_trials":len(records),"completed_trials":len(completed),"job_budget":2*policy["max_trials"],
            "next_validation":None,"diagnosis":None,"comparison":None,"incumbent":None}
    def stop(reason,diagnosis):
        result.update(status="stopped",stop_reason=reason,diagnosis=diagnosis)
        return result
    if any(state[n]["status"]=="cancelled" for n in state):
        return stop("cancelled","Operator cancellation; no further trial.")
    for r in records:
        if any(state[n]["status"] in ("failed","blocked") for n in (r["extraction"],r["validation"])):
            return stop("trial_failed","A trial failed execution or verification. Inspect its recorded error; do not infer a model-quality cause.")
    # A reserved pair must complete before a new one may be selected.
    if records and len(completed)!=len(records):
        result["next_validation"]=records[-1]["validation"]
        result["diagnosis"]="Complete the reserved trial before selecting another."
        return result
    if not records:
        result.update(next_validation=policy["validation_steps"][0],diagnosis="Evaluate the preregistered baseline.")
        return result
    comparison=evaluate_reference_protocol({**policy,"validation_steps":completed},sections)
    result["comparison"]=comparison
    if comparison["status"]=="inconclusive":
        return stop("inconclusive_evidence","Reference cohort, sample size or native support is insufficient or inconsistent.")
    candidates=comparison["candidates"]
    small_target=policy["small_recall_target"]
    def small(c):
        return next(g for g in c["size_strata"] if g["size"]=="under_100_m2")
    if small_target is not None and any(small(c)["references"]<policy["minimum_small_references"] for c in candidates):
        return stop("insufficient_small_references","Too few small reference buildings for the approved target.")
    def goal(c):
        return c["status"]=="eligible" and (small_target is None or small(c)["recall"]>=small_target)
    # First satisfy the approved constraints; within equal feasibility prefer
    # the approved ranking score, with earlier trials breaking exact ties.
    best=max(candidates,key=lambda c:(goal(c),c["rank_score"]))
    result["incumbent"]=best["step"]
    if goal(best):
        return stop("target_met","The approved calibration targets are met on the designated reference.")
    if len(records)>=policy["max_trials"]:
        return stop("trial_budget_exhausted","The approved trial budget is exhausted; targets remain unmet.")
    # Patience tracks meaningful improvement against the best score observed
    # before the current trial, not merely the immediately preceding trial.
    anchor=candidates[0]["rank_score"]; stale=0
    for c in candidates[1:]:
        if c["rank_score"]>=anchor+policy["minimum_gain"]-1e-12:
            anchor=c["rank_score"];stale=0
        else:stale+=1
    result["rounds_without_gain"]=stale
    if stale>=policy["patience"]:
        return stop("plateau","No meaningful ranking-score improvement within approved patience.")
    pool=pairs(plan); incumbent=pool[best["step"]].params
    remaining=[v for v in policy["validation_steps"] if v not in completed and state[pool[v].id]["status"]=="pending"]
    if not remaining:
        return stop("search_exhausted","Every approved trial has been considered.")
    precision_gap=max(0.,policy["minimum_precision"]-best["precision"])
    recall_gap=max(0.,policy["minimum_recall"]-best["recall"])
    if small_target is not None:recall_gap=max(recall_gap,small_target-small(best)["recall"])
    if precision_gap==recall_gap==0:
        recall_gap=max(0.,best["precision"]-best["recall"])
        precision_gap=max(0.,best["recall"]-best["precision"])
    def preference(v):
        args=pool[v].params
        dt=args["probability_threshold"]-incumbent["probability_threshold"]
        da=args["minimum_area_m2"]-incumbent["minimum_area_m2"]
        route=args["strategy"]!=incumbent["strategy"] or args.get("model_index")!=incumbent.get("model_index")
        if recall_gap>precision_gap:return (int(dt<0)+int(da<0),int(route),-abs(dt))
        if precision_gap>recall_gap:return (int(dt>0)+int(da>0),int(route),-abs(dt))
        return (int(route),int(args["instance_mode"]!=incumbent["instance_mode"]),abs(dt))
    result["next_validation"]=max(remaining,key=preference)
    result["diagnosis"]=("Recall shortfall: prioritize lower thresholds or smaller area filters."
                         if recall_gap>precision_gap else "Precision shortfall: prioritize stricter thresholds or area filters."
                         if precision_gap>recall_gap else "Balanced shortfall: explore a different approved route or parameter.")
    return result

def reserve(plan,state,selection):
    """Persist this reservation under the run lease before enqueueing any job."""
    v=selection["next_validation"]; extract=pairs(plan)[v]
    node=state[extract.id]
    if "optimization_trial" not in node:
        node["optimization_trial"]={"round":len(trials(plan,state))+1,"reason":selection["diagnosis"]}
        return True
    return False

def stop_pending(state,reason):
    for node in state.values():
        if node["status"]=="pending":
            node.update(status="not_applicable",reason="Optimization stopped: "+reason)
