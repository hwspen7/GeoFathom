"""Adaptive, preregistered building calibration on a common reference cohort.

Only choose among sealed trial pairs. A trial reserves one extraction and one
validation; no implicit retries, new models, changed data or relaxed criteria.
The same reference is used for optimization, so this is calibration, not a
held-out performance estimate.
"""

from .research_statistics import evaluate_reference_protocol


def pairs(plan):
    by_id = {s.id: s for s in plan.steps}
    return {
        v: by_id[by_id[v].params["source_step"]]
        for v in plan.optimization.validation_steps
    }


def trials(plan, state):
    return sorted(
        (
            {
                "validation": v,
                "extraction": s.id,
                **state[s.id]["optimization_trial"],
            }
            for v, s in pairs(plan).items()
            if "optimization_trial" in state[s.id]
        ),
        key=lambda r: r["round"],
    )


def model_pass_costs(plan, context):
    from .research_plan import route_models

    costs = {}
    for v, s in pairs(plan).items():
        _, secondary = route_models(
            context["models"],
            s.params["strategy"],
            context["memory_mb"],
            s.params.get("model_index"),
        )
        costs[v] = 1 + int(secondary is not None)
    return costs


def decision(plan, state, sections, costs=None):
    """Pure control decision; sections must be rebuilt from verified job outputs."""
    policy = plan.optimization.model_dump(mode="json")
    records = trials(plan, state)
    if len(records) > policy["max_trials"] or [
        r["round"] for r in records
    ] != list(range(1, len(records) + 1)):
        raise ValueError(
            "Optimization reservation trace exceeds its budget or has invalid round order."
        )
    if records and records[0]["validation"] != policy["validation_steps"][0]:
        raise ValueError(
            "Optimization did not start from the preregistered baseline."
        )
    reserved = {
        sid for r in records for sid in (r["extraction"], r["validation"])
    }
    if any(
        node["status"] in ("queued", "running", "completed", "failed")
        and sid not in reserved
        for sid, node in state.items()
    ):
        raise ValueError("Unreserved optimization job detected.")
    if any(
        state[r["validation"]]["status"] != "completed" for r in records[:-1]
    ):
        raise ValueError(
            "Optimization advanced before prior validation completed."
        )
    if costs is None:
        if policy["max_model_passes"] is not None:
            raise ValueError(
                "Explicit model-pass budget requires resolved route costs."
            )
        # Compatibility for pure decision tests without a frozen model catalog.
        costs = {v: 2 for v in pairs(plan)}
    if set(costs) != set(pairs(plan)) or any(
        type(v) is not int or v not in (1, 2) for v in costs.values()
    ):
        raise ValueError("Invalid candidate model-pass costs.")
    pass_budget = (
        policy["max_model_passes"]
        if policy["max_model_passes"] is not None
        else 2 * policy["max_trials"]
    )
    reserved_passes = sum(costs[r["validation"]] for r in records)
    if reserved_passes > pass_budget:
        raise ValueError("Optimization reservation exceeds model-pass budget.")
    completed = [
        r["validation"]
        for r in records
        if state[r["validation"]]["status"] == "completed"
    ]
    result = {
        "status": "running",
        "stop_reason": None,
        "trials": records,
        "trial_budget": policy["max_trials"],
        "reserved_trials": len(records),
        "completed_trials": len(completed),
        "job_budget": 2 * policy["max_trials"],
        "next_validation": None,
        "diagnosis": None,
        "comparison": None,
        "incumbent": None,
        "model_pass_budget": pass_budget,
        "reserved_model_passes": reserved_passes,
        "candidate_model_passes": costs,
        "pareto_steps": [],
        "objective_history": [],
    }

    def stop(reason, diagnosis):
        result.update(status="stopped", stop_reason=reason, diagnosis=diagnosis)
        return result

    if any(state[n]["status"] == "cancelled" for n in state):
        return stop("cancelled", "Operator cancellation; no further trial.")
    for r in records:
        if any(
            state[n]["status"] in ("failed", "blocked")
            for n in (r["extraction"], r["validation"])
        ):
            return stop(
                "trial_failed",
                "A trial failed execution or verification. Inspect its recorded error; do not infer a model-quality cause.",
            )
    # A reserved pair must complete before a new one may be selected.
    if records and len(completed) != len(records):
        result["next_validation"] = records[-1]["validation"]
        result["diagnosis"] = (
            "Complete the reserved trial before selecting another."
        )
        return result
    if not records:
        if costs[policy["validation_steps"][0]] > pass_budget:
            return stop(
                "model_pass_budget_exhausted",
                "The approved baseline cannot fit the model-pass budget.",
            )
        result.update(
            next_validation=policy["validation_steps"][0],
            diagnosis="Evaluate the preregistered baseline.",
        )
        return result
    comparison = evaluate_reference_protocol(
        {**policy, "validation_steps": completed}, sections
    )
    result["comparison"] = comparison
    if comparison["status"] == "inconclusive":
        return stop(
            "inconclusive_evidence",
            "Reference cohort, sample size or native support is insufficient or inconsistent.",
        )
    candidates = comparison["candidates"]
    small_target = policy["small_recall_target"]

    def small(c):
        return next(g for g in c["size_strata"] if g["size"] == "under_100_m2")

    if small_target is not None and any(
        small(c)["references"] < policy["minimum_small_references"]
        for c in candidates
    ):
        return stop(
            "insufficient_small_references",
            "Too few small reference buildings for the approved target.",
        )

    def goal(c):
        return c["status"] == "eligible" and (
            small_target is None or small(c)["recall"] >= small_target
        )

    def deficits(c):
        gaps = {
            k: max(0.0, policy["minimum_" + k] - c[k])
            for k in ("precision", "recall", "f1")
        }
        if small_target is not None:
            gaps["small_recall"] = max(0.0, small_target - small(c)["recall"])
        return gaps

    def quality(c):
        # Each gap is in [0,1], so the maximum and sum preserve the
        # operator's weakest objective without averaging it away.
        gaps = deficits(c)
        return (max(gaps.values()), sum(gaps.values()))

    def key(c):
        return (
            *quality(c),
            -c["rank_score"],
            costs[c["step"]] if policy["resource_tie_break"] else 0,
        )

    best = min(candidates, key=key)
    result["incumbent"] = best["step"]

    def objectives(c):
        return (
            [c["precision"], c["recall"], c["f1"]]
            + ([small(c)["recall"]] if small_target is not None else [])
            + [-costs[c["step"]]]
        )

    def dominates(a, b):
        x, y = objectives(a), objectives(b)
        return all(i >= j for i, j in zip(x, y)) and any(
            i > j for i, j in zip(x, y)
        )

    result["pareto_steps"] = [
        c["step"]
        for c in candidates
        if not any(
            dominates(other, c) for other in candidates if other is not c
        )
    ]
    anchor = candidates[0]
    stale = 0
    for j, c in enumerate(candidates):
        gain = False
        if j:
            old, new = quality(anchor), quality(c)
            epsilon = 1e-12
            minimum = policy["minimum_gain"]
            gain = (
                new[0] <= old[0] - minimum + epsilon
                or (
                    abs(new[0] - old[0]) <= epsilon
                    and new[1] <= old[1] - minimum + epsilon
                )
                or (
                    all(abs(a - b) <= epsilon for a, b in zip(old, new))
                    and c["rank_score"]
                    >= anchor["rank_score"] + minimum - epsilon
                )
            )
            if gain:
                anchor = c
                stale = 0
            else:
                stale += 1
        result["objective_history"].append(
            {
                "step": c["step"],
                "deficits": deficits(c),
                "maximum_deficit": quality(c)[0],
                "total_deficit": quality(c)[1],
                "rank_score": c["rank_score"],
                "meaningful_gain": gain,
                "rounds_without_gain": stale,
            }
        )
    result["rounds_without_gain"] = stale
    if goal(best):
        return stop(
            "target_met",
            "The approved calibration targets are met on the designated reference.",
        )
    if len(records) >= policy["max_trials"]:
        return stop(
            "trial_budget_exhausted",
            "The approved trial budget is exhausted; targets remain unmet.",
        )
    if stale >= policy["patience"]:
        return stop(
            "plateau",
            "No meaningful reduction in objective deficits or ranking-score improvement within approved patience.",
        )
    pool = pairs(plan)
    incumbent = pool[best["step"]].params
    remaining = [
        v
        for v in policy["validation_steps"]
        if v not in completed and state[pool[v].id]["status"] == "pending"
    ]
    if not remaining:
        return stop(
            "search_exhausted", "Every approved trial has been considered."
        )
    remaining = [
        v for v in remaining if costs[v] <= pass_budget - reserved_passes
    ]
    if not remaining:
        return stop(
            "model_pass_budget_exhausted",
            "Remaining approved candidates exceed the remaining model-pass budget.",
        )
    precision_gap = max(0.0, policy["minimum_precision"] - best["precision"])
    recall_gap = max(0.0, policy["minimum_recall"] - best["recall"])
    if small_target is not None:
        recall_gap = max(recall_gap, small_target - small(best)["recall"])
    if precision_gap == recall_gap == 0:
        recall_gap = max(0.0, best["precision"] - best["recall"])
        precision_gap = max(0.0, best["recall"] - best["precision"])

    def preference(v):
        args = pool[v].params
        dt = args["probability_threshold"] - incumbent["probability_threshold"]
        da = args["minimum_area_m2"] - incumbent["minimum_area_m2"]
        route = args["strategy"] != incumbent["strategy"] or args.get(
            "model_index"
        ) != incumbent.get("model_index")
        if recall_gap > precision_gap:
            return (int(dt < 0) + int(da < 0), int(route), -abs(dt))
        if precision_gap > recall_gap:
            return (int(dt > 0) + int(da > 0), int(route), -abs(dt))
        return (
            int(route),
            int(args["instance_mode"] != incumbent["instance_mode"]),
            abs(dt),
        )

    result["next_validation"] = max(
        remaining,
        key=lambda v: (
            *preference(v),
            -costs[v] if policy["resource_tie_break"] else 0,
        ),
    )
    result["diagnosis"] = (
        "Recall shortfall: prioritize lower thresholds or smaller area filters."
        if recall_gap > precision_gap
        else "Precision shortfall: prioritize stricter thresholds or area filters."
        if precision_gap > recall_gap
        else "Balanced shortfall: explore a different approved route or parameter."
    )
    return result


def reserve(plan, state, selection):
    """Persist this reservation under the run lease before enqueueing any job."""
    v = selection["next_validation"]
    extract = pairs(plan)[v]
    node = state[extract.id]
    if "optimization_trial" not in node:
        node["optimization_trial"] = {
            "round": len(trials(plan, state)) + 1,
            "reason": selection["diagnosis"],
        }
        return True
    return False


def stop_pending(state, reason):
    for node in state.values():
        if node["status"] == "pending":
            node.update(
                status="not_applicable",
                reason="Optimization stopped: " + reason,
            )
