"""Deterministic preregistered decisions, never LLM-generated results."""

import operator
from math import isfinite

OPS = {
    "lt": operator.lt,
    "le": operator.le,
    "gt": operator.gt,
    "ge": operator.ge,
    "eq": operator.eq,
    "ne": operator.ne,
}


def _number(value):
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and isfinite(value)
    )


def evaluate_decisions(plan, sections):
    by_step = {s["step"]: s for s in sections}
    hypotheses = []
    for h in plan.get("hypotheses", []):
        criteria = []
        for c in h["criteria"]:
            section = by_step.get(c["step"], {})
            value = section.get("metrics", {}).get(c["metric"])
            row = {**c, "status": "inconclusive"}
            if (
                section.get("status") == "completed"
                and _number(value)
                and section.get("output_sha256")
            ):
                row.update(
                    observed=value,
                    output_sha256=section["output_sha256"],
                    status="satisfied"
                    if OPS[c["operator"]](value, c["threshold"])
                    else "not_satisfied",
                )
            criteria.append(row)
        states = {c["status"] for c in criteria}
        status = (
            "inconclusive"
            if "inconclusive" in states
            else "not_satisfied"
            if "not_satisfied" in states
            else "satisfied"
        )
        hypotheses.append(
            {
                "id": h["id"],
                "statement": h["statement"],
                "status": status,
                "criteria": criteria,
            }
        )
    selection = plan.get("model_selection")
    comparison = None
    if selection and selection.get("protocol") == "paired_reference_v1":
        from .research_statistics import evaluate_reference_protocol

        comparison = evaluate_reference_protocol(selection, by_step)
    elif selection:
        candidates = []
        reference_counts = set()
        for sid in selection["validation_steps"]:
            section = by_step.get(sid, {})
            metrics = section.get("metrics", {})
            row = {"step": sid, "status": "inconclusive"}
            if (
                section.get("status") == "completed"
                and section.get("output_sha256")
                and all(
                    _number(metrics.get(k))
                    for k in ("f1", "precision", "recall", "references")
                )
                and metrics["references"] > 0
            ):
                reference_counts.add(metrics["references"])
                row.update(
                    {
                        k: metrics[k]
                        for k in ("f1", "precision", "recall", "references")
                    }
                )
                row["output_sha256"] = section["output_sha256"]
                row["status"] = (
                    "eligible"
                    if all(
                        metrics[k] >= selection["minimum_" + k]
                        for k in ("f1", "precision", "recall")
                    )
                    else "below_threshold"
                )
            candidates.append(row)
        preferred = []
        if (
            any(c["status"] == "inconclusive" for c in candidates)
            or len(reference_counts) != 1
        ):
            status = "inconclusive"
        else:
            eligible = [c for c in candidates if c["status"] == "eligible"]
            if not eligible:
                status = "no_eligible_candidate"
            else:
                best = max(c["f1"] for c in eligible)
                preferred = [
                    c["step"]
                    for c in eligible
                    if best - c["f1"] <= selection["tie_tolerance"] + 1e-12
                ]
                status = "tie" if len(preferred) > 1 else "preferred"
        comparison = {
            "status": status,
            "preferred_steps": preferred,
            "candidates": candidates,
            "rule": selection,
            "scope": "Comparison on the approved reference and AOI only; not held-out performance or deployment approval.",
        }
    return {
        "hypotheses": hypotheses,
        "model_selection": comparison,
        "qualification": "Criteria are operational decisions, not proof of a scientific hypothesis or causal effects. No automatic model promotion. Missing evidence remains inconclusive.",
    }
