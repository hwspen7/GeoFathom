"""Deterministic completion of unambiguous, frozen scientific obligations.

This is not intent extraction, a preset or execution approval. Ambiguous
variants, incompatible parameters and gated alternatives are left to the
model's bounded repair; the original strict Plan and coverage checks apply.
"""
from copy import deepcopy
import re

from .research_plan import Plan, TOOLS
from .research_figure_catalog import REGISTRY, resolved_specs
from .research_requirements import coverage_issues, _equal


def reviewed_area(context):
    """Compact, factual AOI evidence; never infer a location from asset names."""
    if context.area is None:
        return None
    from shapely.geometry import shape
    from jobs.reproducibility import canonical_hash
    geometry=shape(context.area)
    if geometry.geom_type not in ("Polygon","MultiPolygon") or geometry.is_empty or not geometry.is_valid:
        return None
    return {"status":"supplied_geometry","crs":"EPSG:4326",
            "bounds":list(geometry.bounds),"area_sha256":canonical_hash(context.area),
            "instruction":"Use this supplied AOI; no geographic clarification is needed."}


def geographic_clarification(question):
    """Recognize a renewed request for geographic extent, not science choices."""
    return bool(question and re.search(
        r"\b(?:which|what|where|specify|provide|define|identify|clarify|confirm)\b.{0,100}"
        r"\b(?:area|region|location|coordinates|bounds|extent|bounding box|study site|aoi|geographic boundary)\b",
        question, re.IGNORECASE) and not re.search(
        r"\b(?:method|variable|threshold|dates?|temporal|units?|resolution|dataset|data source)\b",
        question, re.IGNORECASE))


def complete_candidate(plan, contract):
    """Fill uniquely determined dependencies, parameters and figure bindings.

    Do not choose among parameter variants, remove gates, rewrite existing
    explicit parameters, add unrequested scientific operations, or modify
    the contract. Any invalid candidate falls back to ordinary model repair.
    """
    if plan.intent_requirements is not None:
        raise ValueError("A generated DAG cannot author its own requirements contract.")
    original=plan.model_dump(mode="json")
    raw=deepcopy(original)
    if contract.figure_policy is not None:
        raw["figure_policy"]=contract.figure_policy
    steps=raw["steps"]
    rows=contract.steps
    # Missing required steps may be compiled only from a single frozen row,
    # with registered defaults, uniquely bound references and no guessed gate.
    for _ in range(len(rows)+1):
        changed=False
        for row in rows:
            if row.gate or sum(r.tool==row.tool for r in rows)!=1:
                continue
            candidates=[s for s in steps if s["tool"]==row.tool]
            if len(candidates)>1:continue
            current=candidates[0] if candidates else None
            if current and (current.get("when") or any(
                    k not in current["params"] or not _equal(current["params"][k],v)
                    for k,v in row.params.items())):
                continue
            deps=set(row.depends_on_tools)
            # Registered ID parameters must refer to their actual source.
            source_tools={"building_statistics":"building_extraction",
                "building_terrain":"building_extraction",
                "building_reference_validation":"building_extraction",
                "spatial_statistics":"spatial_select"}
            source_tool=source_tools.get(row.tool)
            if source_tool:deps.add(source_tool)
            upstream={}
            for tool in sorted(deps):
                choices=[s for s in steps if s["tool"]==tool and s is not current]
                if len(choices)==1:upstream[tool]=choices[0]["id"]
            if set(upstream)!=deps:continue
            if current is not None:
                # Only add missing edges; existing source bindings are immutable.
                if source_tool and current["params"].get("source_step")!=upstream[source_tool]:
                    continue
                missing=[sid for sid in upstream.values() if sid not in current["depends_on"]]
                if missing:
                    current["depends_on"].extend(missing);changed=True
                continue
            if len(steps)>=24 or row.tool in contract.forbidden_tools:
                continue
            params=dict(row.params)
            if source_tool:params["source_step"]=upstream[source_tool]
            try:
                params=TOOLS[row.tool][0].model_validate(params).model_dump(mode="json")
            except ValueError:
                continue
            # Never invent a binding for multi-source operations.
            if "comparison_step" in params or ("source_step" in params and not source_tool):
                continue
            used={s["id"] for s in steps}
            sid=next((f"required_{i}" for i in range(1,25) if f"required_{i}" not in used),None)
            if sid is None:continue
            steps.append({"id":sid,"tool":row.tool,"params":params,
                          "depends_on":list(dict.fromkeys(upstream.values()))})
            changed=True
        if not changed:break
    try:
        candidate=Plan.model_validate(raw)
        specs=resolved_specs(candidate.model_dump(mode="json"))
        existing={f["kind"] for f in specs}
        for kind in contract.required_figures:
            if kind in existing:continue
            sources=[s for s in candidate.steps if s.tool==REGISTRY[kind][0]]
            if len(sources)!=1:continue
            raw.setdefault("figures",[]).append({"kind":kind,"source_step":sources[0].id})
            existing.add(kind)
        candidate=Plan.model_validate(raw)
    except ValueError:
        return plan
    # No weakening of the frozen contract, even for figures or extra variants.
    # Return partial improvements only if they eliminate at least one issue
    # without introducing a new kind of violation.
    before=coverage_issues(plan,contract)
    after=coverage_issues(candidate,contract)
    def identity(issue):
        return issue["type"],issue.get("requirement")
    if set(map(identity,after))-set(map(identity,before)):
        return plan
    return candidate
