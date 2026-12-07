"""Compile explicitly supplied scientific operation declarations without rewriting them.

The language model supplies a presentation title only for this mode. The
operator's exact typed DAG is authoritative; this is NOT autonomous planning.
No historic result, expected metric or benchmark fixture is consulted.
"""
import json
import re
from collections import Counter
from functools import lru_cache

from pydantic import Field
from .research_plan import Plan, ResearchRequirements, Strict
from .research_requirements import exact_tool_multiset, require_coverage, attach, complete
from jobs.reproducibility import canonical_hash

MARKER="Preserve these operation parameters and dependency references:"
POLICY=re.compile(r"\s*\.\s*Figure policy:\s*(professional|all_steps|selected)\s*\.")
FIGURES=re.compile(r"\s*Required figures:\s*")


class ProtocolTitle(Strict):
    title: str=Field(min_length=1,max_length=180)


def _unique_object(pairs):
    result={}
    for key,value in pairs:
        if key in result:raise ValueError("Duplicate key in explicit scientific declaration: "+key)
        result[key]=value
    return result


def _reject_constant(value):
    raise ValueError("Non-finite explicit scientific parameter: "+value)


def parse(question):
    """Recognize only the explicit, sentence-delimited declaration grammar.

    Malformed declarations fail closed; free-form questions never enter this
    path. Required figures must point to their exact declared source step.
    """
    if MARKER not in question:return None
    if question.count(MARKER)!=1:raise ValueError("Provide exactly one scientific operation declaration.")
    prefix,tail=question.split(MARKER,1)
    exact=exact_tool_multiset(prefix)
    if exact is None or not prefix.rstrip().endswith("."):
        raise ValueError("Explicit operations require a preceding exact tool multiset.")
    decoder=json.JSONDecoder(object_pairs_hook=_unique_object,parse_constant=_reject_constant)
    tail=tail.lstrip()
    steps,end=decoder.raw_decode(tail)
    if not isinstance(steps,list) or any(not isinstance(s,dict) or
        not {"id","tool","params","depends_on"}<=set(s) or set(s)-{"id","tool","params","depends_on","when"}
        for s in steps):
        raise ValueError("Declare each step's ID, tool, parameters and dependencies explicitly.")
    rest=tail[end:];policy=POLICY.match(rest)
    if policy is None:raise ValueError("Explicit operation declaration requires a figure policy.")
    rest=rest[policy.end():];figures=[]
    if rest.strip():
        marker=FIGURES.match(rest)
        if marker is None:raise ValueError("Unexpected content following the explicit figure policy.")
        figures,end=decoder.raw_decode(rest[marker.end():])
        if rest[marker.end()+end:].strip()!=".":
            raise ValueError("Unexpected content following the explicit figure list.")
    plan=Plan.model_validate({"title":"Declared scientific protocol","steps":steps,
                              "figure_policy":policy[1],"figures":figures})
    if Counter(exact)!=Counter(s.tool for s in plan.steps):
        raise ValueError("Declared scientific operations differ from the exact tool multiset.")
    return plan


def contract_for(plan,question,explicit=None):
    by_id={s.id:s for s in plan.steps}
    @lru_cache(maxsize=24)
    def unconditional(sid):
        step=by_id[sid]
        return step.when is None and all(unconditional(d) for d in step.depends_on)
    rows=[]
    for s in plan.steps:
        gate=s.when.model_dump(mode="json") if s.when else None
        if gate:gate["source_tool"]=by_id[gate.pop("source_step")].tool
        rows.append({"tool":s.tool,"quote":s.tool,
            "params":{k:v for k,v in s.params.items() if k not in ("source_step","comparison_step")},
            "depends_on_tools":list(dict.fromkeys(by_id[d].tool for d in s.depends_on)),
            "unconditional":unconditional(s.id),"gate":gate})
    contract=ResearchRequirements.model_validate({"steps":rows,"allow_additional_tools":False,
         "figure_policy":plan.figure_policy,"required_figures":list(dict.fromkeys(f.kind for f in plan.figures))})
    require_coverage(plan,contract)
    if explicit is not None:
        from .research_requirements import verify_quotes,verify_declared_tools
        verify_quotes(explicit,question);verify_declared_tools(explicit,question)
        require_coverage(plan,explicit)
    return contract


async def compile_declared(provider,plan,question,deadline,explicit=None):
    contract=contract_for(plan,question,explicit)
    # Expose only a title field to the model; the requested computation is
    # already explicit and is not a probabilistic generation task.
    data={"question":question,"declared_steps":[s.model_dump(mode="json") for s in plan.steps],
          "figure_policy":plan.figure_policy,"schema":ProtocolTitle.model_json_schema()}
    system=("Return a concise scientific title as JSON. The operator has explicitly supplied every "
            "operation, parameter, dependency and figure policy. Do not propose steps, gates, "
            "figures, metrics or findings. Do not claim the computation has been executed.")
    for attempt in range(2):
        raw=await complete(provider,system,json.dumps(data,ensure_ascii=False,separators=(",",":")),
                           deadline,stage="plan generation",output_limit=512)
        try:
            title=ProtocolTitle.model_validate(raw).title.strip()
            if not title:raise ValueError("Empty protocol title.")
            break
        except ValueError:
            if attempt:raise
            system+=" Return only the title string inside the JSON object."
    candidate=Plan.model_validate({**plan.model_dump(mode="json"),"title":title})
    candidate=attach(candidate,contract)
    return candidate,contract,{"compilation_mode":"explicit_protocol",
         "model_role":"presentation_title","autonomous_planning":False,
         "declaration_sha256":canonical_hash({k:v for k,v in plan.model_dump(mode="json").items() if k!="title"})}


def graph_signatures(plan):
    """ID-independent identity, including physical parameters and gate edges."""
    by_id={s.id:s for s in plan.steps}
    @lru_cache(maxsize=24)
    def visit(sid):
        s=by_id[sid];params=dict(s.params)
        for key in ("source_step","comparison_step"):
            if key in params:params[key]=visit(params[key])
        gate=s.when.model_dump(mode="json") if s.when else None
        if gate:gate["source_step"]=visit(gate["source_step"])
        return canonical_hash({"tool":s.tool,"params":params,
            "dependencies":sorted(visit(d) for d in s.depends_on),"when":gate})
    return {sid:visit(sid) for sid in by_id}


def require_exact_graph(candidate,declared):
    from .research_figure_catalog import resolved_specs
    a,b=graph_signatures(candidate),graph_signatures(declared)
    if Counter(a.values())!=Counter(b.values()):
        raise ValueError("Generated DAG differs from the explicit scientific operation parameters or dependency references.")
    if candidate.figure_policy!=declared.figure_policy:
        raise ValueError("Generated figure policy differs from the explicit declaration.")
    if candidate.hypotheses or candidate.optimization or candidate.model_selection or candidate.holdout:
        raise ValueError("Generated DAG added an undeclared experimental policy.")
    actual=Counter((f["kind"],a[f["source_step"]]) for f in resolved_specs(candidate.model_dump(mode="json")))
    required=Counter((f["kind"],b[f["source_step"]]) for f in resolved_specs(declared.model_dump(mode="json")))
    if required!=actual:raise ValueError("Generated figure bindings differ from the explicit declaration.")


def constrain_plan_schema(schema,contract,exact=None,declared=None):
    """Tighten only facts explicitly known before the model call.

    The server's semantic graph/coverage validators remain authoritative.
    """
    props=schema.get("properties",{})
    if exact:
        props["steps"]["minItems"]=props["steps"]["maxItems"]=len(exact)
    if contract.figure_policy:
        props["figure_policy"]={"type":"string","const":contract.figure_policy}
        if contract.figure_policy!="selected":
            schema["required"]=list(dict.fromkeys(schema.get("required",[])+["figure_policy"]))
    node=schema.get("$defs",{}).get("Step",{})
    if (exact and len(exact)==1) or (declared and all(s.when is None for s in declared.steps)) or (
        not contract.allow_additional_tools and all(r.unconditional for r in contract.steps)):
        if "when" in node.get("properties",{}):
            node["properties"]["when"]={"type":"null","default":None}
    if exact and len(exact)==1 and "depends_on" in node.get("properties",{}):
        node["properties"]["depends_on"]={"type":"array","maxItems":0,"default":[]}
    if declared:
        # Additional unsolicited figures can introduce scientifically
        # unsupported products. Explicit requests already bind figure kinds
        # to steps; professional defaults are materialized by the server.
        if "figures" in props:
            if not declared.figures:
                props["figures"]={"type":"array","maxItems":0,"default":[]}
            else:
                figure=schema.get("$defs",{}).get("FigureRequest",{})
                if "kind" in figure.get("properties",{}):
                    figure["properties"]["kind"]["enum"]=sorted({f.kind for f in declared.figures})
                props["figures"]["maxItems"]=len(declared.figures)
        for key in ("hypotheses","model_selection","optimization","holdout"):
            if key in props:
                props[key]={"type":"array","maxItems":0} if key=="hypotheses" else (
                    {"type":"boolean","const":False} if key=="holdout" else {"type":"null"})
    return schema
