"""Independent request decomposition and deterministic plan-coverage checks.

A requirement contract is extracted from the original question before any
candidate DAG exists. An operator can supply an authoritative typed contract
instead. The compiler cannot silently rewrite the frozen contract. This
checks extracted/declared requirements, not arbitrary natural-language truth.
"""
import asyncio
import json
import time
from pydantic import Field,model_validator
from typing import Literal

from .research_plan import Strict, ResearchRequirements, TOOLS, catalog
from .research_figure_catalog import public_registry, resolved_specs
from jobs.reproducibility import canonical_hash


class IntentAssessment(Strict):
    status: Literal["supported","clarification","unsupported"]
    requirements: ResearchRequirements | None = None
    clarification: str | None = Field(default=None,max_length=300)
    @model_validator(mode="after")
    def coherent(self):
        if (self.requirements is not None)!=(self.status=="supported"):
            raise ValueError("Only supported requests contain a requirements contract.")
        if self.status=="clarification":
            if not self.clarification or not self.clarification.endswith(("?","？")):
                raise ValueError("Clarification must be a question.")
        elif self.clarification is not None:
            raise ValueError("Unexpected clarification.")
        return self


class CoverageError(ValueError):
    def __init__(self,issues):
        self.issues=issues
        super().__init__("Scientific requirement coverage failed: "+"; ".join(
            issue["message"] for issue in issues)[:440])


def verify_quotes(contract,question,*,required=False):
    for row in contract.steps:
        if (required and not row.quote) or (row.quote is not None and row.quote not in question):
            raise ValueError("Scientific requirement quote is not grounded in the original question.")


def _equal(actual,expected):
    if isinstance(expected,bool) or isinstance(actual,bool):
        return type(actual) is type(expected) and actual==expected
    if isinstance(expected,(int,float)) and isinstance(actual,(int,float)):
        return actual==expected
    if isinstance(expected,list):
        return isinstance(actual,list) and len(actual)==len(expected) and all(_equal(a,b) for a,b in zip(actual,expected))
    if isinstance(expected,dict):
        return isinstance(actual,dict) and set(actual)==set(expected) and all(_equal(actual[k],v) for k,v in expected.items())
    return type(actual) is type(expected) and actual==expected


def coverage_issues(plan,requirements):
    by_id={s.id:s for s in plan.steps}
    def unconditional(step,seen=None):
        # Plan is already a valid DAG; also reject cycles if invoked on an
        # unvalidated object. A gated ancestor makes a descendant conditional.
        seen=set() if seen is None else seen
        return step.id not in seen and step.when is None and all(
            unconditional(by_id[d],seen|{step.id}) for d in step.depends_on)
    def matches(step,row):
        if step.tool!=row.tool or any(k not in step.params or not _equal(step.params[k],v) for k,v in row.params.items()):
            return False
        if not set(row.depends_on_tools)<={by_id[d].tool for d in step.depends_on}:
            return False
        if row.unconditional and not unconditional(step):
            return False
        if row.gate:
            gate=step.when
            if not gate or by_id[gate.source_step].tool!=row.gate.source_tool or gate.metric!=row.gate.metric or gate.operator!=row.gate.operator or not _equal(gate.threshold,row.gate.threshold):
                return False
        return True

    issues=[]
    # Bipartite matching ensures two required parameter variants cannot
    # be satisfied by a single scientific step, even if one is less specific.
    options=[[s.id for s in plan.steps if matches(s,row)] for row in requirements.steps]
    assigned={}
    def place(index,seen):
        for step_id in options[index]:
            if step_id in seen:continue
            seen.add(step_id)
            if step_id not in assigned or place(assigned[step_id],seen):
                assigned[step_id]=index
                return True
        return False
    for index in sorted(range(len(options)),key=lambda i:len(options[i])):
        if not place(index,set()):
            row=requirements.steps[index]
            issues.append({"type":"missing_requirement","requirement":index,
                "message":f"Missing distinct matching step for {row.tool} (parameters, dependencies and conditions must match).",
                "required":row.model_dump(mode="json")})
    actual={s.tool for s in plan.steps}
    forbidden=actual&set(requirements.forbidden_tools)
    if forbidden:
        issues.append({"type":"forbidden_tools","message":"Forbidden tools: "+", ".join(sorted(forbidden))})
    if not requirements.allow_additional_tools:
        extra=actual-{r.tool for r in requirements.steps}
        if extra:issues.append({"type":"unrequested_tools","message":"Unrequested tools: "+", ".join(sorted(extra))})
    if requirements.figure_policy and plan.figure_policy!=requirements.figure_policy:
        issues.append({"type":"figure_policy","message":"Required figure policy: "+requirements.figure_policy})
    actual_figures={f["kind"] for f in resolved_specs(plan.model_dump(mode="json"))}
    missing=set(requirements.required_figures)-actual_figures
    if missing:
        issues.append({"type":"missing_figures","message":"Missing registered figures: "+", ".join(sorted(missing))})
    return issues


def require_coverage(plan,requirements):
    issues=coverage_issues(plan,requirements)
    if issues:raise CoverageError(issues)


def proposal_schema(model):
    """The compiler may not author its own coverage contract."""
    schema=model.model_json_schema()
    for value in [schema,*schema.get("$defs",{}).values()]:
        value.get("properties",{}).pop("intent_requirements",None)
    return schema


async def complete(provider,system,prompt,deadline):
    remaining=deadline-time.monotonic()
    if remaining<=0:raise ValueError("Research planning time budget exceeded.")
    try:return await asyncio.wait_for(provider.complete_json(system,prompt),timeout=remaining)
    except asyncio.TimeoutError as error:raise ValueError("Research planning time budget exceeded.") from error


async def extract(provider,question,deadline,explicit=None):
    if explicit is not None:
        verify_quotes(explicit,question)
        return IntentAssessment(status="supported",requirements=explicit),"operator_declared"
    # No candidate plan and no available-data filter: missing input cannot
    # change the requested scientific objective. No project IDs or source bytes.
    data={"task":"extract_scientific_requirements","question":question,
          "tools":[{"name":row["name"],"description":row["description"],
                    "parameters":list(TOOLS[row["name"]][0].model_fields)}
                   for row in catalog()],
          "figure_registry":public_registry(),"schema":IntentAssessment.model_json_schema()}
    system=("Independently decompose the ORIGINAL question into a scientific requirements contract, not an execution plan. "
            "Return ONLY schema-valid JSON. Enumerate every explicitly requested distinct scientific operation; "
            "do not collapse separate deliverables simply because tools overlap. Choose registered tools by their documented scopes. "
            "Each step must quote an exact nonempty substring from the question supporting it. "
            "Use params only for explicitly specified method, number or option values, never guessed defaults. "
            "Use depends_on_tools for explicit upstream tool dependencies; do not use hypothetical step IDs. "
            "Use unconditional only when the request requires it; encode explicit verified-metric gates when present. "
            "Distinguish required operations from optional alternatives and negated requests. "
            "Only prohibit extra tools when the user explicitly limits the scope. "
            "Record a requested comprehensive illustrated report as figure_policy all_steps; record specifically requested registered figure kinds. "
            "If the question is ambiguous or requests unsupported operations, return clarification or unsupported rather than a partial contract. "
            "Do not invent data, scientific results, or claims of accuracy.")
    raw=await complete(provider,system,json.dumps(data,ensure_ascii=False),deadline)
    assessment=IntentAssessment.model_validate(raw)
    if assessment.requirements:verify_quotes(assessment.requirements,question,required=True)
    return assessment,"independent_model_extraction"


def attach(plan,requirements):
    from .research_plan import Plan
    if plan.intent_requirements is not None:
        raise ValueError("A generated DAG cannot author its own requirements contract.")
    require_coverage(plan,requirements)
    return Plan.model_validate({**plan.model_dump(mode="json"),"intent_requirements":requirements.model_dump(mode="json")})


def receipt(requirements,source,repaired):
    return {"status":"satisfied","source":source,"required_steps":len(requirements.steps),
            "requirements_sha256":canonical_hash(requirements.model_dump(mode="json")),
            "coverage_repaired":repaired,
            "qualification":"Coverage of declared or extracted requirements; review semantic extraction before approval."}
