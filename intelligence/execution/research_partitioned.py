"""Bounded multi-stage compilation for independent closed-scope research.

Partition only where the original contract permits independent subgraphs.
No cross-partition scientific dependencies, hypotheses or optimization
policies are discarded. The final Plan and original coverage are mandatory.
"""

import json
import re
from collections import Counter

from .research_plan import Plan, ResearchRequirements
from .research_figure_catalog import REGISTRY
from .research_requirements import require_coverage, normalize_model_parameters
from .research_runtime import is_live_provider, model_figures

PREREQUISITES = {
    "building_statistics": {"building_extraction"},
    "building_terrain": {"building_extraction"},
    "building_reference_validation": {"building_extraction"},
    "building_sensitivity": {"building_extraction"},
    "spatial_statistics": {"spatial_select"},
}


def partitions(contract, question, exact):
    if (
        not exact
        or len(contract.steps) < 3
        or Counter(exact) != Counter(r.tool for r in contract.steps)
    ):
        return []
    # Global experiment policies have no independent-subgraph representation.
    # Keep such tasks on the complete-plan compiler instead of dropping them.
    if re.search(
        r"\b(hypotheses|hypothesis|adaptive|optimization|holdout|model selection|factorial)\b",
        question,
        re.I,
    ):
        return []
    if any(
        word in question
        for word in (
            "\u5047\u8bbe",
            "\u81ea\u9002\u5e94",
            "\u4f18\u5316",
            "\u7559\u51fa",
            "\u56e0\u5b50",
        )
    ):
        return []
    tools = {r.tool for r in contract.steps}
    components = {t: {t} for t in tools}

    def link(a, b):
        if b not in components:
            raise ValueError("Closed scope omits a required prerequisite.")
        merged = components[a] | components[b]
        for t in merged:
            components[t] = merged

    try:
        for r in contract.steps:
            for t in (
                set(r.depends_on_tools)
                | PREREQUISITES.get(r.tool, set())
                | ({r.gate.source_tool} if r.gate else set())
            ):
                link(r.tool, t)
    except ValueError:
        return []
    groups = []
    seen = set()
    for row in contract.steps:
        if row.tool in seen:
            continue
        group = components[row.tool]
        seen.update(group)
        groups.append([r for r in contract.steps if r.tool in group])
    # Pack small connected components; never split dependencies or variants.
    if len(groups) < 2:
        return []
    packed = []
    for group in groups:
        if len(group) > 6:
            return []
        if packed and len(packed[-1]) + len(group) <= 4:
            packed[-1].extend(group)
        else:
            packed.append(list(group))
    if len(packed) == 1:
        packed = groups
    if not 2 <= len(packed) <= 6:
        return []
    return packed


def merge(plans, contract):
    if not plans:
        raise ValueError("No partitioned scientific plan.")
    policies = {p.figure_policy for p in plans}
    if len(policies) != 1:
        raise ValueError("Partitioned figure policies differ.")
    rows = []
    figures = []
    for i, plan in enumerate(plans, 1):
        if (
            plan.hypotheses
            or plan.optimization
            or plan.model_selection
            or plan.holdout
            or plan.intent_requirements
        ):
            raise ValueError(
                "Global experiment policies cannot be silently partitioned."
            )
        ids = {s.id: f"g{i}_s{j}" for j, s in enumerate(plan.steps, 1)}
        for step in plan.steps:
            row = step.model_dump(mode="json")
            row["id"] = ids[step.id]
            row["depends_on"] = [ids[d] for d in step.depends_on]
            for key in ("source_step", "comparison_step"):
                if key in row["params"]:
                    row["params"][key] = ids[row["params"][key]]
            if row["when"]:
                row["when"]["source_step"] = ids[row["when"]["source_step"]]
            rows.append(row)
        figures.extend(
            {"kind": f.kind, "source_step": ids[f.source_step]}
            for f in plan.figures
        )
    result = Plan.model_validate(
        {
            "title": "Scientific research: " + plans[0].title[:150],
            "steps": rows,
            "figure_policy": next(iter(policies)),
            "figures": figures,
        }
    )
    require_coverage(result, contract)
    if Counter(s.tool for s in result.steps) != Counter(
        r.tool for r in contract.steps
    ):
        raise ValueError("Partitioned plan changed the exact scientific scope.")
    return result


async def compile_partitions(
    provider, system, question, available, contract, groups, deadline
):
    from .research_protocol import typed_schema, tool_descriptions
    from .research_requirements import complete
    from .research_intelligence import input_requirements, validate_capability

    if not is_live_provider(provider) or not groups:
        raise ValueError("Partitioned compilation unavailable.")
    plans = []
    for i, rows in enumerate(groups, 1):
        allowed = {r.tool for r in rows}
        part = ResearchRequirements(
            steps=rows,
            forbidden_tools=contract.forbidden_tools,
            allow_additional_tools=False,
            figure_policy=contract.figure_policy or "selected",
            required_figures=[
                k
                for k in contract.required_figures
                if REGISTRY[k][0] in allowed
            ],
        )
        figures = model_figures(
            provider, question, allowed, part.required_figures
        )
        data = {
            "question": question,
            "partition": i,
            "partition_count": len(groups),
            "requirements": part.model_dump(mode="json"),
            "available": available,
            "tools": tool_descriptions(allowed),
            "figure_registry": figures,
            "unavailable_tool_inputs": {
                k: v
                for k, v in input_requirements(available).items()
                if k in allowed
            },
            "plan_schema": typed_schema(
                Plan, allowed_tools=allowed, figure_kinds=figures
            ),
        }
        raw = await complete(
            provider,
            system
            + " Compile only this independent subgraph, not the entire question. Preserve the supplied frozen requirements and policy; omit global experiment policies.",
            json.dumps(data, separators=(",", ":"), ensure_ascii=False),
            deadline,
            stage="plan generation",
            output_limit=4096,
        )
        plan = Plan.model_validate(normalize_model_parameters(raw))
        require_coverage(plan, part)
        validate_capability(plan, available)
        plans.append(plan)
    return merge(plans, contract)
