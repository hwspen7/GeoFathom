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
    from orchestration.reproducibility import canonical_hash

    geometry = shape(context.area)
    if (
        geometry.geom_type not in ("Polygon", "MultiPolygon")
        or geometry.is_empty
        or not geometry.is_valid
    ):
        return None
    return {
        "status": "supplied_geometry",
        "crs": "EPSG:4326",
        "bounds": list(geometry.bounds),
        "area_sha256": canonical_hash(context.area),
        "instruction": "Use this supplied AOI; no geographic clarification is needed.",
    }


def geographic_clarification(question):
    """Recognize a renewed request for geographic extent, not science choices."""
    return bool(
        question
        and re.search(
            r"\b(?:which|what|where|specify|provide|define|identify|clarify|confirm)\b.{0,100}"
            r"\b(?:area|region|location|coordinates|bounds|extent|bounding box|study site|aoi|geographic boundary)\b",
            question,
            re.IGNORECASE,
        )
        and not re.search(
            r"\b(?:method|variable|threshold|dates?|temporal|units?|resolution|dataset|data source)\b",
            question,
            re.IGNORECASE,
        )
    )


def complete_candidate(plan, contract):
    """Fill uniquely determined dependencies, parameters and figure bindings.

    The frozen contract is authoritative over an unapproved model proposal.
    Reconcile uniquely identified nodes; never modify the contract, choose
    among ambiguous variants, or change an approved plan. Any invalid
    candidate falls back to ordinary model repair.
    """
    if plan.intent_requirements is not None:
        raise ValueError(
            "A generated DAG cannot author its own requirements contract."
        )
    original = plan.model_dump(mode="json")
    raw = deepcopy(original)
    if contract.figure_policy is not None:
        raw["figure_policy"] = contract.figure_policy
    steps = raw["steps"]
    rows = contract.steps
    # Missing required steps may be compiled only from a single frozen row,
    # with registered defaults, uniquely bound references and no guessed gate.
    for _ in range(len(rows) + 1):
        changed = False
        for row in rows:
            if row.gate or sum(r.tool == row.tool for r in rows) != 1:
                continue
            candidates = [s for s in steps if s["tool"] == row.tool]
            if len(candidates) > 1:
                continue
            current = candidates[0] if candidates else None
            # The candidate is unapproved. Explicit frozen parameter values
            # outrank model-selected defaults on a uniquely identified node.
            # Preserve all unspecified parameter values and never guess gates.
            if current and current.get("when") and not row.unconditional:
                continue
            deps = set(row.depends_on_tools)
            # Registered ID parameters must refer to their actual source.
            source_tools = {
                "building_statistics": "building_extraction",
                "building_terrain": "building_extraction",
                "building_reference_validation": "building_extraction",
                "spatial_statistics": "spatial_select",
            }
            source_tool = source_tools.get(row.tool)
            if source_tool:
                deps.add(source_tool)
            upstream = {}
            for tool in sorted(deps):
                choices = [
                    s for s in steps if s["tool"] == tool and s is not current
                ]
                if len(choices) == 1:
                    upstream[tool] = choices[0]["id"]
            if set(upstream) != deps:
                continue
            if current is not None:
                if (
                    source_tool
                    and current["params"].get("source_step")
                    != upstream[source_tool]
                ):
                    continue
                updated = {**current["params"], **row.params}
                try:
                    updated = (
                        TOOLS[row.tool][0]
                        .model_validate(updated)
                        .model_dump(mode="json")
                    )
                except ValueError:
                    continue
                if not _equal(updated, current["params"]):
                    current["params"] = updated
                    changed = True
                # Only a frozen unconditional requirement authorizes removal
                # of an invented gate on its unique, unapproved node.
                if row.unconditional and current.get("when"):
                    current["when"] = None
                    changed = True
                missing = [
                    sid
                    for sid in upstream.values()
                    if sid not in current["depends_on"]
                ]
                if missing:
                    current["depends_on"].extend(missing)
                    changed = True
                continue
            if len(steps) >= 24 or row.tool in contract.forbidden_tools:
                continue
            params = dict(row.params)
            if source_tool:
                params["source_step"] = upstream[source_tool]
            try:
                params = (
                    TOOLS[row.tool][0]
                    .model_validate(params)
                    .model_dump(mode="json")
                )
            except ValueError:
                continue
            # Never invent a binding for multi-source operations.
            if "comparison_step" in params or (
                "source_step" in params and not source_tool
            ):
                continue
            used = {s["id"] for s in steps}
            sid = next(
                (
                    f"required_{i}"
                    for i in range(1, 25)
                    if f"required_{i}" not in used
                ),
                None,
            )
            if sid is None:
                continue
            steps.append(
                {
                    "id": sid,
                    "tool": row.tool,
                    "params": params,
                    "depends_on": list(dict.fromkeys(upstream.values())),
                }
            )
            changed = True
        if not changed:
            break
    try:
        candidate = Plan.model_validate(raw)
        specs = resolved_specs(candidate.model_dump(mode="json"))
        existing = {f["kind"] for f in specs}
        for kind in contract.required_figures:
            if kind in existing:
                continue
            sources = [
                s for s in candidate.steps if s.tool == REGISTRY[kind][0]
            ]
            if len(sources) != 1:
                continue
            raw.setdefault("figures", []).append(
                {"kind": kind, "source_step": sources[0].id}
            )
            existing.add(kind)
        candidate = Plan.model_validate(raw)
    except ValueError:
        return plan
    # No weakening of the frozen contract, even for figures or extra variants.
    # Return partial improvements only if they eliminate at least one issue
    # without introducing a new kind of violation.
    before = coverage_issues(plan, contract)
    after = coverage_issues(candidate, contract)

    def identity(issue):
        return issue["type"], issue.get("requirement")

    if set(map(identity, after)) - set(map(identity, before)):
        return plan
    return candidate


def explicit_observation_schedule(question):
    """Recognize only explicitly stated finite observation count and day cadence."""
    counts = re.findall(
        r"\b([0-9]{1,3})\s+(?:actual\s+|historical\s+|regular\s+|daily\s+)?observations\b",
        question,
        re.I,
    )
    words = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
        "eleven": 11,
        "twelve": 12,
        "thirteen": 13,
        "fourteen": 14,
        "fifteen": 15,
        "sixteen": 16,
        "seventeen": 17,
        "eighteen": 18,
        "nineteen": 19,
        "twenty": 20,
    }
    intervals = re.findall(
        r"\bat\s+([0-9]{1,3}|" + "|".join(words) + r")[- ]day\s+intervals\b",
        question,
        re.I,
    )
    counts = {int(v) for v in counts}
    cadences = {int(v) if v.isdigit() else words[v.lower()] for v in intervals}
    count = next(iter(counts)) if len(counts) == 1 else None
    cadence = next(iter(cadences)) if len(cadences) == 1 else None
    return count, cadence


def normalize_candidate_document(
    document, contract=None, question="", *, normalize_schedule=True
):
    """Repair only model-authored transport bindings before strict validation.

    Explicit soil parameters and ambiguous figure bindings are never changed.
    The operator's Plan schema, physical checks and frozen coverage stay strict.
    """
    from .research_figure_selection import explicit_kinds

    value = deepcopy(document)
    if not isinstance(value, dict):
        return value, []
    plan = value.get("plan", value)
    if not isinstance(plan, dict) or not isinstance(plan.get("steps"), list):
        return value, []
    changes = []
    count, cadence = explicit_observation_schedule(question)
    for step in plan["steps"]:
        if not isinstance(step, dict):
            continue
        tool = step.get("tool")
        params = step.get("params")
        if (
            normalize_schedule
            and tool == "raster_forecast"
            and "params" not in step
        ):
            params = step.setdefault("params", {})
        if (
            normalize_schedule
            and tool == "raster_forecast"
            and isinstance(params, dict)
        ):
            frozen = (
                {
                    k
                    for row in contract.steps
                    if row.tool == tool
                    for k in row.params
                }
                if contract
                else set()
            )
            # Preserve explicitly specified scientific settings. Only repair
            # infeasible unapproved defaults; the execution gate remains strict.
            explicit_training = re.search(
                r"\b(?:training|minimum[ _-]+observations|warm[ _-]?up|lookback|training window)\b",
                question,
                re.I,
            )
            current = params.get(
                "minimum_observations",
                TOOLS[tool][0].model_fields["minimum_observations"].default,
            )
            if (
                count is not None
                and 5 <= count <= 24
                and type(current) is int
                and current > count - 2
                and not explicit_training
                and "minimum_observations" not in frozen
            ):
                params["minimum_observations"] = min(
                    count - 2,
                    TOOLS[tool][0].model_fields["minimum_observations"].default,
                )
                changes.append(
                    {
                        "type": "infeasible_unapproved_training_window",
                        "step": step.get("id"),
                        "from": current,
                        "to": params["minimum_observations"],
                        "observation_count": count,
                    }
                )
            if (
                cadence is not None
                and 1 <= cadence <= 366
                and "horizon" not in frozen
                and re.search(
                    r"\b(?:next observation|next scheduled observation)\b",
                    question,
                    re.I,
                )
                and not re.search(
                    r"\b(?:horizon|ahead|lead time)\b", question, re.I
                )
                and params.get("horizon") != float(cadence)
            ):
                params["horizon"] = float(cadence)
                changes.append(
                    {
                        "type": "next_observation_cadence",
                        "step": step.get("id"),
                        "horizon_days": cadence,
                    }
                )
        if tool not in (
            "optical_profile",
            "optical_change",
            "terrain_optical_association",
        ) or not isinstance(params, dict):
            continue
        if (
            params.get("index", "ndvi") == "savi"
            or "soil_l" not in params
            or params["soil_l"] == 0.5
        ):
            continue
        if re.search(
            r"\bsoil(?:[ _-]+l|[ _-]+adjustment)\b|\bSAVI\b",
            question,
            re.IGNORECASE,
        ):
            continue
        if contract and any(
            r.tool == tool and "soil_l" in r.params for r in contract.steps
        ):
            continue
        # This parameter is physically inactive outside SAVI; use its
        # canonical neutral default without changing the selected index.
        del params["soil_l"]
        changes.append(
            {
                "type": "inactive_parameter",
                "step": step.get("id"),
                "parameter": "soil_l",
            }
        )
    by_id = {
        s.get("id"): s.get("tool")
        for s in plan["steps"]
        if isinstance(s, dict) and isinstance(s.get("id"), str)
    }
    # ModelSelection/OptimizationPolicy are building-reference protocols,
    # not general-purpose forecasting controls. Remove an unsolicited
    # incompatible model-generated policy before typed validation only.
    # Explicit experimental policies or frozen building validation stay strict.
    requested_policy = bool(
        re.search(
            r"\b(?:optimi[sz]ation|optimi[sz]e|model[ _-]+selection|trial[ _-]+budget|patience)\b",
            question,
            re.I,
        )
    )
    building_experiment = bool(
        re.search(r"\b(?:building|footprint)\b", question, re.I)
        and re.search(r"\b(?:calibrat(?:e|ion)|holdout)\b", question, re.I)
    )
    # A forecast's internal historical holdout is not a request for the
    # separate building-reference optimization protocol.
    building_policy = "building_reference_validation" in by_id.values() or bool(
        contract
        and any(
            r.tool == "building_reference_validation" for r in contract.steps
        )
    )
    if not building_policy and not requested_policy and not building_experiment:
        for key in ("optimization", "model_selection"):
            if plan.get(key) is not None:
                plan[key] = None
                changes.append(
                    {"type": "inapplicable_building_policy", "parameter": key}
                )
    mandatory = set(explicit_kinds(question))
    if contract:
        mandatory.update(contract.required_figures)
    figures = plan.get("figures", [])
    if not isinstance(figures, list):
        return value, changes
    out = []
    seen = set()
    for figure in figures:
        if (
            not isinstance(figure, dict)
            or not isinstance(figure.get("kind"), str)
            or figure["kind"] not in REGISTRY
        ):
            out.append(figure)
            continue
        kind = figure["kind"]
        tool = REGISTRY[kind][0]
        source = figure.get("source_step")
        if by_id.get(source) != tool:
            matching = [sid for sid, t in by_id.items() if t == tool]
            if len(matching) == 1:
                figure["source_step"] = matching[0]
                changes.append(
                    {
                        "type": "figure_source_binding",
                        "kind": kind,
                        "source_step": matching[0],
                    }
                )
            elif (
                not matching
                and kind not in mandatory
                and plan.get("figure_policy", "selected") == "professional"
            ):
                # An unsolicited illustration has no scientific output;
                # retain the omission in the planner receipt, not a fake plot.
                changes.append(
                    {"type": "unsupported_optional_figure", "kind": kind}
                )
                continue
        key = (kind, figure.get("source_step"))
        if key in seen:
            changes.append({"type": "duplicate_figure_binding", "kind": kind})
            continue
        seen.add(key)
        out.append(figure)
    if "figures" in plan:
        plan["figures"] = out
    return value, changes


def compile_frozen_obligations(plan, contract):
    """Conservative independent fallback for unambiguous frozen contracts.

    No benchmark, place or expected result enters this compiler. A unique
    required operation can use its registered defaults when the user did not
    specify a value. Ambiguous variants, gates and explicit experimental
    policies are not simplified. The full coverage validator still decides.
    """
    if not coverage_issues(plan, contract):
        return plan
    if (
        plan.intent_requirements is not None
        or plan.holdout
        or plan.optimization
        or plan.model_selection
        or plan.hypotheses
    ):
        return plan
    rows = contract.steps
    required = {r.tool: r for r in rows}
    if len(required) != len(rows) or any(r.gate for r in rows):
        return plan
    source_tools = {
        "building_statistics": "building_extraction",
        "building_terrain": "building_extraction",
        "building_reference_validation": "building_extraction",
        "spatial_statistics": "spatial_select",
    }
    dependencies = {r.tool: set(r.depends_on_tools) for r in rows}
    from .research_plan import ScientificRequirement
    # The schema-defined prerequisite is necessary to execute the required
    # operation even if independent intent extraction did not name it.
    # A closed or explicitly forbidden scope must still fail closed.
    for tool in tuple(required):
        source = source_tools.get(tool)
        if source:
            if source not in required:
                if (
                    not contract.allow_additional_tools
                    or source in contract.forbidden_tools
                ):
                    return plan
                required[source] = ScientificRequirement(
                    tool=source, unconditional=True
                )
                dependencies[source] = set()
            dependencies[tool].add(source)
    if len(required) > 24 or any(
        not ds <= set(required) for ds in dependencies.values()
    ):
        return plan
    ids = {tool: f"required_{i+1}" for i, tool in enumerate(required)}
    steps = []
    done = set()
    while len(done) < len(required):
        ready = [
            tool
            for tool in required
            if tool not in done and dependencies[tool] <= done
        ]
        if not ready:
            return plan
        for tool in ready:
            row = required[tool]
            matches = [
                s
                for s in plan.steps
                if s.tool == tool
                and all(
                    k in s.params and _equal(s.params[k], v)
                    for k, v in row.params.items()
                )
            ]
            # Keep a unique matching model method; multiple distinct method
            # variants require review and must not be silently discarded.
            variants = {repr(sorted(s.params.items())) for s in matches}
            if len(variants) > 1:
                return plan
            params = dict(matches[0].params) if matches else {}
            params.update(row.params)
            if source_tools.get(tool):
                params["source_step"] = ids[source_tools[tool]]
            if "comparison_step" in params or (
                "source_step" in params and tool not in source_tools
            ):
                return plan
            try:
                params = (
                    TOOLS[tool][0]
                    .model_validate(params)
                    .model_dump(mode="json")
                )
            except ValueError:
                return plan
            steps.append(
                {
                    "id": ids[tool],
                    "tool": tool,
                    "params": params,
                    "depends_on": [ids[d] for d in sorted(dependencies[tool])],
                }
            )
            done.add(tool)
    policy = contract.figure_policy or plan.figure_policy
    raw = {"title": plan.title, "steps": steps, "figure_policy": policy}
    # Preserve model-selected figures when their source tool survives.
    old_by_id = {s.id: s.tool for s in plan.steps}
    figures = []
    for fig in plan.figures:
        tool = old_by_id[fig.source_step]
        if tool in ids:
            figures.append({"kind": fig.kind, "source_step": ids[tool]})
    for kind in contract.required_figures:
        tool = REGISTRY[kind][0]
        if tool not in ids:
            return plan
        figures.append({"kind": kind, "source_step": ids[tool]})
    raw["figures"] = [
        dict(t) for t in dict.fromkeys(tuple(f.items()) for f in figures)
    ]
    try:
        result = Plan.model_validate(raw)
        if coverage_issues(result, contract):
            return plan
    except ValueError:
        return plan
    return result


def prune_incompatible_optional_steps(plan, contract, context):
    """Remove model-invented optional branches only if they obstruct inputs.

    Keep all required tools, their entire dependency closure and mandatory
    figures. Explicit experiments and already approved plans are immutable.
    No source date, method parameter, AOI or coverage gate is changed.
    """
    if (
        plan.intent_requirements is not None
        or plan.holdout
        or plan.optimization
        or plan.model_selection
        or plan.hypotheses
        or coverage_issues(plan, contract)
    ):
        return plan
    from .research_source_preparation import schedule

    def manual(p):
        result = schedule(p, context)
        return {
            key
            for a in result["actions"]
            if a["mode"] == "requires_approved_input"
            for key in a["keys"]
        }, set(result["conflicts"])

    original_manual, original_conflicts = manual(plan)
    if not original_manual and not original_conflicts:
        return plan
    required = {r.tool for r in contract.steps}
    required.update(REGISTRY[k][0] for k in contract.required_figures)
    by_id = {s.id: s for s in plan.steps}
    keep = {s.id for s in plan.steps if s.tool in required}
    pending = list(keep)
    while pending:
        for dep in by_id[pending.pop()].depends_on:
            if dep not in keep:
                keep.add(dep)
                pending.append(dep)
    if len(keep) == len(plan.steps) or not keep:
        return plan
    raw = plan.model_dump(mode="json")
    raw["steps"] = [s for s in raw["steps"] if s["id"] in keep]
    raw["figures"] = [
        f for f in raw.get("figures", []) if f["source_step"] in keep
    ]
    try:
        candidate = Plan.model_validate(raw)
        if coverage_issues(candidate, contract):
            return plan
        new_manual, new_conflicts = manual(candidate)
        if (
            new_manual <= original_manual
            and new_conflicts <= original_conflicts
            and (
                new_manual < original_manual
                or new_conflicts < original_conflicts
            )
        ):
            return candidate
    except ValueError:
        return plan
    return plan
