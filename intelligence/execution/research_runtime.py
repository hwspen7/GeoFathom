"""Bounded model transport and native prompt projection.

The original typed schema is retained as the provider grammar and server
validation remains authoritative. No requirements or scientific input
capabilities are removed from the request.
"""

import json

LIMITS = {
    "requirements": 4096,
    "plan generation": 16384,
    "plan repair": 16384,
    "design": 16384,
    "revision": 8192,
    "review": 4096,
}


def stage_output_limit(stage):
    return LIMITS.get(stage, 8192)


def compact_native_prompt(prompt):
    data = json.loads(prompt)
    body = data.get("original_request", data)
    for key in ("plan_schema", "patch_schema", "schema"):
        schema = body.get(key)
        if not isinstance(schema, dict):
            continue
        body.pop(key)
        status = schema.get("properties", {}).get("status", {})
        if "enum" in status:
            body["status_values"] = status["enum"]
        names = {
            "IntentAssessment",
            "ResearchRequirements",
            "ScientificRequirement",
            "RequiredGate",
            "Plan",
            "Step",
            "FigureRequest",
            "Condition",
            "Design",
            "Patch",
            "ReviewSelection",
            "FactRef",
            "ProtocolTitle",
            "ScientificOperationSlots",
        }
        body["response_fields"] = {
            name: list(node["properties"])
            for name, node in [
                (schema.get("title", ""), schema),
                *schema.get("$defs", {}).items(),
            ]
            if (name in names or name == schema.get("title"))
            and isinstance(node.get("properties"), dict)
        }
        body["response_schema_transport"] = (
            "Native format grammar; return only registered fields."
        )
        break
    if isinstance(body.get("figure_registry"), dict):
        body["figure_registry"] = {
            kind: {
                k: v
                for k, v in row.items()
                if k
                in ("source_tool", "title", "category", "family", "definition")
            }
            for kind, row in body["figure_registry"].items()
        }
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def is_live_provider(provider):
    from .llm import OllamaProvider, OpenAICompatibleProvider

    return isinstance(provider, (OllamaProvider, OpenAICompatibleProvider))


def scoped_tools(provider, contract, question, allowed=None):
    """All tools remain searchable; compile only a relevant typed subregistry.

    Explicit closed scope is inviolable. For open scope include required
    operations, typed prerequisites, requested figure sources and a bounded
    shortlist of genuinely matching optional tools.
    """
    if allowed is not None or not is_live_provider(provider):
        return allowed
    from .research_plan import catalog
    from .research_figure_catalog import REGISTRY
    from .research_figure_selection import tokens

    required = {r.tool for r in contract.steps}
    required.update(t for r in contract.steps for t in r.depends_on_tools)
    required.update(REGISTRY[k][0] for k in contract.required_figures)
    prerequisites = {
        "building_statistics": {"building_extraction"},
        "building_terrain": {"building_extraction"},
        "building_reference_validation": {"building_extraction"},
        "building_sensitivity": {"building_extraction"},
        "spatial_statistics": {"spatial_select"},
    }
    for tool in tuple(required):
        required.update(prerequisites.get(tool, set()))
    words = tokens(question)
    rank = []
    for row in catalog():
        name = row["name"]
        if name in required or name in contract.forbidden_tools:
            continue
        score = 4 * len(words & tokens(name)) + len(
            words & tokens(row["description"])
        )
        if score >= 4:
            rank.append((score, name))
    required.update(
        name for _, name in sorted(rank, key=lambda r: (-r[0], r[1]))[:8]
    )
    return required


def model_figures(provider, question, allowed=None, required=()):
    from .research_figure_catalog import planning_registry, public_registry, PROFESSIONAL_DEFAULTS

    if not is_live_provider(provider):
        return planning_registry(question, allowed, required)
    from .research_figure_selection import explicit_kinds, ranked

    ids = set(required) | set(explicit_kinds(question))
    ids.update(k for k, s in ranked(question, allowed)[:32] if s > 0)
    for tool, kinds in PROFESSIONAL_DEFAULTS.items():
        if allowed is None or tool in allowed:
            ids.add(kinds[0])
    return public_registry(allowed, kinds=ids)
