"""Versioned, registry-derived research protocol and JSON Schema export.

The Python models and their semantic validators remain authoritative. JSON
Schema captures the structural subset; graph/evidence/approval checks are
additional mandatory server-side checks.
"""

import argparse
import json
from pathlib import Path
from functools import lru_cache
from copy import deepcopy

from .research_plan import Plan, ResearchRequirements, ResearchContext, TOOLS, catalog
from .research_figure_catalog import public_registry
from orchestration.reproducibility import canonical_hash

VERSION = "geofathom-scientific-research-1"
SKILL_PATH = (
    Path(__file__).resolve().parents[2] / "intelligence/research_skill.md"
)


@lru_cache(maxsize=1)
def skill_text():
    text = SKILL_PATH.read_text(encoding="utf-8")
    if not text.startswith("---\n") or ("protocol: " + VERSION) not in text:
        raise ValueError("Research skill protocol version mismatch.")
    return text


def instructions(system, stage):
    if stage not in ("requirements", "design", "plan", "revision"):
        raise ValueError("Unregistered scientific protocol stage.")
    return (
        system + "\n\nScientific protocol stage: " + stage + "\n" + skill_text()
    )


def typed_schema(
    model, *, proposal=True, allowed_tools=None, figure_kinds=None
):
    """Generate a tool-discriminated schema without a second parameter registry."""
    if proposal:
        from .research_requirements import proposal_schema

        schema = proposal_schema(model)
    else:
        schema = model.model_json_schema()
    defs = schema.setdefault("$defs", {})
    if figure_kinds is not None:
        from .research_figure_catalog import REGISTRY

        allowed = set(figure_kinds)
        if not allowed <= set(REGISTRY):
            raise ValueError("Unknown scientific figure schema subset")
        for node in [schema, *defs.values()]:
            props = node.get("properties", {})
            if node.get("title") == "FigureRequest" and "kind" in props:
                props["kind"]["enum"] = sorted(allowed)
            if "required_figures" in props:
                if allowed:
                    props["required_figures"]["items"]["enum"] = sorted(allowed)
                else:
                    # An empty enum is invalid JSON Schema. A general report
                    # with no named figures still permits a professional policy.
                    props["required_figures"] = {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": 0,
                        "default": [],
                    }
    for name, partial in (("Step", False), ("ScientificRequirement", True)):
        node = defs.get(name)
        if node is None and schema.get("title") == name:
            node = schema
        if node is None:
            continue
        if allowed_tools is not None:
            node["properties"]["tool"]["enum"] = sorted(allowed_tools)
        conditions = []
        for tool, (model_type, _) in sorted(TOOLS.items()):
            if allowed_tools is not None and tool not in allowed_tools:
                continue
            spec = model_type.model_json_schema()
            # Current tool parameter definitions are self-contained. Fail closed
            # rather than emit broken references if future models add nested defs.
            if "$defs" in spec:
                raise ValueError(
                    "Nested tool parameter schema needs explicit reference integration: "
                    + tool
                )
            if partial:
                spec.pop("required", None)
                for field in ("source_step", "comparison_step"):
                    spec.get("properties", {}).pop(field, None)
                for prop in spec.get("properties", {}).values():
                    prop.pop("default", None)
                spec["maxProperties"] = 24
            key = ("requirement_params_" if partial else "step_params_") + tool
            defs[key] = spec
            then = {"properties": {"params": {"$ref": "#/$defs/" + key}}}
            if not partial and spec.get("required"):
                then["required"] = ["params"]
            conditions.append(
                {
                    "if": {
                        "properties": {"tool": {"const": tool}},
                        "required": ["tool"],
                    },
                    "then": then,
                }
            )
        node.setdefault("allOf", []).extend(conditions)
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    return schema


def native_output_schema(schema):
    """Project registry conditionals to disjoint tool-specific anyOf branches.

    Ollama accepts JSON Schema in format. Conditional allOf/if/then is not
    assumed to be supported by every grammar backend. Preserve each branch's
    required fields and precise tool parameter definitions; server validation
    remains authoritative for all structural and semantic constraints.
    """
    result = deepcopy(schema)
    result.pop("$schema", None)
    for node in result.get("$defs", {}).values():
        if not isinstance(node, dict) or not node.get("allOf"):
            continue
        conditions = node["allOf"]
        if not all("if" in row and "then" in row for row in conditions):
            continue
        variants = []
        base = {k: v for k, v in node.items() if k != "allOf"}
        for row in conditions:
            variant = deepcopy(base)
            variant["properties"]["tool"] = row["if"]["properties"]["tool"]
            variant["properties"].update(row["then"]["properties"])
            variant["required"] = list(
                dict.fromkeys(
                    variant.get("required", [])
                    + row["then"].get("required", [])
                )
            )
            variants.append(variant)
        node.clear()
        node["anyOf"] = variants
    return result


def response_schema(prompt):
    """Read server-authored schemas from the original or repair prompt."""
    try:
        data = json.loads(prompt)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    data = data.get("original_request", data)
    if not isinstance(data, dict):
        return None
    for key in ("plan_schema", "patch_schema", "schema"):
        schema = data.get(key)
        if isinstance(schema, dict) and schema.get("type") == "object":
            return native_output_schema(schema)
    return None


def tool_descriptions(allowed=None):
    """Avoid duplicating full parameter schemas in the model context."""
    return [
        {k: v for k, v in row.items() if k != "parameters"}
        for row in catalog()
        if allowed is None or row["name"] in allowed
    ]


def manifest():
    from .research_requirements import IntentAssessment
    from .research_design import Design
    from .research_revision import Patch

    document = {
        "version": VERSION,
        "skill": skill_text(),
        "schemas": {
            "intent": typed_schema(IntentAssessment, proposal=False),
            "design": typed_schema(Design),
            "plan": typed_schema(Plan),
            "revision": typed_schema(Patch),
            "approval_plan": typed_schema(Plan, proposal=False),
            "requirements": typed_schema(ResearchRequirements, proposal=False),
            "context": typed_schema(ResearchContext, proposal=False),
        },
        "tools": catalog(),
        "figures": public_registry(),
        "validation_scope": "JSON Schema structure plus mandatory Python semantic, evidence and approval validation",
    }
    return {**document, "protocol_sha256": canonical_hash(document)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    document = manifest()
    args.output.write_text(
        json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(
        "RESEARCH PROTOCOL:", document["version"], document["protocol_sha256"]
    )
    print(
        "Tools:",
        len(document["tools"]),
        "Schema documents:",
        len(document["schemas"]),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
