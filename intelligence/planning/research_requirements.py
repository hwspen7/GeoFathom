"""Independent request decomposition and deterministic plan-coverage checks.

A requirement contract is extracted from the original question before any
candidate DAG exists. An operator can supply an authoritative typed contract
instead. The compiler cannot silently rewrite the frozen contract. This
checks extracted/declared requirements, not arbitrary natural-language truth.
"""

import asyncio
import json
import logging
from collections import Counter
import re
import time
import httpx
from functools import lru_cache
from copy import deepcopy
from typing import get_args, get_origin
from pydantic import Field, model_validator, ValidationError
from typing import Literal

from .research_plan import Strict, ResearchRequirements, TOOLS, catalog
from .research_figure_catalog import planning_registry, resolved_specs
from orchestration.reproducibility import canonical_hash


class IntentAssessment(Strict):
    status: Literal["supported", "clarification", "unsupported"]
    requirements: ResearchRequirements | None = None
    clarification: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def coherent(self):
        if (self.requirements is not None) != (self.status == "supported"):
            raise ValueError(
                "Only supported requests contain a requirements contract."
            )
        if self.status == "clarification":
            if not self.clarification or not self.clarification.endswith(
                ("?", "？")
            ):
                raise ValueError("Clarification must be a question.")
        elif self.clarification is not None:
            raise ValueError("Unexpected clarification.")
        return self


@lru_cache(maxsize=128)
def parameter_literals(tool):
    """Enumerate string Literal fields from the authoritative tool schema."""
    return {
        name: tuple(get_args(field.annotation))
        for name, field in TOOLS[tool][0].model_fields.items()
        if get_origin(field.annotation) is Literal
        and all(isinstance(value, str) for value in get_args(field.annotation))
    }


def _enum_key(value):
    # Only spelling/case/separator differences, not semantic aliases.
    return re.sub(r"[ _-]+", "_", value.strip().casefold())


def normalize_model_parameters(raw):
    """Canonicalize unambiguous string enums in untrusted model-generated steps.

    Never coerce numeric fields, IDs, unknown keys, unknown methods or user
    approval payloads. Strict typed plan and coverage validation still follow.
    No changes to the original provider response.
    """
    if not isinstance(raw, dict):
        return raw
    result = deepcopy(raw)
    for document in (result, result.get("plan"), result.get("requirements")):
        if not isinstance(document, dict) or not isinstance(
            document.get("steps"), list
        ):
            continue
        for step in document["steps"]:
            if not isinstance(step, dict):
                continue
            tool = step.get("tool")
            params = step.get("params")
            if (
                not isinstance(tool, str)
                or tool not in TOOLS
                or not isinstance(params, dict)
            ):
                continue
            for name, choices in parameter_literals(tool).items():
                value = params.get(name)
                if not isinstance(value, str) or value in choices:
                    continue
                matches = [
                    choice
                    for choice in choices
                    if _enum_key(choice) == _enum_key(value)
                ]
                if len(matches) == 1:
                    params[name] = matches[0]
    return result


class CoverageError(ValueError):

    def __init__(self, issues):
        self.issues = issues
        super().__init__(
            "Scientific requirement coverage failed: "
            + "; ".join(issue["message"] for issue in issues)
        )


def verify_quotes(contract, question, *, required=False):
    for row in contract.steps:
        if (required and not row.quote) or (
            row.quote is not None and row.quote not in question
        ):
            raise ValueError(
                "Scientific requirement quote is not grounded in the original question."
            )


def _equal(actual, expected):
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return actual == expected
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_equal(a, b) for a, b in zip(actual, expected))
        )
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and set(actual) == set(expected)
            and all(_equal(actual[k], v) for k, v in expected.items())
        )
    return type(actual) is type(expected) and actual == expected


def coverage_issues(plan, requirements):
    by_id = {s.id: s for s in plan.steps}

    @lru_cache(maxsize=24)
    def unconditional(step_id):
        # Plan validation has already proved acyclicity. Memoization bounds
        # traversal even for dense DAGs with many convergent dependencies.
        step = by_id[step_id]
        return step.when is None and all(
            unconditional(d) for d in step.depends_on
        )

    def matches(step, row):
        if step.tool != row.tool or any(
            k not in step.params or not _equal(step.params[k], v)
            for k, v in row.params.items()
        ):
            return False
        if not set(row.depends_on_tools) <= {
            by_id[d].tool for d in step.depends_on
        }:
            return False
        if row.unconditional and not unconditional(step.id):
            return False
        if row.gate:
            gate = step.when
            if (
                not gate
                or by_id[gate.source_step].tool != row.gate.source_tool
                or gate.metric != row.gate.metric
                or gate.operator != row.gate.operator
                or not _equal(gate.threshold, row.gate.threshold)
            ):
                return False
        return True

    issues = []
    # Bipartite matching ensures two required parameter variants cannot
    # be satisfied by a single scientific step, even if one is less specific.
    options = [
        [s.id for s in plan.steps if matches(s, row)]
        for row in requirements.steps
    ]
    assigned = {}

    def place(index, seen):
        for step_id in options[index]:
            if step_id in seen:
                continue
            seen.add(step_id)
            if step_id not in assigned or place(assigned[step_id], seen):
                assigned[step_id] = index
                return True
        return False

    for index in sorted(range(len(options)), key=lambda i: len(options[i])):
        if not place(index, set()):
            row = requirements.steps[index]
            issues.append(
                {
                    "type": "missing_requirement",
                    "requirement": index,
                    "message": f"Missing distinct matching step for {row.tool} (parameters, dependencies and conditions must match). "
                    + "Required: "
                    + json.dumps(
                        row.model_dump(mode="json", exclude={"quote"}),
                        separators=(",", ":"),
                    )
                    + "; requirement occurrence "
                    + str(index + 1)
                    + " of "
                    + str(len(requirements.steps))
                    + "; source quote: "
                    + json.dumps(row.quote, ensure_ascii=False)
                    + "; matching options: "
                    + json.dumps(options[index])
                    + "; candidate variants: "
                    + json.dumps(
                        [
                            {
                                "id": s.id,
                                "params": s.params,
                                "dependency_tools": [
                                    by_id[d].tool for d in s.depends_on
                                ],
                                "unconditional": unconditional(s.id),
                                "gate": s.when.model_dump(mode="json")
                                if s.when
                                else None,
                            }
                            for s in plan.steps
                            if s.tool == row.tool
                        ],
                        separators=(",", ":"),
                    )
                    + "; available nodes: "
                    + json.dumps(
                        [{"id": s.id, "tool": s.tool} for s in plan.steps],
                        separators=(",", ":"),
                    ),
                    "required": row.model_dump(mode="json"),
                }
            )
    actual = {s.tool for s in plan.steps}
    forbidden = actual & set(requirements.forbidden_tools)
    if forbidden:
        issues.append(
            {
                "type": "forbidden_tools",
                "message": "Forbidden tools: " + ", ".join(sorted(forbidden)),
            }
        )
    if not requirements.allow_additional_tools:
        extra = actual - {r.tool for r in requirements.steps}
        if extra:
            issues.append(
                {
                    "type": "unrequested_tools",
                    "message": "Unrequested tools: " + ", ".join(sorted(extra)),
                }
            )
        if not extra and len(plan.steps) > len(requirements.steps):
            issues.append(
                {
                    "type": "unrequested_variants",
                    "message": "The exact-scope contract does not allow extra step variants.",
                }
            )
    if (
        requirements.figure_policy
        and plan.figure_policy != requirements.figure_policy
    ):
        issues.append(
            {
                "type": "figure_policy",
                "message": "Required figure policy: "
                + requirements.figure_policy,
            }
        )
    actual_figures = {
        f["kind"] for f in resolved_specs(plan.model_dump(mode="json"))
    }
    missing = set(requirements.required_figures) - actual_figures
    if missing:
        issues.append(
            {
                "type": "missing_figures",
                "message": "Missing registered figures: "
                + ", ".join(sorted(missing)),
            }
        )
    return issues


def require_coverage(plan, requirements):
    issues = coverage_issues(plan, requirements)
    if issues:
        raise CoverageError(issues)


def proposal_schema(model):
    """The compiler may not author its own coverage contract."""
    schema = model.model_json_schema()
    for value in [schema, *schema.get("$defs", {}).values()]:
        value.get("properties", {}).pop("intent_requirements", None)
    # Drop unreferenced definitions after removing the server-authored field.
    definitions = schema.get("$defs", {})
    reachable = set()

    def scan(value):
        if isinstance(value, dict):
            ref = value.get("$ref", "")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                name = ref.rsplit("/", 1)[-1]
                if name not in reachable and name in definitions:
                    reachable.add(name)
                    scan(definitions[name])
            for key, child in value.items():
                if key != "$defs":
                    scan(child)
        elif isinstance(value, list):
            for child in value:
                scan(child)

    scan(schema)
    if "$defs" in schema:
        schema["$defs"] = {
            k: v for k, v in definitions.items() if k in reachable
        }
    return schema


class PlanningDeadlineExceeded(TimeoutError):
    pass


class PlanningOutputExhausted(RuntimeError):
    pass


def bounded_deadline(seconds, *, started=None):
    """Construct an absolute monotonic deadline without rounding past its budget.

    A float addition can round upward by an ulp; subtracting the same
    clock value may then exceed the specified budget. Round the absolute
    deadline toward negative infinity, preserving the shared deadline
    across retries and repairs rather than granting each attempt new time.
    """
    import math

    start = time.monotonic() if started is None else started
    if not math.isfinite(start) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid research time budget.")
    deadline = start + seconds
    if not math.isfinite(deadline):
        raise ValueError("Invalid research deadline.")
    return math.nextafter(deadline, -math.inf)


async def complete(
    provider, system, prompt, deadline, *, stage="research", output_limit=None
):
    from .llm import research_request_timeout, research_response_schema, research_output_limit, research_progress, research_stage, ModelOutputError, ModelLengthError, OllamaProvider
    from .research_protocol import response_schema

    schema = response_schema(prompt)
    native_provider = (
        isinstance(provider, OllamaProvider)
        and schema is not None
        and stage
        in (
            "requirements",
            "plan generation",
            "plan repair",
            "design",
            "revision",
            "review",
            "intent",
        )
        and isinstance(schema.get("title"), str)
    )
    if native_provider:
        from .research_runtime import compact_native_prompt, stage_output_limit

        prompt = compact_native_prompt(prompt)
        output_limit = output_limit or stage_output_limit(stage)
        system += " Return the shortest complete object. Omit optional default-valued fields; preserve every explicit requirement, ID, dependency and figure. Do not narrate."
    schema_token = research_response_schema.set(schema)
    limit_token = research_output_limit.set(output_limit)
    stage_token = research_stage.set(stage)
    try:
        for attempt in range(2):
            remaining = deadline - time.monotonic()
            timeout_message = f"Research planning time budget exceeded during {stage} (provider attempt {attempt + 1})."
            if remaining <= 0:
                raise PlanningDeadlineExceeded(timeout_message)
            logging.getLogger("uvicorn.error").info(
                "Research model stage=%s attempt=%s prompt_bytes=%s remaining_seconds=%.1f",
                stage,
                attempt + 1,
                len((system + prompt).encode()),
                remaining,
            )
            progress = (
                {"phase": "reading_model_metadata", "json_chars": 0}
                if native_provider
                else None
            )
            progress_token = research_progress.set(progress)
            token = research_request_timeout.set(remaining)
            try:
                retry_instruction = (
                    "\nThe previous response was empty, truncated or malformed. Return one complete JSON object matching the supplied schema."
                    if attempt
                    else ""
                )
                return await asyncio.wait_for(
                    provider.complete_json(system + retry_instruction, prompt),
                    timeout=remaining,
                )
            except ModelOutputError as error:
                if output_limit is not None and isinstance(
                    error, ModelLengthError
                ):
                    if (
                        native_provider
                        and not attempt
                        and deadline - time.monotonic() > 15
                    ):
                        system += " The previous response exceeded its generation limit. Use only required keys and concise titles and verbatim quotes; do not emit defaults or optional illustrations. Preserve all explicit scientific operations."
                        continue
                    raise PlanningOutputExhausted(
                        f"Model reached a length limit during {stage} (provider attempt {attempt + 1})."
                    ) from error
                if attempt:
                    if stage == "research":
                        raise
                    raise PlanningOutputExhausted(
                        f"Model returned unusable structured output during {stage} after bounded recovery."
                    ) from error
            except (asyncio.TimeoutError, httpx.TimeoutException) as error:
                if (
                    isinstance(error, httpx.TimeoutException)
                    and time.monotonic() < deadline
                ):
                    raise
                if progress is not None:
                    timeout_message += f" Ollama phase={progress['phase']}, json_chars={progress['json_chars']}."
                raise PlanningDeadlineExceeded(timeout_message) from error
            finally:
                research_progress.reset(progress_token)
                research_request_timeout.reset(token)
    finally:
        research_stage.reset(stage_token)
        research_output_limit.reset(limit_token)
        research_response_schema.reset(schema_token)


def exact_tool_multiset(question):
    """Read an affirmative, sentence-delimited declaration, including repeated tools."""
    matches = re.findall(
        r"(?:^|(?<=[.!?]))[ \t]*Required exact tool multiset:[ \t]*"
        r"([a-z][a-z0-9_]*(?:[ \t]*,[ \t]*[a-z][a-z0-9_]*)*)[ \t]*(?=\.(?:\s|$)|$)",
        question,
        re.IGNORECASE | re.MULTILINE,
    )
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError("Specify one exact tool multiset per question.")
    names = [name.strip().lower() for name in matches[0].split(",")]
    if len(names) > 24 or set(names).difference(TOOLS):
        raise ValueError(
            "Invalid exact tool multiset: use at most 24 registered tools."
        )
    return names


def declared_tools(question):
    """Recognize an explicit, unambiguous machine-readable affirmative list.

    Natural-language mentions (including negative or optional mentions) are
    not treated as mandatory by a keyword search. The optional declaration
    is a standalone line: Required tools: tool_a, tool_b.
    """
    found = set()
    for line in question.splitlines():
        match = re.fullmatch(
            r"\s*Required tools\s*:\s*([a-z][a-z0-9_]*(?:\s*,\s*[a-z][a-z0-9_]*)*)\.?\s*",
            line,
            re.IGNORECASE,
        )
        if not match:
            continue
        names = {x.strip().lower() for x in match.group(1).split(",")}
        if names - set(TOOLS):
            raise ValueError(
                "Unregistered tool in explicit required-tools declaration."
            )
        found.update(names)
    if len(found) > 24:
        raise ValueError(
            "Required-tools declaration exceeds scientific step budget."
        )
    return found


def verify_declared_tools(contract, question):
    exact = exact_tool_multiset(question)
    if exact is not None and Counter(exact) != Counter(
        row.tool for row in contract.steps
    ):
        raise CoverageError(
            [
                {
                    "type": "exact_tool_multiset",
                    "message": "Requirement tools and counts differ from the explicit exact tool multiset.",
                }
            ]
        )
    missing = declared_tools(question) - {r.tool for r in contract.steps}
    if missing:
        raise CoverageError(
            [
                {
                    "type": "missing_declared_tool",
                    "message": "Explicit required tools omitted from intent contract: "
                    + ", ".join(sorted(missing)),
                }
            ]
        )


def deduplicate_extracted_transport(contract, question):
    """Remove identical provider rows, not explicit repeated experiments."""
    if exact_tool_multiset(question) is not None:
        return contract
    # Repeated measurements may legitimately share a supporting quote and
    # parameters. Preserve them when the request explicitly says to repeat.
    if re.search(
        r"\b(?:twice|repeat(?:ed|edly)?|replicat(?:e|ion)|separate variants|two runs|three runs)\b|\u91cd\u590d|\u4e24\u6b21|\u4e09\u6b21",
        question,
        re.I,
    ):
        return contract
    seen = set()
    unique = []
    for row in contract.steps:
        key = canonical_hash(row.model_dump(mode="json"))
        if key not in seen:
            unique.append(row)
            seen.add(key)

    # A generic reporting/coverage clause describes how to communicate an
    # already-required result, not a second scientific computation. Only
    # collapse empty, ungated, dependency-free reporting rows with a
    # unique existing operation of the same tool and condition.
    def reporting(row):
        return bool(
            row.quote
            and re.fullmatch(
                r"(?:report|present|document|summari[sz]e)\s+(?:the\s+)?(?:results?|changes?|findings?|outputs?)\s+with\s+(?:valid[- ]observation|valid[- ]pixel|data|spatial|temporal)\s+coverage[.!]?",
                row.quote.strip(),
                re.I,
            )
            and not row.params
            and not row.depends_on_tools
            and row.gate is None
        )

    cleaned = []
    for row in unique:
        matches = [
            other
            for other in unique
            if other is not row
            and not reporting(other)
            and other.tool == row.tool
            and other.unconditional == row.unconditional
            and other.gate is None
        ]
        if reporting(row) and len(matches) == 1:
            continue
        cleaned.append(row)
    if len(cleaned) == len(contract.steps):
        return contract
    return ResearchRequirements.model_validate(
        {
            **contract.model_dump(mode="json"),
            "steps": [row.model_dump(mode="json") for row in cleaned],
        }
    )


# Multilingual runtime input patterns use explicit Unicode codepoints; project text stays English.
# Aerial photographs and quantitative calibrated reflectance are different
# physical roles. The lexical guard below is intentionally narrow: it only
# identifies a cross-role interpretation of an explicitly building/terrain
# request whose cited text does not establish an optical operation.
_OPTICAL_INTENT_TOOLS = {
    "optical_profile",
    "optical_change",
    "terrain_optical_association",
}
_OPTICAL_EVIDENCE = re.compile(
    r"\b(?:ndvi|ndwi|mndwi|savi|evi|nbr|gndvi|ndmi|ndre|msavi|"
    r"optical|spectral|multispectral|hyperspectral|reflectance|radiance|"
    r"vegetation|greenness|chlorophyll|biomass|crop|canopy|water index|"
    r"infrared|nir|swir|red[- ]edge|bands?|indices|index|"
    r"sentinel[- ]?2|landsat|cloud[- ]screen|cloud[- ]mask|"
    r"albedo|leaf area|photosynth\w*|plant health|vegetation health)\b"
    r"|\u5149\u8c31|\u690d\u88ab|\u53cd\u5c04\u7387|\u8fd1\u7ea2\u5916|\u7ea2\u8fb9|\u6ce2\u6bb5|\u53f6\u7eff\u7d20|\u9065\u611f\u6307\u6570|\u6c34\u4f53\u6307\u6570",
    re.I,
)
_BUILDING_EVIDENCE = re.compile(
    r"\b(?:building|buildings|footprint|footprints)\b|\u5efa\u7b51|\u697c\u5b87",
    re.I,
)
_TERRAIN_EVIDENCE = re.compile(
    r"\b(?:ground elevation|elevation|terrain|slope|slopes|topography|relief)\b|\u5730\u5f62|\u9ad8\u7a0b|\u5761\u5ea6",
    re.I,
)
_AERIAL_EVIDENCE = re.compile(
    r"\b(?:aerial|orthophoto|orthophotograph|photograph|photographs)\b|\u822a\u7a7a\u5f71\u50cf|\u822a\u62cd|\u6b63\u5c04\u5f71\u50cf",
    re.I,
)
_REPORT_EVIDENCE = re.compile(
    r"\b(?:report|illustrated|evidence|limitations)\b|\u62a5\u544a|\u8bc1\u636e|\u5c40\u9650",
    re.I,
)


def review_building_optical_intent(contract, question):
    """Repair only an unsealed, clearly unsupported optical role.

    An operator contract, declared tools, explicit optical objective, or
    ambiguous dependency/figure/gate is not eligible for silent removal.
    Return affected row evidence and unresolved issues separately.
    """
    if exact_tool_multiset(question) is not None or _OPTICAL_EVIDENCE.search(
        question
    ):
        return contract, [], []
    if not (
        _BUILDING_EVIDENCE.search(question)
        and _TERRAIN_EVIDENCE.search(question)
    ):
        return contract, [], []
    names = {row.tool for row in contract.steps}
    if not names & {
        "building_extraction",
        "building_statistics",
        "building_terrain",
    }:
        return contract, [], []
    if "building_terrain" not in names:
        return contract, [], []
    from .research_figure_catalog import REGISTRY

    declared = declared_tools(question)
    figure_sources = {REGISTRY[k][0] for k in contract.required_figures}
    kept = []
    removed = []
    issues = []
    for row in contract.steps:
        if row.tool not in _OPTICAL_INTENT_TOOLS or row.tool in declared:
            kept.append(row)
            continue
        quote = row.quote or ""
        # Limit to a quote that is itself about building/terrain, ordinary
        # aerial photography, or reporting. No inference from city names,
        # evaluator expectations or source availability.
        direct = bool(
            _BUILDING_EVIDENCE.search(quote)
            or _TERRAIN_EVIDENCE.search(quote)
            or _AERIAL_EVIDENCE.search(quote)
            or _REPORT_EVIDENCE.search(quote)
        )
        protected = (
            row.gate is not None
            or row.tool in figure_sources
            or any(
                row.tool in other.depends_on_tools
                or (other.gate and other.gate.source_tool == row.tool)
                for other in contract.steps
                if other is not row
            )
        )
        # A model can invent a default index even with no corresponding
        # text. Do not erase explicit numeric, comparison or gate settings.
        if (
            direct
            and not protected
            and set(row.params) <= {"index"}
            and not row.depends_on_tools
        ):
            removed.append(
                {
                    "tool": row.tool,
                    "quote": quote,
                    "reason": "Building/terrain or ordinary aerial/reporting clause does not establish calibrated optical-index computation.",
                }
            )
        else:
            kept.append(row)
            issues.append(
                {
                    "tool": row.tool,
                    "quote": quote,
                    "reason": "Optical operation lacks a clear physical objective in a building/terrain request; verify against original wording.",
                }
            )
    if not removed:
        return contract, [], issues
    result = ResearchRequirements.model_validate(
        {
            **contract.model_dump(mode="json"),
            "steps": [row.model_dump(mode="json") for row in kept],
        }
    )
    return result, removed, issues


# Explicit affirmative report and local point-cloud geometry objectives
# are independently grounded in the original language, before contract
# sealing. Do not read evaluator expectations or data availability here.
_REPORT_REQUEST = re.compile(
    r"\b(?:produce|generate|prepare|create|provide|deliver|write|compile)\s+"
    r"(?:me\s+)?(?:an?\s+|the\s+)?(?:comprehensive\s+|detailed\s+|full\s+)?"
    r"(?:professional\s+(?:illustrated\s+)?|illustrated\s+(?:professional\s+)?)"
    r"(?:scientific\s+|research\s+|technical\s+)?report\b",
    re.I,
)
_CLOUD_OBJECTIVE = re.compile(
    r"\b(?:estimate|assess|characteri[sz]e|analy[sz]e|compute|quantify|measure|evaluate|calculate|map)\s+"
    r"(?:the\s+)?(?:local\s+)?(?:(?:three[- ]dimensional|3[- ]?d)\s+)?"
    r"(?:surface\s+geometry|point[- ]cloud\s+geometry|geometric\s+structure|"
    r"surface\s+roughness|local\s+planarity|local\s+curvature|"
    r"(?:surface\s+)?normals|local\s+PCA)\b",
    re.I,
)
_CLOUD_SUBJECT = re.compile(
    r"\b(?:lidar|point[- ]clouds?|native point returns|las/laz)\b", re.I
)


def _affirmative_matches(pattern, question):
    # Reject matches within negated, optional, hypothetical or alternative
    # clauses. Keep recognition conservative when a preceding modifier is
    # ambiguous. Only original exact substrings become requirement quotes.
    for match in pattern.finditer(question):
        prefix = question[: match.start()]
        clause = re.split(r"[.;!?]\s*|\n", prefix)[-1]
        if re.search(
            r"\b(?:not|never|avoid|exclude|without|skip|optional(?:ly)?|"
            r"if|unless|instead of|rather than|no need to|may|might|could|or)\b",
            clause,
            re.I,
        ):
            continue
        yield match


def reconcile_explicit_objectives(contract, question):
    """Restore narrow, unambiguous affirmative objectives before freeze.

    Existing variants, gates, explicit operator contracts and tool-list
    contracts are not changed. Conflicting extracted prohibitions or figure
    policies request model repair rather than silently overriding scope.
    """
    if exact_tool_multiset(question) is not None:
        return contract, [], []
    changes = []
    issues = []
    raw = contract.model_dump(mode="json")
    report = next(_affirmative_matches(_REPORT_REQUEST, question), None)
    if report and contract.figure_policy != "professional":
        # Explicit affirmative user language outranks the model's accidental
        # selected/all_steps default, but not a competing explicit restriction.
        competing = re.search(
            r"\b(?:only\s+(?:the\s+)?(?:selected|specified|named)\s+(?:figures|plots|maps)|"
            r"no\s+(?:additional|extra|automatic)\s+(?:figures|plots|maps)|"
            r"(?:one\s+)?(?:figure|plot)\s+(?:for|per)\s+(?:every|each)\s+step|"
            r"(?:all_steps|figure_policy))\b",
            question,
            re.I,
        )
        if competing:
            issues.append(
                {
                    "type": "figure_policy_conflict",
                    "quote": report.group(),
                    "reason": "The professional report and an explicit figure-policy restriction need reconciliation.",
                }
            )
        else:
            raw["figure_policy"] = "professional"
            changes.append(
                {
                    "type": "explicit_figure_policy",
                    "quote": report.group(),
                    "previous_policy": contract.figure_policy,
                }
            )
    geom = (
        next(_affirmative_matches(_CLOUD_OBJECTIVE, question), None)
        if _CLOUD_SUBJECT.search(question)
        else None
    )
    if geom and not any(row.tool == "lidar_geometry" for row in contract.steps):
        if (
            not contract.allow_additional_tools
            or "lidar_geometry" in contract.forbidden_tools
            or len(raw["steps"]) >= 24
        ):
            issues.append(
                {
                    "type": "explicit_geometry_scope_conflict",
                    "quote": geom.group(),
                    "reason": "An explicit local point-cloud geometry objective conflicts with extracted scope.",
                }
            )
        elif re.search(
            r"\b(?:[0-9]+\s*(?:nearest[- ]?)?neighbou?rs|"
            r"(?:neighbou?rhood|neighbou?r|PCA)\s+(?:size|count|window|radius|k)\b|"
            r"k\s*=\s*[0-9]+)\b",
            question,
            re.I,
        ):
            issues.append(
                {
                    "type": "explicit_geometry_parameter_missing",
                    "quote": geom.group(),
                    "reason": "Local geometry has an explicit neighborhood setting; extract its actual registered parameter instead of inserting a default.",
                }
            )
        else:
            raw["steps"].append(
                {
                    "tool": "lidar_geometry",
                    "quote": geom.group(),
                    "unconditional": True,
                }
            )
            changes.append(
                {"type": "explicit_local_cloud_geometry", "quote": geom.group()}
            )
    elif geom:
        rows = [row for row in contract.steps if row.tool == "lidar_geometry"]
        if len(rows) == 1 and not rows[0].unconditional:
            if rows[0].gate is not None:
                issues.append(
                    {
                        "type": "explicit_geometry_gate_conflict",
                        "quote": geom.group(),
                        "reason": "An affirmative local geometry objective has an extracted conditional gate.",
                    }
                )
            else:
                for row in raw["steps"]:
                    if row["tool"] == "lidar_geometry":
                        row["unconditional"] = True
                changes.append(
                    {
                        "type": "explicit_unconditional_cloud_geometry",
                        "quote": geom.group(),
                    }
                )
    return (
        (ResearchRequirements.model_validate(raw) if changes else contract),
        changes,
        issues,
    )


async def extract(
    provider,
    question,
    deadline,
    explicit=None,
    *,
    output_limit=None,
    reviewed_area=None,
):
    if explicit is not None:
        verify_quotes(explicit, question)
        verify_declared_tools(explicit, question)
        return (
            IntentAssessment(status="supported", requirements=explicit),
            "operator_declared",
        )
    from .research_protocol import instructions, typed_schema
    # No candidate plan and no available-data filter: missing input cannot
    # change the requested scientific objective. No project IDs or source bytes.
    exact = exact_tool_multiset(question)
    allowed = set(exact) if exact else None
    from .research_runtime import model_figures, is_live_provider

    figures = model_figures(provider, question, allowed)
    if is_live_provider(provider):
        # Discovery/recommendation is not a mandatory deliverable. Only expose
        # named or title-grounded recipes to independent requirement extraction;
        # general visual semantics are handled by tools and professional policy.
        from .research_figure_selection import explicit_kinds
        from .research_figure_catalog import public_registry

        named = set(explicit_kinds(question))
        q = question.casefold()
        for kind, entry in public_registry(allowed).items():
            if re.search(
                r"(?<!\w)" + re.escape(entry["title"].casefold()) + r"(?!\w)", q
            ):
                named.add(kind)
        figures = public_registry(allowed, kinds=named)
    data = {
        "task": "extract_scientific_requirements",
        "question": question,
        "tools": [
            {
                "name": row["name"],
                "description": row["description"],
                "parameters": list(TOOLS[row["name"]][0].model_fields),
                "string_enums": parameter_literals(row["name"]),
            }
            for row in catalog()
            if allowed is None or row["name"] in allowed
        ],
        "figure_registry": figures,
        "schema": typed_schema(
            IntentAssessment,
            proposal=False,
            allowed_tools=allowed,
            figure_kinds=figures,
        ),
    }
    if reviewed_area is not None:
        data["reviewed_area"] = reviewed_area
    if exact:
        data["exact_tool_multiset"] = exact
    system = (
        "Independently decompose the ORIGINAL question into a scientific requirements contract, not an execution plan. "
        "Return ONLY schema-valid JSON. Enumerate every explicitly requested distinct scientific operation; "
        "do not collapse separate deliverables simply because tools overlap. Reporting the same result with coverage or limitations is not a new computation; do not add another operation for a reporting-only clause. Choose registered tools by their documented scopes. "
        "Each step must quote an exact nonempty substring from the question supporting it. "
        "Use params only for explicitly specified method, number or option values, never guessed defaults. "
        "Copy canonical parameter enumeration values from string_enums exactly. "
        "Use depends_on_tools for explicit upstream tool dependencies; do not use hypothetical step IDs. "
        "Affirmatively requested operations are unconditional unless the user explicitly requests a verified-metric gate. Never invent conditional execution. "
        "Distinguish required operations from optional alternatives and negated requests. Ordinary aerial RGB building extraction and building-elevation/slope association do not imply NDVI or calibrated optical-index science. A terrain relationship involving buildings is building_terrain, not terrain_optical_association. Require a separate affirmative optical objective before adding calibrated optical computations. "
        "Only prohibit extra tools when the user explicitly limits the scope. "
        "Local three-dimensional point-cloud surface geometry is a separate lidar_geometry operation, not a synonym for lidar_quality or lidar_canopy. When requested, preserve it as an independent required operation. Record a requested comprehensive illustrated report as figure_policy professional (spatial-first); use all_steps only for an explicitly requested historical report; record specifically requested registered figure kinds. A general illustrated report does not require each retrieved candidate or every derivative; those are optional recommendations. If reviewed_area is supplied, the geographic extent is already confirmed; do not ask for it again. "
        "If the question is ambiguous or requests unsupported operations, return clarification or unsupported rather than a partial contract. "
        "Do not invent data, scientific results, or claims of accuracy."
    )
    declared = declared_tools(question)
    if declared:
        data["explicit_required_tools"] = sorted(declared)
    # An exact count is a structural constraint, not a suggestion. The
    # semantic validator below still checks the per-tool multiset.
    if exact:
        node = data["schema"]["$defs"]["ResearchRequirements"]["properties"][
            "steps"
        ]
        node["minItems"] = node["maxItems"] = len(exact)
        data["exact_tool_counts"] = dict(Counter(exact))
        system += " Preserve each declared tool occurrence exactly; do not add, merge or replace occurrences."
    prompt = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    for attempt in range(2):
        raw = await complete(
            provider,
            instructions(system, "requirements"),
            prompt,
            deadline,
            stage="requirements",
            output_limit=output_limit,
        )
        try:
            normalized = normalize_model_parameters(raw)
            # Deduplicate unordered sets only. Never merge scientific steps.
            if isinstance(normalized, dict) and isinstance(
                normalized.get("requirements"), dict
            ):
                if exact:
                    normalized["requirements"]["allow_additional_tools"] = False
                for key in ("forbidden_tools", "required_figures"):
                    values = normalized["requirements"].get(key)
                    if isinstance(values, list) and all(
                        isinstance(v, str) for v in values
                    ):
                        normalized["requirements"][key] = list(
                            dict.fromkeys(values)
                        )
            assessment = IntentAssessment.model_validate(normalized)
            if (
                assessment.requirements
                and is_live_provider(provider)
                and exact is None
            ):
                verify_quotes(assessment.requirements, question, required=True)
                # Identical extracted rows quoting the SAME source text are
                # transport duplicates, not independent scientific variants.
                # Preserve distinct quotes, explicit multiplicities and every
                # different parameter, edge, gate or condition.
                unique = deduplicate_extracted_transport(
                    assessment.requirements, question
                )
                if unique != assessment.requirements:
                    assessment = IntentAssessment(
                        status="supported", requirements=unique
                    )
            semantic_source = "independent_model_extraction"
            if (
                assessment.requirements
                and is_live_provider(provider)
                and exact is None
            ):
                corrected, removed, issues = review_building_optical_intent(
                    assessment.requirements, question
                )
                if issues:
                    if attempt:
                        return (
                            IntentAssessment(
                                status="clarification",
                                clarification="Do you require a separate calibrated optical-index analysis in addition to the building and terrain analysis?",
                            ),
                            "independent_model_extraction",
                        )
                    prompt = json.dumps(
                        {
                            "original_request": data,
                            "semantic_issues": issues,
                            "instruction": "Re-extract from the original question. Preserve every explicitly requested operation, parameter and figure. Do not infer a calibrated optical-index operation from ordinary aerial imagery or building-elevation/slope association.",
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    continue
                if removed:
                    logging.getLogger(__name__).info(
                        "Pre-freeze scientific source-role correction: %s",
                        [row["tool"] for row in removed],
                    )
                    assessment = IntentAssessment(
                        status="supported", requirements=corrected
                    )
                    semantic_source = (
                        "independent_model_extraction_source_role_reconciled"
                    )
            if (
                assessment.requirements
                and is_live_provider(provider)
                and exact is None
            ):
                corrected, changes, issues = reconcile_explicit_objectives(
                    assessment.requirements, question
                )
                if issues:
                    if attempt:
                        raise ValueError(
                            "Explicit scientific objectives conflict with the extracted scope."
                        )
                    prompt = json.dumps(
                        {
                            "original_request": data,
                            "semantic_issues": issues,
                            "instruction": "Re-extract the original affirmative objectives and resolve scope conflicts without dropping requested science.",
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    continue
                if changes:
                    logging.getLogger(__name__).info(
                        "Pre-freeze explicit objective reconciliation: %s",
                        [row["type"] for row in changes],
                    )
                    assessment = IntentAssessment(
                        status="supported", requirements=corrected
                    )
                    semantic_source = (
                        "independent_model_extraction_objectives_reconciled"
                    )
            if assessment.requirements:
                verify_quotes(assessment.requirements, question, required=True)
                verify_declared_tools(assessment.requirements, question)
                if is_live_provider(provider) and not set(
                    assessment.requirements.required_figures
                ) <= set(figures):
                    raise ValueError(
                        "Requirement contains an ungrounded mandatory figure; distinguish named figures from optional recommendations."
                    )
            if (
                reviewed_area is not None
                and assessment.status == "clarification"
            ):
                from .research_contract_completion import geographic_clarification

                if geographic_clarification(assessment.clarification):
                    if attempt:
                        return assessment, "independent_model_extraction"
                    failure = "The supplied reviewed_area already defines the geographic extent. Extract the scientific requirements without asking for another location."
                    prompt = json.dumps(
                        {"original_request": data, "validation_error": failure},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    continue
            return assessment, semantic_source
        except CoverageError as error:
            # Only a mismatched exact multiset is eligible for bounded
            # extraction repair. Ordinary required-tool omissions are
            # terminal, as are ungrounded quotations (plain ValueError).
            if (
                attempt
                or not exact
                or any(
                    issue["type"] != "exact_tool_multiset"
                    for issue in error.issues
                )
            ):
                raise
            failure = str(error)
        except ValidationError as error:
            if attempt:
                raise
            failure = str(error)
        except ValueError as error:
            if attempt or not str(error).startswith(
                "Requirement contains an ungrounded mandatory figure"
            ):
                raise
            failure = str(error)
        # Keep the original question and schema intact. No missing tool
        # parameters or gates are invented during recovery.
        prompt = json.dumps(
            {
                "original_request": data,
                "validation_error": failure[:600],
                "instruction": "Return a complete corrected intent contract; preserve the exact tool counts and explicit parameters.",
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )


def attach(plan, requirements):
    from .research_plan import Plan

    if plan.intent_requirements is not None:
        raise ValueError(
            "A generated DAG cannot author its own requirements contract."
        )
    require_coverage(plan, requirements)
    return Plan.model_validate(
        {
            **plan.model_dump(mode="json"),
            "intent_requirements": requirements.model_dump(mode="json"),
        }
    )


def receipt(requirements, source, repaired):
    return {
        "status": "satisfied",
        "source": source,
        "required_steps": len(requirements.steps),
        "requirements_sha256": canonical_hash(
            requirements.model_dump(mode="json")
        ),
        "coverage_repaired": repaired,
        "qualification": "Coverage of declared or extracted requirements; review semantic extraction before approval.",
    }
