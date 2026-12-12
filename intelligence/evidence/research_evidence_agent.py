"""Result-driven figure recommendations from verified research evidence.

The model selects only registered source-bound candidates; the production
renderer proves actual support. Recommendations never alter a sealed report.
"""

from pydantic import Field, model_validator
from .research_plan import Strict, FigureRequest
from .research_figure_catalog import REGISTRY, resolved_specs, figure_category
from .research_figure_selection import ranked, semantic_key
from orchestration.reproducibility import canonical_hash


class FigureDecision(Strict):
    figures: list[FigureRequest] = Field(default_factory=list, max_length=6)

    @model_validator(mode="after")
    def distinct(self):
        pairs = [(f.kind, f.source_step) for f in self.figures]
        if len(set(pairs)) != len(pairs):
            raise ValueError("Duplicate recommended figure.")
        return self


def source_profile(result):
    """Expose shape and physical field metadata, never source arrays or URLs."""
    profile = {}

    def info(value):
        if not isinstance(value, dict):
            return {}
        grid = value.get("grid")
        return {
            **{
                k: value[k]
                for k in ("quantity", "unit", "protocol", "common_pixels")
                if k in value and isinstance(value[k], (str, int, float))
            },
            **({"shape": grid.get("shape")} if isinstance(grid, dict) else {}),
        }

    for key in ("preview", "figure_data", "atlas_frames"):
        if isinstance(result.get(key), dict):
            profile[key] = info(result[key])
    fields = result.get("figure_fields")
    if isinstance(fields, dict):
        profile["native_fields"] = {
            k: info(v) for k, v in fields.items() if isinstance(k, str)
        }
    if isinstance(result.get("features"), list):
        profile["feature_count"] = len(result["features"])
    return profile


def candidates(document, question, profiles):
    existing = resolved_specs(document["plan"])
    by_step = {}
    for row in existing:
        by_step.setdefault(row["source_step"], set()).add(
            semantic_key(row["kind"])
        )
    groups = []
    for section in document["sections"]:
        step = section["step"]
        tool = section["tool"]
        if section["status"] != "completed" or step not in profiles:
            continue
        seen = by_step.setdefault(step, set()).copy()
        # The observed metric and field names provide task-independent
        # evidence vocabulary, while the question determines relevance.
        evidence = (
            " ".join(list(section.get("metrics", {}))[:60])
            + " "
            + " ".join(profiles[step].get("native_fields", {}))
        )
        rows = []
        for kind, score in ranked(question + " " + evidence, {tool}):
            key = semantic_key(kind)
            if key in seen:
                continue
            seen.add(key)
            category = figure_category(kind)
            rows.append(
                {
                    "kind": kind,
                    "source_step": step,
                    "title": REGISTRY[kind][1],
                    "category": category,
                    "score": score
                    + (4 if category != "scientific_statistic" else 0),
                }
            )
        rows.sort(key=lambda r: (-r["score"], r["kind"]))
        if rows:
            groups.append(rows[:8])
    # Preserve representation of every eligible completed step.
    result = []
    for rank in range(8):
        for group in groups:
            if rank < len(group):
                result.append(group[rank])
            if len(result) >= 48:
                return result
    return result


def check_selection(selection, choices):
    allowed = {(r["kind"], r["source_step"]) for r in choices}
    seen = set()
    for row in selection.figures:
        if (row.kind, row.source_step) not in allowed:
            raise ValueError(
                "Recommended figure is outside verified candidate scope."
            )
        key = (row.source_step, semantic_key(row.kind))
        if key in seen:
            raise ValueError("Recommended figures repeat scientific content.")
        seen.add(key)
    return selection
