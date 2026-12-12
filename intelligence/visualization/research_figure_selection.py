"""Full-catalog task retrieval, semantic deduplication, and frozen selections.

No figure is excluded from automatic retrieval because it is outside the
small baseline set. The baseline is a bounded, scientifically useful fallback.
All selected additions are materialized into the reviewed Plan before sealing.
"""

import re
from functools import lru_cache

# Physical and grammatical terms, not guessed scientific values.
_ALIASES = {
    "\u7b49\u9ad8\u7ebf": "contours",
    "\u9ad8\u7a0b": "elevation",
    "\u5761\u5ea6": "slope",
    "\u5761\u5411": "aspect",
    "\u5730\u5f62": "terrain",
    "\u5730\u8c8c": "geomorphology",
    "\u66f2\u7387": "curvature",
    "\u5256\u9762": "transect profile section",
    "\u4e09\u7ef4": "3d mesh",
    "\u7f51\u683c": "grid",
    "\u6cb3\u7f51": "channel stream",
    "\u6d41\u57df": "basin watershed",
    "\u6c47\u6d41": "contributing area",
    "\u9634\u5f71": "shaded relief",
    "\u70b9\u4e91": "lidar cloud",
    "\u76f8\u5e72\u6027": "coherence",
    "\u4e0d\u786e\u5b9a\u6027": "uncertainty",
    "\u514b\u91cc\u91d1": "kriging",
    "\u9884\u6d4b": "forecast prediction",
    "\u65f6\u5e8f": "temporal",
    "\u8d8b\u52bf": "trend",
    "\u7a81\u53d8": "break",
    "\u6301\u7eed\u6027": "persistence",
    "\u5c40\u90e8": "local",
    "\u68af\u5ea6": "gradient",
    "\u4e2d\u4f4d\u6570": "median",
    "\u767e\u5206\u4f4d": "percentile",
    "\u5206\u4f4d\u6570": "quantile",
    "\u65b9\u5dee": "variance",
    "\u6807\u51c6\u5dee": "standard deviation",
    "\u5404\u5411\u5f02\u6027": "anisotropy",
    "\u7a7a\u95f4\u5173\u8054": "spatial association",
    "\u534a\u65b9\u5dee": "semivariance",
    "\u7a7a\u95f4\u5206\u89e3": "spatial decomposition",
    "\u571f\u5730\u8986\u76d6": "landcover",
    "\u5206\u7c7b": "class",
    "\u53d8\u5316": "change",
    "\u5efa\u7b51": "building",
    "\u70ed\u529b\u56fe": "heatmap",
    "\u5bc6\u5ea6": "density",
    "\u8fb9\u754c": "boundary",
    "\u663e\u8457\u6027": "significance",
    "\u6b8b\u5dee": "residual",
    "\u5149\u8c31": "spectral",
    "\u5438\u6536": "absorption",
    "\u591a\u5c3a\u5ea6": "multiscale",
    "\u79bb\u6563\u533a\u57df": "district",
    "\u65ad\u88c2": "discontinuity",
    "\u9762\u79ef\u8c31": "area spectrum",
    "\u96c6\u4e2d\u5ea6": "concentration",
    "\u56db\u5206\u4f4d\u8ddd": "interquartile range",
    "\u7a33\u5065": "robust",
    "\u5206\u5e03": "distribution",
}
_STOP = set(
    "atlas native spatial publication figure figures scientific chart charts map maps plot plots report reports professional research analysis analyze study area data using with from and the for show make generate produce of in on to by a an true verified complete all real".split()
)


def tokens(value):
    value = value.casefold()
    value += " " + " ".join(
        word for key, word in _ALIASES.items() if key in value
    )
    return set(re.findall(r"[a-z0-9]+", value)) - _STOP


@lru_cache(maxsize=1)
def _index():
    from .research_figure_catalog import REGISTRY, public_registry

    rows = public_registry()
    return {
        kind: (
            REGISTRY[kind][0],
            row,
            tokens(kind + " " + row["title"]),
            tokens(
                row.get("definition", "") + " " + str(row.get("operation", ""))
            ),
        )
        for kind, row in rows.items()
    }


def explicit_kinds(question):
    names = set(re.findall(r"[a-z0-9_]+", question.casefold()))
    return sorted(names.intersection(_index()))


def ranked(question, allowed_tools=None):
    """Return every eligible kind with a relevance score, even if score=0."""
    q = question.casefold()
    words = tokens(q)
    exact = set(explicit_kinds(q))
    out = []
    for kind, (tool, row, primary, secondary) in _index().items():
        if allowed_tools is not None and tool not in allowed_tools:
            continue
        # Tool-name matches alone do not justify a novel scientific product.
        terms = words - tokens(tool)
        matched = terms & primary
        score = 4 * len(matched) + len((terms & secondary) - matched)
        if row["title"].casefold() in q:
            score += 100
        if kind in exact:
            score += 10000
        out.append((kind, score))
    return sorted(out, key=lambda p: (-p[1], p[0]))


def search(question="", tool=None, category=None, offset=0, limit=100):
    from .research_figure_catalog import REGISTRY

    all_rows = ranked(question, {tool} if tool else None)
    if category:
        all_rows = [
            r for r in all_rows if _index()[r[0]][1]["category"] == category
        ]
    if question.strip():
        all_rows = [r for r in all_rows if r[1] > 0]
    return {
        "registered": len(REGISTRY),
        "eligible": len(REGISTRY),
        "matched": len(all_rows),
        "offset": offset,
        "items": [
            {"kind": k, **_index()[k][1], "relevance": v}
            for k, v in all_rows[offset : offset + limit]
        ],
    }


def semantic_key(kind):
    """Conservative same-field/same-grammar aliases, not visual similarity."""
    from .research_figure_catalog import REGISTRY, ATLAS, NATIVE, RECIPES

    tool = REGISTRY[kind][0]
    aliases = {
        "elevation_map": "elevation:field",
        "slope_map": "slope:field",
        "native_aoi_geometry": "area:geometry",
        "study_area_map": "area:geometry",
        "native_selection_geometry": "results:geometry",
        "selected_features_map": "results:geometry",
        "building_footprint_map": "features:geometry",
        "native_network_geometry": "network:geometry",
        "native_trend_sen_map": "trend_sen:field",
        "native_trend_ols_map": "trend_ols:field",
        "native_trend_disagreement": "trend_difference:field",
    }
    if kind in aliases:
        return tool, aliases[kind]
    if kind in ATLAS:
        _, _, field, operation = ATLAS[kind]
        return tool, field + ":" + (
            "field" if operation == "native" else operation
        )
    if kind in NATIVE:
        _, _, grammar, arg = NATIVE[kind]
        return tool, str(arg) + ":" + (
            "field"
            if grammar in ("field_map", "signed_map", "fixed_map")
            else grammar
        )
    if kind in RECIPES:
        _, _, family, arg = RECIPES[kind]
        return tool, str(arg) + ":" + family
    return tool, kind


def automatic_additions(plan, question, *, per_step=2):
    """Choose task-relevant distinct products across the full 968-kind pool.

    Exact IDs are always considered. Non-exact additions require a meaningful
    recipe/title match. Nothing is appended after approval. The core plan
    remains useful when a query has no specific figure semantics.
    """
    from .research_figure_catalog import resolved_specs

    if plan.get("figure_policy") != "professional":
        return []
    existing = resolved_specs(plan)
    out = []
    by_step = {s["id"]: s["tool"] for s in plan["steps"]}
    exact = set(explicit_kinds(question))
    # Resolve exact requested kind to the first matching registered step;
    # the language model/operator may explicitly choose another step.
    for step, tool in by_step.items():
        seen = {
            semantic_key(f["kind"])
            for f in existing
            if f["source_step"] == step
        }
        known = {f["kind"] for f in existing if f["source_step"] == step}
        count = 0
        for kind, score in ranked(question, {tool}):
            if score < 12 and kind not in exact:
                break
            if kind in known:
                continue
            key = semantic_key(kind)
            if key in seen and kind not in exact:
                continue
            if kind not in exact and count >= per_step:
                continue
            if len(existing) + len(out) >= 144:
                break
            out.append({"kind": kind, "source_step": step})
            seen.add(key)
            known.add(kind)
            if kind not in exact:
                count += 1
    return out


def freeze_selection(plan, question):
    from .research_plan import Plan

    value = plan.model_dump(mode="json")
    extra = automatic_additions(value, question)
    if not extra:
        return plan
    return Plan.model_validate(
        {**value, "figures": [*value.get("figures", []), *extra]}
    )
