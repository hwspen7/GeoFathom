"""Evidence-driven selection and numeric interpretation do not invent results."""

import pytest
from intelligence.research_evidence_agent import FigureDecision, source_profile, candidates, check_selection
from intelligence.research_intelligence import ReviewSelection, materialize_review
from intelligence.research_figure_selection import semantic_key
from intelligence.research_figure_catalog import resolved_specs
from intelligence.research_plan import Plan


def test_recommendations_search_full_catalog_and_do_not_repeat_approved_products():
    plan = Plan.model_validate(
        {
            "title": "Terrain",
            "steps": [{"id": "surface", "tool": "terrain_morphology"}],
            "figure_policy": "professional",
        }
    ).model_dump(mode="json")
    doc = {
        "plan": plan,
        "sections": [
            {
                "step": "surface",
                "tool": "terrain_morphology",
                "status": "completed",
                "metrics": {"mean_slope_deg": 5.0, "valid_pixels": 144},
            }
        ],
    }
    profile = source_profile(
        {
            "figure_data": {
                "protocol": "native_terrain_figures_v1",
                "grid": {"shape": [12, 12]},
                "elevation": "private pixel bytes",
            }
        }
    )
    assert profile == {
        "figure_data": {
            "protocol": "native_terrain_figures_v1",
            "shape": [12, 12],
        }
    }
    exact = "spatial_elevation_discontinuity_edges"
    rows = candidates(doc, exact, {"surface": profile})
    assert exact in {r["kind"] for r in rows}
    used = {semantic_key(f["kind"]) for f in resolved_specs(plan)}
    assert not any(semantic_key(r["kind"]) in used for r in rows)
    check_selection(
        FigureDecision(figures=[{"kind": exact, "source_step": "surface"}]),
        rows,
    )
    with pytest.raises(ValueError, match="outside"):
        check_selection(
            FigureDecision(
                figures=[
                    {"kind": "sar_coherence_map", "source_step": "surface"}
                ]
            ),
            rows,
        )


def test_review_comparison_is_materialized_from_verified_metrics():
    def section(step, value, digest):
        return {
            "step": step,
            "tool": "terrain_summary",
            "status": "completed",
            "metrics": {"mean_slope_deg": value},
            "output_sha256": digest,
            "evidence": {"job_id": step},
            "limitations": ["Descriptive only."],
            "accuracy_validation": "not established",
        }

    doc = {
        "run_id": "run",
        "report_sha256": "a" * 64,
        "context": {"area_sha256": "b" * 64},
        "plan": {
            "steps": [
                {"id": "a", "params": {"gradient_method": "horn"}},
                {
                    "id": "b",
                    "params": {"gradient_method": "zevenbergen_thorne"},
                },
            ]
        },
        "sections": [
            section("a", 10.0, "c" * 64),
            section("b", 12.0, "d" * 64),
        ],
    }
    a = {"step": "a", "metric": "mean_slope_deg"}
    b = {"step": "b", "metric": "mean_slope_deg"}
    selection = ReviewSelection(focus=[a, b], comparisons=[{"a": a, "b": b}])
    value = materialize_review(doc, selection)
    assert value["comparisons"][0]["difference_b_minus_a"] == 2.0
    assert "2.0" in value["markdown"] and "c" * 64 in value["markdown"]
    with pytest.raises(ValueError):
        ReviewSelection.model_validate(
            {
                "focus": [a, b],
                "comparisons": [{"a": a, "b": b, "difference": 999}],
            }
        )
    doc["plan"]["steps"][1]["params"]["index"] = "ndvi"
    with pytest.raises(ValueError, match="physical quantities"):
        materialize_review(doc, selection)
