from collections import Counter
import pytest
from intelligence.research_plan import Plan
from tooling.research_live_replay import signatures, question_for, select_cases, bindings
from intelligence.research_requirements import exact_tool_multiset


def test_signature_renaming_and_dependency_change():
    a = Plan.model_validate(
        {
            "title": "Study",
            "steps": [
                {"id": "extract", "tool": "building_extraction"},
                {
                    "id": "statistics",
                    "tool": "building_statistics",
                    "depends_on": ["extract"],
                    "params": {"source_step": "extract"},
                },
            ],
        }
    )
    b = Plan.model_validate(
        {
            "title": "Study",
            "steps": [
                {"id": "buildings", "tool": "building_extraction"},
                {
                    "id": "stats",
                    "tool": "building_statistics",
                    "depends_on": ["buildings"],
                    "params": {"source_step": "buildings"},
                },
            ],
        }
    )
    assert Counter(signatures(a).values()) == Counter(signatures(b).values())
    data = b.model_dump(mode="json")
    data["steps"][0]["params"]["probability_threshold"] = 0.7
    assert Counter(signatures(a).values()) != Counter(
        signatures(Plan.model_validate(data)).values()
    )


def test_question_declares_exact_tools_and_professional_policy():
    p = Plan.model_validate(
        {
            "title": "Study",
            "steps": [{"id": "a", "tool": "measure"}],
            "figure_policy": "professional",
        }
    )
    row = {
        "request": {
            "plan": p.model_dump(mode="json"),
            "question": "Measure the area.",
        }
    }
    for variant in (0, 1):
        q = question_for(row, variant)
        assert exact_tool_multiset(q) == ["measure"]
        assert "Figure policy: professional." in q


def test_selection_is_seeded_and_requires_real_distinct_families():
    def row(name, x):
        return {
            "target": name,
            "report": {
                "context": {
                    "area": {
                        "type": "Polygon",
                        "coordinates": [
                            [[x, 0], [x + 1, 0], [x + 1, 1], [x, 1], [x, 0]]
                        ],
                    }
                }
            },
        }

    rows = [
        row("terrain_summary", 0),
        row("optical_profile", 2),
        row("lidar_summary", 4),
    ]
    assert select_cases(rows, 5, 42) == select_cases(rows, 5, 42)
    assert len(select_cases(rows, 3, 42, True)) == 3
    with pytest.raises(ValueError, match="Insufficient"):
        select_cases(rows, 4, 42, True)
    assert bindings({"area_sha256": "a", "software": 1}) == bindings(
        {"area_sha256": "a", "software": 2}
    )
