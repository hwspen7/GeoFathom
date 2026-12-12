import json
import pytest
from tooling.copilot_intent_benchmark import DEFAULT_CASES, validate_cases, score, summarize
from intelligence.research_copilot import TASKS


def test_english_intent_reference_cases_cover_all_workflows():
    cases = json.loads(DEFAULT_CASES.read_text(encoding="utf-8"))
    validate_cases(cases)
    assert len(cases) == 66
    assert {
        c["expected_task"]
        for c in cases
        if c["expected_status"] == "recommended"
    } == set(TASKS)
    for task in TASKS:
        assert sum(c["expected_task"] == task for c in cases) == 3
    assert {c["language"] for c in cases} == {"en"}
    assert {c["expected_status"] for c in cases} == {
        "recommended",
        "unsupported",
        "clarification",
    }


def test_intent_scoring_rejects_wrong_workflow_and_missing_provider():
    case = {
        "expected_status": "recommended",
        "expected_task": "hydrology_research",
    }
    body = {
        "status": "recommended",
        "task": "hydrology_research",
        "planner": {"mode": "guided_intent", "provider": "live", "model": "m"},
        "readiness": {"task": "hydrology_research", "status": "needs_inputs"},
    }
    assert score(case, body) == (True, None)
    assert not score(case, {**body, "task": "vector_review"})[0]
    assert not score(case, {**body, "planner": {}})[0]
    assert not score(case, {**body, "readiness": None})[0]
    assert not score(
        {"expected_status": "unsupported", "expected_task": None},
        {**body, "status": "unsupported", "task": None},
    )[0]


def test_intent_scoring_uses_separate_denominators():
    rows = [
        {"expected_status": "recommended", "language": "en", "passed": True},
        {"expected_status": "unsupported", "language": "en", "passed": False},
    ]
    result = summarize(rows)
    assert result["all"]["accuracy"] == 0.5
    assert result["status:recommended"]["accuracy"] == 1.0
    assert result["status:unsupported"]["accuracy"] == 0.0
    with pytest.raises(ValueError):
        validate_cases(
            [
                {
                    "id": "bad",
                    "language": "en",
                    "question": "foo",
                    "expected_status": "recommended",
                    "expected_task": "fake",
                }
            ]
        )


def test_intent_reference_policy_rejects_non_english_metadata():
    with pytest.raises(ValueError, match="English-language"):
        validate_cases(
            [
                {
                    "id": "bad-language",
                    "language": "zh",
                    "question": "test",
                    "expected_status": "unsupported",
                    "expected_task": None,
                }
            ]
        )
