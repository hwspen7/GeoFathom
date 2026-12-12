import copy
import pytest
from intelligence.research_experiments import FAMILIES, specification, recognize, evaluate


def fixture(family):
    values = {
        "routing": [20.0, 18.0, 19.0],
        "connectivity": [8, 4],
        "vegetation_threshold": [0.8, 0.5, 0.2],
        "spatial_neighborhood": [-0.2, 0.1],
    }[family]
    metric = FAMILIES[family][3]
    return {
        s["id"]: {
            "status": "completed",
            "output_sha256": "a" * 64,
            "result": {
                "support_sha256": "b" * 64,
                "provenance": {"source_sha256": {"asset": "c" * 64}},
            },
            "metrics": {"valid_pixels": 100, "cell_area_m2": 1.0, metric: v},
        }
        for s, v in zip(specification(family)["steps"], values)
    }


@pytest.mark.parametrize("family", FAMILIES)
def test_controlled_protocol_and_deltas(family):
    plan = specification(family)
    assert recognize(plan) == family
    result = evaluate(family, fixture(family))
    assert result["status"] == "descriptive_comparison"
    assert result["candidates"][0]["difference_from_reference"] == 0
    for row in result["candidates"]:
        assert row["difference_from_reference"] == pytest.approx(
            row["value"] - result["candidates"][0]["value"]
        )
    assert "not significance" in result["qualification"]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "failed",
        "support",
        "source",
        "count",
        "cell",
        "nan",
        "hash",
        "empty_source",
    ],
)
def test_controlled_experiment_fails_closed(family, mutation):
    evidence = fixture(family)
    row = evidence["experiment_1"]
    if mutation == "missing":
        del evidence["experiment_1"]
    elif mutation == "failed":
        row["status"] = "failed"
    elif mutation == "support":
        row["result"]["support_sha256"] = "d" * 64
    elif mutation == "source":
        row["result"]["provenance"]["source_sha256"]["asset"] = "d" * 64
    elif mutation == "empty_source":
        row["result"]["provenance"]["source_sha256"] = {}
    elif mutation == "count":
        row["metrics"]["valid_pixels"] = 99
    elif mutation == "cell":
        row["metrics"]["cell_area_m2"] = 2.0
    elif mutation == "nan":
        row["metrics"][FAMILIES[family][3]] = float("nan")
    else:
        row["output_sha256"] = "bad"
    result = evaluate(family, evidence)
    assert result["status"] == "inconclusive" and result["candidates"] == []


@pytest.mark.parametrize(
    "family,value",
    [
        ("connectivity", 9),
        ("vegetation_threshold", 0.95),
        ("routing", 101.0),
        ("connectivity", 2.5),
    ],
)
def test_controlled_experiment_invariants(family, value):
    evidence = fixture(family)
    evidence["experiment_1"]["metrics"][FAMILIES[family][3]] = value
    assert evaluate(family, evidence)["status"] == "inconclusive"


@pytest.mark.parametrize("family", FAMILIES)
def test_controlled_protocol_rejects_changed_design(family):
    plan = specification(family)
    for change in (
        "order",
        "parameter",
        "conditional",
        "dependency",
        "extra",
        "hypothesis",
    ):
        altered = copy.deepcopy(plan)
        if change == "order":
            altered["steps"].reverse()
        elif change == "parameter":
            altered["steps"][1]["params"]["extra"] = True
        elif change == "conditional":
            altered["steps"][1]["when"] = {"metric": "x"}
        elif change == "dependency":
            altered["steps"][1]["depends_on"] = ["experiment_0"]
        elif change == "extra":
            altered["steps"].append(altered["steps"][0])
        else:
            altered["hypotheses"] = [{"id": "new"}]
        assert recognize(altered) is None
