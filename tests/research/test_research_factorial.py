import copy
import pytest
from intelligence.research_factorial import PROTOCOLS, specification, recognize, evaluate


def fixture(family):
    values = {
        "runoff_factorial": [2.0, 10.0, 20.0, 50.0],
        "routing_factorial": [20.0, 22.0, 18.0, 25.0],
        "savi_factorial": [0.8, 0.5, 0.6, 0.1],
    }[family]
    metric = PROTOCOLS[family][-2]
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


@pytest.mark.parametrize(
    "family,expected",
    [
        ("runoff_factorial", (29.0, 19.0, 22.0)),
        ("routing_factorial", (0.5, 4.5, 5.0)),
        ("savi_factorial", (-0.3, -0.4, -0.2)),
    ],
)
def test_factorial_exact_contrasts(family, expected):
    design = specification(family)
    assert recognize(design) == family and len(design["steps"]) == 4
    result = evaluate(family, fixture(family))
    assert result["status"] == "descriptive_comparison"
    c = result["contrasts"]
    a, b = result["factors"]
    assert (
        c["main_effects"][a],
        c["main_effects"][b],
        c["interaction_difference_of_differences"],
    ) == pytest.approx(expected)
    assert len(c["simple_effects"][a]) == len(c["simple_effects"][b]) == 2
    assert result["valid_pixels"] == 100 and len(result["arms"]) == 4


@pytest.mark.parametrize("family", PROTOCOLS)
@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "failed",
        "support",
        "source",
        "count",
        "cell",
        "nan",
        "inf",
        "hash",
        "empty_source",
        "bool",
        "huge",
    ],
)
def test_factorial_rejects_unverified_arm(family, change):
    evidence = fixture(family)
    row = evidence["factorial_2"]
    metric = PROTOCOLS[family][-2]
    if change == "missing":
        del evidence["factorial_2"]
    elif change == "failed":
        row["status"] = "failed"
    elif change == "support":
        row["result"]["support_sha256"] = "d" * 64
    elif change == "source":
        row["result"]["provenance"]["source_sha256"]["asset"] = "d" * 64
    elif change == "empty_source":
        row["result"]["provenance"]["source_sha256"] = {}
    elif change == "count":
        row["metrics"]["valid_pixels"] = 99
    elif change == "cell":
        row["metrics"]["cell_area_m2"] = 2.0
    elif change == "hash":
        row["output_sha256"] = "bad"
    else:
        row["metrics"][metric] = {
            "nan": float("nan"),
            "inf": float("inf"),
            "bool": True,
            "huge": 10**1000,
        }[change]
    result = evaluate(family, evidence)
    assert (
        result["status"] == "inconclusive"
        and result["arms"] == []
        and result["contrasts"] is None
    )


@pytest.mark.parametrize("budget", [0, 1, 3, 25, True, 4.0])
def test_factorial_budget_never_truncates(budget):
    with pytest.raises(ValueError):
        specification("runoff_factorial", budget)


@pytest.mark.parametrize("family", PROTOCOLS)
def test_factorial_graph_identity(family):
    design = specification(family, 24)
    assert design == specification(family, 4)
    for change in (
        "order",
        "parameter",
        "conditional",
        "dependency",
        "extra",
        "hypothesis",
    ):
        altered = copy.deepcopy(design)
        if change == "order":
            altered["steps"].reverse()
        elif change == "parameter":
            altered["steps"][1]["params"]["extra"] = True
        elif change == "conditional":
            altered["steps"][1]["when"] = {"metric": "x"}
        elif change == "dependency":
            altered["steps"][1]["depends_on"] = ["factorial_0"]
        elif change == "extra":
            altered["steps"].append(altered["steps"][0])
        else:
            altered["hypotheses"] = [{"id": "new"}]
        assert recognize(altered) is None


@pytest.mark.parametrize(
    "family,arm,value",
    [
        ("runoff_factorial", 1, 51.0),
        ("runoff_factorial", 1, 1.0),
        ("runoff_factorial", 2, 1.0),
        ("routing_factorial", 1, 101.0),
        ("routing_factorial", 1, 0.0),
        ("savi_factorial", 1, 0.9),
        ("savi_factorial", 3, 1.1),
    ],
)
def test_factorial_physical_invariants(family, arm, value):
    evidence = fixture(family)
    evidence["factorial_" + str(arm)]["metrics"][PROTOCOLS[family][-2]] = value
    assert evaluate(family, evidence)["status"] == "inconclusive"
