"""Adaptive decisions require comparable evidence and retain validation constraints."""

import pytest
from intelligence.research_adaptive import advice, compare_predictors
from intelligence.research_copilot_parameters import configured_preset


def grid(step, h=64, w=64, dx=2.0, dy=3.0):
    return {
        "step": step,
        "shape": [h, w],
        "resolution_m": [dx, dy],
        "window_pixels": h * w,
    }


def test_spatial_advice_does_not_reduce_buffer_or_choose_from_labels():
    plan = configured_preset(
        "terrain_ecology", {"block_cells": 16, "buffer_cells": 4}
    )
    result = advice("terrain_ecology", plan, [grid("elevation")])[0]
    assert result["kind"] == "spatial_design" and result["candidates"]
    for c in result["candidates"]:
        assert c["options"]["buffer_cells"] == 4
        block = c["options"]["block_cells"]
        assert c["block_size_m"] == [2 * block, 3 * block]
        assert c["minimum_training_cells"] >= 410
    small = advice("terrain_ecology", plan, [grid("elevation", 4, 4)])[0]
    assert small["kind"] == "insufficient_geometry" and not small["candidates"]


def test_channel_advice_converts_cells_to_physical_area():
    plan = configured_preset("drainage_screening", {"stream_cells": 100})
    row = advice("drainage_screening", plan, [grid("height", 10, 10)])[0]
    assert [x["options"]["stream_cells"] for x in row["candidates"]] == [
        50,
        100,
    ]
    assert [x["contributing_area_m2"] for x in row["candidates"]] == [
        300.0,
        600.0,
    ]


def item(name, losses, mask="a" * 64):
    import math

    rows = [
        {"fold": j, "train": 40, "test": 20, "sse": loss, "baseline_sse": 20.0}
        for j, loss in enumerate(losses)
    ]
    return {
        "step": name,
        "params": {
            "predictor": name,
            "block_cells": 8,
            "buffer_cells": 2,
            "folds": 3,
        },
        "result": {
            "support_sha256": mask,
            "fold_results": rows,
            "provenance": {"source_sha256": {"dem": "d", "image": "i"}},
        },
        "metrics": {
            "cv_skill": 1 - sum(losses) / 60,
            "cv_rmse": math.sqrt(sum(losses) / 60),
        },
        "output_sha256": "f" * 64,
    }


@pytest.mark.parametrize(
    "losses,expected",
    [
        (([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]), "exploratory_preference"),
        (([1.0, 7.0, 1.0], [4.0, 2.0, 5.0]), "inconclusive"),
        (([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), "inconclusive"),
        (([20.0, 20.0, 20.0], [21.0, 22.0, 23.0]), "stop_no_baseline_gain"),
    ],
)
def test_adaptive_selection_uses_every_fold_and_baseline(losses, expected):
    a, b = [
        item(name, loss) for name, loss in zip(("elevation", "slope"), losses)
    ]
    answer = compare_predictors([a, b])
    assert answer["status"] == expected
    assert answer["preferred_step"] == (
        "elevation" if expected == "exploratory_preference" else None
    )


@pytest.mark.parametrize(
    "mutator",
    [
        lambda x: x["result"].update(support_sha256="b" * 64),
        lambda x: x["params"].update(buffer_cells=1),
        lambda x: x["result"]["fold_results"][0].update(baseline_sse=21.0),
        lambda x: x["result"]["provenance"]["source_sha256"].update(
            image="changed"
        ),
    ],
)
def test_refuses_noncomparable_evidence(mutator):
    a = item("elevation", [1.0, 2.0, 3.0])
    b = item("slope", [4.0, 5.0, 6.0])
    mutator(b)
    answer = compare_predictors([a, b])
    assert (
        answer["status"] == "not_comparable"
        and answer["preferred_step"] is None
    )
