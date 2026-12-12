import pytest
from tooling.copilot_rc import exact_ci, WORKFLOWS, gpu_check, manifest_check, intent_check


def test_rc_requires_exact_successful_commit_and_latest_attempt():
    rows = [
        {
            "workflowName": name,
            "headSha": "a",
            "status": "completed",
            "conclusion": "success",
            "databaseId": i + 1,
            "event": "push",
        }
        for i, name in enumerate(WORKFLOWS)
    ]
    assert set(exact_ci(rows, "a")) == set(WORKFLOWS)
    with pytest.raises(ValueError, match="Missing"):
        exact_ci(rows, "b")
    with pytest.raises(ValueError, match="not successful"):
        exact_ci(
            rows
            + [
                {
                    **rows[0],
                    "databaseId": 99,
                    "status": "queued",
                    "conclusion": None,
                }
            ],
            "a",
        )
    with pytest.raises(ValueError, match="Missing"):
        exact_ci(rows[:-1], "a")


def test_rc_gpu_cannot_substitute_short_or_invalid_run():
    r = {
        "model_id": "m",
        "gpu": "NVIDIA GeForce RTX 4070 Ti SUPER",
        "runs": 100,
        "median_latency_ms": 4.0,
        "p95_latency_ms": 6.0,
        "throughput_tiles_per_second": 220.0,
        "gpu_total_mb": 16384,
        "gpu_peak_observed_mb": 4000,
    }
    gpu_check(r, "m")
    for update in (
        {"runs": 99},
        {"p95_latency_ms": 3.0},
        {"gpu_peak_observed_mb": 20000},
        {"gpu": "CPU"},
    ):
        with pytest.raises(ValueError):
            gpu_check({**r, **update}, "m")


def test_rc_rejects_bundled_intent_examples_and_empty_regions():
    import json
    from tooling.copilot_intent_benchmark import DEFAULT_CASES

    with pytest.raises(ValueError, match="separately authored"):
        intent_check(json.loads(DEFAULT_CASES.read_text(encoding="utf-8")))
    with pytest.raises(ValueError):
        manifest_check([])
