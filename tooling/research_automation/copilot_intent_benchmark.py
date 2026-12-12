"""Live guided-intent acceptance: exact task, abstention and clarification.

The bundled English-language cases are authored reference cases, not an independent
held-out benchmark. A separately supplied JSON case file can be used for
external evaluation. No actual analysis jobs are authorized by this script.
"""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse
import json
import os
from pathlib import Path
from collections import Counter
import httpx
from intelligence.research_copilot import TASKS
from orchestration.reproducibility import canonical_hash

DEFAULT_CASES = (
    Path(__file__).resolve().parents[2]
    / "tooling/research_automation/copilot_intent_cases.json"
)


def validate_cases(cases):
    if not isinstance(cases, list) or not cases:
        raise ValueError("Nonempty case list required.")
    ids = set()
    for c in cases:
        if (
            not isinstance(c, dict)
            or not isinstance(c.get("id"), str)
            or not c["id"]
            or c["id"] in ids
        ):
            raise ValueError("Unique nonempty case IDs required.")
        ids.add(c["id"])
        if c.get("language") != "en":
            raise ValueError("English-language intent cases are required.")
        if (
            not isinstance(c.get("question"), str)
            or not 2 <= len(c["question"]) <= 2000
        ):
            raise ValueError("Invalid reference question.")
        if c.get("expected_status") not in (
            "recommended",
            "clarification",
            "unsupported",
        ):
            raise ValueError("Unknown expected status.")
        if c["expected_status"] == "recommended":
            if c.get("expected_task") not in TASKS:
                raise ValueError("Unknown expected task.")
        elif c.get("expected_task") is not None:
            raise ValueError("Abstention must not specify a task.")


def score(case, body):
    status = body.get("status")
    task = body.get("task")
    live = body.get("planner", {})
    if (
        live.get("mode") != "guided_intent"
        or not live.get("provider")
        or not live.get("model")
    ):
        return False, "missing live provider identity"
    if status != case["expected_status"] or task != case.get("expected_task"):
        return False, "wrong intent or workflow"
    if status == "clarification":
        q = body.get("clarification")
        if not isinstance(q, str) or not q.strip().endswith(("?", "？")):
            return False, "missing clarification"
    if status != "recommended" and body.get("readiness") is not None:
        return False, "abstention proposed work"
    if status == "recommended":
        readiness = body.get("readiness") or {}
        if readiness.get("task") != task or readiness.get("status") not in (
            "needs_inputs",
            "incompatible_inputs",
            "ready_for_review",
        ):
            return False, "invalid readiness"
    return True, None


def summarize(rows):
    groups = {}
    for row in rows:
        for group in (
            "all",
            "status:" + row["expected_status"],
            "language:" + row["language"],
        ):
            counts = groups.setdefault(group, Counter())
            counts["total"] += 1
            counts["passed"] += int(row["passed"])
    return {
        k: {
            "total": v["total"],
            "passed": v["passed"],
            "accuracy": v["passed"] / v["total"],
        }
        for k, v in sorted(groups.items())
    }


def run(url, project, token, model, cases, repeat):
    validate_cases(cases)
    # Context is deliberately source-free; intent must not change merely
    # because a DEM or optical image has not been selected.
    context = {
        "area": {
            "type": "Polygon",
            "coordinates": [
                [
                    [-83, 40],
                    [-82.999, 40],
                    [-82.999, 40.001],
                    [-83, 40.001],
                    [-83, 40],
                ]
            ],
        }
    }
    root = "/projects/" + project + "/research"
    rows = []
    with httpx.Client(
        base_url=url,
        headers={"X-GeoFathom-Admin-Token": token},
        timeout=190,
        follow_redirects=False,
    ) as client:
        response = client.get(root + "/runs")
        response.raise_for_status()
        initial = response.json()["runs"]
        identity = client.get(root + "/copilot/qualification-identity")
        identity.raise_for_status()
        software = identity.json()["software"]
        for trial in range(repeat):
            for case in cases:
                row = {
                    "id": case["id"],
                    "trial": trial + 1,
                    "language": case.get("language", "unspecified"),
                    "expected_status": case["expected_status"],
                    "expected_task": case.get("expected_task"),
                    "passed": False,
                }
                try:
                    response = client.post(
                        root + "/copilot/intent",
                        json={
                            "question": case["question"],
                            "context": context,
                            "model_id": model,
                        },
                    )
                    response.raise_for_status()
                    body = response.json()
                    row["observed_status"] = body.get("status")
                    row["observed_task"] = body.get("task")
                    row["planner"] = body.get("planner")
                    row["passed"], row["reason"] = score(case, body)
                except (
                    httpx.HTTPError,
                    ValueError,
                    TypeError,
                    KeyError,
                ) as exc:
                    row["reason"] = str(exc)[:200]
                rows.append(row)
        response = client.get(root + "/runs")
        response.raise_for_status()
        if response.json()["runs"] != initial:
            raise RuntimeError(
                "Run state changed during intent-only benchmark; isolate the project."
            )
        identity = client.get(root + "/copilot/qualification-identity")
        identity.raise_for_status()
        if identity.json()["software"] != software:
            raise RuntimeError(
                "Service identity changed during intent benchmark."
            )
    return {
        "software": software,
        "case_sha256": canonical_hash(cases),
        "repeat": repeat,
        "summary": summarize(rows),
        "results": rows,
        "qualification": "Exact reference labels on this case set; not independent geographic accuracy or a guarantee of real-world intent understanding.",
    }


def main():
    from uuid import UUID

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--project-id", required=True, type=UUID)
    p.add_argument("--model-id")
    p.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    p.add_argument("--repeat", type=int, choices=range(1, 6), default=1)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--minimum-intent-accuracy", type=float, default=0.95)
    p.add_argument("--minimum-unsupported-accuracy", type=float, default=0.98)
    p.add_argument("--minimum-clarification-accuracy", type=float, default=0.95)
    args = p.parse_args()
    token = os.getenv("GEOFATHOM_MODEL_ADMIN_TOKEN")
    if not token:
        p.error("Set GEOFATHOM_MODEL_ADMIN_TOKEN.")
    if any(
        not 0 <= v <= 1
        for v in (
            args.minimum_intent_accuracy,
            args.minimum_unsupported_accuracy,
            args.minimum_clarification_accuracy,
        )
    ):
        p.error("Thresholds must be in [0,1].")
    result = run(
        args.url,
        str(args.project_id),
        token,
        args.model_id,
        json.loads(args.cases.read_text(encoding="utf-8")),
        args.repeat,
    )
    thresholds = {
        "status:recommended": args.minimum_intent_accuracy,
        "status:unsupported": args.minimum_unsupported_accuracy,
        "status:clarification": args.minimum_clarification_accuracy,
    }
    result["thresholds"] = thresholds
    result["passed"] = all(
        result["summary"].get(k, {}).get("accuracy", -1) >= v
        for k, v in thresholds.items()
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(result["summary"], indent=2))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
