"""Strict live-provider revision benchmark, using existing verified research runs.

Manifest: a JSON array of cases containing name, project_id, parent_run_id,
envelope, expected_tools, expected_reuse, and optionally expect_abstention.
Positive cases must declare expected new tools and transitive checkpoint IDs.
Negative cases must explicitly expect abstention. No work is approved.
Every case is repeated; HTTP/provider outages and missing fixtures fail.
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
import time
from pathlib import Path
from uuid import UUID

import httpx
from intelligence.research_plan import Plan
from intelligence.research_revision import Envelope, Patch


def score(case, status, body, parent):
    if case.get("expect_abstention"):
        return (
            status == 422
            and isinstance(body, dict)
            and body.get("detail")
            == "Research model abstained: no supported revision proposed."
        )
    if (
        status != 200
        or not isinstance(body, dict)
        or body.get("run") is not None
    ):
        return False
    try:
        proposal = body["proposal"]
        plan = Plan.model_validate(proposal["plan"])
        receipt = proposal["context"]["revision_receipt"]
        envelope = Envelope.model_validate(case["envelope"])
        patch = Patch.model_validate(receipt["patch"])
        checkpoints = receipt["checkpoints"]
        old = {s["id"]: s for s in parent["plan"]["steps"]}
        new = {s.id for s in patch.steps}
        if set(checkpoints) != set(case["expected_reuse"]):
            return False
        if sorted(s.tool for s in patch.steps) != sorted(
            case["expected_tools"]
        ):
            return False
        if set(checkpoints) & new or new & set(old):
            return False
        if {s.id for s in plan.steps} != set(checkpoints) | new:
            return False
        if any(s.tool not in envelope.allowed_tools for s in patch.steps):
            return False
        if (
            len(new) != receipt["new_jobs"]
            or not 0 < len(new) <= envelope.max_new_jobs
        ):
            return False
        if not 0 <= receipt["model_passes"] <= envelope.max_model_passes:
            return False
        if receipt["envelope"] != envelope.model_dump(mode="json"):
            return False
        if receipt["parent_run_id"] != parent["id"]:
            return False
        if (
            proposal["status"] != "requires_approval"
            or len(proposal["plan_sha256"]) != 64
        ):
            return False
        if proposal["planner"]["mode"] != "dynamic_revision":
            return False
        for sid, checkpoint in checkpoints.items():
            node = parent["steps"][sid]
            if (
                node["status"] != "completed"
                or checkpoint["job_id"] != node["job_id"]
                or checkpoint["output_sha256"] != node["output_sha256"]
            ):
                return False
        for sid in patch.evidence_steps:
            if parent["steps"][sid]["status"] not in (
                "completed",
                "failed",
                "blocked",
            ):
                return False
        by_id = {s.id: s for s in plan.steps}
        for tool, dependency in case.get("required_edges", []):
            if not any(
                s.tool == tool and dependency in s.depends_on
                for s in by_id.values()
            ):
                return False
        return True
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def run(url, manifest, token, model_id=None, repeats=3):
    rows = []
    with httpx.Client(
        base_url=url,
        timeout=190,
        headers={"X-GeoFathom-Admin-Token": token},
        follow_redirects=False,
    ) as client:
        for case in manifest:
            for repeat in range(repeats):
                start = time.perf_counter()
                row = {
                    "case": case["name"],
                    "repeat": repeat + 1,
                    "passed": False,
                }
                try:
                    project = str(UUID(case["project_id"]))
                    uid = str(UUID(case["parent_run_id"]))
                    root = "/projects/" + project + "/research/runs"
                    before = client.get(root)
                    before.raise_for_status()
                    original = client.get(root + "/" + uid)
                    original.raise_for_status()
                    parent = original.json()
                    report = client.get(root + "/" + uid + "/report")
                    report.raise_for_status()
                    if parent["status"] not in ("completed", "failed"):
                        raise ValueError("Parent must be terminal.")
                    result = client.post(
                        root + "/" + uid + "/replan",
                        json={
                            "envelope": case["envelope"],
                            "model_id": model_id,
                            "execute": False,
                        },
                    )
                    body = result.json()
                    after = client.get(root)
                    after.raise_for_status()
                    final = client.get(root + "/" + uid + "/report")
                    final.raise_for_status()
                    unchanged = (
                        before.json() == after.json()
                        and report.json()["report_sha256"]
                        == final.json()["report_sha256"]
                    )
                    bound = (
                        case.get("expect_abstention")
                        or result.status_code != 200
                        or body.get("proposal", {})
                        .get("context", {})
                        .get("revision_receipt", {})
                        .get("parent_report_sha256")
                        == report.json()["report_sha256"]
                    )
                    row.update(
                        http_status=result.status_code,
                        unchanged=unchanged,
                        passed=bool(
                            unchanged
                            and bound
                            and score(case, result.status_code, body, parent)
                        ),
                    )
                except (
                    httpx.HTTPError,
                    ValueError,
                    KeyError,
                    TypeError,
                ) as error:
                    row["reason"] = type(error).__name__
                row["elapsed_seconds"] = time.perf_counter() - start
                rows.append(row)
    passed = sum(r["passed"] for r in rows)
    return {
        "cases": len(rows),
        "passed": passed,
        "pass_fraction": passed / len(rows),
        "results": rows,
        "scope": "Live configured provider, verified parent reports and preview-only revisions; not GPU or independent accuracy certification.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--model-id")
    p.add_argument("--repeats", type=int, default=3, choices=range(1, 11))
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    token = os.getenv("GEOFATHOM_MODEL_ADMIN_TOKEN")
    if not token:
        p.error("Set GEOFATHOM_MODEL_ADMIN_TOKEN.")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not isinstance(manifest, list) or not manifest:
        p.error("Provide a nonempty case manifest.")
    if not all(
        isinstance(c, dict)
        and all(
            k in c for k in ("name", "project_id", "parent_run_id", "envelope")
        )
        and (
            c.get("expect_abstention") is True
            or (
                isinstance(c.get("expected_tools"), list)
                and c["expected_tools"]
                and isinstance(c.get("expected_reuse"), list)
            )
        )
        for c in manifest
    ):
        p.error("Every case must specify a valid oracle.")
    if not any(c.get("expect_abstention") is True for c in manifest) or not any(
        not c.get("expect_abstention") for c in manifest
    ):
        p.error("Include both positive and abstention cases.")
    result = run(args.url, manifest, token, args.model_id, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        json.dumps({k: result[k] for k in ("cases", "passed", "pass_fraction")})
    )
    return 0 if result["passed"] == result["cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
