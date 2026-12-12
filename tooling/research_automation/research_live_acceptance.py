"""Live provider AND executed real-region scientific acceptance.

Manifest is an operator-authored JSON array. Each positive case specifies
project_id, question, ResearchContext, exact expected tool/parameter sequence,
required source hashes, and independently established numeric metric bounds.
No synthetic oracle is represented as independent real-region accuracy.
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
import hashlib
import io
import zipfile
import json
import math
import os
import time
from pathlib import Path
from uuid import UUID
import httpx
from intelligence.research_plan import Plan, ResearchContext
from orchestration.reproducibility import canonical_hash


def validate_manifest(cases):
    if not isinstance(cases, list) or not 1 <= len(cases) <= 100:
        raise ValueError("Provide 1–100 approved benchmark cases.")
    names = set()
    for case in cases:
        if (
            not isinstance(case, dict)
            or not isinstance(case.get("name"), str)
            or not case["name"]
            or case["name"] in names
        ):
            raise ValueError(
                "Benchmark case names must be unique and nonempty."
            )
        names.add(case["name"])
        UUID(case["project_id"])
        ResearchContext.model_validate(case["context"])
        if (
            not isinstance(case["question"], str)
            or not 2 <= len(case["question"]) <= 2000
        ):
            raise ValueError("Invalid question.")
        if case.get("expect_abstention"):
            continue
        expected = case["expected_steps"]
        if not isinstance(expected, list) or not 1 <= len(expected) <= 12:
            raise ValueError("Exact expected steps required; max 12.")
        if any(
            not isinstance(s.get("tool"), str)
            or not isinstance(s.get("params"), dict)
            or not isinstance(s.get("metrics"), dict)
            or not s["metrics"]
            for s in expected
        ):
            raise ValueError(
                "Every step needs exact parameters and preregistered metric intervals."
            )
        for step in expected:
            for bounds in step["metrics"].values():
                if (
                    not isinstance(bounds, list)
                    or len(bounds) != 2
                    or any(
                        isinstance(v, bool)
                        or not isinstance(v, (int, float))
                        or not math.isfinite(v)
                        for v in bounds
                    )
                    or bounds[0] > bounds[1]
                ):
                    raise ValueError(
                        "Invalid independently supplied metric interval."
                    )
        if not case.get("reference_source") or not case.get("cohort"):
            raise ValueError("Declare reference provenance and cohort.")
        hashes = case["source_sha256"]
        if (
            not isinstance(hashes, dict)
            or not hashes
            or any(
                not isinstance(v, str)
                or len(v) != 64
                or any(c not in "0123456789abcdef" for c in v)
                for v in hashes.values()
            )
        ):
            raise ValueError(
                "Bind reference evaluation to approved source SHA-256."
            )
    # Cohorts may reuse inputs internally, but not across claimed independent cohorts.
    ownership = {}
    for case in cases:
        if case.get("expect_abstention"):
            continue
        for digest in case["source_sha256"].values():
            if digest in ownership and ownership[digest] != case["cohort"]:
                raise ValueError(
                    "Distinct cohorts share source bytes; independence not established."
                )
            ownership[digest] = case["cohort"]


def validate_blind_five(cases):
    """Freeze five independent region/task contracts before live execution."""
    from shapely.geometry import shape

    validate_manifest(cases)
    if len(cases) != 5 or any(case.get("expect_abstention") for case in cases):
        raise ValueError(
            "Blind qualification requires five positive real-region cases."
        )
    if len({case["cohort"] for case in cases}) != 5:
        raise ValueError("Blind cases require five separate cohorts.")
    if len({case["project_id"] for case in cases}) != 5:
        raise ValueError("Blind cases require separate project identities.")
    domains = [case.get("task_family") for case in cases]
    if (
        any(
            not isinstance(value, str) or not value.strip() for value in domains
        )
        or len(set(domains)) != 5
    ):
        raise ValueError("Declare five distinct scientific task families.")
    task_sets = [
        frozenset(
            step["tool"]
            for step in case["expected_steps"]
            if step["tool"] != "measure"
        )
        for case in cases
    ]
    if any(not tools for tools in task_sets) or len(set(task_sets)) != 5:
        raise ValueError(
            "Five distinct nontrivial scientific tool sets are required."
        )
    areas = []
    for case in cases:
        if not case["context"].get("area"):
            raise ValueError("Preregister each geographic AOI explicitly.")
        g = shape(case["context"]["area"])
        if (
            g.geom_type not in ("Polygon", "MultiPolygon")
            or g.is_empty
            or not g.is_valid
            or g.area <= 0
        ):
            raise ValueError("Invalid preregistered geographic polygon.")
        if any(g.intersection(other).area > 0 for other in areas):
            raise ValueError("Blind study areas must not overlap.")
        areas.append(g)


def check_publication(data, report):
    from intelligence.research_publication import _validate
    from intelligence.research_figure_style import PROFILE, validate_artifacts

    receipts = _validate(data, report)
    rendered = [r for r in receipts if r["status"] == "rendered"]
    if not rendered or len(rendered) != len(receipts):
        raise ValueError("Full positive-case figure coverage required.")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for receipt in rendered:
            quality = validate_artifacts(
                archive.read(receipt["png"]), archive.read(receipt["svg"])
            )
            recorded = receipt.get("render_quality", {})
            if recorded.get("profile") != PROFILE or any(
                recorded.get(k) != v for k, v in quality.items()
            ):
                raise ValueError(
                    "Publication did not pass current figure profile: "
                    + receipt["kind"]
                )
    from intelligence.research_figure_catalog import figure_inventory, figure_category, resolved_specs

    inventory = figure_inventory(receipts)
    if report["plan"].get("figure_policy") == "professional":
        required = {
            x["source_step"]
            for x in resolved_specs(report["plan"])
            if figure_category(x["kind"]) != "scientific_statistic"
        }
        actual = {
            x["source_step"]
            for x in rendered
            if figure_category(x["kind"]) != "scientific_statistic"
        }
        if required != actual:
            raise ValueError(
                "Professional spatial figure coverage differs from approved plan."
            )
    return {
        "archive_sha256": hashlib.sha256(data).hexdigest(),
        "figure_count": len(rendered),
        "figure_inventory": inventory,
        "render_profile": PROFILE,
        "automated_quality": "passed",
        "visual_review": "required_separately",
    }


def source_hashes(context):
    return {
        **{role: a["sha256"] for role, a in context.get("assets", {}).items()},
        **{
            role: a["sha256"]
            for role, a in context.get("cloud_assets", {}).items()
        },
    }


def check_proposal(case, body):
    plan = Plan.model_validate(body["plan"])
    expected = case["expected_steps"]
    if (
        len(plan.steps) != len(expected)
        or body["status"] != "requires_approval"
        or not body.get("plan_sha256")
    ):
        raise ValueError("Planner returned unexpected scope.")
    if body.get("planner", {}).get("mode") not in (
        "llm",
        "language_model",
        "model",
        "configured_model",
    ):
        # Accept only explicit live-provider metadata, not offline preset.
        planner = body.get("planner", {})
        if (
            not planner.get("provider")
            or not planner.get("model")
            or planner.get("mode") in ("explicit_preset", "locked_holdout")
        ):
            raise ValueError("No actual language-model planner metadata.")
    if source_hashes(body["context"]) != case["source_sha256"]:
        raise ValueError("Approved inputs differ from independent manifest.")
    for j, (step, expect) in enumerate(zip(plan.steps, expected)):
        if (
            step.tool != expect["tool"]
            or step.params != expect["params"]
            or step.when is not None
        ):
            raise ValueError(
                "Plan tool, parameters or condition differs from preregistration."
            )
        positions = {s.id: k for k, s in enumerate(plan.steps)}
        if sorted(positions[d] for d in step.depends_on) != sorted(
            expect.get("depends_on", [])
        ):
            raise ValueError(
                "Plan dependency structure differs from preregistration."
            )
    if plan.optimization or plan.model_selection or plan.holdout:
        raise ValueError(
            "Benchmark must not approve unregistered adaptive experiments."
        )
    return plan


def check_report(case, proposal, report, project, run):
    digest = report.get("report_sha256")
    if (
        canonical_hash(
            {k: v for k, v in report.items() if k != "report_sha256"}
        )
        != digest
    ):
        raise ValueError("Report checksum mismatch.")
    if (
        report["project_id"] != project
        or report["run_id"] != run
        or not report["complete"]
        or report["status"] != "completed"
        or report["plan_sha256"] != proposal["plan_sha256"]
        or source_hashes(report["context"]) != case["source_sha256"]
    ):
        raise ValueError("Report identity, completion or sources differ.")
    sections = report["sections"]
    if len(sections) != len(case["expected_steps"]):
        raise ValueError("Report scope differs.")
    metrics = []
    for section, expect, step in zip(
        sections, case["expected_steps"], proposal["plan"]["steps"]
    ):
        if (
            section["step"] != step["id"]
            or section["tool"] != expect["tool"]
            or section["status"] != "completed"
            or section["verification"] != "contract_and_input_identity_checked"
        ):
            raise ValueError("Unverified or incomplete step.")
        receipt = section["evidence"]["execution_receipt"]
        if not receipt or receipt["step_id"] != section["step"]:
            raise ValueError("Missing matching execution receipt.")
        for key, (lo, hi) in expect["metrics"].items():
            value = section["metrics"].get(key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not lo <= value <= hi
            ):
                raise ValueError("Metric outside preregistered range: " + key)
            metrics.append(
                {
                    "step": section["step"],
                    "metric": key,
                    "observed": value,
                    "lower": lo,
                    "upper": hi,
                }
            )
    return metrics


def run(
    url, cases, token, model, timeout, *, blind_five=False, publication_dir=None
):
    if blind_five:
        validate_blind_five(cases)
        if publication_dir is None:
            raise ValueError(
                "Blind qualification requires a publication output directory."
            )
    else:
        validate_manifest(cases)
    if publication_dir is not None:
        publication_dir = Path(publication_dir)
        publication_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    software = None
    with httpx.Client(
        base_url=url,
        headers={"X-GeoFathom-Admin-Token": token},
        timeout=httpx.Timeout(1900, connect=30),
        follow_redirects=False,
    ) as client:
        for index, case in enumerate(cases, 1):
            row = {
                "name": case["name"],
                "cohort": case.get("cohort"),
                "passed": False,
            }
            start = time.monotonic()
            uid = None
            project = str(UUID(case["project_id"]))
            root = "/projects/" + project + "/research"
            try:
                identity = client.get(root + "/copilot/qualification-identity")
                identity.raise_for_status()
                observed = identity.json()["software"]
                if software is None:
                    software = observed
                if observed != software:
                    raise ValueError(
                        "Service software changed during acceptance."
                    )
                response = client.post(
                    root + "/plan",
                    json={
                        "question": case["question"],
                        "context": case["context"],
                        "model_id": model,
                    },
                )
                body = response.json()
                if case.get("expect_abstention"):
                    detail = body.get("detail", "")
                    row["passed"] = (
                        response.status_code == 422
                        and isinstance(detail, str)
                        and any(
                            x in detail.lower()
                            for x in (
                                "validation error",
                                "unavailable tool inputs",
                                "unsupported",
                                "empty steps",
                            )
                        )
                    )
                    if not row["passed"]:
                        row["reason"] = "No explicit safe abstention."
                else:
                    response.raise_for_status()
                    plan = check_proposal(case, body)
                    if (
                        publication_dir is not None
                        and plan.figure_policy
                        not in ("all_steps", "professional")
                    ):
                        raise ValueError(
                            "Full scientific publication required by the benchmark."
                        )
                    response = client.post(
                        root + "/runs",
                        json={
                            "question": case["question"],
                            "context": case["context"],
                            "plan": plan.model_dump(mode="json"),
                            "plan_sha256": body["plan_sha256"],
                            "autonomous": False,
                        },
                    )
                    response.raise_for_status()
                    uid = response.json()["id"]
                    row["run_id"] = uid
                    deadline = time.monotonic() + timeout
                    while True:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Execution acceptance timeout.")
                        status = client.post(root + "/runs/" + uid + "/advance")
                        status.raise_for_status()
                        state = status.json()
                        if state["status"] == "completed":
                            break
                        if state["status"] in ("failed", "cancelled"):
                            raise ValueError("Research execution failed.")
                        time.sleep(0.5)
                    response = client.get(root + "/runs/" + uid + "/report")
                    response.raise_for_status()
                    report = response.json()
                    if report["context"]["software"] != software:
                        raise ValueError(
                            "Executed scientific software differs from benchmark service."
                        )
                    row["metrics"] = check_report(
                        case, body, report, project, uid
                    )
                    row["report_sha256"] = report["report_sha256"]
                    row["planner"] = body.get("planner", {})
                    if publication_dir is not None:
                        with client.stream(
                            "GET",
                            root + "/runs/" + uid + "/report",
                            params={"format": "zip"},
                        ) as response:
                            response.raise_for_status()
                            chunks = []
                            length = 0
                            for chunk in response.iter_bytes():
                                length += len(chunk)
                                if length > 48_000_000:
                                    raise ValueError(
                                        "Publication download exceeds bounded size."
                                    )
                                chunks.append(chunk)
                        data = b"".join(chunks)
                        row["publication"] = check_publication(data, report)
                        output = publication_dir / f"case-{index:02d}.zip"
                        with output.open("xb") as stream:
                            stream.write(data)
                        row["publication"]["path"] = str(output)
                    row["passed"] = True
            except (
                httpx.HTTPError,
                ValueError,
                TypeError,
                KeyError,
                TimeoutError,
                OSError,
                zipfile.BadZipFile,
            ) as error:
                row["reason"] = str(error)[:240]
                if uid:
                    try:
                        client.post(root + "/runs/" + uid + "/cancel")
                    except httpx.HTTPError:
                        pass
            row["elapsed_seconds"] = time.monotonic() - start
            rows.append(row)
    return {
        "software": software,
        "manifest_sha256": canonical_hash(cases),
        "cases": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "results": rows,
        "blind_five": blind_five,
        "publication_visual_review": "required"
        if publication_dir is not None
        else "not_requested",
        "scope": "Live planner and executed manifest cases. Reference independence and metric validity depend on the externally supplied reference provenance; passing does not certify all real-world scientific accuracy.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model-id")
    p.add_argument("--timeout", type=int, default=600, choices=range(30, 3601))
    p.add_argument("--execute-approved-manifest", action="store_true")
    p.add_argument("--blind-five", action="store_true")
    p.add_argument("--publication-dir", type=Path)
    args = p.parse_args()
    token = os.getenv("GEOFATHOM_MODEL_ADMIN_TOKEN")
    if not token or not args.execute_approved_manifest:
        p.error(
            "Set operator token and explicitly authorize manifest execution."
        )
    cases = json.loads(args.manifest.read_text(encoding="utf-8"))
    result = run(
        args.url,
        cases,
        token,
        args.model_id,
        args.timeout,
        blind_five=args.blind_five,
        publication_dir=args.publication_dir,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"{result['passed']}/{result['cases']} passed")
    return int(result["passed"] != result["cases"])


if __name__ == "__main__":
    raise SystemExit(main())
