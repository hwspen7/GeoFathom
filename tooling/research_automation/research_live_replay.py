"""Live LLM regression on previously qualified, real scientific protocols.

This is a known-case replay, not blind geographic generalization or an
independent accuracy test. No historical plan is submitted as a model preset.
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
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import time
from uuid import uuid4

import httpx
from shapely.geometry import shape

from intelligence.research_plan import Plan, ResearchContext, research_software, TOOLS
from intelligence.research_figure_catalog import resolved_specs
from orchestration.reproducibility import canonical_hash
from tooling.research_live_acceptance import check_publication
from tooling.atlas_render_runtime import atomic


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, value):
    atomic(path, json.dumps(value, indent=2, allow_nan=False).encode())


def signatures(plan):
    """Map each node to its computation and dependency signature, not its ID."""
    by_id = {s.id: s for s in plan.steps}
    seen = {}

    def visit(sid):
        if sid in seen:
            return seen[sid]
        s = by_id[sid]
        params = dict(s.params)
        for key in ("source_step", "comparison_step"):
            if key in params:
                params[key] = visit(params[key])
        gate = s.when.model_dump(mode="json") if s.when else None
        if gate:
            gate["source_step"] = visit(gate["source_step"])
        seen[sid] = canonical_hash(
            {
                "tool": s.tool,
                "params": params,
                "dependencies": sorted(visit(d) for d in s.depends_on),
                "when": gate,
            }
        )
        return seen[sid]

    for sid in by_id:
        visit(sid)
    return seen


def comparable(plan):
    require(
        not (
            plan.hypotheses
            or plan.optimization
            or plan.model_selection
            or plan.holdout
        ),
        "Replay does not certify adaptive experiment policies.",
    )
    return plan


def figure_signatures(plan, ids):
    return Counter(
        (f["kind"], ids[f["source_step"]])
        for f in resolved_specs(plan.model_dump(mode="json"))
    )


def bindings(context):
    return {
        k: context.get(k)
        for k in (
            "area_sha256",
            "assets",
            "cloud_assets",
            "models",
            "vector_sha256",
            "reference_layer",
            "network_layer",
            "spectral_bands",
            "optical_config",
            "raster_config",
            "max_pixels",
            "memory_mb",
        )
    }


def read_cases(campaign):
    rows = {}
    for path in sorted(Path(campaign).glob("*/runs/protocol-*/request.json")):
        report_path = path.with_name("report.json")
        if not report_path.is_file():
            continue
        request = json.loads(path.read_bytes())
        report = json.loads(report_path.read_bytes())
        require(
            canonical_hash(
                {k: v for k, v in report.items() if k != "report_sha256"}
            )
            == report.get("report_sha256"),
            "Historical report checksum mismatch: " + str(report_path),
        )
        if not report.get("complete") or report.get("status") != "completed":
            continue
        plan = comparable(Plan.model_validate(request["plan"]))
        require(
            report["plan"] == plan.model_dump(mode="json"),
            "Historical report plan differs.",
        )
        require(
            all(
                s["status"] == "completed"
                and s["verification"] == "contract_and_input_identity_checked"
                for s in report["sections"]
            ),
            "Historical scientific verification missing.",
        )
        target = path.parent.name.removeprefix("protocol-").replace("-", "_")
        require(
            target in TOOLS and any(s.tool == target for s in plan.steps),
            "Unexpected protocol target.",
        )
        ResearchContext.model_validate(request["context"])
        rows.setdefault(
            target,
            {
                "target": target,
                "request": request,
                "report": report,
                "source": str(path),
            },
        )
    require(rows, "No completed historical protocols found.")
    return list(rows.values())


def select_cases(rows, count, seed, distinct_regions=False):
    rng = random.Random(seed)
    ordered = list(rows)
    rng.shuffle(ordered)
    if distinct_regions:
        chosen = []
        families = set()
        areas = []
        for row in ordered:
            family = row["target"].split("_")[0]
            area = shape(row["report"]["context"]["area"])
            if family in families or any(area.intersects(a) for a in areas):
                continue
            families.add(family)
            areas.append(area)
            chosen.append(row)
            if len(chosen) == count:
                break
        require(
            len(chosen) == count,
            "Insufficient disjoint known regions and task families.",
        )
        return chosen
    return [ordered[i % len(ordered)] for i in range(count)]


def question_for(row, variant):
    plan = Plan.model_validate(row["request"]["plan"])
    specs = [
        {
            "id": s.id,
            "tool": s.tool,
            "params": s.params,
            "depends_on": s.depends_on,
            **({"when": s.when.model_dump(mode="json")} if s.when else {}),
        }
        for s in plan.steps
    ]
    prefix = (
        row["request"]["question"] + " "
        if variant == 0
        else "Conduct this reviewed scientific study using the selected real inputs. "
    )
    question = (
        prefix
        + "Required exact tool multiset: "
        + ", ".join(s.tool for s in plan.steps)
        + ". Preserve these operation parameters and dependency references: "
        + json.dumps(specs, separators=(",", ":"), ensure_ascii=False)
        + ". Figure policy: "
        + plan.figure_policy
        + "."
    )
    if plan.figures:
        question += (
            " Required figures: "
            + json.dumps(
                [f.model_dump(mode="json") for f in plan.figures],
                separators=(",", ":"),
            )
            + "."
        )
    require(
        len(question) <= 2000,
        "Protocol question exceeds the API question budget.",
    )
    return question


def checked_plan(row, proposal, software, model):
    expected = comparable(Plan.model_validate(row["request"]["plan"]))
    actual = comparable(Plan.model_validate(proposal["plan"]))
    planner = proposal.get("planner", {})
    require(
        planner.get("mode") == "language_model"
        and planner.get("provider")
        and planner.get("model")
        and planner.get("model_id") == model,
        "No selected live model planner provenance.",
    )
    require(
        proposal["status"] == "requires_approval"
        and proposal.get("plan_sha256"),
        "Approval seal missing.",
    )
    require(
        proposal["context"]["software"] == software,
        "Service software fingerprint differs.",
    )
    require(
        bindings(proposal["context"]) == bindings(row["report"]["context"]),
        "Scientific input bindings differ.",
    )
    old, new = signatures(expected), signatures(actual)
    require(
        Counter(old.values()) == Counter(new.values()),
        "Tool, parameter or dependency graph differs.",
    )
    require(
        expected.figure_policy == actual.figure_policy, "Figure policy differs."
    )
    require(
        not (figure_signatures(expected, old) - figure_signatures(actual, new)),
        "Required figure missing.",
    )
    return actual


def checked_report(row, proposal, report, run_id):
    require(
        canonical_hash(
            {k: v for k, v in report.items() if k != "report_sha256"}
        )
        == report.get("report_sha256"),
        "New report checksum mismatch.",
    )
    require(
        report["complete"]
        and report["status"] == "completed"
        and report["run_id"] == run_id
        and report["project_id"] == row["report"]["project_id"]
        and report["plan_sha256"] == proposal["plan_sha256"]
        and report["context"] == proposal["context"]
        and report["plan"] == proposal["plan"],
        "Execution is not the approved plan.",
    )
    previous = signatures(Plan.model_validate(row["request"]["plan"]))
    current = signatures(Plan.model_validate(proposal["plan"]))
    historical = {previous[s["step"]]: s for s in row["report"]["sections"]}
    require(
        len(historical) == len(previous),
        "Ambiguous identical historical node signatures.",
    )
    checked = []
    require(
        len(report["sections"]) == len(current)
        and {s["step"] for s in report["sections"]} == set(current),
        "Executed node scope differs.",
    )
    for s in report["sections"]:
        require(
            s["status"] == "completed"
            and s["verification"] == "contract_and_input_identity_checked"
            and s["evidence"]["execution_receipt"]["step_id"] == s["step"],
            "Unverified scientific result.",
        )
        prior = historical[current[s["step"]]]
        for key, value in prior["metrics"].items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                continue
            actual = s["metrics"].get(key)
            require(
                isinstance(actual, (int, float))
                and not isinstance(actual, bool)
                and math.isfinite(actual)
                and math.isclose(actual, value, rel_tol=1e-6, abs_tol=1e-8),
                "Replay metric differs: " + key,
            )
            checked.append(
                {
                    "step": s["step"],
                    "metric": key,
                    "historical": value,
                    "actual": actual,
                }
            )
    require(checked, "No comparable verified numerical metrics.")
    return checked


def run(args):
    token = os.getenv("GEOFATHOM_MODEL_ADMIN_TOKEN")
    require(token, "Operator token is required.")
    rows = read_cases(args.campaign)
    if args.count >= len(TOOLS) and not args.distinct_regions:
        require(
            {r["target"] for r in rows} == set(TOOLS),
            "Full known-tool replay requires all 56 historical targets.",
        )
    chosen = select_cases(rows, args.count, args.seed, args.distinct_regions)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    software = research_software()
    manifest = [
        {
            "target": r["target"],
            "source": r["source"],
            "question": question_for(r, int(i >= len(rows))),
            "project_id": r["report"]["project_id"],
            "historical_report_sha256": r["report"]["report_sha256"],
        }
        for i, r in enumerate(chosen)
    ]
    save(output / "manifest.json", manifest)
    result = {
        "scope": "Known real-region protocol replay; not blind or independent accuracy.",
        "planning_mode": args.planning_mode,
        "model_id": args.model_id,
        "seed": args.seed,
        "software": software,
        "execute": args.execute,
        "expected": len(chosen),
        "results": [],
    }

    def checkpoint():
        rr = result["results"]
        result.update(
            planning_passed=sum(x.get("planning_passed", False) for x in rr),
            execution_passed=sum(x.get("execution_passed", False) for x in rr),
            passed=sum(x["passed"] for x in rr),
            distinct_passed_targets=len(
                {x["target"] for x in rr if x["passed"]}
            ),
            explicit_protocol_passed=sum(
                x["passed"] and x.get("compilation_mode") == "explicit_protocol"
                for x in rr
            ),
            model_generated_passed=sum(
                x["passed"]
                and x.get("compilation_mode") == "model_generated_dag"
                for x in rr
            ),
            operation_slots_passed=sum(
                x["passed"]
                and x.get("model_generation_strategy") == "operation_slots"
                for x in rr
            ),
            full_dag_generated_passed=sum(
                x["passed"] and x.get("model_generation_strategy") == "full_dag"
                for x in rr
            ),
            manifest_sha256=canonical_hash(manifest),
        )
        save(output / "summary.json", result)

    checkpoint()
    with httpx.Client(
        base_url=args.url,
        headers={"X-GeoFathom-Admin-Token": token},
        timeout=httpx.Timeout(960, connect=15),
        follow_redirects=False,
    ) as client:

        def post(path, data=None):
            r = (
                client.post(path, json=data)
                if data is not None
                else client.post(path)
            )
            if not r.is_success:
                raise ValueError(
                    "HTTP " + str(r.status_code) + ": " + r.text[:600]
                )
            return r.json()

        def get(path):
            r = client.get(path)
            r.raise_for_status()
            return r.json()

        for i, (row, case) in enumerate(zip(chosen, manifest), 1):
            start = time.monotonic()
            uid = None
            status = {
                "target": row["target"],
                "case": i,
                "passed": False,
                "planning_passed": False,
                "execution_passed": False,
            }
            folder = output / f"case-{i:03d}"
            folder.mkdir()
            root = "/projects/" + case["project_id"] + "/research"
            try:
                require(
                    get(root + "/copilot/qualification-identity")["software"]
                    == software,
                    "API must use current candidate.",
                )
                proposal = post(
                    root + "/plan",
                    {
                        "question": case["question"],
                        "context": row["request"]["context"],
                        "model_id": args.model_id,
                        "planning_mode": args.planning_mode,
                    },
                )
                save(folder / "proposal.json", proposal)
                provenance = proposal.get("planner", {})
                status["compilation_mode"] = provenance.get("compilation_mode")
                status["model_role"] = provenance.get(
                    "model_role", "dag_generation"
                )
                status["model_generation_strategy"] = provenance.get(
                    "model_generation_strategy"
                )
                status["autonomous_planning"] = provenance.get(
                    "autonomous_planning", False
                )
                required_mode = (
                    "model_generated_dag"
                    if args.planning_mode == "model_generated"
                    else "explicit_protocol"
                )
                require(
                    status["compilation_mode"] == required_mode,
                    "Unexpected compiler provenance; refusing to mix benchmark modes.",
                )
                plan = checked_plan(row, proposal, software, args.model_id)
                status["planning_passed"] = True
                status["planning_seconds"] = time.monotonic() - start
                if args.execute:
                    created = post(
                        root + "/runs",
                        {
                            "question": case["question"],
                            "context": row["request"]["context"],
                            "plan": plan.model_dump(mode="json"),
                            "plan_sha256": proposal["plan_sha256"],
                            "autonomous": False,
                            "request_id": str(uuid4()),
                        },
                    )
                    uid = created["id"]
                    status["run_id"] = uid
                    deadline = time.monotonic() + args.execution_timeout
                    while time.monotonic() < deadline:
                        state = post(root + "/runs/" + uid + "/advance")
                        if state["status"] == "completed":
                            break
                        require(
                            state["status"] not in ("failed", "cancelled"),
                            "Scientific execution failed.",
                        )
                        time.sleep(1)
                    else:
                        raise TimeoutError(
                            "Execution acceptance deadline exceeded."
                        )
                    report = get(root + "/runs/" + uid + "/report")
                    save(folder / "report.json", report)
                    status["metrics"] = checked_report(
                        row, proposal, report, uid
                    )
                    archive = folder / "research.zip"
                    with client.stream(
                        "GET",
                        root + "/runs/" + uid + "/report",
                        params={"format": "zip"},
                    ) as r:
                        r.raise_for_status()
                        size = 0
                        with archive.open("xb") as f:
                            for chunk in r.iter_bytes():
                                size += len(chunk)
                                require(
                                    size <= 48_000_000,
                                    "Publication exceeds byte budget.",
                                )
                                f.write(chunk)
                    status["publication"] = check_publication(
                        archive.read_bytes(), report
                    )
                    status["execution_passed"] = True
                status["passed"] = True
            except (
                httpx.HTTPError,
                ValueError,
                TypeError,
                KeyError,
                OSError,
                RuntimeError,
            ) as exc:
                status["reason"] = str(exc)[:1000]
                if uid:
                    try:
                        client.post(root + "/runs/" + uid + "/cancel")
                    except httpx.HTTPError:
                        pass
            status["elapsed_seconds"] = time.monotonic() - start
            result["results"].append(status)
            checkpoint()
            print(
                f"{i}/{len(chosen)} {row['target']}: {'PASS' if status['passed'] else 'FAIL'} {status.get('reason','')}",
                flush=True,
            )
    print(
        f"Explicit protocol passes: {result['explicit_protocol_passed']}; model-generated DAG passes: {result['model_generated_passed']}",
        flush=True,
    )
    print(
        f"Full DAG generated passes: {result['full_dag_generated_passed']}; constrained operation-slot recovery passes: {result['operation_slots_passed']}",
        flush=True,
    )
    print(
        f"LIVE KNOWN-CASE REPLAY: {result['passed']}/{len(chosen)}; planning={result['planning_passed']}; execution={result['execution_passed']}",
        flush=True,
    )
    return int(result["passed"] != len(chosen))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-id", default="local-saluki")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--count", type=int, choices=range(1, 101), default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--distinct-regions", action="store_true")
    parser.add_argument(
        "--planning-mode",
        choices=("auto", "model_generated"),
        default="model_generated",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--execution-timeout", type=int, choices=range(30, 3601), default=1800
    )
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
